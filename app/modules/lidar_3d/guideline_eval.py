"""Score auto label output against the guideline ground truth (``guideline_gt.py``), along the guideline's reviewer
criteria (section 7).

A prediction and a GT box of the same guideline class match when their centres are within ``MATCH_M`` in bird's-eye
view (greedy, most confident prediction first, per frame). Then, per criterion:

* **Taxonomy & Completeness**: mAP over the 8 classes (nuScenes-style AP, which also counts the interpolated
  occluded GT boxes), and recall / precision per class at ``MATCH_M``; predictions outside the 8 classes or beyond
  the class range.
* **Cuboid Accuracy**: share of matched boxes whose L, W and H are all within the guideline's tolerance of the GT
  (vehicle 5 %, others 10 %); centre error; bottom (ground contact) error.
* **Heading & Yaw**: share of matched boxes facing the wrong way (off by more than 150 degrees; barriers have no
  front), mean heading error.
* **Size Consistency**: share of predicted tracks whose L / W / H vary more than 5 % along the track.
* **Track ID & Interpolation**: ID switches (a GT track matched by another predicted id than the frame before),
  predicted ids covering more than one GT track (an id reused), gaps inside predicted tracks (outside then back),
  and how well ``occluded`` agrees with the GT on matched boxes. ID switches also come normalised: MOTA and IDF1
  (GT tracks paired one-to-one with predicted tracks over the sequence).

Beyond the criteria, :meth:`GuidelineScore.report` answers "how much work is left for the annotator":

* ``usable_boxes``: share of boxes right on IoU, heading, size and bottom at the same time (``USABLE_STRICT`` at the
  guideline's tolerances, ``USABLE_LOOSE`` for a box that needs a nudge at most);
* ``yaw_distribution``: matched boxes per heading error band, so a long tail (90 / 180 degrees) is not hidden in a mean;
* ``false_tracks``: predicted tracks that never match anything, i.e. what the annotator has to delete;
* ``breakdown``: the main numbers per range, per LiDAR points in the GT box and per scene condition;
* ``by_object``: the same errors counted once per object. Size and heading are fixed once per track in CVAT, and one
  parked motorcycle facing backwards for 27 frames is one mistake, not 27. An object has an error when more than half
  of its matched boxes have it;
* ``pedestrian_heading``: heading bands of walking and standing pedestrians (the guideline gives a heading rule only
  for moving objects and for vehicles).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.modules.lidar_3d import guideline as gl
from app.modules.lidar_3d.nuscenes_eval import evaluate_nuscenes, rotated_iou_3d
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D

MATCH_M = 2.0
FLIP_RAD = math.radians(150.0)
BOTTOM_OK_M = 0.10
MOVING_M = 1.0          # an object whose GT centre travels less than this over the scene (world frame) stands still
SIZE_LEVELS = (0.05, 0.10, 0.15, 0.20)


@dataclass(frozen=True)
class UsableSpec:
    """A matched box needs no (or little) work when all of these hold."""

    min_iou: float
    max_yaw_deg: float
    size_scale: float      # times the guideline's size tolerance (vehicle 5 %, others 10 %)
    max_bottom_m: float


USABLE_STRICT = UsableSpec(0.5, 5.0, 1.0, 0.10)
USABLE_LOOSE = UsableSpec(0.5, 10.0, 2.0, 0.20)
# Heading error bands in degrees, [low, high).
YAW_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("<5", 0.0, 5.0), ("5-15", 5.0, 15.0), ("15-75", 15.0, 75.0), ("75-105 (~90)", 75.0, 105.0),
    ("105-165", 105.0, 165.0), (">=165 (~180)", 165.0, 180.01),
)
RANGE_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("0-20 m", 0.0, 20.0), ("20-40 m", 20.0, 40.0), (">40 m", 40.0, math.inf),
)
POINT_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("0", 0, 1), ("1-5", 1, 6), ("6-20", 6, 21), ("21-100", 21, 101), (">100", 101, math.inf),
)
# nuScenes evaluator names for the guideline classes (its range and barrier heading rules go by name).
EVAL_NAME = {
    "Car": "car", "Truck": "truck", "Trailer": "trailer", "Bus": "bus",
    "Construction_vehicle": "construction_vehicle", "Pedestrian": "pedestrian", "Two_wheels": "motorcycle",
    "Barrier": "barrier",
}


def _box(p: CuboidPrediction3D) -> List[float]:
    q = p.cuboid_points
    return [float(q[0]), float(q[1]), float(q[2]), float(q[6]), float(q[7]), float(q[8]), float(q[5])]


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _band(v: float, bands: Sequence[Tuple[str, float, float]]) -> str:
    return next((name for name, lo, hi in bands if lo <= v < hi), bands[-1][0])


def _points_in(xyz: np.ndarray, box: Sequence[float]) -> int:
    d = xyz[:, :3] - np.asarray(box[:3], dtype=np.float64)
    c, s = math.cos(box[6]), math.sin(box[6])
    return int(np.count_nonzero(
        (np.abs(d[:, 0] * c + d[:, 1] * s) <= 0.5 * box[3])
        & (np.abs(-d[:, 0] * s + d[:, 1] * c) <= 0.5 * box[4])
        & (np.abs(d[:, 2]) <= 0.5 * box[5])
    ))


def _share(n: float, total: float) -> Optional[float]:
    return round(float(n) / total, 4) if total else None


def _moving_objects(
    gt_frames: Mapping[int, List[Dict[str, Any]]], poses: Mapping[int, np.ndarray]
) -> Dict[int, bool]:
    """GT track id -> whether the object travels more than ``MOVING_M`` in the world frame."""
    xy: Dict[int, List[np.ndarray]] = defaultdict(list)
    for f, gts in gt_frames.items():
        pose = poses.get(f)
        if pose is None:
            continue
        for g in gts:
            xy[int(g["track_id"])].append((np.asarray(pose) @ np.array([*g["box"][:3], 1.0]))[:2])
    return {t: bool(np.linalg.norm(np.ptp(np.asarray(v), axis=0)) > MOVING_M) for t, v in xy.items() if len(v) > 1}


class GuidelineScore:
    """Accumulates scenes; :meth:`report` gives the numbers."""

    def __init__(self) -> None:
        self.ap_preds: Dict[str, List[Dict[str, Any]]] = {}
        self.ap_gts: Dict[str, List[Dict[str, Any]]] = {}
        self.tp: Counter = Counter()
        self.fp: Counter = Counter()
        self.fn: Counter = Counter()
        self.size_ok: Counter = Counter()
        self.centre_err: List[float] = []
        self.bottom_err: List[float] = []
        self.iou_3d: List[float] = []
        self.iou_3d_by_cls: Dict[str, List[float]] = defaultdict(list)
        self.flips = 0
        self.heading_n = 0
        self.yaw_err: List[float] = []
        self.track_spread: List[float] = []
        self.id_switches = 0
        self.gt_tracks = 0
        self.gt_boxes = 0
        self.pred_ids_over_gt_tracks = 0
        self.pred_tracks = 0
        self.pred_gaps: Counter = Counter()
        self.not_guideline_class = 0
        self.beyond_range = 0
        self.occ = Counter()          # (pred occluded, gt occluded) on matched boxes
        self.rows: List[Dict[str, Any]] = []   # one per matched / missed GT box and per extra prediction
        self.id_tp = 0                # frames covered by the best one-to-one GT track <-> predicted track pairing
        self.gt_in_tracks = 0
        self.pred_in_tracks = 0
        self.false_tracks = 0
        self.false_track_boxes = 0

    def add_scene(
        self,
        name: str,
        preds_by_frame: Mapping[int, List[CuboidPrediction3D]],
        gt_frames: Mapping[int, List[Dict[str, Any]]],
        *,
        points_by_frame: Optional[Mapping[int, np.ndarray]] = None,
        condition: Optional[str] = None,
        poses_by_frame: Optional[Mapping[int, np.ndarray]] = None,
    ) -> None:
        """Score one scene. ``points_by_frame`` (LiDAR xyz), ``condition`` (day / night / rain) and
        ``poses_by_frame`` (LiDAR to world, tells moving from standing objects) only feed the breakdown tables."""
        moving = _moving_objects(gt_frames, poses_by_frame) if poses_by_frame else {}
        order = sorted(gt_frames)
        pos_of = {f: k for k, f in enumerate(order)}
        last_pred_of_gt: Dict[int, int] = {}
        gt_ids_of_pred: Dict[int, set] = defaultdict(set)
        pred_rows: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)
        overlap: Counter = Counter()      # (gt track, predicted track) -> frames within MATCH_M
        matched_preds: Counter = Counter()

        for f in order:
            gts = gt_frames.get(f, [])
            self.gt_boxes += len(gts)
            preds = []
            for p in preds_by_frame.get(f, []):
                cls = gl.guideline_class(p.cls_type)
                if cls is None:
                    self.not_guideline_class += 1
                    continue
                b = _box(p)
                if math.hypot(b[0], b[1]) > gl.RANGE_M[cls] + 1e-6:
                    self.beyond_range += 1
                preds.append((p, cls, b))
                if p.track_id > 0:
                    pred_rows[p.track_id].append((pos_of[f], b))
                    self.pred_in_tracks += 1
            xyz = None if points_by_frame is None else points_by_frame.get(f)

            def _row(kind: str, cls: str, box: Sequence[float], **extra: Any) -> None:
                self.rows.append({
                    "kind": kind, "cls": cls, "condition": condition,
                    "range": _band(math.hypot(box[0], box[1]), RANGE_BANDS),
                    "points": None if xyz is None else _band(_points_in(np.asarray(xyz), box), POINT_BANDS),
                    **extra,
                })

            key = f"{name}/{f}"
            self.ap_preds[key] = [{"category": EVAL_NAME[c], "confidence": float(p.confidence), "box": b}
                                  for p, c, b in preds]
            # No point counts: the interpolated occluded GT boxes count too.
            self.ap_gts[key] = [{"category": EVAL_NAME[g["label"]], "box": g["box"]} for g in gts]

            pairs = []
            for i, (p, c, b) in enumerate(preds):
                for j, g in enumerate(gts):
                    if g["label"] != c:
                        continue
                    d = math.hypot(b[0] - g["box"][0], b[1] - g["box"][1])
                    if d <= MATCH_M:
                        pairs.append((-float(p.confidence), d, i, j))
                        if p.track_id > 0:
                            overlap[(int(g["track_id"]), p.track_id)] += 1
            used_p, used_g = set(), set()
            for _negc, d, i, j in sorted(pairs):
                if i in used_p or j in used_g:
                    continue
                used_p.add(i)
                used_g.add(j)
                p, c, b = preds[i]
                g = gts[j]
                gb = g["box"]
                self.tp[c] += 1
                self.centre_err.append(d)
                iou3d = rotated_iou_3d(b, gb)
                self.iou_3d.append(iou3d)
                self.iou_3d_by_cls[c].append(iou3d)
                tol = gl.size_tolerance(c)
                self.size_ok[c] += all(abs(b[3 + k] - gb[3 + k]) <= tol * gb[3 + k] for k in range(3))
                self.bottom_err.append(abs((b[2] - 0.5 * b[5]) - (gb[2] - 0.5 * gb[5])))
                dyaw = abs(_wrap(b[6] - gb[6]))
                if c == "Barrier":
                    dyaw = min(dyaw, math.pi - dyaw)
                else:
                    self.heading_n += 1
                    self.flips += dyaw > FLIP_RAD
                self.yaw_err.append(dyaw)
                _row("tp", c, gb, iou=iou3d, yaw=math.degrees(dyaw),
                     size=max(abs(b[3 + k] - gb[3 + k]) / gb[3 + k] for k in range(3)), tol=tol,
                     bottom=self.bottom_err[-1], obj=(name, int(g["track_id"])), moving=moving.get(int(g["track_id"])))
                matched_preds[p.track_id] += 1
                self.occ[(bool(p.occluded), bool(g["occluded"]))] += 1
                gid = int(g["track_id"])
                if p.track_id > 0:
                    prev = last_pred_of_gt.get(gid)
                    if prev is not None and prev != p.track_id:
                        self.id_switches += 1
                    last_pred_of_gt[gid] = p.track_id
                    gt_ids_of_pred[p.track_id].add(gid)
            for i, (p, c, b) in enumerate(preds):
                if i not in used_p:
                    self.fp[c] += 1
                    _row("fp", c, b)
            for j, g in enumerate(gts):
                if j not in used_g:
                    self.fn[g["label"]] += 1
                    _row("fn", g["label"], g["box"], obj=(name, int(g["track_id"])))

        self.gt_tracks += len({int(g["track_id"]) for gts in gt_frames.values() for g in gts})
        self.pred_ids_over_gt_tracks += sum(1 for ids in gt_ids_of_pred.values() if len(ids) > 1)
        self.gt_in_tracks += sum(len(gts) for gts in gt_frames.values())
        if overlap:
            gids = sorted({k[0] for k in overlap})
            pids = sorted({k[1] for k in overlap})
            cost = np.array([[-overlap[(g, q)] for q in pids] for g in gids])
            self.id_tp += int(-cost[linear_sum_assignment(cost)].sum())
        for tid, rows in pred_rows.items():
            if not matched_preds[tid]:
                self.false_tracks += 1
                self.false_track_boxes += len(rows)
            self.pred_tracks += 1
            positions = sorted({r[0] for r in rows})
            for a, b in zip(positions, positions[1:]):
                if b - a > 1:
                    self.pred_gaps["<=6" if b - a - 1 <= gl.MAX_OCCLUDED_FRAMES else ">6"] += 1
            dims = np.asarray([r[1][3:6] for r in rows])
            self.track_spread.append(float(np.max(dims.max(0) / np.maximum(dims.min(0), 1e-6) - 1.0)))

    @staticmethod
    def _usable(row: Mapping[str, Any], spec: UsableSpec) -> Tuple[bool, bool, bool, bool]:
        return (
            row["iou"] >= spec.min_iou,
            row["yaw"] <= spec.max_yaw_deg,
            row["size"] <= spec.size_scale * row["tol"] + 1e-9,
            row["bottom"] <= spec.max_bottom_m,
        )

    def _usable_report(self, spec: UsableSpec) -> Dict[str, Any]:
        checks = [self._usable(r, spec) for r in self.rows if r["kind"] == "tp"]
        n = len(checks)
        every = sum(all(c) for c in checks)
        return {
            "min_iou": spec.min_iou, "max_yaw_deg": spec.max_yaw_deg, "size_tolerance_x": spec.size_scale,
            "max_bottom_m": spec.max_bottom_m,
            "share_of_matched": _share(every, n),
            "share_of_gt": _share(every, self.gt_boxes),
            "share_of_predictions": _share(every, n + sum(self.fp.values())),
            "iou_ok": _share(sum(c[0] for c in checks), n),
            "yaw_ok": _share(sum(c[1] for c in checks), n),
            "size_ok": _share(sum(c[2] for c in checks), n),
            "bottom_ok": _share(sum(c[3] for c in checks), n),
        }

    def _breakdown(self, key: str, order: Sequence[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for name in order:
            rows = [r for r in self.rows if r[key] == name]
            tp = [r for r in rows if r["kind"] == "tp"]
            n_gt = len(tp) + sum(r["kind"] == "fn" for r in rows)
            n_pred = len(tp) + sum(r["kind"] == "fp" for r in rows)
            if not n_gt and not n_pred:
                continue
            out[name] = {
                "gt": n_gt,
                "recall": _share(len(tp), n_gt),
                "precision": _share(len(tp), n_pred),
                "iou_3d_mean": round(float(np.mean([r["iou"] for r in tp])), 4) if tp else None,
                "recall_iou3d_050": _share(sum(r["iou"] >= 0.5 for r in tp), n_gt),
                "yaw_err_median_deg": round(float(np.median([r["yaw"] for r in tp])), 2) if tp else None,
                "flipped_share": _share(
                    sum(r["yaw"] > math.degrees(FLIP_RAD) for r in tp), sum(r["cls"] != "Barrier" for r in tp)
                ),
                "size_within_tolerance": _share(sum(r["size"] <= r["tol"] + 1e-9 for r in tp), len(tp)),
                "bottom_within_10cm": _share(sum(r["bottom"] <= BOTTOM_OK_M for r in tp), len(tp)),
                "usable_strict": _share(sum(all(self._usable(r, USABLE_STRICT)) for r in tp), len(tp)),
                "usable_loose": _share(sum(all(self._usable(r, USABLE_LOOSE)) for r in tp), len(tp)),
            }
        return out

    def _by_object(self) -> Dict[str, Any]:
        objects: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
        for r in self.rows:
            if r["kind"] != "fp":
                objects[r["obj"]].append(r)
        out: Dict[str, Any] = {}
        for c in (None, *gl.CLASSES):
            objs = [rows for rows in objects.values() if c is None or rows[0]["cls"] == c]
            if not objs:
                continue
            found = [tp for tp in ([r for r in rows if r["kind"] == "tp"] for rows in objs) if tp]
            turnable = [tp for tp in found if tp[0]["cls"] != "Barrier"]

            def most(tps: List[List[Dict[str, Any]]], test: Any) -> int:
                return sum(2 * sum(bool(test(r)) for r in tp) > len(tp) for tp in tps)

            def flipped(r: Mapping[str, Any]) -> bool:
                return r["yaw"] > math.degrees(FLIP_RAD)

            out[c or "all"] = {
                "objects": len(objs),
                "found": len(found),
                "flipped_objects": most(turnable, flipped),
                "objects_with_some_flip": sum(any(flipped(r) for r in tp) for tp in turnable),
                "flipped_boxes": sum(flipped(r) for tp in turnable for r in tp),
                "turnable_objects": len(turnable),
                "size_ok_objects": most(found, lambda r: r["size"] <= r["tol"] + 1e-9),
                "size_near_objects": most(found, lambda r: r["size"] <= 2.0 * r["tol"] + 1e-9),
                "usable_strict_objects": most(found, lambda r: all(self._usable(r, USABLE_STRICT))),
                "usable_loose_objects": most(found, lambda r: all(self._usable(r, USABLE_LOOSE))),
            }
        return out

    def _pedestrian_heading(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for name, want in (("walking", True), ("standing", False)):
            rows = [r for r in self.rows if r["kind"] == "tp" and r["cls"] == "Pedestrian" and r.get("moving") is want]
            if rows:
                counts = Counter(_band(r["yaw"], YAW_BANDS) for r in rows)
                out[name] = {
                    "matched": len(rows), "objects": len({r["obj"] for r in rows}),
                    "yaw_err_median_deg": round(float(np.median([r["yaw"] for r in rows])), 2),
                    **{b[0]: _share(counts[b[0]], len(rows)) for b in YAW_BANDS},
                }
        return out

    def report(self) -> Dict[str, Any]:
        ap = evaluate_nuscenes(self.ap_preds, self.ap_gts, classes=tuple(EVAL_NAME.values()))
        per_class = {}
        for c in gl.CLASSES:
            tp, fp, fn = self.tp[c], self.fp[c], self.fn[c]
            row = ap.get("per_class", {}).get(EVAL_NAME[c], {})
            cls_ious = self.iou_3d_by_cls.get(c, [])
            per_class[c] = {
                "AP": round(float(row["ap"]), 4) if row.get("gt_count") else None,
                "gt": tp + fn,
                "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                "iou_3d_mean": round(float(np.mean(cls_ious)), 4) if cls_ious else None,
                "size_within_tolerance": round(self.size_ok[c] / tp, 4) if tp else None,
            }
        tp_all = sum(self.tp.values())
        occ_pp = self.occ[(True, True)]
        occ_pred = occ_pp + self.occ[(True, False)]
        occ_gt = occ_pp + self.occ[(False, True)]
        spread = np.asarray(self.track_spread) if self.track_spread else np.zeros(0)
        tp_rows = [r for r in self.rows if r["kind"] == "tp"]
        fp_all, fn_all = sum(self.fp.values()), sum(self.fn.values())
        yaw_dist = {}
        for c in (None, *gl.CLASSES):
            errs = [r["yaw"] for r in tp_rows if c is None or r["cls"] == c]
            if errs:
                counts = Counter(_band(e, YAW_BANDS) for e in errs)
                yaw_dist[c or "all"] = {"matched": len(errs),
                                        **{b[0]: _share(counts[b[0]], len(errs)) for b in YAW_BANDS}}
        conditions = sorted({r["condition"] for r in self.rows if r["condition"]})
        return {
            gl.TAXONOMY: {
                "mAP": round(float(ap.get("mAP", 0.0)), 4),
                "recall": round(tp_all / max(1, tp_all + sum(self.fn.values())), 4),
                "precision": round(tp_all / max(1, tp_all + sum(self.fp.values())), 4),
                "pred_not_a_guideline_class": self.not_guideline_class,
                "pred_beyond_range": self.beyond_range,
                "per_class": per_class,
            },
            gl.CUBOID: {
                "iou_3d_mean": round(float(np.mean(self.iou_3d)), 4) if self.iou_3d else None,
                "iou_3d_median": round(float(np.median(self.iou_3d)), 4) if self.iou_3d else None,
                "recall_iou3d_025": round(sum(1 for v in self.iou_3d if v >= 0.25) / max(1, self.gt_boxes), 4),
                "recall_iou3d_050": round(sum(1 for v in self.iou_3d if v >= 0.50) / max(1, self.gt_boxes), 4),
                "size_within_tolerance": round(sum(self.size_ok.values()) / max(1, tp_all), 4),
                "centre_error_median_m": round(float(np.median(self.centre_err)), 3) if self.centre_err else None,
                "bottom_error_median_m": round(float(np.median(self.bottom_err)), 3) if self.bottom_err else None,
                "bottom_within_10cm": round(float(np.mean(np.asarray(self.bottom_err) <= BOTTOM_OK_M)), 4)
                if self.bottom_err else None,
            },
            gl.HEADING: {
                "flipped_share": round(self.flips / max(1, self.heading_n), 4),
                "heading_error_mean_deg": round(math.degrees(float(np.mean(self.yaw_err))), 2) if self.yaw_err else None,
                # Error folded mod 180 deg: how far the body axis is off, whatever the front / back.
                "axial_yaw_err_median_deg": (
                    round(math.degrees(float(np.median([min(e, math.pi - e) for e in self.yaw_err]))), 2)
                    if self.yaw_err else None
                ),
            },
            gl.SIZE: {
                "pred_tracks": self.pred_tracks,
                "tracks_over_5pct": round(float(np.mean(spread > gl.TRACK_SIZE_LOCK)), 4) if len(spread) else None,
            },
            gl.TRACK: {
                "gt_tracks": self.gt_tracks,
                "id_switches": self.id_switches,
                "id_switches_per_gt_track": round(self.id_switches / self.gt_tracks, 3) if self.gt_tracks else None,
                "MOTA": round(1.0 - (fp_all + fn_all + self.id_switches) / self.gt_boxes, 4) if self.gt_boxes else None,
                "IDF1": _share(2 * self.id_tp, self.gt_in_tracks + self.pred_in_tracks),
                "false_tracks": self.false_tracks,
                "false_track_boxes": self.false_track_boxes,
                "pred_ids_over_several_gt_tracks": self.pred_ids_over_gt_tracks,
                "pred_gaps_inside_tracks": dict(self.pred_gaps),
                "occluded_precision": round(occ_pp / occ_pred, 4) if occ_pred else None,
                "occluded_recall": round(occ_pp / occ_gt, 4) if occ_gt else None,
                "matched_gt_occluded": occ_gt,
            },
            "usable_boxes": {"strict": self._usable_report(USABLE_STRICT), "loose": self._usable_report(USABLE_LOOSE)},
            "size_within": {f"{int(round(100 * x))}%": _share(sum(r["size"] <= x + 1e-9 for r in tp_rows), len(tp_rows))
                            for x in SIZE_LEVELS},
            "yaw_distribution": yaw_dist,
            "by_object": self._by_object(),
            "pedestrian_heading": self._pedestrian_heading(),
            "breakdown": {
                "range": self._breakdown("range", [b[0] for b in RANGE_BANDS]),
                "points_in_gt_box": self._breakdown("points", [b[0] for b in POINT_BANDS]),
                "condition": self._breakdown("condition", conditions),
            },
            "matched": tp_all,
            "gt_boxes": self.gt_boxes,
        }


def report_markdown(rep: Dict[str, Any], title: str) -> str:
    """The report as a short Markdown page."""
    t, c, h, s, k = (rep[x] for x in gl.CRITERIA)
    lines = [f"# {title}", "", f"{rep['gt_boxes']} GT boxes, {rep['matched']} matched (centre within {MATCH_M:.0f} m).", ""]
    lines += ["## Taxonomy & Completeness", "",
              f"mAP {t['mAP']:.3f} · recall {t['recall']:.3f} · precision {t['precision']:.3f} · "
              f"boxes outside the 8 classes {t['pred_not_a_guideline_class']} · beyond range {t['pred_beyond_range']}",
              "", "| Class | GT | AP | Recall | Precision | IoU 3D | Size within tolerance |",
              "|---|---|---|---|---|---|---|"]
    fmt = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
    for cls, row in t["per_class"].items():
        lines.append(f"| {cls} | {row['gt']} | {fmt(row['AP'])} | {fmt(row['recall'])} | {fmt(row['precision'])} | "
                     f"{fmt(row.get('iou_3d_mean'))} | {fmt(row['size_within_tolerance'])} |")
    lines += ["", "## Cuboid Accuracy", "",
              f"IoU 3D mean {fmt(c.get('iou_3d_mean'))} (median {fmt(c.get('iou_3d_median'))}, "
              f"R@0.25 {fmt(c.get('recall_iou3d_025'))}, R@0.50 {fmt(c.get('recall_iou3d_050'))}) · "
              f"size within tolerance {fmt(c['size_within_tolerance'])} · centre error median "
              f"{fmt(c['centre_error_median_m'])} m · bottom error median {fmt(c['bottom_error_median_m'])} m · "
              f"bottom within 10 cm {fmt(c['bottom_within_10cm'])}",
              "", "## Heading & Yaw", "",
              f"Facing the wrong way {fmt(h['flipped_share'])} · mean heading error {h['heading_error_mean_deg']}°",
              "", "## Size Consistency", "",
              f"Predicted tracks {s['pred_tracks']} · L/W/H varying more than 5 % {fmt(s['tracks_over_5pct'])}",
              "", "## Track ID & Interpolation", "",
              f"GT tracks {k['gt_tracks']} · ID switches {k['id_switches']} · predicted ids over several GT tracks "
              f"{k['pred_ids_over_several_gt_tracks']} · gaps inside predicted tracks {k['pred_gaps_inside_tracks'] or 0}",
              f"Occluded on matched boxes: precision {fmt(k['occluded_precision'])}, recall {fmt(k['occluded_recall'])} "
              f"({k['matched_gt_occluded']} occluded GT boxes matched)", ""]
    return "\n".join(lines)
