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
  and how well ``occluded`` agrees with the GT on matched boxes.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d import guideline as gl
from app.modules.lidar_3d.nuscenes_eval import evaluate_nuscenes, rotated_iou_3d
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D

MATCH_M = 2.0
FLIP_RAD = math.radians(150.0)
BOTTOM_OK_M = 0.10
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

    def add_scene(
        self, name: str, preds_by_frame: Mapping[int, List[CuboidPrediction3D]], gt_frames: Mapping[int, List[Dict[str, Any]]]
    ) -> None:
        order = sorted(gt_frames)
        pos_of = {f: k for k, f in enumerate(order)}
        last_pred_of_gt: Dict[int, int] = {}
        gt_ids_of_pred: Dict[int, set] = defaultdict(set)
        pred_rows: Dict[int, List[Tuple[int, List[float]]]] = defaultdict(list)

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
            for j, g in enumerate(gts):
                if j not in used_g:
                    self.fn[g["label"]] += 1

        self.gt_tracks += len({int(g["track_id"]) for gts in gt_frames.values() for g in gts})
        self.pred_ids_over_gt_tracks += sum(1 for ids in gt_ids_of_pred.values() if len(ids) > 1)
        for rows in pred_rows.values():
            self.pred_tracks += 1
            positions = sorted({r[0] for r in rows})
            for a, b in zip(positions, positions[1:]):
                if b - a > 1:
                    self.pred_gaps["<=6" if b - a - 1 <= gl.MAX_OCCLUDED_FRAMES else ">6"] += 1
            dims = np.asarray([r[1][3:6] for r in rows])
            self.track_spread.append(float(np.max(dims.max(0) / np.maximum(dims.min(0), 1e-6) - 1.0)))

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
                "pred_ids_over_several_gt_tracks": self.pred_ids_over_gt_tracks,
                "pred_gaps_inside_tracks": dict(self.pred_gaps),
                "occluded_precision": round(occ_pp / occ_pred, 4) if occ_pred else None,
                "occluded_recall": round(occ_pp / occ_gt, 4) if occ_gt else None,
                "matched_gt_occluded": occ_gt,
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
