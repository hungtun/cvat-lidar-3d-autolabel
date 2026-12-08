"""nuScenes ground truth rewritten the way the team's annotation guideline asks, to score auto label (and
annotators) against.

nuScenes annotates its own way; the guideline differs, so scoring against raw nuScenes would mark guideline-correct
output wrong. Per scene, in frame order:

1. **Classes** (section 2): the 8 guideline classes; bicycle and motorcycle become Two_wheels; traffic cones and
   nuScenes classes outside the 8 are dropped.
2. **Riders** (Two_wheels includes its rider): a pedestrian standing in the footprint of a two-wheeler that nuScenes
   marks ``cycle.with_rider`` goes into the two-wheeler's box (the box grows to the rider's top and, up to 0.95 m,
   width) and the pedestrian box is dropped. A ridden two-wheeler whose rider is not annotated gets at least
   ``RIDDEN_MIN_H``. The track keeps one size: the largest over its frames.
3. **Range** (vehicle 50 m, vulnerable road user 40 m, barrier 30 m from the LiDAR): beyond it the object is
   outside, so the box goes.
4. **Visibility and track ids** (3.1, 4.2): a box is seen when the LiDAR has at least ``min_pts`` points in it (the
   guideline's "about 15-20 % of the cuboid seen" cannot be measured on the GT; nuScenes' own detection benchmark
   also keeps a box with one point). Between two seen frames of an object, at most ``MAX_OCCLUDED_FRAMES`` unseen
   frames in range keep the id and their boxes, occluded; a longer gap, or one where the object left the range,
   ends the track and the object comes back under a new id. Unseen boxes before the object is first seen or after
   it is last seen go. Ids count from 1 per scene and are never used again.
5. **Occluded** (3.1, "partly or temporarily hidden"): on for the interpolated boxes of step 4 and for boxes nuScenes
   rates 0-40 % visible in the cameras (``visibility_token`` 1).
6. **Barrier kind** (the team keeps concrete and water-filled blocks, not fences): ``drop_instances`` removes the
   objects a caller judged to be fences (the conversion script uses the same CLIP check as auto label).

What cannot be done from nuScenes is left as it is: the barrier heading follows nuScenes (across the barrier, the
team's choice), and nuScenes sizes stay even where they are outside the guideline's size table (e.g. its buses).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.modules.lidar_3d import guideline as gl

RIDDEN_MIN_H = 1.55        # m: a ridden two-wheeler is at least this tall (table: 1.40-1.90)
RIDER_MARGIN_M = 0.4       # a rider's centre may stand this far outside the two-wheeler's footprint
MAX_RIDER_W = 0.95         # the table's widest two-wheeler with a rider


@dataclass
class GuidelineGTConfig:
    min_pts: int = 1
    max_occluded_frames: int = gl.MAX_OCCLUDED_FRAMES
    occluded_visibility: Tuple[str, ...] = ("1",)


@dataclass
class SceneGT:
    frames: Dict[int, List[Dict[str, Any]]]
    dropped: Dict[str, int] = field(default_factory=dict)
    tracks: int = 0


def _in_footprint(px: float, py: float, box: Sequence[float], margin: float) -> bool:
    dx, dy = px - float(box[0]), py - float(box[1])
    c, s = math.cos(float(box[6])), math.sin(float(box[6]))
    return abs(dx * c + dy * s) <= 0.5 * float(box[3]) + margin and abs(-dx * s + dy * c) <= 0.5 * float(box[4]) + margin


def _absorb_riders(frame_gts: List[Dict[str, Any]], dropped: Counter) -> Dict[str, Tuple[float, float]]:
    """Drop the rider pedestrians of one frame; return per two-wheeler instance the (height, width) its box needs
    to cover the rider. The height is measured from the two-wheeler's bottom in this frame: z of one object changes
    from frame to frame in the LiDAR frame (slopes), so tops of different frames cannot be compared."""
    need: Dict[str, Tuple[float, float]] = {}
    cycles = [g for g in frame_gts if g["label"] == "Two_wheels" and "cycle.with_rider" in g["attributes"]]
    riders: Set[int] = set()
    for cyc in cycles:
        b = cyc["box"]
        top, width = float(b[2]) + 0.5 * float(b[5]), float(b[4])
        found = False
        for k, g in enumerate(frame_gts):
            if k in riders or g["label"] != "Pedestrian":
                continue
            p = g["box"]
            if _in_footprint(float(p[0]), float(p[1]), b, RIDER_MARGIN_M):
                riders.add(k)
                found = True
                top = max(top, float(p[2]) + 0.5 * float(p[5]))
                width = max(width, min(float(p[4]), MAX_RIDER_W))
        bottom = float(b[2]) - 0.5 * float(b[5])
        height = max(top - bottom, RIDDEN_MIN_H if not found else 0.0)
        inst = cyc["instance_token"]
        old = need.get(inst, (0.0, 0.0))
        need[inst] = (max(old[0], height), max(old[1], width))
    for k in sorted(riders, reverse=True):
        frame_gts.pop(k)
        dropped["rider_in_two_wheels_box"] += 1
    return need


def convert_scene(
    frames: Sequence[Tuple[int, List[Dict[str, Any]]]],
    *,
    cfg: Optional[GuidelineGTConfig] = None,
    drop_instances: Iterable[str] = (),
) -> SceneGT:
    """Guideline ground truth of one scene. ``frames`` are ``(frame index, nuScenes GT of that frame)`` in order,
    each GT as ``NuScenesMini.load_gt`` gives it (LiDAR frame boxes)."""
    cfg = cfg or GuidelineGTConfig()
    drop = set(drop_instances)
    dropped: Counter = Counter()

    # 1-3: classes, riders, range.
    per_frame: List[Tuple[int, List[Dict[str, Any]]]] = []
    rider_need: Dict[str, Tuple[float, float]] = {}
    for fidx, gts in frames:
        kept = []
        for g in gts:
            label = gl.guideline_class(g["category"])
            if label is None:
                dropped[f"not_a_guideline_class:{g['category']}"] += 1
                continue
            if g.get("instance_token") in drop:
                dropped["fence_barrier"] += 1
                continue
            kept.append({**g, "label": label, "box": [float(v) for v in g["box"][:7]],
                         "attributes": list(g.get("attributes") or [])})
        for inst, (height, width) in _absorb_riders(kept, dropped).items():
            old = rider_need.get(inst, (0.0, 0.0))
            rider_need[inst] = (max(old[0], height), max(old[1], width))
        in_range = []
        for g in kept:
            if math.hypot(g["box"][0], g["box"][1]) > gl.RANGE_M[g["label"]]:
                dropped["beyond_range"] += 1
                continue
            in_range.append(g)
        per_frame.append((int(fidx), in_range))

    # Riders: one size per two-wheeler, from its tallest / widest ridden frame.
    grow: Dict[str, Tuple[float, float]] = {}
    for _f, gts in per_frame:
        for g in gts:
            inst = g["instance_token"]
            if inst in rider_need:
                b = g["box"]
                old = grow.get(inst, (0.0, 0.0))
                grow[inst] = (max(old[0], rider_need[inst][0], b[5]), max(old[1], rider_need[inst][1], b[4]))
    for _f, gts in per_frame:
        for g in gts:
            if g["instance_token"] in grow:
                b = g["box"]
                h, w = grow[g["instance_token"]]
                bottom = b[2] - 0.5 * b[5]
                g["box"] = [b[0], b[1], bottom + 0.5 * h, b[3], w, h, b[6]]

    # 4-5: visibility, occlusion, track ids.
    by_inst: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for pos, (_f, gts) in enumerate(per_frame):
        for g in gts:
            by_inst.setdefault(g["instance_token"], {})[pos] = g
    out: Dict[int, List[Dict[str, Any]]] = {f: [] for f, _g in per_frame}
    next_id = 1
    for inst in sorted(by_inst, key=lambda i: (min(by_inst[i]), i)):
        rows = by_inst[inst]
        seen = sorted(p for p, g in rows.items() if int(g.get("num_lidar_pts", 0)) >= cfg.min_pts)
        dropped["unseen"] += sum(1 for p in rows if p < (seen[0] if seen else math.inf) or p > (seen[-1] if seen else -1))
        if not seen:
            continue
        tid = next_id
        next_id += 1
        keep: List[Tuple[int, int, bool]] = [(seen[0], tid, False)]
        for a, b in zip(seen, seen[1:]):
            between = list(range(a + 1, b))
            if between and (len(between) > cfg.max_occluded_frames or any(p not in rows for p in between)):
                dropped["unseen"] += sum(1 for p in between if p in rows)
                tid = next_id
                next_id += 1
            else:
                keep += [(p, tid, True) for p in between]
            keep.append((b, tid, False))
        for pos, track_id, interp in keep:
            g = rows[pos]
            occluded = interp or str(g.get("visibility_token", "")) in cfg.occluded_visibility
            out[per_frame[pos][0]].append({
                "track_id": track_id,
                "label": g["label"],
                "box": [round(float(v), 4) for v in g["box"]],
                "occluded": bool(occluded),
                "num_lidar_pts": int(g.get("num_lidar_pts", 0)),
                "instance_token": inst,
            })
    return SceneGT(frames=out, dropped=dict(sorted(dropped.items())), tracks=next_id - 1)


def scene_summary(scene: SceneGT) -> Dict[str, Any]:
    labels = Counter(g["label"] for gts in scene.frames.values() for g in gts)
    occluded = sum(1 for gts in scene.frames.values() for g in gts if g["occluded"])
    return {
        "frames": len(scene.frames),
        "boxes": int(sum(labels.values())),
        "tracks": scene.tracks,
        "occluded_boxes": occluded,
        "by_class": {c: labels.get(c, 0) for c in gl.CLASSES},
        "dropped": scene.dropped,
    }


def size_table_share(scene: SceneGT) -> Dict[str, float]:
    """Share of each class's boxes that fit the guideline size table (for the notes: nuScenes buses do not)."""
    tot: Counter = Counter()
    ok: Counter = Counter()
    for gts in scene.frames.values():
        for g in gts:
            tot[g["label"]] += 1
            ok[g["label"]] += gl.size_in_table(g["label"], g["box"][3:6])
    return {c: round(ok[c] / tot[c], 3) for c in tot}

