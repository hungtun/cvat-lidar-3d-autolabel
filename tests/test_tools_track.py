"""Track tools (phase 6): Snap the sequence, Fix 180° flips, Align heading (track), Analyze track."""

from __future__ import annotations

import math
import unittest
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.tools.base import ToolInput
from app.modules.lidar_3d.tools.boxes import points_to_box9
from app.modules.lidar_3d.tools.common import global_xy, global_yaw
from app.modules.lidar_3d.tools.track import (
    is_static,
    plan_flips,
    run_align_heading_track,
    run_analyze_track,
    run_fix_flips,
    run_snap_sequence,
)
from tests import tools_synth as synth

FLAT = (0.0, 0.0, -1.8)
DT = 0.5
TRUE_SIZE = (4.6, 1.9, 1.6)


def drive(
    frames: int, obj_xy0: Tuple[float, float], obj_v: Tuple[float, float], ego_v: float = 5.0,
    hidden: Sequence[int] = (), yaw_g: Optional[float] = None, seed: int = 0,
    start_noise: float = 0.3, start_size=(4.0, 1.7, 1.4),
):
    """An object moving at ``obj_v`` (global, m/s), seen from an ego driving along +x at ``ego_v``.
    Returns ``(clouds, truth box9 by frame, start ToolBoxes)``; frames in ``hidden`` have no object points."""
    rng = np.random.default_rng(seed)
    heading = math.atan2(obj_v[1], obj_v[0]) if yaw_g is None else yaw_g
    clouds, truth, starts = {}, {}, []
    for f in range(frames):
        ex = ego_v * DT * f
        p = synth.pose(ex, 0.0, 0.0)
        gx = obj_xy0[0] + obj_v[0] * DT * f
        gy = obj_xy0[1] + obj_v[1] * DT * f
        box = synth.car_on(FLAT, gx - ex, gy, yaw=heading, lwh=TRUE_SIZE)
        parts = [synth.road(-20, 45, -15, 15, FLAT, step=0.25, seed=f)]
        if f not in hidden:
            parts += [synth.box_surface(box, faces=synth.visible_faces(box), seed=f), synth.wheels(box)]
        clouds[f] = synth.cloud(np.concatenate(parts), f, p)
        truth[f] = box
        start = box.copy()
        start[0] += rng.uniform(-start_noise, start_noise)
        start[1] += rng.uniform(-start_noise, start_noise)
        start[6] += math.radians(rng.uniform(-5, 5))
        bottom = start[2] - start[5] / 2
        start[3:6] = start_size
        start[2] = bottom + 0.2 + start[5] / 2  # floating a little
        starts.append(synth.tool_box(start, client_id=7, frame=f))
    return clouds, truth, starts


def xy_err(a, b) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def proposed(res) -> Dict[int, np.ndarray]:
    return {p.frame: points_to_box9(p.points) for p in res.proposals}


class SnapSequenceTests(unittest.TestCase):
    def test_moving_car_size_lock_and_hidden_frame(self) -> None:
        clouds, truth, starts = drive(8, (8.0, 4.0), (8.0, 0.0), hidden=[4])
        ctx = synth.context(clouds)
        res = run_snap_sequence(ctx, ToolInput(job_id=1, boxes=starts, frame_range=(0, 7)))
        out = proposed(res)
        self.assertEqual(set(out), set(range(8)))
        for f, box in out.items():
            self.assertLess(xy_err(box, truth[f]), 0.15, f"frame {f}")
            self.assertAlmostEqual(box[2] - box[5] / 2, -1.8, delta=0.05)
        sizes = {tuple(np.round(b[3:6], 3)) for b in out.values()}
        self.assertEqual(len(sizes), 1)  # one size for the track
        np.testing.assert_allclose(next(iter(sizes)), TRUE_SIZE, atol=0.15)
        notes = {r["frame"]: r.get("note", "") for r in res.report}
        self.assertIn("no points: from the track", notes[4])
        self.assertTrue(any("seed" in n for n in notes.values()))
        self.assertIn("Snap the sequence #7 car: 8 frame(s)", res.summary)
        self.assertIn("1 without points", res.summary)

    def test_parked_car_gets_one_position(self) -> None:
        clouds, truth, starts = drive(8, (20.0, 5.0), (0.0, 0.0), yaw_g=0.3)
        res = run_snap_sequence(synth.context(clouds), ToolInput(job_id=1, boxes=starts, frame_range=(0, 7)))
        out = proposed(res)
        g = np.array([global_xy(clouds[f], out[f]) for f in sorted(out)])
        self.assertLess(float(np.ptp(g, axis=0).max()), 0.01)
        self.assertLess(xy_err(g[0], (20.0, 5.0)), 0.12)
        yaws = {round(global_yaw(clouds[f], float(out[f][6])), 6) for f in out}
        self.assertEqual(len(yaws), 1)
        self.assertAlmostEqual(next(iter(yaws)), 0.3, delta=math.radians(2))
        self.assertIn("standing", res.summary)

    def test_frames_without_points_follow_the_track(self) -> None:
        # Points only on frames 0-3: frames 4-7 keep the annotator's motion, smoothed.
        clouds, truth, starts = drive(8, (8.0, 4.0), (8.0, 0.0), hidden=[4, 5, 6, 7])
        res = run_snap_sequence(synth.context(clouds), ToolInput(job_id=1, boxes=starts, frame_range=(0, 7)))
        notes = {r["frame"]: r.get("note", "") for r in res.report}
        self.assertIn("no points: from the track", notes[6])
        self.assertIn("4 without points", res.summary)
        out = proposed(res)
        for f in range(4):
            self.assertLess(xy_err(out[f], truth[f]), 0.15, f"frame {f}")
        for f in range(4, 8):
            self.assertLess(xy_err(out[f], truth[f]), max(0.3, xy_err(starts[f].box9, truth[f])), f"frame {f}")

    def test_far_snap_is_not_trusted(self) -> None:
        # An annotated box 3 m from its object: the points are out of reach, the box stays with its track.
        clouds, truth, starts = drive(6, (20.0, 5.0), (0.0, 0.0), yaw_g=0.0, start_noise=0.05)
        b = starts[3].box9
        b[0] += 3.0
        starts[3] = synth.tool_box(b, client_id=7, frame=3)
        res = run_snap_sequence(synth.context(clouds), ToolInput(job_id=1, boxes=starts, frame_range=(0, 5)))
        out = proposed(res)
        self.assertLess(xy_err(out[3], truth[3]), 0.15)

    def test_static_test(self) -> None:
        t = np.arange(6) * DT
        self.assertTrue(is_static(t, np.column_stack([np.full(6, 3.0), 0.1 * np.sin(t * 7)]), 1.0))
        self.assertFalse(is_static(t, np.column_stack([1.0 * t, np.zeros(6)]), 1.0))

    def test_pinned_manual_frame_locks_size_and_is_never_overwritten(self) -> None:
        clouds, truth, starts = drive(6, (8.0, 4.0), (8.0, 0.0))
        manual_size = (4.48, 1.88, 1.56)
        b2 = truth[2].copy()
        b2[3:6] = manual_size
        starts[2] = synth.tool_box(b2, client_id=7, frame=2)

        res = run_snap_sequence(
            synth.context(clouds),
            ToolInput(job_id=1, boxes=starts, frame_range=(0, 5), options={"pinned_frames": [2]}),
        )
        out = proposed(res)
        self.assertNotIn(2, out, "Manually edited frame 2 must never be overwritten")
        self.assertEqual(set(out), {0, 1, 3, 4, 5})
        for f, box in out.items():
            np.testing.assert_allclose(box[3:6], manual_size, atol=1e-4, err_msg=f"frame {f} uses pinned size")


class FlipTests(unittest.TestCase):
    def _flip(self, boxes, frames) -> List:
        out = list(boxes)
        for f in frames:
            b = out[f].box9
            b[6] += math.pi
            out[f] = synth.tool_box(b, client_id=out[f].client_id, frame=f)
        return out

    def test_flipped_frames_of_a_moving_car(self) -> None:
        clouds, _truth, starts = drive(8, (8.0, 4.0), (8.0, 0.0), start_noise=0.05)
        boxes = self._flip(starts, [3, 4])
        res = run_fix_flips(synth.context(clouds), ToolInput(job_id=1, boxes=boxes, frame_range=(0, 7)))
        self.assertEqual(sorted(p.frame for p in res.proposals), [3, 4])
        for p in res.proposals:
            fixed = points_to_box9(p.points)
            self.assertLess(abs(math.remainder(float(fixed[6]) - float(starts[p.frame].box9[6]), 2 * math.pi)), 1e-6)
        self.assertIn("turned 2 frame(s) by 180°: 3-4", res.summary)

    def test_standing_frames_follow_the_moving_ones(self) -> None:
        # Moves for 5 frames, then stands; frame 7 is flipped while standing.
        clouds, _truth, starts = drive(10, (8.0, 4.0), (8.0, 0.0), start_noise=0.0)
        boxes = list(starts)
        last = boxes[4].box9
        for f in range(5, 10):
            b = last.copy()
            # Standing: same global place, so the LiDAR x shrinks as the ego drives on.
            b[0] = last[0] - 5.0 * DT * (f - 4)
            boxes[f] = synth.tool_box(b, client_id=7, frame=f)
        boxes = self._flip(boxes, [7])
        plan = plan_flips(boxes, clouds, DT)
        self.assertEqual(plan.flips, [7])

    def test_parked_car_minority_is_flipped(self) -> None:
        clouds, _truth, starts = drive(6, (20.0, 5.0), (0.0, 0.0), yaw_g=0.3, start_noise=0.0)
        plan = plan_flips(self._flip(starts, [2]), clouds, DT)
        self.assertEqual(plan.flips, [2])

    def test_whole_track_backwards_is_left(self) -> None:
        clouds, _truth, starts = drive(6, (8.0, 4.0), (8.0, 0.0), start_noise=0.0)
        boxes = self._flip(starts, range(6))
        res = run_fix_flips(synth.context(clouds), ToolInput(job_id=1, boxes=boxes, frame_range=(0, 5)))
        self.assertEqual(res.proposals, [])
        self.assertIn("reversing", res.summary)

    def test_pinned_manual_frame_sets_reference_heading_and_is_kept(self) -> None:
        # Parked car where ALL 6 frames were backwards, then user manually fixed frame 4 only:
        # Fix 180 flips must keep frame 4 untouched and flip the OTHER 5 frames to match frame 4!
        clouds, _truth, starts = drive(6, (20.0, 5.0), (0.0, 0.0), yaw_g=0.3, start_noise=0.0)
        boxes = self._flip(starts, [0, 1, 2, 3, 5])  # frame 4 is the only right-way-round manual frame
        res = run_fix_flips(
            synth.context(clouds),
            ToolInput(job_id=1, boxes=boxes, frame_range=(0, 5), options={"pinned_frames": [4]}),
        )
        self.assertEqual(sorted(p.frame for p in res.proposals), [0, 1, 2, 3, 5])


class AlignTrackTests(unittest.TestCase):
    def test_every_moving_frame_is_aligned(self) -> None:
        clouds, _truth, starts = drive(6, (8.0, 4.0), (6.0, 6.0), start_noise=0.0, yaw_g=0.2)
        res = run_align_heading_track(synth.context(clouds), ToolInput(job_id=1, boxes=starts, frame_range=(0, 5)))
        self.assertEqual(len(res.proposals), 6)
        for p in res.proposals:
            self.assertAlmostEqual(global_yaw(clouds[p.frame], float(points_to_box9(p.points)[6])),
                                   math.pi / 4, places=4)


class AnalyzeTrackTests(unittest.TestCase):
    def test_every_kind_of_problem(self) -> None:
        clouds, _truth, starts = drive(10, (8.0, 4.0), (8.0, 0.0), hidden=[8], start_noise=0.0,
                                       start_size=TRUE_SIZE)
        boxes = {b.frame: b for b in starts}
        b = boxes[2].box9
        b[6] += math.pi                     # flip on frame 2 (and back on 3)
        boxes[2] = synth.tool_box(b, client_id=7, frame=2)
        b = boxes[5].box9
        b[3] *= 1.5                         # too long on frame 5
        boxes[5] = synth.tool_box(b, client_id=7, frame=5)
        b = boxes[7].box9
        b[0] += 3.0                         # jumps 3 m forward on frame 7
        boxes[7] = synth.tool_box(b, client_id=7, frame=7)
        del boxes[4]                        # not on frame 4
        req = ToolInput(job_id=1, boxes=list(boxes.values()), frame_range=(0, 9))
        res = run_analyze_track(synth.context(clouds), req)
        self.assertEqual(res.proposals, [])
        issues = {(r["issue"], r["frame"]) for r in res.report}
        self.assertIn(("flip", 2), issues)
        self.assertIn(("flip", 3), issues)
        self.assertIn(("size", 5), issues)
        self.assertIn(("missing", 4), issues)
        self.assertIn(("empty", 8), issues)
        self.assertTrue(any(i == "speed" and f in (6, 7, 8) for i, f in issues))
        self.assertIn("2 flip(s), 1 size outlier(s)", res.summary)
        self.assertIn("1 missing frame(s)", res.summary)

    def test_clean_track(self) -> None:
        clouds, _truth, starts = drive(6, (8.0, 4.0), (8.0, 0.0), start_noise=0.0, start_size=TRUE_SIZE)
        res = run_analyze_track(synth.context(clouds), ToolInput(job_id=1, boxes=starts, frame_range=(0, 5)))
        self.assertEqual(res.report, [])
        self.assertIn("no problem found", res.summary)


if __name__ == "__main__":
    unittest.main()
