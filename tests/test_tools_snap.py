"""Snap (phase 4) and heading against motion: synthetic objects seen from the sensor at the origin."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.modules.lidar_3d.tools import snap
from app.modules.lidar_3d.tools.base import ToolInput
from app.modules.lidar_3d.tools.boxes import points_to_box9
from app.modules.lidar_3d.tools.heading import motion_at, run_align_heading, run_check_heading
from app.modules.lidar_3d.tools.snap_tools import run_snap_all, run_snap_frame, run_snap_measure
from tests import tools_synth as synth

FLAT = (0.0, 0.0, -1.8)


def shifted(box9, du: float, dv: float, dyaw: float = 0.0) -> np.ndarray:
    """``box9`` moved ``du`` along its heading and ``dv`` across it, turned by ``dyaw``."""
    out = np.asarray(box9, dtype=np.float64).copy()
    c, s = math.cos(out[6]), math.sin(out[6])
    out[0] += du * c - dv * s
    out[1] += du * s + dv * c
    out[6] += dyaw
    return out


def xy_error(a, b) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def yaw_error_deg(a, b) -> float:
    d = float(a[6] - b[6])
    return abs(math.degrees(math.atan2(math.sin(d), math.cos(d))))


def scene(*boxes, faces: str = "all") -> np.ndarray:
    parts = [synth.road(-5, 30, -12, 12, FLAT)]
    for i, b in enumerate(boxes):
        parts.append(synth.box_surface(b, faces=faces, seed=i))
    return np.concatenate(parts)


class SnapBoxTests(unittest.TestCase):
    def test_snap_keeps_the_size_and_finds_position_and_heading(self) -> None:
        truth = synth.car_on(FLAT, 12.0, 6.0, yaw=0.2)
        # From the origin the sensor sees the back and the right side.
        pts = scene(truth, faces="br")
        start = shifted(truth, 0.4, -0.3, math.radians(6))
        res = snap.snap_box(start, "car", synth.cloud(pts))
        self.assertIsNotNone(res.box9)
        self.assertEqual(res.yaw_source, "l-shape")
        self.assertLess(xy_error(res.box9, truth), 0.12)
        self.assertLess(yaw_error_deg(res.box9, truth), 2.0)
        np.testing.assert_allclose(res.box9[3:6], truth[3:6])
        self.assertAlmostEqual(res.box9[2] - res.box9[5] / 2, -1.8, delta=0.05)
        self.assertTrue(res.length_seen and res.width_seen)

    def test_snap_measure_reads_the_size_from_the_seen_faces(self) -> None:
        truth = synth.car_on(FLAT, 12.0, 6.0, yaw=0.2, lwh=(4.6, 1.9, 1.55))
        pts = scene(truth, faces="brt")
        start = shifted(truth, 0.2, 0.1)
        start[3:6] = (4.1, 1.75, 1.4)
        res = snap.snap_box(start, "car", synth.cloud(pts), measure=True)
        self.assertAlmostEqual(res.box9[3], 4.6, delta=0.1)
        self.assertAlmostEqual(res.box9[4], 1.9, delta=0.1)
        self.assertAlmostEqual(res.box9[5], 1.55, delta=0.1)
        self.assertLess(xy_error(res.box9, truth), 0.15)

    def test_measure_clamps_to_the_class(self) -> None:
        # Points of a 7 m long object labelled car: length clamped to the car's largest.
        truth = synth.car_on(FLAT, 14.0, 4.0, yaw=0.0, lwh=(7.0, 1.9, 1.6))
        res = snap.snap_box(shifted(truth, 0, 0), "car", synth.cloud(scene(truth)), measure=True)
        self.assertLessEqual(res.box9[3], 5.8 + 1e-6)
        self.assertIn("length", res.clamped)
        self.assertIn("class", res.note)

    def test_no_points_leaves_the_box(self) -> None:
        box = synth.car_on(FLAT, 12.0, 3.0)
        res = snap.snap_box(box, "car", synth.cloud(scene()))
        self.assertIsNone(res.box9)
        self.assertIn("guessed (no cluster)", res.note)

    def test_pedestrian_heading_is_never_changed(self) -> None:
        truth = synth.car_on(FLAT, 8.0, 2.0, yaw=0.0, lwh=(0.6, 0.6, 1.75))
        start = shifted(truth, 0.15, 0.1, math.radians(12))
        res = snap.snap_box(start, "pedestrian", synth.cloud(scene(truth)))
        self.assertEqual(res.yaw_source, "kept")
        self.assertAlmostEqual(res.box9[6], start[6])

    def test_annotated_neighbour_is_not_swallowed(self) -> None:
        # Parked nose to tail, 10 cm apart: B's points are B's because B has a box.
        a = synth.car_on(FLAT, 10.0, 4.0)
        b = synth.car_on(FLAT, 14.6, 4.0)
        pts = scene(a, b, faces="brl")
        res = snap.snap_box(shifted(a, 0.35, 0.0), "car", synth.cloud(pts), exclude=[b])
        self.assertLess(xy_error(res.box9, a), 0.15)

    def test_unboxed_neighbour_limits_the_move(self) -> None:
        # Same row, but B has no box: the cluster runs into B, so the box moves only a little.
        a = synth.car_on(FLAT, 10.0, 4.0)
        b = synth.car_on(FLAT, 14.6, 4.0)
        pts = scene(a, b, faces="brl")
        start = shifted(a, 0.3, 0.0)
        res = snap.snap_box(start, "car", synth.cloud(pts))
        self.assertLessEqual(xy_error(res.box9, start), snap.SnapConfig().doubtful_move_m + 0.05)
        self.assertLess(xy_error(res.box9, a), 0.45)

    def test_place_along(self) -> None:
        # The sensor sees the face at hi: the box goes against it.
        self.assertAlmostEqual(snap.place_along(-1.0, 1.5, 4.0, 10.0, 2.0), -0.5)
        # Beside the object, points over the whole size: centred on them.
        self.assertAlmostEqual(snap.place_along(-1.8, 2.2, 4.0, 0.5, 2.0), 0.2)
        # Beside, only part seen: the smallest move that holds the points.
        self.assertAlmostEqual(snap.place_along(0.5, 2.5, 4.0, 1.0, 2.0), 0.5)
        # Never past max_move.
        self.assertAlmostEqual(snap.place_along(2.0, 3.0, 4.0, 10.0, 0.4), 0.4)
        # Face toward the sensor not shown by the points: not put against it.
        self.assertAlmostEqual(snap.place_along(-1.0, 1.5, 4.0, 10.0, 2.0, face_seen=False), 0.0)


class SnapToolTests(unittest.TestCase):
    def test_snap_frame_tool(self) -> None:
        truth = synth.car_on(FLAT, 12.0, 6.0, yaw=0.2)
        ctx = synth.context({0: synth.cloud(scene(truth, faces="br"))})
        start = shifted(truth, 0.4, -0.3)
        res = run_snap_frame(ctx, ToolInput(job_id=1, boxes=[synth.tool_box(start)], frame=0))
        self.assertEqual(len(res.proposals), 1)
        row = res.report[0]
        self.assertGreater(row["points_after"], row["points_before"])
        self.assertEqual(row["size"], "4.50 × 1.90 × 1.60")
        self.assertTrue(res.summary.startswith("Snapped 1 box(es). Points in box"))
        self.assertLess(xy_error(points_to_box9(res.proposals[0].points), truth), 0.12)

    def test_snap_measure_tool_without_points(self) -> None:
        box = synth.car_on(FLAT, 12.0, 3.0)
        ctx = synth.context({0: synth.cloud(scene())})
        res = run_snap_measure(ctx, ToolInput(job_id=1, boxes=[synth.tool_box(box)], frame=0))
        self.assertEqual(res.proposals, [])
        self.assertIn("guessed (no cluster)", res.summary)

    def test_snap_all_gives_each_point_to_one_box(self) -> None:
        # Two cars side by side, 30 cm apart; both start shifted towards each other.
        a = synth.car_on(FLAT, 12.0, 2.0)
        b = synth.car_on(FLAT, 12.0, 4.2)
        pts = scene(a, b, faces="brlt")
        boxes = [synth.tool_box(shifted(a, 0.0, 0.35), client_id=1),
                 synth.tool_box(shifted(b, 0.0, -0.35), client_id=2)]
        ctx = synth.context({0: synth.cloud(pts)})
        res = run_snap_all(ctx, ToolInput(job_id=1, boxes=boxes, frame=0))
        out = {p.client_id: points_to_box9(p.points) for p in res.proposals}
        self.assertEqual(set(out), {1, 2})
        self.assertLess(xy_error(out[1], a), 0.15)
        self.assertLess(xy_error(out[2], b), 0.15)
        gap = (out[2][1] - out[2][4] / 2) - (out[1][1] + out[1][4] / 2)
        self.assertGreater(gap, 0.0)


def moving_track(speed: float, box_yaw_offset: float, frames: int = 5, ego_yaw: float = 0.3):
    """A car driving along global +x at ``speed`` m/s, seen from an ego turned by ``ego_yaw``; its box
    heading is ``box_yaw_offset`` off the motion. Returns clouds and boxes."""
    clouds, boxes = {}, []
    dt = 0.5
    for f in range(frames):
        p = synth.pose(50.0 + 3.0 * f, 20.0, ego_yaw)
        clouds[f] = synth.cloud(np.zeros((1, 3)), f, p)
        g = np.array([70.0 + speed * dt * f, 24.0, 0.0, 1.0])
        local = np.linalg.inv(p) @ g
        yaw_local = 0.0 - ego_yaw + box_yaw_offset
        boxes.append(synth.tool_box([local[0], local[1], -1.0, 4.5, 1.9, 1.6, yaw_local, 0, 0], frame=f))
    return clouds, boxes


class HeadingTests(unittest.TestCase):
    def test_motion_is_a_line_fit_over_the_window(self) -> None:
        pos = {f: np.array([2.0 * f, 1.0 * f]) for f in range(6)}
        m = motion_at(3, pos, 0.5)
        np.testing.assert_allclose(m.velocity, [4.0, 2.0], atol=1e-9)
        self.assertEqual(m.frames, 5)
        self.assertIsNone(motion_at(0, {0: np.zeros(2)}, 0.5))

    def test_align_heading_turns_the_box_to_the_motion(self) -> None:
        clouds, boxes = moving_track(6.0, math.radians(25))
        ctx = synth.context(clouds)
        req = ToolInput(job_id=1, boxes=[boxes[2]], context=boxes, frame=2, frame_range=(0, 4))
        res = run_align_heading(ctx, req)
        self.assertEqual(len(res.proposals), 1)
        new = points_to_box9(res.proposals[0].points)
        self.assertAlmostEqual(new[6], -0.3, places=6)  # global 0 seen from the ego turned by 0.3
        self.assertAlmostEqual(res.report[0]["heading_change"], -25.0, delta=0.1)
        self.assertAlmostEqual(res.report[0]["speed"], 6.0, delta=0.05)

    def test_align_heading_leaves_a_standing_object(self) -> None:
        clouds, boxes = moving_track(0.4, math.radians(25))
        req = ToolInput(job_id=1, boxes=[boxes[2]], context=boxes, frame=2, frame_range=(0, 4))
        res = run_align_heading(synth.context(clouds), req)
        self.assertEqual(res.proposals, [])
        self.assertIn("standing still", res.summary)

    def test_align_heading_needs_the_object_on_other_frames(self) -> None:
        clouds, boxes = moving_track(6.0, 0.5)
        res = run_align_heading(synth.context(clouds), ToolInput(job_id=1, boxes=[boxes[2]], frame=2))
        self.assertEqual(res.proposals, [])
        self.assertIn("no neighbouring frame", res.summary)

    def test_check_heading_flags_a_backwards_box(self) -> None:
        clouds, boxes = moving_track(6.0, 0.0)
        flipped = list(boxes)
        b = boxes[3].box9
        b[6] += math.pi
        flipped[3] = synth.tool_box(b, frame=3)
        req = ToolInput(job_id=1, boxes=flipped, frame_range=(0, 4))
        res = run_check_heading(synth.context(clouds), req)
        self.assertEqual(res.proposals, [])
        notes = {r["frame"]: r["note"] for r in res.report}
        self.assertTrue(notes[3].startswith("backwards"))
        self.assertTrue(notes[1].startswith("ok"))
        self.assertIn("1 do not follow the motion", res.summary)


if __name__ == "__main__":
    unittest.main()
