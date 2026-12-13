"""Unit tests for copying standing tracks into the frames that missed them (static_fill.py)."""

from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np

from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16
from app.modules.lidar_3d.qc_rules import cvat_cuboid_to_box7
from app.modules.lidar_3d.static_fill import (
    ShapeHeadingConfig,
    box_from_world,
    box_to_world,
    count_support,
    fill_static_tracks,
    orient_standing_tracks,
    thin_points,
)

CAR = (4.6, 1.9, 1.6)
CLASSES = ["car", "traffic_cone"]


def _pose(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [x, y]
    return T


def _pred(box7, *, tid: int, cls: str = "car", conf: float = 0.8) -> CuboidPrediction3D:
    return CuboidPrediction3D(
        cls_type=cls,
        cuboid_points=box7_to_cvat_cuboid16(np.asarray(box7, dtype=np.float64)),
        heading_points=None,
        confidence=conf,
        track_id=tid,
        occluded=False,
        attributes={"source": "auto"},
        num_pts=40,
    )


def _points_on(box7, n: int = 10) -> np.ndarray:
    """A few points on the box's sides, half way up, in the box's own frame (LiDAR frame of the frame)."""
    cx, cy, cz, l, w, h, yaw = box7
    u = np.linspace(-l / 2 + 0.2, l / 2 - 0.2, n)
    local = np.stack([u, np.full(n, -w / 2 + 0.05), np.zeros(n)], axis=1)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (local @ R.T + [cx, cy, cz]).astype(np.float32)


def _ground(box7) -> np.ndarray:
    cx, cy, cz, _l, _w, h, _yaw = box7
    return np.array([[cx, cy, cz - h / 2 + 0.02], [cx + 1, cy, cz - h / 2 + 0.05]], dtype=np.float32)


class SceneBuilder:
    """Ego drives along a curve; one parked car at a fixed world box."""

    def __init__(self, n_frames: int = 6) -> None:
        self.poses = {f: _pose(3.0 * f, 0.2 * f, 0.05 * f) for f in range(n_frames)}
        self.car_w = np.array([22.0, 6.0, 0.8, *CAR, 0.3])

    def car_in(self, f: int) -> np.ndarray:
        return box_from_world(self.car_w, self.poses[f])


class TestTransforms(unittest.TestCase):
    def test_world_round_trip(self) -> None:
        T = _pose(10.0, -4.0, 2.5)
        box = np.array([5.0, 2.0, -1.0, *CAR, -2.9])
        back = box_from_world(box_to_world(box, T), T)
        np.testing.assert_allclose(back[:6], box[:6], atol=1e-9)
        self.assertAlmostEqual(math.cos(back[6] - box[6]), 1.0, places=9)

    def test_support_skips_ground_and_counts_body(self) -> None:
        box = [10.0, 0.0, -1.0, *CAR, 0.4]
        self.assertEqual(count_support(_ground(box), box, 0.1, 0.15), 0)
        self.assertEqual(count_support(_points_on(box, 7), box, 0.1, 0.15), 7)
        far = np.array([[20.0, 0.0, -1.0]], dtype=np.float32)
        self.assertEqual(count_support(far, box, 0.1, 0.15), 0)

    def test_thin_points_keeps_one_per_voxel(self) -> None:
        pts = np.array([[0.01, 0.01, 0.01], [0.02, 0.03, 0.04], [0.55, 0.0, 0.0]], dtype=np.float32)
        self.assertEqual(len(thin_points(pts, 0.1)), 2)


class TestFillStaticTracks(unittest.TestCase):
    def test_fills_missed_frames_with_points_only(self) -> None:
        sc = SceneBuilder(6)
        preds = {f: [_pred(sc.car_in(f), tid=7)] if f in (0, 1, 2) else [] for f in range(6)}
        points = {f: np.zeros((0, 3), dtype=np.float32) for f in range(6)}
        points[3] = _points_on(sc.car_in(3))      # seen, but missed by the detector: fill
        points[4] = _ground(sc.car_in(4))         # only ground in the box (hidden / gone): no fill
        points[5] = _points_on(sc.car_in(5))
        preds[5] = [_pred(sc.car_in(5) + np.array([0.5, 0.2, 0, 0, 0, 0, 0]), tid=9)]  # another box there: no fill
        out, added = fill_static_tracks(preds, points, sc.poses, CLASSES)
        self.assertEqual(added, 1)
        self.assertEqual([p.track_id for p in out[3]], [7])
        self.assertEqual(out[4], [])
        self.assertEqual([p.track_id for p in out[5]], [9])
        filled = out[3][0]
        np.testing.assert_allclose(cvat_cuboid_to_box7(filled.cuboid_points)[:3], sc.car_in(3)[:3], atol=1e-3)
        self.assertAlmostEqual(filled.confidence, 0.8 * 0.8)
        self.assertEqual(filled.attributes, {"source": "auto"})
        # The input is not changed.
        self.assertEqual(preds[3], [])

    def test_moving_short_and_other_class_tracks_are_left_alone(self) -> None:
        sc = SceneBuilder(6)
        preds = {f: [] for f in range(6)}
        for f in (0, 1, 2):
            moving_w = sc.car_w + np.array([2.0 * f, 0, 0, 0, 0, 0, 0])
            preds[f].append(_pred(box_from_world(moving_w, sc.poses[f]), tid=1))
            preds[f].append(_pred(sc.car_in(f) + np.array([0, 8.0, 0, 0, 0, 0, 0]), tid=2, cls="truck"))
        for f in (0, 1):
            preds[f].append(_pred(sc.car_in(f) + np.array([0, -8.0, 0, 0, 0, 0, 0]), tid=3))
        points = {f: np.vstack([
            _points_on(box_from_world(sc.car_w + np.array([2.0 * f, 0, 0, 0, 0, 0, 0]), sc.poses[f])),
            _points_on(sc.car_in(f) + np.array([0, 8.0, 0, 0, 0, 0, 0])),
            _points_on(sc.car_in(f) + np.array([0, -8.0, 0, 0, 0, 0, 0])),
        ]) for f in range(6)}
        out, added = fill_static_tracks(preds, points, sc.poses, CLASSES)
        self.assertEqual(added, 0)
        self.assertEqual(out, preds)

    def test_out_of_range_and_no_pose(self) -> None:
        sc = SceneBuilder(5)
        sc.car_w = np.array([60.0, 0.0, 0.8, *CAR, 0.0])
        preds = {f: [_pred(sc.car_in(f), tid=4)] if f < 3 else [] for f in range(5)}
        points = {f: _points_on(sc.car_in(f)) for f in range(5)}
        poses = dict(sc.poses)
        poses[4] = None
        # Frame 3: the car is beyond 50 m of the sensor; frame 4: no pose.
        sc.poses[3] = _pose(-20.0, 0.0, 0.0)
        poses[3] = sc.poses[3]
        points[3] = _points_on(sc.car_in(3))
        out, added = fill_static_tracks(preds, points, poses, CLASSES)
        self.assertEqual(added, 0)

    def test_empty_class_list_is_off(self) -> None:
        sc = SceneBuilder(4)
        preds = {f: [_pred(sc.car_in(f), tid=7)] if f < 3 else [] for f in range(4)}
        points = {f: _points_on(sc.car_in(f)) for f in range(4)}
        out, added = fill_static_tracks(preds, points, sc.poses, [])
        self.assertEqual(added, 0)
        out, added = fill_static_tracks(preds, points, sc.poses, CLASSES)
        self.assertEqual(added, 1)


def _car_profile(box7, *, front_sign: float, n: int = 40) -> np.ndarray:
    """Points of a car's side profile: low hood (0.9 m) at the +heading end when front_sign > 0, roof and boot
    (1.5 m) elsewhere."""
    cx, cy, cz, l, w, h, yaw = box7
    u = np.linspace(-l / 2 + 0.1, l / 2 - 0.1, n)
    front = u * front_sign > l / 6
    z = np.where(front, 0.9, 1.5) - h / 2
    pts = []
    for top in (z, z - 0.3, z - 0.6):
        local = np.stack([u, np.full(n, -w / 2 + 0.05), top], axis=1)
        pts.append(local)
    local = np.concatenate(pts)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (local @ R.T + [cx, cy, cz]).astype(np.float32)


class TestOrientStandingTracks(unittest.TestCase):
    def _scene(self, *, front_sign: float, n_frames: int = 3, moving: bool = False, n_pts: int = 40):
        """A parked car at world (10, 5) seen from an ego driving along x; its box heading points +x in the world."""
        box_w = np.array([10.0, 5.0, 0.8, *CAR, 0.0])
        preds, pts, poses = {}, {}, {}
        for f in range(n_frames):
            pose = _pose(2.0 * f, 0.0, 0.1 * f)
            poses[f] = pose
            bw = box_w.copy()
            if moving:
                bw[0] += 3.0 * f
            box = box_from_world(bw, pose)
            preds[f] = [_pred(box, tid=7)]
            pts[f] = _car_profile(box_from_world(box_w, pose), front_sign=front_sign, n=n_pts)
        return preds, pts, poses

    def _world_yaws(self, out, poses):
        return [box_to_world(cvat_cuboid_to_box7(out[f][0].cuboid_points), poses[f])[6] for f in sorted(out)]

    def test_turns_a_track_whose_heading_points_at_the_high_end(self) -> None:
        preds, pts, poses = self._scene(front_sign=-1.0)
        out, turned = orient_standing_tracks(preds, pts, poses, ["car"])
        self.assertEqual(turned, 3)
        for yaw in self._world_yaws(out, poses):
            self.assertAlmostEqual(abs(yaw), math.pi, places=4)
        self.assertEqual(out[0][0].track_id, 7)

    def test_keeps_a_track_that_already_faces_its_hood(self) -> None:
        preds, pts, poses = self._scene(front_sign=1.0)
        out, turned = orient_standing_tracks(preds, pts, poses, ["car"])
        self.assertEqual(turned, 0)
        for yaw in self._world_yaws(out, poses):
            self.assertAlmostEqual(yaw, 0.0, places=4)

    def test_aligns_a_stray_box_of_a_decided_track(self) -> None:
        preds, pts, poses = self._scene(front_sign=1.0)
        b = np.asarray(cvat_cuboid_to_box7(preds[1][0].cuboid_points), dtype=np.float64)
        b[6] += math.pi
        preds[1] = [_pred(b, tid=7)]
        out, turned = orient_standing_tracks(preds, pts, poses, ["car"])
        self.assertEqual(turned, 1)
        for yaw in self._world_yaws(out, poses):
            self.assertAlmostEqual(yaw, 0.0, places=4)

    def test_camera_vote_turns_a_truck_track(self) -> None:
        preds, pts, poses = self._scene(front_sign=1.0)
        preds = {f: [dataclasses.replace(p, cls_type="truck") for p in ps] for f, ps in preds.items()}
        asked = []

        def vote(requests):
            asked.extend(f for f, _b in requests)
            return [0.2] * len(requests)

        out, turned = orient_standing_tracks(preds, pts, poses, [], camera_classes=["truck"], camera_vote=vote)
        self.assertEqual((turned, sorted(asked)), (3, [0, 1, 2]))
        for yaw in self._world_yaws(out, poses):
            self.assertAlmostEqual(abs(yaw), math.pi, places=4)

    def test_camera_goes_before_shape_and_shape_decides_when_camera_does_not(self) -> None:
        preds, pts, poses = self._scene(front_sign=1.0)  # shape says keep
        _out, turned = orient_standing_tracks(preds, pts, poses, ["car"], camera_classes=["car"],
                                              camera_vote=lambda r: [0.1] * len(r))
        self.assertEqual(turned, 3)
        preds, pts, poses = self._scene(front_sign=-1.0)  # shape says turn
        _out, turned = orient_standing_tracks(preds, pts, poses, ["car"], camera_classes=["car"],
                                              camera_vote=lambda r: [0.55, None, 0.5][: len(r)])
        self.assertEqual(turned, 3)

    def test_weighted_camera_vote_lets_a_sure_view_outweigh_unsure_ones(self) -> None:
        # Two unsure side views (0.58) and one sure end-on view (0.1): the plain mean 0.42 stays within the
        # margin, the confidence-weighted mean (about 0.24) turns the track.
        votes = lambda r: [0.58, 0.58, 0.1][: len(r)]
        for weighted, expected in ((False, 0), (True, 3)):
            preds, pts, poses = self._scene(front_sign=1.0)
            preds = {f: [dataclasses.replace(p, cls_type="truck") for p in ps] for f, ps in preds.items()}
            _out, turned = orient_standing_tracks(preds, pts, poses, [], ShapeHeadingConfig(camera_weighted=weighted),
                                                  camera_classes=["truck"], camera_vote=votes)
            self.assertEqual(turned, expected, weighted)

    def test_camera_votes_are_read_against_a_common_reference(self) -> None:
        preds, pts, poses = self._scene(front_sign=1.0)
        b = np.asarray(cvat_cuboid_to_box7(preds[1][0].cuboid_points), dtype=np.float64)
        b[6] += math.pi
        preds[1] = [_pred(b, tid=7)]
        # frames 0 and 2 face their front (0.9), the stray frame 1 faces its back (0.1): the track keeps heading 0
        out, turned = orient_standing_tracks(preds, pts, poses, [], camera_classes=["car"],
                                             camera_vote=lambda r: [0.1 if f == 1 else 0.9 for f, _b in r])
        self.assertEqual(turned, 1)
        for yaw in self._world_yaws(out, poses):
            self.assertAlmostEqual(yaw, 0.0, places=4)

    def test_one_badly_placed_box_does_not_hide_a_parked_car(self) -> None:
        for quantile, expected in ((1.0, 0), (0.5, 3)):
            preds, pts, poses = self._scene(front_sign=1.0)
            b = np.asarray(cvat_cuboid_to_box7(preds[1][0].cuboid_points), dtype=np.float64)
            b[0] += 1.5
            preds[1] = [_pred(b, tid=7)]
            _out, turned = orient_standing_tracks(preds, pts, poses, [], ShapeHeadingConfig(spread_quantile=quantile),
                                                  camera_classes=["car"], camera_vote=lambda r: [0.1] * len(r))
            self.assertEqual(turned, expected, quantile)

    def test_leaves_moving_sparse_and_other_class_tracks(self) -> None:
        for kw, classes in (({"moving": True}, ["car"]), ({"n_pts": 3}, ["car"]), ({}, ["truck"])):
            preds, pts, poses = self._scene(front_sign=-1.0, **kw)
            _out, turned = orient_standing_tracks(preds, pts, poses, classes)
            self.assertEqual(turned, 0, kw)


if __name__ == "__main__":
    unittest.main()
