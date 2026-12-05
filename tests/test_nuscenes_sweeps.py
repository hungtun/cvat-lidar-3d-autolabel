"""Merging nuScenes LiDAR sweeps into a keyframe (NuScenesMini(n_sweeps=...)), on a tiny synthetic dataset."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini

IDENTITY_Q = [1.0, 0.0, 0.0, 0.0]


def _write_dataset(root: Path, ego_x: list[float], wall_x: float) -> None:
    """One scene, one sample: LIDAR_TOP scans at 0.05 s steps, the last one the keyframe. The ego drives along +x
    (``ego_x`` per scan); each scan sees the same wall point at global x = ``wall_x``."""
    meta = root / "v1.0-mini"
    meta.mkdir(parents=True)
    (root / "sweeps").mkdir()
    tables = {
        "scene": [{"token": "sc", "name": "scene-0001", "first_sample_token": "s0", "log_token": "lg"}],
        "sample": [{"token": "s0", "scene_token": "sc", "timestamp": 0, "prev": "", "next": ""}],
        "log": [{"token": "lg", "location": "test"}],
        "sensor": [{"token": "lidar", "channel": "LIDAR_TOP", "modality": "lidar"}],
        "calibrated_sensor": [{"token": "cs", "sensor_token": "lidar", "translation": [0.0, 0.0, 1.8],
                               "rotation": IDENTITY_Q}],
        "instance": [], "category": [], "sample_annotation": [],
        "ego_pose": [], "sample_data": [],
    }
    n = len(ego_x)
    for i, x in enumerate(ego_x):
        t = 1_000_000 - (n - 1 - i) * 50_000
        name = f"sweeps/scan{i}.bin"
        # The wall point in this scan's LiDAR frame (no rotation): global x minus where the ego is.
        pts = np.array([[wall_x - x, 0.0, 0.0, 7.0, 0.0], [0.0, 5.0, 0.0, 1.0, 0.0]], dtype=np.float32)
        pts.tofile(root / name)
        tables["ego_pose"].append({"token": f"ep{i}", "translation": [x, 0.0, 0.0], "rotation": IDENTITY_Q,
                                   "timestamp": t})
        tables["sample_data"].append({
            "token": f"sd{i}", "sample_token": "s0", "ego_pose_token": f"ep{i}", "calibrated_sensor_token": "cs",
            "filename": name, "timestamp": t, "is_key_frame": i == n - 1,
            "prev": f"sd{i - 1}" if i > 0 else "", "next": f"sd{i + 1}" if i < n - 1 else "",
        })
    for name, rows in tables.items():
        (meta / f"{name}.json").write_text(json.dumps(rows))


class SweepMergeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _write_dataset(self.root, ego_x=[0.0, 1.0, 2.0], wall_x=20.0)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_one_sweep_is_the_keyframe_scan(self) -> None:
        pts, age = NuScenesMini(self.root).load_lidar_points("s0")
        self.assertEqual(pts.shape, (2, 4))
        np.testing.assert_allclose(pts[0, :3], [18.0, 0.0, 0.0])
        np.testing.assert_allclose(age, 0.0)

    def test_sweeps_land_where_the_keyframe_sees_the_same_point(self) -> None:
        pts, age = NuScenesMini(self.root, n_sweeps=3).load_lidar_points("s0")
        self.assertEqual(len(pts), 6)
        wall = pts[pts[:, 3] == 7.0]
        np.testing.assert_allclose(wall[:, :3], [[18.0, 0.0, 0.0]] * 3, atol=1e-5)   # ego motion compensated
        np.testing.assert_allclose(sorted(set(np.round(age, 3))), [0.0, 0.05, 0.1])

    def test_chain_shorter_than_asked_stops_at_the_first_scan(self) -> None:
        pts, _age = NuScenesMini(self.root, n_sweeps=10).load_lidar_points("s0")
        self.assertEqual(len(pts), 6)

    def test_near_points_of_older_sweeps_are_left_out(self) -> None:
        pts, age = NuScenesMini(self.root, n_sweeps=3, sweep_min_range_m=10.0).load_lidar_points("s0")
        # The keyframe keeps its near point (5 m); older sweeps keep only the far wall.
        self.assertEqual(int(np.sum(age == 0)), 2)
        self.assertTrue(np.all(np.hypot(pts[age > 0, 0], pts[age > 0, 1]) >= 10.0))
        self.assertEqual(len(pts), 4)


if __name__ == "__main__":
    unittest.main()
