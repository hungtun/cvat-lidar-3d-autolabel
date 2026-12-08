"""Unit tests for the camera front/back cue (heading_camera.py)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.modules.lidar_3d.heading_camera import (
    OrientAnythingVoter,
    _build_model,
    best_view,
    cached_image_getter,
    p_front_from_probs,
    preprocess,
)
from app.modules.lidar_3d.nuscenes_profile import NuScenesCameraCalib, NuScenesFrameCalib


def _front_calib() -> NuScenesFrameCalib:
    """One camera at the LiDAR origin looking along LiDAR +x (camera x = -LiDAR y, y = -LiDAR z, z = LiDAR x)."""
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    return NuScenesFrameCalib(lidar_height=1.8, cameras={"CAM_FRONT": NuScenesCameraCalib("CAM_FRONT", K, T)})


class TestGeometry(unittest.TestCase):
    def test_best_view_gives_the_heading_relative_to_the_ray(self) -> None:
        calib = _front_calib()
        name, (x0, y0, x1, y1), vis, alloc = best_view([20.0, 0.0, 0.0, 4.5, 1.9, 1.6, math.pi], calib)
        self.assertEqual(name, "CAM_FRONT")
        self.assertAlmostEqual(vis, 1.0)
        self.assertLess(x0, 800)
        self.assertGreater(x1, 800)
        self.assertAlmostEqual(abs(alloc), math.pi, places=6)  # facing the camera
        _n, _b, _v, alloc = best_view([20.0, 0.0, 0.0, 4.5, 1.9, 1.6, math.pi / 2], calib)
        self.assertAlmostEqual(alloc, -math.pi / 2, places=6)  # LiDAR +y is camera -x
        self.assertIsNone(best_view([-20.0, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0], calib))

    def test_p_front_counts_the_bins_on_the_heading_side(self) -> None:
        probs = np.zeros(360)
        probs[180] = 1.0  # bin 180 = allocentric 0
        self.assertAlmostEqual(p_front_from_probs(probs, 0.0), 1.0)
        self.assertAlmostEqual(p_front_from_probs(probs, math.pi), 0.0)
        self.assertAlmostEqual(p_front_from_probs(np.full(360, 1 / 360), 0.3), 0.5, places=2)


class TestModel(unittest.TestCase):
    def test_architecture_matches_the_checkpoint_layout(self) -> None:
        import torch

        m = _build_model().eval()
        sd = m.state_dict()
        self.assertEqual(len(sd), 237)
        self.assertEqual(tuple(sd["dinov2.embeddings.position_embeddings"].shape), (1, 1370, 384))
        self.assertIn("dinov2.encoder.layer.11.attention.attention.query.weight", sd)
        with torch.no_grad():
            out = m(torch.from_numpy(np.stack([preprocess(np.zeros((40, 90, 3), np.uint8))] * 2)))
        self.assertEqual(tuple(out.shape), (2, 722))

    def test_preprocess_shape(self) -> None:
        self.assertEqual(preprocess(np.full((30, 300, 3), 128, np.uint8)).shape, (3, 224, 224))


class TestVoter(unittest.TestCase):
    def test_p_front_crops_and_skips(self) -> None:
        voter = OrientAnythingVoter.__new__(OrientAnythingVoter)
        voter.min_px, voter.min_vis, voter.pad_frac, voter.batch = 16.0, 0.5, 0.08, 32
        seen = []

        def fake_probs(crops):
            seen.extend(c.shape for c in crops)
            probs = np.zeros((len(crops), 360))
            probs[:, 0] = 1.0  # bin 0 = allocentric -180: the vehicle faces the camera
            return probs

        voter.azimuth_probs = fake_probs
        img = np.zeros((900, 1600, 3), np.uint8)
        calibs = {0: _front_calib(), 1: _front_calib()}
        res = voter.p_front(
            [(0, [20.0, 0, 0, 4.5, 1.9, 1.6, math.pi]), (1, [20.0, 0, 0, 4.5, 1.9, 1.6, 0.0]),
             (0, [-20.0, 0, 0, 4.5, 1.9, 1.6, 0.0]), (2, [20.0, 0, 0, 4.5, 1.9, 1.6, 0.0])],
            calibs, lambda f, cam: img,
        )
        self.assertAlmostEqual(res[0], 1.0)  # box faces the camera, as the image says
        self.assertAlmostEqual(res[1], 0.0)  # box faces away: its heading is the back
        self.assertIsNone(res[2])  # behind the camera
        self.assertIsNone(res[3])  # no calibration
        self.assertEqual(len(seen), 2)

    def test_cached_image_getter_reads_once_per_frame_and_camera(self) -> None:
        calls = []
        get = cached_image_getter(lambda f, cam: calls.append((f, cam)) or None)
        self.assertIsNone(get(0, "CAM_FRONT"))
        get(0, "CAM_FRONT")
        get(1, "CAM_FRONT")
        self.assertEqual(calls, [(0, "CAM_FRONT"), (1, "CAM_FRONT")])


if __name__ == "__main__":
    unittest.main()
