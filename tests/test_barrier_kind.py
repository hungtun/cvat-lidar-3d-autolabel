"""Unit tests for dropping fence / railing tracks from the barrier class (barrier_kind.py)."""

from __future__ import annotations

import unittest

import numpy as np

from app.modules.lidar_3d.barrier_kind import GROUPS, PROMPT_GROUPS, drop_fence_barriers
from app.modules.lidar_3d.nuscenes_profile import NuScenesCameraCalib, NuScenesFrameCalib
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16


def _calib() -> NuScenesFrameCalib:
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]  # camera looking along LiDAR +x
    K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    return NuScenesFrameCalib(lidar_height=1.8, cameras={"CAM_FRONT": NuScenesCameraCalib("CAM_FRONT", K, T)})


def _pred(cls_type, y, *, tid, x=12.0):
    box = np.array([x, y, -1.0, 2.0, 0.6, 1.0, 1.5708])
    return CuboidPrediction3D(cls_type=cls_type, cuboid_points=box7_to_cvat_cuboid16(box), heading_points=None,
                              confidence=0.7, track_id=tid, occluded=False, attributes={}, num_pts=20)


class TestDropFenceBarriers(unittest.TestCase):
    def setUp(self) -> None:
        # the image is dark on the left (y > 0 in LiDAR is image left) and bright on the right
        img = np.zeros((900, 1600, 3), np.uint8)
        img[:, 800:] = 255
        self.get_image = lambda f, cam: img
        self.calibs = {0: _calib(), 1: _calib()}
        # fake CLIP (mean logits of block, fence, other): bright crops are fences, dark crops blocks
        self.score = lambda crops: np.array([[20.0, 22.0, 18.0] if c.mean() > 128 else [22.0, 20.0, 18.0] for c in crops])

    def test_drops_fence_tracks_and_keeps_blocks_and_other_classes(self) -> None:
        frames = {f: [_pred("barrier", 2.0, tid=1), _pred("barrier", -2.0, tid=2), _pred("car", -2.0, tid=3),
                      _pred("barrier", -3.0, tid=0)] for f in (0, 1)}
        frames[2] = [_pred("barrier", -2.0, tid=2)]  # no calibration: kept with its track's verdict
        seen = []
        out, n = drop_fence_barriers(frames, self.calibs, self.get_image, lambda c: seen.append(len(c)) or self.score(c))
        self.assertEqual(n, 3)  # track 2 and the untracked box of frames 0 and 1 are fences; track 1 is a block
        self.assertEqual([(p.cls_type, p.track_id) for p in out[0]], [("barrier", 1), ("car", 3)])
        self.assertEqual(out[2], [])
        self.assertEqual(seen, [6])

    def test_needs_the_fence_score_a_margin_above_block_and_off_switch(self) -> None:
        frames = {0: [_pred("barrier", -2.0, tid=2)]}
        _out, n = drop_fence_barriers(frames, self.calibs, self.get_image, lambda c: np.array([[20.0, 20.6, 0.0]] * len(c)))
        self.assertEqual(n, 1)
        _out, n = drop_fence_barriers(frames, self.calibs, self.get_image, lambda c: np.array([[20.0, 20.4, 0.0]] * len(c)))
        self.assertEqual(n, 0)
        same, n = drop_fence_barriers(frames, self.calibs, self.get_image, self.score, fence_margin=0.0)
        self.assertIs(same, frames)
        self.assertEqual(n, 0)

    def test_crops_are_spread_over_the_track(self) -> None:
        frames = {f: [_pred("barrier", 2.0, tid=1, x=8.0 + f)] for f in range(5)}
        calibs = {f: _calib() for f in range(5)}
        asked = []
        get = lambda f, cam: asked.append(f) or self.get_image(f, cam)
        drop_fence_barriers(frames, calibs, get, self.score, crops_per_track=3)
        self.assertEqual(asked, [0, 2, 4])

    def test_prompt_groups(self) -> None:
        self.assertEqual(GROUPS, ("block", "fence", "other"))
        self.assertTrue(all(PROMPT_GROUPS[g] for g in GROUPS))


if __name__ == "__main__":
    unittest.main()
