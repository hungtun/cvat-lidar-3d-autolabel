"""Training data of the Package C models: whole drives stay on one side of the split."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from colab_package_c_pipeline import eval_sensor_files  # noqa: E402
from extract_nuscenes_frustum_dataset import split_scenes_by_drive  # noqa: E402


class SplitByDriveTest(unittest.TestCase):
    def setUp(self) -> None:
        self.logs = {f"scene-{i:04d}": f"drive-{i // 5}" for i in range(200)}

    def test_held_out_scene_takes_its_whole_drive_out(self) -> None:
        train, val, left_out = split_scenes_by_drive(self.logs, ["scene-0007"], 0.2)
        self.assertEqual(left_out, [f"scene-{i:04d}" for i in range(5, 10)])
        self.assertFalse(set(left_out) & (set(train) | set(val)))

    def test_no_drive_is_in_both_train_and_val(self) -> None:
        train, val, left_out = split_scenes_by_drive(self.logs, ["scene-0007"], 0.2)
        self.assertTrue(train and val)
        self.assertFalse({self.logs[s] for s in train} & {self.logs[s] for s in val})
        self.assertEqual(len(train) + len(val) + len(left_out), len(self.logs))

    def test_unknown_holdout_scene_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            split_scenes_by_drive(self.logs, ["scene-9999"], 0.2)


class EvalSensorFilesTest(unittest.TestCase):
    def test_lists_camera_images_before_they_are_downloaded(self) -> None:
        from types import SimpleNamespace

        from app.modules.lidar_3d.nuscenes_profile import NUSC_CAMERAS

        files = {("tok", c): {"filename": f"samples/{c}/a.jpg"} for c in ("LIDAR_TOP", *NUSC_CAMERAS)}
        ds = SimpleNamespace(sd_by_sample_chan=files, scene_sample_tokens=lambda _s: ["tok"])
        self.assertEqual(len(eval_sensor_files(ds, ["scene-0012"])), 7)


if __name__ == "__main__":
    unittest.main()
