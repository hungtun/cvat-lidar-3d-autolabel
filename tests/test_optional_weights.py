"""Optional weights: reported by /api/health and warned about before a run."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.modules.lidar_3d.optional_weights import (
    OPTIONAL_WEIGHTS,
    missing_optional_weights,
    optional_weights_status,
)

BOX = "clean_1212/frustum_pointnet_lite.onnx"
HEADING = "clean_1212/heading_2d_letterbox.onnx"


class OptionalWeightsTests(unittest.TestCase):
    def test_status_counts_empty_files_as_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights"
            (weights / "clean_1212").mkdir(parents=True)
            (weights / "nuimages_det_yolov8s.pt").write_bytes(b"x")
            (weights / BOX).write_bytes(b"x")
            (weights / HEADING).write_bytes(b"")
            self.assertEqual(optional_weights_status(tmp),
                             {"nuimages_det_yolov8s.pt": True, BOX: True, HEADING: False})
            self.assertEqual([w.file for w in missing_optional_weights(tmp)], [HEADING])

    def test_the_weights_the_config_names_are_checked(self) -> None:
        from app.modules.lidar_3d.nuscenes_pipeline import load_tuned_config

        cfg = load_tuned_config()
        checked = {f"weights/{w.file}" for w in OPTIONAL_WEIGHTS}
        self.assertLessEqual({cfg.frustum_pointnet_weights, cfg.camera_heading_weights}, checked)

    def test_preflight_warns_about_missing_weights_but_still_runs(self) -> None:
        from app.modules.lidar_3d.adapter import Lidar3DDetectionAdapter

        adapter = Lidar3DDetectionAdapter()
        with tempfile.TemporaryDirectory() as tmp:
            local_models = SimpleNamespace(settings=SimpleNamespace(project_root=Path(tmp)))
            task = SimpleNamespace(labels=[SimpleNamespace(name="Car", attributes=[])])
            adapter._is_worker_configured = lambda: (False, "")
            adapter._is_builtin_available = lambda _lm: (True, "")
            rep = adapter.preflight_check(task, {}, None, local_models)
        self.assertTrue(rep.compatible)
        for w in OPTIONAL_WEIGHTS:
            self.assertTrue(any(w.file in msg for msg in rep.warnings), w.file)


if __name__ == "__main__":
    unittest.main()
