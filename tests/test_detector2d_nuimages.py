"""The optional nuImages-trained detector inside NuScenesDetector2D."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.modules.lidar_3d.nuscenes_detector2d import CACHE_VERSION, NUIMAGES_CLASSES, NuScenesDetector2D


class _Tensor:
    def __init__(self, a) -> None:
        self.a = np.asarray(a)

    def cpu(self) -> "_Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.a


class _Boxes:
    def __init__(self, xyxy, conf, cls) -> None:
        self.xyxy, self.conf, self.cls = _Tensor(xyxy), _Tensor(conf), _Tensor(cls)

    def __len__(self) -> int:
        return len(self.conf.a)


class _Result:
    def __init__(self, boxes) -> None:
        self.boxes = boxes
        self.names = {0: "traffic_cone", 1: "barrier", 2: "construction_vehicle", 3: "trailer"}


class _FakeModel:
    def __init__(self, result) -> None:
        self.result = result
        self.kwargs = {}

    def predict(self, image, **kwargs):
        self.kwargs = kwargs
        return [self.result]


class TestNuImagesDetector(unittest.TestCase):
    def test_cache_version_follows_the_weights_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "weights").mkdir()
            self.assertEqual(NuScenesDetector2D(root).cache_version, CACHE_VERSION)
            (root / "weights" / "nuimages_det_yolov8s.pt").write_bytes(b"x")
            self.assertEqual(NuScenesDetector2D(root).cache_version, CACHE_VERSION + "_nuim_bc")
            self.assertEqual(
                NuScenesDetector2D(root, nuimages_classes=NUIMAGES_CLASSES).cache_version, CACHE_VERSION + "_nuim_tbct"
            )
            self.assertEqual(
                NuScenesDetector2D(root, nuimages_classes=("barrier", "traffic_cone")).cache_version,
                CACHE_VERSION + "_nuim_bt",
            )
            self.assertEqual(NuScenesDetector2D(root, enable_nuimages=False).cache_version, CACHE_VERSION)
            self.assertEqual(NuScenesDetector2D(root, nuimages_classes=()).cache_version, CACHE_VERSION)

    def test_has_cache_checks_the_version(self) -> None:
        import pickle

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "weights").mkdir()
            det = NuScenesDetector2D(root)
            f = root / "tok_CAM_FRONT.pkl"
            self.assertFalse(det.has_cache(f))
            f.write_bytes(pickle.dumps({"version": CACHE_VERSION, "dets": []}))
            self.assertTrue(det.has_cache(f))
            # Adding the nuImages weights changes the version: the old cache no longer counts.
            (root / "weights" / "nuimages_det_yolov8s.pt").write_bytes(b"x")
            self.assertFalse(NuScenesDetector2D(root).has_cache(f))

    def test_detections_are_mapped_to_pipeline_classes(self) -> None:
        boxes = _Boxes([[10, 20, 30, 60], [100, 100, 300, 160], [0, 0, 50, 50], [5, 5, 9, 9]], [0.8, 0.4, 0.5, 0.6], [0, 1, 2, 3])
        det = NuScenesDetector2D(Path(tempfile.gettempdir()), nuimages_conf=0.07, nuimages_classes=NUIMAGES_CLASSES)
        det._nuimages_model = _FakeModel(_Result(boxes))
        out = det._detect_nuimages(np.zeros((900, 1600, 3), dtype=np.uint8))
        self.assertEqual([d.cls_type for d in out], ["traffic_cone", "barrier", "construction_vehicle", "trailer"])
        self.assertEqual(out[1].box2d, (100.0, 100.0, 300.0, 160.0))
        self.assertEqual({d.branch for d in out}, {"nuimages"})
        self.assertAlmostEqual(det._nuimages_model.kwargs["conf"], 0.07)
        # Only the chosen classes are taken from the trained model.
        det = NuScenesDetector2D(Path(tempfile.gettempdir()), nuimages_classes=("barrier", "construction_vehicle"))
        det._nuimages_model = _FakeModel(_Result(boxes))
        out = det._detect_nuimages(np.zeros((900, 1600, 3), dtype=np.uint8))
        self.assertEqual([d.cls_type for d in out], ["barrier", "construction_vehicle"])
        det._nuimages_model = _FakeModel(_Result(_Boxes(np.zeros((0, 4)), [], [])))
        self.assertEqual(det._detect_nuimages(np.zeros((9, 16, 3), dtype=np.uint8)), [])


if __name__ == "__main__":
    unittest.main()
