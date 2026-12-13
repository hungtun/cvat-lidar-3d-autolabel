"""Unit tests for Package C Pillar 2: Letterbox 2D Heading model, ONNX parity, and auto-dispatch."""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from app.modules.lidar_3d.heading_2d_model import (
    HEADING_2D_CLASSES,
    HEADING_SIZE_CLASSES,
    INPUT_SIZE,
    NUM_AZ_BINS,
    LetterboxHeading2DVoter,
    alloc_from_letterbox_outputs,
    build_heading_2d_torch,
    compute_heading_2d_loss,
    compute_size_res_loss,
    export_heading_2d_onnx,
    letterbox_rgb,
    p_front_from_letterbox_probs,
    preprocess_letterbox,
    von_mises_soft_target,
)
from app.modules.lidar_3d.heading_camera import resolve_camera_heading_voter
from app.modules.lidar_3d.nuscenes_profile import NuScenesCameraCalib, NuScenesFrameCalib, wrap_angle


# The serving image has onnxruntime but not onnx, which only the export to ONNX needs.
HAS_ONNX = importlib.util.find_spec("onnx") is not None

class TestHeading2DModel(unittest.TestCase):
    def test_letterbox_preserves_full_vehicle_aspect_ratio(self) -> None:
        # Wide side-view car (320 x 80) with distinct red front bumper on left and blue rear on right
        wide = np.zeros((80, 320, 3), dtype=np.uint8)
        wide[:, :20, 0] = 255   # red front
        wide[:, -20:, 2] = 255  # blue rear
        sq = letterbox_rgb(wide, size=INPUT_SIZE)
        self.assertEqual(sq.shape, (INPUT_SIZE, INPUT_SIZE, 3))
        # Both left (red) and right (blue) ends survive inside the letterbox (unlike center-crop!)
        self.assertGreater(int(sq[:, :10, 0].max()), 200)
        self.assertGreater(int(sq[:, -10:, 2].max()), 200)
        # Top/bottom bands are neutral gray padding (114)
        self.assertEqual(int(sq[0, 0, 0]), 114)

        px = preprocess_letterbox(wide, size=INPUT_SIZE)
        self.assertEqual(px.shape, (3, INPUT_SIZE, INPUT_SIZE))
        self.assertEqual(px.dtype, np.float32)

    def test_von_mises_target_and_p_front_alignment(self) -> None:
        for angle in (-2.5, -0.4, 0.0, 1.2, 3.0):
            probs = von_mises_soft_target(angle, kappa=12.0)
            self.assertEqual(probs.shape, (NUM_AZ_BINS,))
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
            self.assertGreater(p_front_from_letterbox_probs(probs, angle), 0.95)
            self.assertLess(p_front_from_letterbox_probs(probs, wrap_angle(angle + math.pi)), 0.05)
            dec = alloc_from_letterbox_outputs(probs[None, :])
            self.assertLess(abs(wrap_angle(float(dec[0]) - angle)), 0.05)

    @unittest.skipUnless(HAS_ONNX, "onnx is only needed to train and export: pip install -r requirements-dev.txt")
    def test_size_output_starts_at_the_prior_and_the_voter_still_reads_the_model(self) -> None:
        torch.manual_seed(3)
        kw = dict(num_aux_classes=len(HEADING_SIZE_CLASSES), with_size=True)
        model = build_heading_2d_torch(backbone="mobilenet_v3_large", pretrained=False, **kw).eval()
        self.assertEqual(HEADING_SIZE_CLASSES[: len(HEADING_2D_CLASSES)], HEADING_2D_CLASSES)
        with torch.no_grad():
            size_res = model(torch.zeros(2, 3, INPUT_SIZE, INPUT_SIZE))[2]
        self.assertEqual(tuple(size_res.shape), (2, len(HEADING_SIZE_CLASSES), 3))
        self.assertEqual(float(size_res.abs().max()), 0.0)

        cls_idx = torch.tensor([0, 7])
        pred = torch.zeros(2, 8, 3)
        pred[0, 1] = 9.0  # another class's row is ignored
        self.assertEqual(float(compute_size_res_loss(pred, torch.zeros(2, 3), cls_idx)), 0.0)

        crop = np.full((40, 90, 3), 90, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            onnx_path = export_heading_2d_onnx(model, Path(tmp) / "m.onnx")
            pt_path = Path(tmp) / "m.pt"
            torch.save({"model_state_dict": model.state_dict(), "backbone": "mobilenet_v3_large"}, pt_path)
            a = LetterboxHeading2DVoter(onnx_path).azimuth_probs([crop])
            b = LetterboxHeading2DVoter(pt_path, device="cpu").azimuth_probs([crop])
        self.assertEqual(a.shape, (1, NUM_AZ_BINS))
        np.testing.assert_allclose(a, b, atol=1e-3)

    @unittest.skipUnless(HAS_ONNX, "onnx is only needed to train and export: pip install -r requirements-dev.txt")
    def test_train_step_onnx_export_and_voter_dropin(self) -> None:
        torch.manual_seed(3)
        model = build_heading_2d_torch(backbone="mobilenet_v3_large", pretrained=False)
        px = torch.randn(4, 3, INPUT_SIZE, INPUT_SIZE)
        alloc = torch.tensor([-1.2, 0.0, 0.7, 2.8], dtype=torch.float32)
        soft = torch.from_numpy(np.stack([von_mises_soft_target(float(a)) for a in alloc]))
        cidx = torch.tensor([0, 5, 1, 2], dtype=torch.long)

        bl, sc, aux = model.forward_train(px)
        loss, parts = compute_heading_2d_loss(bl, sc, aux, soft_targets=soft, gt_alloc_rad=alloc, gt_cls_idx=cidx)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(parts["total"], 0.0)
        loss.backward()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wdir = root / "weights"
            wdir.mkdir()
            onnx_p = export_heading_2d_onnx(model, wdir / "heading_2d_letterbox.onnx")
            pt_p = wdir / "heading_2d_letterbox.pt"
            torch.save({"model_state_dict": model.state_dict(), "backbone": "mobilenet_v3_large"}, pt_p)

            # Drop-in voter parity (ONNX vs PyTorch)
            v_onnx = LetterboxHeading2DVoter(onnx_p)
            v_pt = LetterboxHeading2DVoter(pt_p, device="cpu")
            img_bgr = np.full((900, 1600, 3), 120, dtype=np.uint8)
            K = np.array([[800.0, 0.0, 800.0], [0.0, 800.0, 450.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            T = np.array(
                [[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64
            )
            cam = NuScenesCameraCalib(name="CAM_FRONT", K=K, T_lidar_to_cam=T, width=1600, height=900)
            calib = NuScenesFrameCalib(
                sample_token="tok0",
                timestamp=0,
                cameras={"CAM_FRONT": cam},
                T_lidar_to_global=np.eye(4),
                lidar_height=1.84,
            )
            reqs = [(0, [15.0, 0.0, -1.0, 4.6, 2.0, 1.6, 0.1])]
            pf_o = v_onnx.p_front(reqs, {0: calib}, lambda _f, _c: img_bgr)
            pf_p = v_pt.p_front(reqs, {0: calib}, lambda _f, _c: img_bgr)
            self.assertIsNotNone(pf_o[0])
            self.assertIsNotNone(pf_p[0])
            self.assertAlmostEqual(float(pf_o[0]), float(pf_p[0]), delta=1e-3)

            # Auto-dispatch picks up weights/heading_2d_letterbox.onnx automatically
            resolved = resolve_camera_heading_voter(root, backend="auto")
            self.assertIsInstance(resolved, LetterboxHeading2DVoter)

    def test_resolve_heading_weights_clean_1212_fallback(self) -> None:
        from app.modules.lidar_3d.heading_2d_model import resolve_heading_2d_weights

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = root / "weights" / "clean_1212"
            cdir.mkdir(parents=True)
            cfile = cdir / "heading_2d_letterbox.onnx"
            cfile.write_bytes(b"stub")
            self.assertEqual(resolve_heading_2d_weights(root), cfile.resolve())


if __name__ == "__main__":
    unittest.main()
