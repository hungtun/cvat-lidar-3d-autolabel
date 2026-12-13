"""Unit tests for Package C Pillar 1: FrustumPointNetLite (geometry, loss, ONNX export, pipeline hook)."""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from app.modules.lidar_3d.frustum_pointnet import (
    DEFAULT_PRIOR_LWH,
    NUM_FRUSTUM_POINTS,
    NUM_GLOBAL_FEATS,
    NUM_POINT_FEATS,
    FrustumPointNetRunner,
    build_frustum_pointnet_torch,
    compute_frustum_pointnet_loss,
    decode_heading_bin,
    encode_heading_bin,
    export_frustum_pointnet_onnx,
    extract_frustum_sample,
    frustum_to_lidar_box7,
    lidar_to_frustum_box7,
    points_in_mask_poly,
)
from app.modules.lidar_3d.nuscenes_profile import NuScenesCameraCalib, wrap_angle


def _dummy_cam() -> NuScenesCameraCalib:
    # Simple front camera looking along +X_lidar -> +Z_cam (x_cam = -y_lidar, y_cam = -z_lidar, z_cam = x_lidar)
    K = np.array([[800.0, 0.0, 800.0], [0.0, 800.0, 450.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return NuScenesCameraCalib(name="CAM_FRONT", K=K, T_lidar_to_cam=T, width=1600, height=900)


# The serving image has onnxruntime but not onnx, which only the export to ONNX needs.
HAS_ONNX = importlib.util.find_spec("onnx") is not None

class TestFrustumPointNetLite(unittest.TestCase):
    def test_frustum_coordinate_and_heading_bin_roundtrip(self) -> None:
        for theta in (-2.7, -0.8, 0.0, 0.55, 2.9):
            box_l = np.array([18.4, -4.2, -0.9, 4.6, 1.95, 1.62, -2.95], dtype=np.float64)
            box_f = lidar_to_frustum_box7(box_l, theta)
            back = frustum_to_lidar_box7(box_f, theta)
            np.testing.assert_allclose(back[:6], box_l[:6], atol=1e-6)
            self.assertLess(abs(wrap_angle(back[6] - box_l[6])), 1e-6)

        # Heading 12-bin encode/decode exact across [-pi, pi) including seam +-pi
        for deg in (-179.5, -165.0, -90.0, -15.1, 0.0, 14.9, 95.3, 179.5):
            rad = math.radians(deg)
            b, r = encode_heading_bin(rad)
            logits = np.full((1, 12), -10.0, dtype=np.float32)
            logits[0, b] = 10.0
            res = np.zeros((1, 12), dtype=np.float32)
            res[0, b] = r
            dec, conf = decode_heading_bin(logits, res)
            self.assertGreater(float(conf[0]), 0.99)
            self.assertLess(abs(wrap_angle(float(dec[0]) - rad)), 1e-5)

    def test_extract_frustum_sample_and_mask_rasterization(self) -> None:
        cam = _dummy_cam()
        # Synthetic car cluster at (20, 0, -1) in LiDAR frame -> projects around (800, 490)
        rng = np.random.default_rng(0)
        pts = np.column_stack([
            20.0 + rng.uniform(-1.5, 1.5, 40),
            rng.uniform(-0.9, 0.9, 40),
            -1.0 + rng.uniform(-0.6, 0.6, 40),
        ]).astype(np.float32)
        z_g = np.full(len(pts), -1.8, dtype=np.float32)
        poly = np.array([[740, 430], [860, 430], [860, 550], [740, 550]], dtype=np.float32)
        smp = extract_frustum_sample(pts, z_g, cam, (730.0, 420.0, 870.0, 560.0), "car", 0.91, mask_poly=poly)
        self.assertIsNotNone(smp)
        assert smp is not None
        self.assertEqual(smp.pt_feats.shape, (NUM_POINT_FEATS, NUM_FRUSTUM_POINTS))
        self.assertEqual(smp.valid_mask.shape, (1, NUM_FRUSTUM_POINTS))
        self.assertEqual(smp.global_feats.shape, (NUM_GLOBAL_FEATS,))
        self.assertEqual(int(smp.valid_mask.sum()), len(smp.raw_indices))
        self.assertGreater(float(smp.pt_feats[4].sum()), 10.0)  # in_mask hits
        # Verify mask polygon helper explicitly
        m = points_in_mask_poly(np.array([[800.0, 490.0], [10.0, 10.0]]), poly)
        self.assertEqual(m.tolist(), [1.0, 0.0])

    @unittest.skipUnless(HAS_ONNX, "onnx is only needed to train and export: pip install -r requirements-dev.txt")
    def test_torch_loss_backward_and_onnx_runner_parity(self) -> None:
        torch.manual_seed(7)
        model = build_frustum_pointnet_torch(hidden_scale=0.5)
        B = 4
        pt = torch.randn(B, NUM_POINT_FEATS, NUM_FRUSTUM_POINTS)
        pt[:, 0, :] = pt[:, 0, :].abs() + 10.0
        vm = torch.zeros(B, 1, NUM_FRUSTUM_POINTS)
        vm[:, :, :48] = 1.0
        gl = torch.zeros(B, NUM_GLOBAL_FEATS)
        gl[:, 0] = 1.0
        seg = torch.zeros(B, NUM_FRUSTUM_POINTS)
        seg[:, :20] = 1.0
        gt_box = torch.tensor([[12.0, 0.2, -1.0, 4.6, 2.0, 1.6, 0.3]] * B, dtype=torch.float32)
        hbin = torch.zeros(B, dtype=torch.long)
        hres = torch.full((B,), 0.2, dtype=torch.float32)
        cidx = torch.zeros(B, dtype=torch.long)
        iou_t = torch.full((B,), 0.65, dtype=torch.float32)

        outs = model(pt, vm, gl)
        loss, parts = compute_frustum_pointnet_loss(
            outs,
            valid_mask=vm,
            gt_seg=seg,
            gt_box_f=gt_box,
            gt_head_bin=hbin,
            gt_head_res=hres,
            cls_idx=cidx,
            prior_lwh_table=torch.from_numpy(DEFAULT_PRIOR_LWH),
            gt_iou_target=iou_t,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(parts["total"], 0.0)
        loss.backward()
        grad_norms = [float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(grad_norms), 10)
        self.assertTrue(all(math.isfinite(g) for g in grad_norms))

        with tempfile.TemporaryDirectory() as td:
            onnx_p = export_frustum_pointnet_onnx(model, Path(td) / "fpn.onnx")
            pt_p = Path(td) / "fpn.pt"
            torch.save({"model_state_dict": model.state_dict(), "hidden_scale": 0.5}, pt_p)

            r_onnx = FrustumPointNetRunner(onnx_p)
            r_pt = FrustumPointNetRunner(pt_p, device="cpu")
            cam = _dummy_cam()
            rng = np.random.default_rng(1)
            pts = np.column_stack([
                16.0 + rng.uniform(-1.0, 1.0, 30),
                rng.uniform(-0.8, 0.8, 30),
                -1.0 + rng.uniform(-0.5, 0.5, 30),
            ]).astype(np.float32)
            smp = extract_frustum_sample(pts, np.full(30, -1.8, np.float32), cam, (720, 410, 880, 580), "car", 0.9)
            assert smp is not None
            p1 = r_onnx.predict_batch([smp, smp])
            p2 = r_pt.predict_batch([smp, smp])
            self.assertEqual(len(p1), 2)
            np.testing.assert_allclose(p1[0].box7_lidar, p2[0].box7_lidar, atol=1e-3)
            self.assertAlmostEqual(p1[0].iou_pred, p2[0].iou_pred, delta=1e-3)

    def test_tuned_config_package_c_fields(self) -> None:
        from app.modules.lidar_3d.nuscenes_pipeline import NuScenesPipelineConfig, load_tuned_config

        cfg_ns = load_tuned_config(guideline_profile="nuscenes_native")
        cfg_vf = load_tuned_config(guideline_profile="vf_guideline")
        self.assertTrue(cfg_ns.enable_frustum_pointnet)
        self.assertTrue(cfg_vf.enable_frustum_pointnet)
        self.assertEqual(cfg_ns.frustum_pointnet_mode, "replace")
        self.assertNotIn("truck", cfg_ns.frustum_pointnet_classes)
        self.assertNotIn("bus", cfg_ns.frustum_pointnet_classes)
        self.assertNotIn("trailer", cfg_ns.frustum_pointnet_classes)
        self.assertIn("car", cfg_ns.frustum_pointnet_classes)
        self.assertIn("car", cfg_ns.frustum_pointnet_box_expand)
        self.assertEqual(len(cfg_ns.frustum_pointnet_box_expand["car"]), 2)
        self.assertEqual(cfg_ns.barrier_radial_shift_m, 0.0)
        # Round-trip serialization
        rt = NuScenesPipelineConfig.from_dict(cfg_ns.to_dict())
        self.assertEqual(rt.frustum_pointnet_box_expand, cfg_ns.frustum_pointnet_box_expand)
        self.assertEqual(rt.frustum_pointnet_ego_heading_classes, cfg_ns.frustum_pointnet_ego_heading_classes)
        self.assertEqual(rt.frustum_pointnet_use_mask, cfg_ns.frustum_pointnet_use_mask)

    def test_resolve_weights_clean_1212_fallback(self) -> None:
        from app.modules.lidar_3d.frustum_pointnet import resolve_frustum_pointnet_weights

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cdir = root / "weights" / "clean_1212"
            cdir.mkdir(parents=True)
            cfile = cdir / "frustum_pointnet_lite.onnx"
            cfile.write_bytes(b"stub")
            self.assertEqual(resolve_frustum_pointnet_weights(root), cfile.resolve())


if __name__ == "__main__":
    unittest.main()
