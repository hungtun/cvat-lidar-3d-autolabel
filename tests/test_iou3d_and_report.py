"""Unit tests for rotated 3D IoU, dual-table N1-01B reporting, and evaluator metrics."""

from __future__ import annotations

import math
import unittest

from app.modules.lidar_3d import guideline as gl
from app.modules.lidar_3d.guideline_eval import GuidelineScore, report_markdown
from app.modules.lidar_3d.nuscenes_eval import evaluate_nuscenes, format_eval_table, rotated_iou_3d
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16
from scripts.eval_n1_01b_report import render_report_markdown, scene_condition


class TestRotatedIoU3D(unittest.TestCase):
    def test_exact_geometry_cases(self) -> None:
        yaw = math.radians(37.0)
        b = [10.0, -4.0, 0.8, 4.6, 2.0, 1.6, yaw]
        # Identical rotated box and 180-deg flip share exact volume -> IoU = 1.0
        self.assertAlmostEqual(rotated_iou_3d(b, b), 1.0, places=6)
        b_flip = list(b)
        b_flip[6] = yaw + math.pi
        self.assertAlmostEqual(rotated_iou_3d(b, b_flip), 1.0, places=6)

        # Shift by half-length along the rotated X axis -> overlap = 1/2 V, union = 3/2 V -> IoU = 1/3
        b_shift_l = list(b)
        b_shift_l[0] += 0.5 * b[3] * math.cos(yaw)
        b_shift_l[1] += 0.5 * b[3] * math.sin(yaw)
        self.assertAlmostEqual(rotated_iou_3d(b, b_shift_l), 1.0 / 3.0, places=5)

        # Shift vertically by half-height -> IoU = 1/3
        b_shift_z = list(b)
        b_shift_z[2] += 0.5 * b[5]
        self.assertAlmostEqual(rotated_iou_3d(b, b_shift_z), 1.0 / 3.0, places=5)

        # Non-overlapping Z -> 0.0
        b_high = list(b)
        b_high[2] += b[5] + 0.01
        self.assertEqual(rotated_iou_3d(b, b_high), 0.0)

        # Non-overlapping BEV -> 0.0
        b_far = list(b)
        b_far[0] += 20.0
        self.assertEqual(rotated_iou_3d(b, b_far), 0.0)

        # Square rotated by 45 degrees: area intersection of 2x2 squares = 8*(sqrt(2)-1) / 4 = 2*sqrt(2)-2
        sq1 = [0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0]
        sq2 = [0.0, 0.0, 0.0, 2.0, 2.0, 2.0, math.pi / 4.0]
        inter_bev = 8.0 * (math.sqrt(2.0) - 1.0)
        expected = inter_bev / (8.0 - inter_bev)
        self.assertAlmostEqual(rotated_iou_3d(sq1, sq2), expected, places=5)


class TestEvaluatorsAndDualReport(unittest.TestCase):
    def test_axial_yaw_error_ignores_180_flip(self) -> None:
        gt_box = [12.0, 2.0, 0.8, 4.6, 2.0, 1.6, 0.3]
        flipped = [12.0, 2.0, 0.8, 4.6, 2.0, 1.6, 0.3 + math.pi + math.radians(10.0)]
        gts = {"f0": [{"category": "car", "box": gt_box, "num_lidar_pts": 50}]}
        preds = {"f0": [{"category": "car", "box": flipped, "confidence": 0.9}]}
        m = evaluate_nuscenes(preds, gts, classes=("car",))
        self.assertAlmostEqual(m["yaw_err_mean_deg"], 170.0, places=1)
        self.assertAlmostEqual(m["axial_yaw_err_median_deg"], 10.0, places=1)
        self.assertAlmostEqual(m["per_class"]["car"]["axial_yaw_err_median_deg"], 10.0, places=1)

    def test_nuscenes_and_guideline_emit_iou3d_and_render_dual_report(self) -> None:
        gt_box = [12.0, 2.0, 0.8, 4.6, 2.0, 1.6, 0.3]
        pred_box = [12.2, 2.0, 0.8, 4.6, 2.0, 1.6, 0.35]

        gts_nusc = {"f0": [{"category": "car", "box": gt_box, "num_lidar_pts": 50}]}
        preds_nusc = {"f0": [{"category": "car", "box": pred_box, "confidence": 0.9}]}
        m_nusc = evaluate_nuscenes(preds_nusc, gts_nusc, classes=("car",))
        self.assertGreater(m_nusc["iou_3d_mean"], 0.8)
        self.assertEqual(m_nusc["recall_iou3d_050"], 1.0)
        self.assertAlmostEqual(m_nusc["yaw_err_mean_deg"], math.degrees(0.05), places=1)
        self.assertIn("IoU3D", format_eval_table(m_nusc))

        gs = GuidelineScore()
        pred_obj = CuboidPrediction3D(
            cls_type="car",
            cuboid_points=box7_to_cvat_cuboid16(pred_box),
            heading_points=None,
            confidence=0.9,
            track_id=1,
            occluded=False,
            attributes={},
            num_pts=50,
        )
        gs.add_scene(
            "scene-test",
            {0: [pred_obj]},
            {0: [{"label": "Car", "box": gt_box, "track_id": 1, "occluded": False}]},
        )
        m_sim = gs.report()
        self.assertGreater(m_sim[gl.CUBOID]["iou_3d_mean"], 0.8)
        self.assertEqual(m_sim[gl.CUBOID]["recall_iou3d_050"], 1.0)
        self.assertIn("IoU 3D", report_markdown(m_sim, "Test"))

        rep = {
            "label": "Pilot Test",
            "split": "mini_val",
            "cache_dir": "cache/det2d_test",
            "elapsed_s": 1.2,
            "time_baseline_sec": 45.0,
            "time_pilot_sec": 9.0,
            "nuscenes_native": m_nusc,
            "guideline_simulated": m_sim,
        }
        md = render_report_markdown(rep, baseline=rep)
        self.assertIn("Chuẩn `nuScenes` thuần", md)
        self.assertIn("không phải dữ liệu VF thật", md)
        self.assertIn("giảm 80.0%", md)
        self.assertIn("Hộp dùng được ngay", md)
        self.assertNotIn("Bộ nhãn đưa lên CVAT", md)

        rep.update(
            det2d_source="YOLO test",
            overlap_note="đã dùng để train",
            label_set={"nuscenes_native": m_nusc, "guideline_simulated": m_sim, "nuscenes_full_per_class": m_nusc["per_class"]},
        )
        md = render_report_markdown(rep)
        self.assertIn("**Box 2D đầu vào:** YOLO test", md)
        self.assertIn("Bảng 1 là 1 class (car)", md)
        self.assertIn("đã dùng để train", md)
        self.assertIn("Bộ nhãn đưa lên CVAT", md)

    def test_scene_condition(self) -> None:
        self.assertEqual(scene_condition("Parking lot, bicycle rack"), "ngày")
        self.assertEqual(scene_condition("Night, big street"), "đêm")
        self.assertEqual(scene_condition("Night, after rain, many peds"), "đêm + mưa")


if __name__ == "__main__":
    unittest.main()
