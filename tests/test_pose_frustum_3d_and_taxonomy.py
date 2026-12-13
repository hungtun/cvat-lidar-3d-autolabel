"""Capability taxonomy and gating tests for the 3D-only build."""

from __future__ import annotations

import unittest
from pathlib import Path


from app.backends.local_models import LocalModelManager
from app.core.enums import DataType
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.modules.registry import CapabilityRegistry
from app.server import default_adapters
from tests.placeholder_weights import placeholder_weight_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestPoseFrustum3DAndTaxonomy(unittest.TestCase):
    def test_3d_only_taxonomy_and_gating(self) -> None:
        mgr = LocalModelManager(self.enterContext(placeholder_weight_settings()))
        adapters = default_adapters()
        self.assertEqual([a.module_id for a in adapters], ["det_lidar_3d"])
        reg = CapabilityRegistry(adapters)

        # 1. Exterior 3D task
        m_3d = TaskMetadata(
            task_id=623,
            task_name="LiDAR 3D Driving",
            job_id=2607,
            data_type=DataType.POINTCLOUD_3D,
            total_frames=2,
            active_frames=[0, 1],
            labels=[CVATLabelInfo(id=1, name="Car", type="cuboid")],
        )
        mat_3d = reg.build_matrix(m_3d, mgr)
        self.assertEqual(mat_3d["recommended_domain"], "exterior")
        self.assertEqual(mat_3d["recommended_branch"], "exterior_3d")
        domains = {d["id"]: [b["id"] for b in d["branches"]] for d in mat_3d["taxonomy"]}
        self.assertEqual(domains, {"exterior": ["exterior_3d"]})
        det3d = next(o for o in mat_3d["options"] if o["module_id"] == "det_lidar_3d")
        self.assertTrue(det3d["enabled"], det3d.get("disabled_reason"))

        # 2. 2D task is cleanly disabled in 3D-only build
        m_2d = TaskMetadata(
            task_id=10,
            task_name="Highway Camera 2D",
            data_type=DataType.IMAGE_2D,
            total_frames=2,
            active_frames=[0, 1],
            labels=[CVATLabelInfo(id=1, name="car", type="rectangle")],
        )
        mat_2d = reg.build_matrix(m_2d, mgr)
        self.assertEqual(mat_2d["recommended_domain"], "exterior")
        self.assertEqual(mat_2d["recommended_branch"], "exterior_3d")
        self.assertFalse(mat_2d["has_enabled_option"])


if __name__ == "__main__":
    unittest.main()
