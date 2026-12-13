"""3D Platform & CVAT Integration Tests: 3D-only adapters, merger, local-only, COEP headers, and Drawer UI assets."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.backends.local_models import LocalModelManager
from app.config.settings import load_settings
from app.core.enums import DataType, MergeMode, ShapeType
from app.core.exceptions import ConfigurationError
from app.core.ir import CanonicalShape
from app.cvat.client import CVATClient
from app.cvat.merger import AnnotationMerger
from app.cvat.task_service import TaskService
from app.server import PlatformContainer, create_app
from tests.mock_cvat_server import MockCVATServer, MockCVATState
from tests.placeholder_weights import placeholder_weight_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _cuboid16(cx: float, cy: float, cz: float, l: float = 4.2, w: float = 1.9, h: float = 1.6, yaw: float = 0.0):
    return [cx, cy, cz, 0.0, 0.0, yaw, l, w, h, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


class Test3DPlatformAndCVATIntegration(unittest.TestCase):
    def test_3d_only_adapters_model_catalog_and_embed_headers(self) -> None:
        settings = load_settings(root_dir=PROJECT_ROOT)
        mgr = LocalModelManager(self.enterContext(placeholder_weight_settings()))
        catalog_ids = {m["id"] for m in mgr.list_models()}
        self.assertEqual(catalog_ids, {"pose_frustum_dual_branch", "yolov8s_worldv2"})

        for mid in ("pose_frustum_dual_branch", "yolov8s_worldv2"):
            self.assertTrue(mgr.resolve_model_path(mid).is_file())
            with self.assertRaises(ConfigurationError):
                mgr.delete_downloaded_model(mid)
        self.assertTrue(mgr.resolve_dependency_path("yolov8s_worldv2", "clip_vit_b32").is_file())

        html = (PROJECT_ROOT / "app" / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn("<title>Auto Label 3D · Mi - CVAT</title>", html)
        self.assertIn('href="static/styles.css"', html)
        self.assertIn('src="static/app.js"', html)
        self.assertNotIn('"/static/', html)
        self.assertNotIn('data-domain="in_cabin"', html)

        with tempfile.TemporaryDirectory() as tmp:
            settings.workspaces_dir = Path(tmp) / "ws"
            tc = TestClient(create_app(PlatformContainer(settings=settings)))
            for ep in ("/", "/api/health"):
                resp = tc.get(ep)
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("X-Frame-Options"), "SAMEORIGIN")
                self.assertEqual(resp.headers.get("Cross-Origin-Embedder-Policy"), "credentialless")
                self.assertEqual(resp.headers.get("Cross-Origin-Resource-Policy"), "same-origin")

            health = tc.get("/api/health").json()
            self.assertEqual(health["adapters_registered"], ["det_lidar_3d"])
            self.assertEqual(health["backend_mode"], "local")
            self.assertEqual(set(health["optional_weights"]),
                             {"nuimages_det_yolov8s.pt", "clean_1212/frustum_pointnet_lite.onnx",
                              "clean_1212/heading_2d_letterbox.onnx"})
            self.assertEqual(tc.get("/api/gemini/models").status_code, 404)
            self.assertEqual(tc.get("/tampermonkey/cvat_app.user.js").status_code, 404)

    def test_cvat_ui_drawer_and_docker_assets_present(self) -> None:
        self.assertFalse((PROJECT_ROOT / "tampermonkey").exists())
        ui_dir = PROJECT_ROOT / "cvat-ui-integration"
        expected_files = [
            PROJECT_ROOT / "Dockerfile.backend",
            PROJECT_ROOT / ".dockerignore",
            ui_dir / "src" / "components" / "common" / "auto-label-button.tsx",
            ui_dir / "autolabel-ui.patch",
            ui_dir / "Dockerfile.cvat-ui",
            ui_dir / "docker-compose.autolabel.yml",
            ui_dir / "docker-compose.autolabel.gpu.yml",
            ui_dir / "docker-compose.autolabel.dev.yml",
            ui_dir / "build-and-deploy.sh",
        ]
        for path in expected_files:
            self.assertTrue(path.is_file(), f"Missing Docker / CVAT Drawer asset: {path}")
        # pose_frustum/ is vendored in this repo; the override for an external pose-frustum-3d checkout is gone.
        self.assertFalse((ui_dir / "docker-compose.autolabel.pose-frustum.yml").exists())

        src = (ui_dir / "src" / "components" / "common" / "auto-label-button.tsx").read_text(encoding="utf-8")
        self.assertIn("Auto Label", src)
        self.assertIn("Drawer", src)
        self.assertIn("/autolabel", src)
        self.assertIn("sual:upload_complete", src)
        self.assertIn("hasUnsavedChanges", src)
        self.assertNotIn("CVAT_PASSWORD", src)
        self.assertNotIn("CVAT_TOKEN", src)

    def test_3d_cvat_inspect_fallback_local_only_and_surgical_undo(self) -> None:
        state = MockCVATState()
        state.add_task(
            task_id=420,
            job_id=990,
            name="3D City Sequence",
            labels=[
                {"id": 1, "name": "Car", "type": "cuboid", "attributes": []},
                {"id": 2, "name": "Truck", "type": "cuboid", "attributes": []},
            ],
            num_frames=4,
            deleted_frames=[2],
            included_frames=[0, 1, 2, 3],
            dimension="3d",
            mode="annotation",
            existing_annotations={
                "shapes": [
                    {
                        "id": 500,
                        "label_id": 1,
                        "frame": 0,
                        "type": "cuboid",
                        "points": _cuboid16(10.0, 2.0, -0.5),
                        "source": "manual",
                    }
                ],
                "tracks": [],
                "tags": [],
            },
        )
        state.forbid_task_annotations.add(420)

        with tempfile.TemporaryDirectory() as tmp, MockCVATServer(state) as srv:
            settings = load_settings(root_dir=PROJECT_ROOT)
            settings.workspaces_dir = Path(tmp) / "ws"
            settings.cvat_host = srv.base_url
            settings.cvat_token = "test-tok"

            tc = TestClient(
                create_app(PlatformContainer(settings=settings, cvat_transport_adapter=srv.transport_adapter))
            )
            ins = tc.post("/api/cvat/inspect", json={"job_id": 990}).json()
            self.assertEqual(ins["task"]["task_id"], 420)
            self.assertEqual(ins["task"]["data_type"], "3d_pointcloud")
            self.assertEqual(ins["task"]["active_frames"], [0, 1, 3])
            self.assertTrue(ins["task"]["existing_annotations"]["from_job_fallback"])
            self.assertEqual({o["backend"] for o in ins["capabilities"]["options"]}, {"local"})
            self.assertEqual(
                tc.post(
                    "/api/jobs",
                    json={"task_id": 420, "module_id": "det_lidar_3d", "backend_type": "gemini", "params": {}},
                ).status_code,
                422,
            )

            client = CVATClient(srv.base_url, token="test-tok", adapter=srv.transport_adapter)
            try:
                meta, existing = TaskService(client).inspect_task(job_id=990)
                self.assertEqual(meta.data_type, DataType.POINTCLOUD_3D)
                merger = AnnotationMerger(chunk_size=10)
                preds = [
                    # Duplicate over manual car -> skipped cleanly
                    CanonicalShape(frame=0, label="Car", shape_type=ShapeType.CUBOID, points=_cuboid16(10.0, 2.0, -0.5)),
                    # New car on frame 1 -> uploaded cleanly
                    CanonicalShape(frame=1, label="Truck", shape_type=ShapeType.CUBOID, points=_cuboid16(18.0, -3.0, 0.2, 8.5, 2.6, 3.1)),
                    # Deleted frame 2 -> dropped
                    CanonicalShape(frame=2, label="Car", shape_type=ShapeType.CUBOID, points=_cuboid16(12.0, 0.0, 0.0)),
                ]
                c_s, c_t, c_g, rep = merger.validate_and_build_candidates(preds, meta)
                self.assertEqual(rep.dropped_invalid, 1)
                f_s, f_t, f_g, to_del, rep = merger.apply_merge_strategy(
                    c_s, c_t, c_g, existing, MergeMode.SAFE_APPEND, report=rep
                )
                self.assertEqual(rep.duplicate_skipped, 1)
                self.assertEqual(len(f_s), 1)

                receipt = merger.upload_to_cvat(
                    client,
                    420,
                    "job_3d_1",
                    Path(tmp),
                    shapes=f_s,
                    tracks=f_t,
                    tags=f_g,
                    to_delete=to_del,
                    merge_mode=MergeMode.SAFE_APPEND,
                    existing_snapshot=existing,
                    cvat_job_id=990,
                    use_job_endpoint=True,
                )
                self.assertEqual(len(receipt.created_shape_ids), 1)
                self.assertEqual(len(state.annotations[420]["shapes"]), 2)

                rolled = merger.rollback_upload(client, receipt, Path(tmp))
                self.assertTrue(rolled.rolled_back)
                self.assertEqual([s["id"] for s in state.annotations[420]["shapes"]], [500])
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
