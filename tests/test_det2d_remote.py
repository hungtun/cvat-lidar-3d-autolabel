"""Unit tests for version-safe Det2D codec, remote worker, HTTP client, bridge app, and unified detector."""

from __future__ import annotations

import http.server
import json
import os
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from app.modules.lidar_3d.det2d_codec import (
    WIRE_SCHEMA,
    dumps_det2d_payload,
    loads_det2d_payload,
    read_det2d_json_gz,
    write_det2d_json_gz,
)
from app.modules.lidar_3d.det2d_remote_client import (
    RemoteDet2DClient,
    RemoteDet2DError,
    pack_bgr_images_tar,
    pack_image_paths_tar,
)
from app.modules.lidar_3d import det2d_remote_worker as worker_mod
from app.modules.lidar_3d.nuscenes_detector2d import Det2D, NuScenesDetector2D
from scripts import colab_train_2d


class _Tensor:
    def __init__(self, arr) -> None:
        self.arr = np.asarray(arr)

    def cpu(self) -> "_Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.arr


class _Boxes:
    def __init__(self, xyxy, conf, cls) -> None:
        self.xyxy = _Tensor(xyxy)
        self.conf = _Tensor(conf)
        self.cls = _Tensor(cls)

    def __len__(self) -> int:
        return len(self.conf.arr)


class _Masks:
    def __init__(self, xy) -> None:
        self.xy = xy


class _Keypoints:
    def __init__(self, data) -> None:
        self.data = _Tensor(data)


class _DetResult:
    def __init__(self, boxes, masks=None, keypoints=None, names=None) -> None:
        self.boxes = boxes
        self.masks = masks
        self.keypoints = keypoints
        self.names = names or {}


class TestDet2DCodec(unittest.TestCase):
    def test_roundtrip_json_gz(self) -> None:
        poly = np.array([[10.25, 20.74], [50.0, 20.0], [50.0, 60.0], [10.0, 60.0]], dtype=np.float32)
        kpts = np.zeros((17, 3), dtype=np.float32)
        kpts[0] = [100.4, 200.6, 0.91234]
        items = {
            "tok1_CAM_FRONT": [
                Det2D("car", (10.12, 20.34, 50.56, 60.78), 0.87654, mask_poly=poly, branch="seg"),
                Det2D("pedestrian", (90.0, 150.0, 130.0, 260.0), 0.65, keypoints=kpts, branch="seg"),
            ],
            "tok1_CAM_BACK": [],
        }
        blob = dumps_det2d_payload(items, version="test_v1", meta={"imgsz": 1280})
        self.assertEqual(blob[:2], b"\x1f\x8b")
        ver, decoded, meta = loads_det2d_payload(blob)
        self.assertEqual(ver, "test_v1")
        self.assertEqual(meta["imgsz"], 1280)
        self.assertEqual(len(decoded["tok1_CAM_FRONT"]), 2)
        self.assertEqual(decoded["tok1_CAM_BACK"], [])
        car = decoded["tok1_CAM_FRONT"][0]
        self.assertEqual(car.cls_type, "car")
        self.assertEqual(car.branch, "seg")
        self.assertAlmostEqual(car.confidence, 0.8765, places=4)
        self.assertIsNotNone(car.mask_poly)
        assert car.mask_poly is not None
        self.assertEqual(car.mask_poly.shape, (4, 2))
        ped = decoded["tok1_CAM_FRONT"][1]
        self.assertIsNotNone(ped.keypoints)
        assert ped.keypoints is not None
        self.assertEqual(ped.keypoints.shape, (17, 3))
        self.assertAlmostEqual(float(ped.keypoints[0, 2]), 0.9123, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.json.gz"
            write_det2d_json_gz(p, items, version="test_v1")
            ver2, dec2, _ = read_det2d_json_gz(p)
            self.assertEqual(ver2, "test_v1")
            self.assertEqual(len(dec2["tok1_CAM_FRONT"]), 2)

        with self.assertRaises(ValueError):
            loads_det2d_payload(b'{"schema":"wrong","items":{}}')


class TestRemoteWorker(unittest.TestCase):
    def test_collect_tar_images_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "bad.tar"
            evil = Path(tmp) / "a.jpg"
            evil.write_bytes(b"jpg")
            with tarfile.open(tpath, "w") as tf:
                tf.add(str(evil), arcname="../../evil.jpg")
            with self.assertRaises(ValueError):
                worker_mod.collect_tar_images(tpath, Path(tmp) / "out")

    def test_worker_rtdetr_sam_pose_roi_and_branch_seg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_p = Path(tmp) / "cam.jpg"
            cv2.imwrite(str(img_p), np.full((300, 400, 3), 80, dtype=np.uint8))

            names10 = {i: c for i, c in enumerate(worker_mod.NUSC_CLASSES)}
            fake_det_res = _DetResult(
                boxes=_Boxes(
                    [[20, 40, 140, 120], [200, 80, 240, 200]],
                    [0.91, 0.77],
                    [3, 5],  # trailer (no mask -> SAM should prompt it), pedestrian (unmatched -> ROI crop pose)
                ),
                names=names10,
            )
            sam_poly = np.array([[22, 42], [138, 42], [138, 118], [22, 118]], dtype=np.float32)
            fake_sam_res = _DetResult(boxes=None, masks=_Masks([sam_poly, sam_poly]))

            crop_kp = np.zeros((1, 17, 3), dtype=np.float32)
            crop_kp[0, 0] = [20.0, 30.0, 0.95]

            class _FakeDet:
                def predict(self, paths, **kwargs):
                    self.kwargs = kwargs
                    return [fake_det_res for _ in paths]

            class _FakeSam:
                def predict(self, path, bboxes=None, **kwargs):
                    self.bboxes = bboxes
                    return [fake_sam_res]

            class _FakePose:
                def predict(self, inp, **kwargs):
                    if isinstance(inp[0], str):
                        # Full-image pose misses the pedestrian, finds 1 high-conf pose-only pedestrian far right.
                        pk = np.zeros((1, 17, 3), dtype=np.float32)
                        pk[0, 0] = [340.0, 120.0, 0.88]
                        return [_DetResult(_Boxes([[320, 90, 360, 210]], [0.80], [0]), keypoints=_Keypoints(pk))]
                    # ROI crop pose call (list of ndarray crops)
                    return [_DetResult(_Boxes([[10, 10, 40, 100]], [0.75], [0]), keypoints=_Keypoints(crop_kp))]

            bundle = object.__new__(worker_mod.LoadedWorkerModels)
            bundle.device = "cpu"
            bundle.model_path = "nuimages_10cls_rtdetr_x.pt"
            bundle.model_type = "rtdetr"
            bundle.pose_model_path = "yolo26x-pose.pt"
            bundle.sam_model_path = "sam2.1_b.pt"
            bundle.det_model = _FakeDet()
            bundle.sam_model = _FakeSam()
            bundle.pose_model = _FakePose()

            pl = bundle.infer_image_paths([("tok_CAM_FRONT", img_p)], imgsz=1280, conf=0.05, max_det=300)
            self.assertEqual(pl["schema"], WIRE_SCHEMA)
            self.assertNotIn("iou", bundle.det_model.kwargs)
            rows = pl["items"]["tok_CAM_FRONT"]
            self.assertEqual([r["c"] for r in rows], ["trailer", "pedestrian", "pedestrian"])
            self.assertEqual(rows[0]["br"], "seg")
            self.assertIn("m", rows[0])  # populated by SAM 2.1
            self.assertEqual(rows[1]["br"], "seg")
            self.assertIn("k", rows[1])  # populated by ROI crop pose, offset by (cx1, cy1)
            # x1=200, bw=40 -> pad_x=8.8 -> cx1=191; crop_kp x=20 -> global x=211.0
            self.assertAlmostEqual(rows[1]["k"][0], 211.0, places=1)
            self.assertEqual(rows[2]["br"], "pose")  # pose-only recovery


class TestRemoteClientAndDetectorFallback(unittest.TestCase):
    def test_http_client_auth_and_sequence_roundtrip(self) -> None:
        received_keys = []

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps({"ok": True, "mode": "test"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def do_POST(self):
                if self.headers.get("Authorization") != "Bearer tok-secret":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b"unauthorized")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_tar = self.rfile.read(length)
                with tempfile.TemporaryDirectory() as td:
                    tp = Path(td) / "req.tar"
                    tp.write_bytes(raw_tar)
                    entries = worker_mod.collect_tar_images(tp, Path(td) / "ex")
                    items = {}
                    for k, _p in entries:
                        received_keys.append(k)
                        items[k] = [Det2D("car", (1.0, 2.0, 30.0, 40.0), 0.9, branch="seg")]
                gz = dumps_det2d_payload(items, version="remote_test_v1", meta={"elapsed_s": 0.1})
                self.send_response(200)
                self.send_header("Content-Type", "application/gzip")
                self.send_header("Content-Length", str(len(gz)))
                self.end_headers()
                self.wfile.write(gz)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p0 = Path(tmp) / "f0_front.jpg"
                p1 = Path(tmp) / "f1_back.jpg"
                cv2.imwrite(str(p0), np.zeros((32, 32, 3), dtype=np.uint8))
                cv2.imwrite(str(p1), np.zeros((32, 32, 3), dtype=np.uint8))

                bad_client = RemoteDet2DClient(f"http://127.0.0.1:{port}", token="wrong")
                with self.assertRaises(RemoteDet2DError):
                    bad_client.infer_paths([("k0", p0)])

                det = NuScenesDetector2D(
                    Path(tmp),
                    backend="remote_http",
                    remote_url=f"http://127.0.0.1:{port}",
                    remote_token="tok-secret",
                    fallback_to_local=False,
                )
                self.assertTrue(det.prefers_batch)
                nested = det.detect_sequence_paths({0: {"CAM_FRONT": p0}, 1: {"CAM_BACK": p1}})
                self.assertEqual(sorted(received_keys), ["f000000/CAM_FRONT", "f000001/CAM_BACK"])
                self.assertEqual(nested[0]["CAM_FRONT"][0].cls_type, "car")
                self.assertEqual(nested[0]["CAM_FRONT"][0].branch, "seg")
                self.assertEqual(nested[1]["CAM_BACK"][0].cls_type, "car")

                # Verify fallback_to_local triggers smoothly when remote fails.
                det_fb = NuScenesDetector2D(
                    Path(tmp),
                    backend="remote_http",
                    remote_url=f"http://127.0.0.1:{port}",
                    remote_token="wrong",
                    fallback_to_local=True,
                )
                with mock.patch.object(det_fb, "detect_image", return_value=[Det2D("bus", (0, 0, 10, 10), 0.5)]):
                    fb_out = det_fb.detect_sequence_paths({0: {"CAM_FRONT": p0}})
                self.assertEqual(fb_out[0]["CAM_FRONT"][0].cls_type, "bus")

                # Verify pack_bgr_images_tar helper.
                t_bgr = Path(tmp) / "bgr.tar"
                self.assertEqual(pack_bgr_images_tar([("x", np.zeros((16, 16, 3), dtype=np.uint8))], t_bgr), 1)
                self.assertEqual(pack_image_paths_tar([("x", p0)], Path(tmp) / "p.tar"), 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_unified_model_and_from_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wdir = root / "weights"
            wdir.mkdir()
            u_pt = wdir / "nuimages_10cls_yolo26x_seg.pt"
            u_pt.write_bytes(b"stub")

            env = {
                "AUTOLABEL_DET2D_REMOTE_URL": "http://127.0.0.1:8777",
                "AUTOLABEL_DET2D_UNIFIED_MODEL": str(u_pt),
                "AUTOLABEL_DET2D_IMGSZ": "1600",
                "AUTOLABEL_DET2D_FALLBACK_LOCAL": "0",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                det = NuScenesDetector2D.from_env(root)
                self.assertEqual(det.backend, "remote_http")
                self.assertTrue(det.prefers_batch)
                self.assertFalse(det.fallback_to_local)
                self.assertEqual(det.imgsz, 1600)
                self.assertEqual(det.cache_version, "nusc_det2d_unified_nuimages_10cls_yolo26x_seg_imgsz1600")

                det_local = NuScenesDetector2D.from_env(root, backend_override="local")
                self.assertEqual(det_local.backend, "local")
                self.assertFalse(det_local.prefers_batch)

            poly = np.array([[5, 5], [25, 5], [25, 25], [5, 25]], dtype=np.float32)

            class _FakeUnified:
                def predict(self, img, **kwargs):
                    self.kwargs = kwargs
                    return [
                        _DetResult(
                            _Boxes([[5, 5, 25, 25], [30, 30, 80, 90]], [0.85, 0.42], [4, 9]),
                            masks=_Masks([poly, poly]),
                            names={4: "construction_vehicle", 9: "barrier"},
                        )
                    ]

            det_u = NuScenesDetector2D(root, unified_model_path=u_pt, enable_pose=False)
            det_u._unified_model = _FakeUnified()
            det_u._models_loaded = True
            out = det_u.detect_image(np.zeros((100, 100, 3), dtype=np.uint8))
            self.assertEqual([d.cls_type for d in out], ["construction_vehicle", "barrier"])
            self.assertEqual({d.branch for d in out}, {"seg"})
            self.assertIsNotNone(out[0].mask_poly)
            self.assertEqual(det_u._unified_model.kwargs["max_det"], 300)


class TestColabTrainCodegenAndManifest(unittest.TestCase):
    def test_generated_colab_python_compiles_for_all_presets(self) -> None:
        self.assertEqual(
            colab_train_2d._redact_url("https://cdn.example.com/a/b.tgz?Signature=secret&Expires=123"),
            "https://cdn.example.com/a/b.tgz?<redacted>",
        )
        for use_drive in (False, True):
            for preset, (wname, mode, mtype, batch) in colab_train_2d.MODEL_PRESETS.items():
                prep = colab_train_2d.build_remote_prep_code(
                    use_drive=use_drive,
                    drive_nuimages="MyDrive/nuimages",
                    runs_root="/content/drive/MyDrive/vf_runs" if use_drive else "/content/vf_runs",
                    run_name=f"run_{preset}",
                    mode=mode,
                    num_classes=10,
                    neg_frac=0.1,
                    night_oversample=2,
                    night_v_thresh=55.0,
                    debug_vis=12,
                    extra_barrier_path="/content/drive/MyDrive/extra_barrier" if use_drive else None,
                    meta_tgz="nuimages-v1.0-all-metadata.tgz",
                    samples_tgz="nuimages-v1.0-all-samples.tgz",
                    meta_url=None if use_drive else "https://example.com/nuimages-v1.0-all-metadata.tgz",
                    samples_url=None if use_drive else "https://example.com/nuimages-v1.0-all-samples.tgz",
                    rm_tgz=not use_drive,
                    ultralytics_spec="ultralytics>=8.4.0",
                )
                train = colab_train_2d.build_remote_train_code(
                    weights_name=wname,
                    model_type=mtype,
                    mode=mode,
                    num_classes=10,
                    runs_root="/content/drive/MyDrive/vf_runs" if use_drive else "/content/vf_runs",
                    run_name=f"run_{preset}",
                    epochs=40,
                    imgsz=1280,
                    batch=batch,
                    workers=8,
                    fraction=1.0,
                    hsv_v=0.55,
                    close_mosaic=10,
                    optimizer="auto",
                    lr0=None,
                    resume=False,
                    export_onnx=(preset == "yolo26m-seg"),
                    export_weights_name=f"nuimages_10cls_{preset.replace('-', '_')}.pt",
                )
                compile(prep, f"<prep:{use_drive}:{preset}>", "exec")
                compile(train, f"<train:{use_drive}:{preset}>", "exec")

    def test_tune_eval_reads_cache_manifest(self) -> None:
        from scripts import nuscenes_tune_eval as te

        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp)
            (cdir / "cache_manifest.json").write_text(
                json.dumps({"version": "remote_yolo26x_seg_imgsz1280"}), encoding="utf-8"
            )
            det = te._make_cache_detector(cdir)
            self.assertEqual(det.cache_version, "remote_yolo26x_seg_imgsz1280")
            det_ov = te._make_cache_detector(cdir, cache_version="manual_override")
            self.assertEqual(det_ov.cache_version, "manual_override")


if __name__ == "__main__":
    unittest.main()
