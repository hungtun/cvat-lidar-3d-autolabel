"""Uploading a guideline, reading it in the background, and running pre-label with it. Gemini gives canned answers."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import guideline_api
from app.config.settings import AppSettings
from app.core.enums import DataType
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.guideline.store import GuidelineStore
from app.server import PlatformContainer, create_app
from tests.test_guideline import FIXTURES, FakeGemini, canned

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V1, V2 = ((FIXTURES / f"{n}.docx").read_bytes() for n in ("v1", "v2"))


class GuidelineApiTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.settings = AppSettings(workspaces_dir=Path(tmp.name), weights_dir=PROJECT_ROOT / "weights", gemini_api_key="k")
        self.ctx = PlatformContainer(settings=self.settings)
        self.addCleanup(lambda: self.ctx.guidelines._reader.shutdown(wait=True))
        self.api = TestClient(create_app(self.ctx), raise_server_exceptions=False)
        # No test may reach the real service.
        patcher = patch("app.guideline.store.gemini_client", side_effect=self._client)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.gemini = FakeGemini()

    def _client(self, key):
        self.assertEqual(key, "k")
        return self.gemini

    def _upload(self, data, name="v1.docx"):
        return self.api.post("/api/guidelines", params={"name": name}, content=data,
                             headers={"Content-Type": "application/octet-stream"})

    def _wait(self):
        for _ in range(500):
            items = self.api.get("/api/guidelines").json()["guidelines"]
            if all(g["state"] != "reading" for g in items):
                return items
            time.sleep(0.01)
        self.fail("still reading")

    def test_upload_read_and_list(self) -> None:
        self.gemini.items = [*canned(30, 2), *canned(40, 3)]
        first = self._upload(V1, "Bản một.docx").json()
        self.assertEqual((first["name"], first["state"]), ("Bản một.docx", "reading"))
        self._wait()
        self._upload(V2, "v2.docx")
        items = self._wait()
        self.assertEqual([(g["name"], g["state"], g["error"]) for g in items], [("v2.docx", "ready", ""), ("Bản một.docx", "ready", "")])
        barrier = [a for a in items[0]["understanding"]["applied"] if a["classes"] == ["barrier"]]
        self.assertEqual([(a["value"], a["section"]) for a in barrier], [(40, "1. Các lớp và khoảng cách")])
        defaults = self.api.get("/api/guidelines").json()["defaults"]
        self.assertEqual((defaults["max_distance_m"]["barrier"], defaults["max_gap_frames"]), (30, 2))

    def test_the_same_file_is_not_sent_twice_and_becomes_the_newest(self) -> None:
        self.gemini.items = [*canned(30, 2), *canned(40, 3)]
        self._upload(V1)
        self._upload(V2, "v2.docx")
        self._wait()
        again = self._upload(V1, "v1 again.docx").json()
        self.assertEqual(again["state"], "ready")
        self.assertEqual([g["name"] for g in self._wait()], ["v1 again.docx", "v2.docx"])
        self.assertEqual(len(self.gemini.requests), 4)

    def test_a_failed_reading_says_why_and_can_be_tried_again(self) -> None:
        self.gemini.items = [TimeoutError(), TimeoutError(), *canned(30, 2), ZeroDivisionError(), ZeroDivisionError()]
        gid = self._upload(V1).json()["id"]
        [item] = self._wait()
        self.assertEqual(item["state"], "failed")
        self.assertIn("TimeoutError", item["error"])
        self.assertEqual(self.api.post(f"/api/guidelines/{gid}/read").json()["state"], "reading")
        [item] = self._wait()
        self.assertEqual((item["state"], item["error"]), ("ready", ""))
        # A second reading that fails keeps the first result.
        self.api.post(f"/api/guidelines/{gid}/read")
        [item] = self._wait()
        self.assertEqual(item["state"], "ready")
        self.assertIn("could not read", item["error"])

    def test_a_reading_cut_off_by_a_restart_is_shown_as_failed(self) -> None:
        with patch.object(GuidelineStore, "_queue"):
            self._upload(V1)
        restarted = GuidelineStore(self.ctx.guidelines.root, lambda: "k")
        [item] = restarted.list()
        self.assertEqual(item["state"], "failed")
        self.assertIn("interrupted", item["error"])

    def test_bad_uploads_and_ids_are_refused(self) -> None:
        self.assertEqual(self._upload(b"%PDF-1.7").status_code, 400)
        self.assertEqual(self._upload(b"").status_code, 400)
        with patch.object(guideline_api, "MAX_UPLOAD_BYTES", 1000):
            self.assertEqual(self._upload(V1).status_code, 413)
        self.assertEqual(self._wait(), [])
        for gid in ("0123456789ab", "nothing", "..%5C..%5Cx"):
            response = self.api.post(f"/api/guidelines/{gid}/read")
            self.assertEqual(response.status_code, 400, gid)
            self.assertIn("There is no guideline", response.json()["detail"])
        broken = self.ctx.guidelines.root / "0123456789ab"
        broken.mkdir(parents=True)
        (broken / "record.json").write_text("{", encoding="utf-8")
        self.assertEqual(self._wait(), [])

    def _task(self):
        labels = [CVATLabelInfo(id=i, name=n, type="cuboid") for i, n in enumerate(("Car", "Two_wheels"), start=1)]
        self.ctx.task_cache[7] = TaskMetadata(task_id=7, task_name="t", data_type=DataType.POINTCLOUD_3D, total_frames=1,
                                              active_frames=[0], labels=labels)

    def _start(self, guideline_id=None, params=None):
        """Start a job whose execution is replaced by a recorder; returns the response and the job's context."""
        seen = []
        with patch.object(self.ctx.job_runner, "_execute_job", side_effect=lambda job, *_a: seen.append(job)):
            body = {"task_id": 7, "module_id": "det_lidar_3d", "params": params or {}, "guideline_id": guideline_id}
            response = self.api.post("/api/jobs", json=body)
            self.ctx.job_runner._inference_executor.submit(lambda: None).result(timeout=5)
        return response, seen[0] if seen else None

    def test_a_run_takes_the_rules_of_its_guideline_and_keeps_a_copy(self) -> None:
        self._task()
        self.gemini.items = canned(40, 3)
        gid = self._upload(V2, "v2.docx").json()["id"]
        self._wait()
        response, job = self._start(gid, {"confidence": 0.1, "guideline": {"skip": {"car": True}}})
        self.assertEqual(response.json()["guideline_name"], "v2.docx")
        rules = job.params["guideline"]
        self.assertEqual((rules["max_distance_m"]["barrier"], rules["max_gap_frames"], rules["skip"]),
                         (40, {"car": 3}, {"traffic_cone": True}))
        self.assertEqual(job.params["confidence"], 0.1)
        kept = json.loads((Path(job.status.workspace_dir) / "guideline.json").read_text(encoding="utf-8"))
        self.assertEqual((kept["id"], kept["name"]), (gid, "v2.docx"))
        self.assertEqual(len(kept["understanding"]["applied"]), len(self._wait()[0]["understanding"]["applied"]))

    def test_a_run_without_a_guideline_has_no_rules(self) -> None:
        self._task()
        # Rules come from a checked guideline only, never from the caller's own params.
        response, job = self._start(None, {"guideline": {"skip": {"car": True}}})
        self.assertIsNone(response.json()["guideline_name"])
        self.assertNotIn("guideline", job.params)
        self.assertFalse((Path(job.status.workspace_dir) / "guideline.json").exists())

    def test_a_run_waits_for_its_guideline(self) -> None:
        self._task()
        go = threading.Event()
        self.gemini.items = canned(40, 3)
        answer = self.gemini.interactions.create
        self.gemini.interactions.create = lambda **request: go.wait(5) and answer(**request)
        gid = self._upload(V2, "v2.docx").json()["id"]
        self.assertEqual(self._upload(V2, "v2 again.docx").json()["state"], "reading")
        response, job = self._start(gid)
        self.assertEqual((response.status_code, job), (400, None))
        self.assertIn("still being read", response.json()["detail"])
        go.set()
        self._wait()
        self.assertEqual(self._start(gid)[0].status_code, 200)
        self.assertEqual(len(self.gemini.requests), 2)  # read once: every line, then the settings

    def test_a_run_is_refused_without_a_usable_guideline(self) -> None:
        self._task()
        self.gemini.items = [TimeoutError(), TimeoutError()]
        gid = self._upload(V2).json()["id"]
        self._wait()
        for unusable, reason in ((gid, "could not be read"), ("0123456789ab", "no guideline"), ("../x", "no guideline")):
            response, job = self._start(unusable)
            self.assertEqual((response.status_code, job), (400, None))
            self.assertIn(reason, response.json()["detail"])

    def test_listing_does_not_get_in_the_way_of_saving(self) -> None:
        store = self.ctx.guidelines
        self.gemini.items = canned(40, 3)
        self._upload(V2)
        self._wait()
        record = store.ready(store.list()[0]["id"])
        stop, counts = threading.Event(), set()

        def keep_listing():
            while not stop.is_set():
                counts.add(len(store.list()))
        reader = threading.Thread(target=keep_listing)
        reader.start()
        try:
            for _ in range(200):
                with store._lock:
                    store._save(record)
        finally:
            stop.set()
            reader.join()
        self.assertEqual(counts, {1})

    def test_preflight_uses_the_guideline(self) -> None:
        self._task()
        self.gemini.items = canned(40, 3)
        gid = self._upload(V2).json()["id"]
        self._wait()
        body = {"task_id": 7, "module_id": "det_lidar_3d"}
        self.assertEqual(self.api.post("/api/jobs/preflight", json=body).json()["matched_labels"], ["Car"])
        own = {"guideline": {"label_name": {"bicycle": "Two_wheels"}}}
        self.assertEqual(self.api.post("/api/jobs/preflight", json={**body, "params": own}).json()["matched_labels"], ["Car"])
        report = self.api.post("/api/jobs/preflight", json={**body, "guideline_id": gid}).json()
        self.assertEqual(report["matched_labels"], ["Car", "Two_wheels"])


if __name__ == "__main__":
    unittest.main()
