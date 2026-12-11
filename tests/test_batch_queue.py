"""Batch auto-label queue: tasks run one at a time, in order, and each is uploaded when its run ends."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.config.settings import load_settings
from app.core.enums import BackendType, JobState, MergeMode
from app.pipeline.batch_queue import BatchQueue, default_params, pick_option
from app.server import PlatformContainer, create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class FakeRunner:
    """Each run takes `steps` polls; task ids in `fail_runs` end FAILED."""

    def __init__(self, steps: int = 3, fail_runs=(), hold: threading.Event | None = None) -> None:
        self.steps = steps
        self.fail_runs = set(fail_runs)
        self.hold = hold
        self.jobs = {}
        self.order = []
        self.uploads = []
        self.stopped = []
        self.running = 0
        self.max_running = 0
        self.lock = threading.Lock()

    def start_job(self, *, task_meta, module_id, backend_type, params):
        with self.lock:
            jid = f"run_{task_meta.task_id}_{len(self.jobs)}"
            self.jobs[jid] = {"task": task_meta.task_id, "left": self.steps, "state": JobState.RUNNING}
            self.order.append(task_meta.task_id)
            self.running += 1
            self.max_running = max(self.max_running, self.running)
            self.last_params = (module_id, backend_type, params)
        return SimpleNamespace(job_id=jid, total_frames=10)

    def get_job(self, jid):
        if self.hold is not None:
            self.hold.wait(5)
        with self.lock:
            j = self.jobs[jid]
            if j["state"] == JobState.RUNNING:
                j["left"] -= 1
                if j["left"] <= 0:
                    j["state"] = JobState.FAILED if j["task"] in self.fail_runs else JobState.COMPLETED
                    self.running -= 1
            done = 10 if j["state"] != JobState.RUNNING else 10 - j["left"]
            return SimpleNamespace(
                state=j["state"], total_frames=10, processed_frames=done, generated_count=done * 2,
                error="boom" if j["state"] == JobState.FAILED else None,
            )

    def stop_job(self, jid):
        with self.lock:
            self.stopped.append(jid)
            if self.jobs[jid]["state"] == JobState.RUNNING:
                self.jobs[jid]["state"] = JobState.CANCELLED
                self.running -= 1

    def upload_job(self, jid, *, merge_mode):
        self.uploads.append((self.jobs[jid]["task"], merge_mode))
        report = SimpleNamespace(auto_replaced_ids={"tracks": [1, 2], "shapes": []})
        receipt = SimpleNamespace(
            created_track_ids=[7, 8, 9], created_shape_ids=[], partial_failure=False, error=None,
        )
        return report, receipt


def prepare(task_id):
    if task_id == 404:
        raise RuntimeError("Task 404 not found in CVAT.")
    return SimpleNamespace(task_id=task_id, task_name=f"scene {task_id}"), "det_lidar_3d", BackendType.LOCAL, {"a": 1}


def by_task(q):
    return {it.task_id: it for it in q.list()}


class TestBatchQueue(unittest.TestCase):
    def test_runs_in_order_one_at_a_time_and_uploads_each(self) -> None:
        runner = FakeRunner()
        q = BatchQueue(runner, prepare, poll_s=0.001)
        out = q.add([3, 1, 2], MergeMode.REPLACE_AUTO_ONLY)
        self.assertEqual([a.task_id for a in out["added"]], [3, 1, 2])
        self.assertTrue(q.wait_idle())
        self.assertEqual(runner.order, [3, 1, 2])
        self.assertEqual(runner.max_running, 1)
        self.assertEqual(runner.uploads, [(3, MergeMode.REPLACE_AUTO_ONLY), (1, MergeMode.REPLACE_AUTO_ONLY),
                                          (2, MergeMode.REPLACE_AUTO_ONLY)])
        items = by_task(q)
        self.assertEqual({it.state for it in items.values()}, {"done"})
        self.assertEqual(items[1].task_name, "scene 1")
        self.assertEqual(items[1].created_objects, 3)
        self.assertEqual(items[1].replaced_objects, 2)
        self.assertEqual(items[1].processed_frames, 10)

    def test_run_on_choice_reaches_the_run_params(self) -> None:
        runner = FakeRunner()
        q = BatchQueue(runner, prepare, poll_s=0.001)
        out = q.add([4], run_on="gpu")
        self.assertEqual(out["added"][0].run_on, "gpu")
        self.assertTrue(q.wait_idle())
        self.assertEqual(runner.last_params[2], {"a": 1, "run_on": "gpu"})
        q.add([5])
        self.assertTrue(q.wait_idle())
        self.assertEqual(runner.last_params[2], {"a": 1})  # no choice keeps the .env default

    def test_a_task_waiting_or_running_is_not_queued_twice(self) -> None:
        hold = threading.Event()
        runner = FakeRunner(hold=hold)
        q = BatchQueue(runner, prepare, poll_s=0.001)
        q.add([5, 6])
        out = q.add([6, 7, 7])
        self.assertEqual([a.task_id for a in out["added"]], [7])
        self.assertEqual(out["skipped_task_ids"], [6])
        hold.set()
        self.assertTrue(q.wait_idle())
        # Once finished, the same task can be queued again (a re-run).
        self.assertEqual([a.task_id for a in q.add([6])["added"]], [6])
        self.assertTrue(q.wait_idle())

    def test_failures_are_reported_and_the_queue_goes_on(self) -> None:
        runner = FakeRunner(fail_runs={2})
        q = BatchQueue(runner, prepare, poll_s=0.001)
        q.add([404, 2, 3], MergeMode.SAFE_APPEND)
        self.assertTrue(q.wait_idle())
        items = by_task(q)
        self.assertEqual(items[404].state, "failed")
        self.assertIn("not found", items[404].error)
        self.assertEqual(items[2].state, "failed")
        self.assertEqual(items[2].error, "boom")
        self.assertEqual(items[3].state, "done")
        self.assertEqual(runner.uploads, [(3, MergeMode.SAFE_APPEND)])  # a failed run is never uploaded

    def test_cancel_waiting_and_running_tasks(self) -> None:
        runner = FakeRunner(steps=10**9)
        q = BatchQueue(runner, prepare, poll_s=0.001)
        q.add([1, 2, 3])
        deadline = time.monotonic() + 5
        while by_task(q)[1].run_id is None and time.monotonic() < deadline:
            time.sleep(0.005)
        runner.steps = 1
        ids = {it.task_id: it.item_id for it in q.list()}
        self.assertEqual(q.cancel(ids[2]).state, "cancelled")  # waiting: taken off the queue
        q.cancel(ids[1])  # running: its run is stopped
        self.assertTrue(q.wait_idle())
        items = by_task(q)
        self.assertEqual(items[1].state, "cancelled")
        self.assertEqual(items[2].state, "cancelled")
        self.assertEqual(items[3].state, "done")
        self.assertEqual(runner.order, [1, 3])
        self.assertEqual([t for t, _ in runner.uploads], [3])
        self.assertTrue(runner.stopped)
        self.assertIsNone(q.cancel("nope"))
        self.assertEqual(q.clear_finished(), 3)
        self.assertEqual(q.list(), [])

    def test_pick_option_and_default_params_match_the_dashboard(self) -> None:
        matrix = {"options": [
            {"module_id": "x", "enabled": False, "method": "detection_3d", "backend": "local"},
            {"module_id": "det_lidar_3d", "enabled": True, "method": "detection_3d", "backend": "local",
             "parameters": [{"name": "score", "default": 0.3}, {"name": "track", "default": True}],
             "models": [{"id": "m1", "installed": False}, {"id": "m2", "installed": True}]},
        ]}
        opt = pick_option(matrix)
        self.assertEqual(opt["module_id"], "det_lidar_3d")
        self.assertEqual(default_params(opt), {"score": 0.3, "track": True, "model_id": "m2"})
        self.assertIsNone(pick_option({"options": []}))


class TestBatchQueueSavedState(unittest.TestCase):
    def test_a_restart_fails_the_running_task_and_runs_the_waiting_ones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "batch_queue.json"
            hold = threading.Event()
            q = BatchQueue(FakeRunner(hold=hold), prepare, poll_s=0.001, state_path=path)
            q.add([1, 2], MergeMode.SAFE_APPEND)
            deadline = time.monotonic() + 5
            while '"running"' not in path.read_text() and time.monotonic() < deadline:
                time.sleep(0.005)
            # The service dies here: task 1 running, task 2 waiting. A new queue reads the saved file.
            q.shutdown()
            runner = FakeRunner()
            q2 = BatchQueue(runner, prepare, poll_s=0.001, state_path=path)
            self.assertTrue(q2.wait_idle())
            items = by_task(q2)
            self.assertEqual(items[1].state, "failed")
            self.assertIn("stopped during this task", items[1].error)
            self.assertIn("Nothing was uploaded", items[1].error)
            self.assertEqual(items[2].state, "done")
            self.assertEqual(runner.uploads, [(2, MergeMode.SAFE_APPEND)])
            hold.set()

    def test_an_unreadable_file_starts_an_empty_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "batch_queue.json"
            path.write_text("{not json")
            q = BatchQueue(FakeRunner(), prepare, poll_s=0.001, state_path=path)
            self.assertEqual(q.list(), [])


class TestReleaseMemory(unittest.TestCase):
    def test_cached_models_are_dropped(self) -> None:
        from functools import lru_cache

        import app.modules.lidar_3d.barrier_kind as bk
        from app.core.memory import release_process_memory

        calls = []

        @lru_cache(maxsize=2)
        def fake_get_classifier(path):
            calls.append(path)
            return object()

        real = bk.get_classifier
        bk.get_classifier = fake_get_classifier
        try:
            fake_get_classifier("w")
            fake_get_classifier("w")
            self.assertEqual(calls, ["w"])
            release_process_memory()
            fake_get_classifier("w")
            self.assertEqual(calls, ["w", "w"])  # loaded again after the release
        finally:
            bk.get_classifier = real


class TestBatchApi(unittest.TestCase):
    def test_add_list_cancel_clear(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = load_settings(root_dir=PROJECT_ROOT)
            settings.workspaces_dir = Path(tmp) / "ws"
            container = PlatformContainer(settings=settings)
            runner = FakeRunner()
            container.batch_queue = BatchQueue(runner, prepare, poll_s=0.001)
            tc = TestClient(create_app(container))

            res = tc.post("/api/batch", json={"task_ids": [11, 12, 11]})
            self.assertEqual(res.status_code, 200)
            self.assertEqual([a["task_id"] for a in res.json()["added"]], [11, 12])
            self.assertEqual(res.json()["added"][0]["merge_mode"], "replace_auto_only")
            self.assertTrue(container.batch_queue.wait_idle())
            items = tc.get("/api/batch").json()["items"]
            self.assertEqual([(i["task_id"], i["state"]) for i in items], [(11, "done"), (12, "done")])
            self.assertEqual(tc.post("/api/batch/nope/cancel").status_code, 404)
            self.assertEqual(tc.post("/api/batch", json={"task_ids": []}).status_code, 422)
            self.assertEqual(tc.post("/api/batch", json={"task_ids": [1], "merge_mode": "bad"}).status_code, 422)
            self.assertEqual(tc.post("/api/batch/clear").json(), {"removed": 2})
            container.batch_queue.shutdown()


if __name__ == "__main__":
    unittest.main()
