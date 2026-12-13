"""Run modes (cpu / gpu / cloud): param mapping, what the bridge's /health offers, and the bridge's own routing."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from app.modules.lidar_3d import run_modes as rm

ROOT = Path(__file__).resolve().parents[1]


def _load_bridge():
    spec = importlib.util.spec_from_file_location("colab_gpu_bridge", ROOT / "scripts" / "colab_gpu_bridge.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_gpu_bridge"] = mod
    spec.loader.exec_module(mod)
    return mod


class ResolveRunOnTest(unittest.TestCase):
    def test_modes_map_to_backend_and_target(self) -> None:
        self.assertEqual(rm.resolve_run_on({"run_on": "cpu"}), ("local", None))
        self.assertEqual(rm.resolve_run_on({"run_on": "gpu"}), ("remote_http", "local"))
        self.assertEqual(rm.resolve_run_on({"run_on": "cloud"}), ("remote_http", "colab"))
        self.assertEqual(rm.resolve_run_on({"run_on": "auto"}), (None, None))
        self.assertEqual(rm.resolve_run_on({}), (None, None))

    def test_older_det2d_backend_param_still_works(self) -> None:
        self.assertEqual(rm.resolve_run_on({"det2d_backend": "local"}), ("local", None))
        self.assertEqual(rm.resolve_run_on({"det2d_backend": "remote_http"}), ("remote_http", None))
        self.assertEqual(rm.resolve_run_on({"run_on": "gpu", "det2d_backend": "local"}), ("remote_http", "local"))


class DescribeRunModesTest(unittest.TestCase):
    def _describe(self, env, health):
        client = mock.MagicMock()
        if isinstance(health, Exception):
            client.return_value.health.side_effect = health
        else:
            client.return_value.health.return_value = health
        with mock.patch.dict(os.environ, env, clear=False), mock.patch(
            "app.modules.lidar_3d.det2d_remote_client.RemoteDet2DClient", client
        ):
            out = rm.describe_run_modes()
        return out["default"], {m["id"]: m for m in out["modes"]}

    def test_no_bridge_url_offers_cpu_only(self) -> None:
        env = {"AUTOLABEL_DET2D_REMOTE_URL": "", "AUTOLABEL_DET2D_BACKEND": "local"}
        default, modes = self._describe(env, {})
        self.assertEqual(default, "cpu")
        self.assertTrue(modes["cpu"]["available"])
        self.assertEqual(modes["gpu"]["reason"], rm.NO_BRIDGE_URL)
        self.assertEqual(modes["cloud"]["reason"], rm.NO_BRIDGE_URL)

    def test_bridge_down(self) -> None:
        from app.modules.lidar_3d.det2d_remote_client import RemoteDet2DError

        env = {"AUTOLABEL_DET2D_REMOTE_URL": "http://h:8777", "AUTOLABEL_DET2D_BACKEND": "local"}
        default, modes = self._describe(env, RemoteDet2DError("refused"))
        self.assertEqual(default, "cpu")
        self.assertEqual(modes["gpu"]["reason"], rm.BRIDGE_DOWN)
        self.assertEqual(modes["cloud"]["reason"], rm.BRIDGE_DOWN)

    def test_single_mode_bridges(self) -> None:
        env = {"AUTOLABEL_DET2D_REMOTE_URL": "http://h:8777", "AUTOLABEL_DET2D_BACKEND": "remote_http"}
        default, modes = self._describe(env, {"ok": True, "mode": "local-gpu", "device": "mps"})
        self.assertEqual(default, "gpu")
        self.assertTrue(modes["gpu"]["available"])
        self.assertEqual(modes["cloud"]["reason"], rm.NOT_SERVED)
        default, modes = self._describe(env, {"ok": True, "mode": "colab", "gpu": "T4", "warm": False})
        self.assertEqual(default, "cpu")  # cloud needs a T4 found first
        self.assertEqual(modes["cloud"]["state"], "off")
        self.assertEqual(modes["gpu"]["reason"], rm.NOT_SERVED)
        self.assertEqual(modes["cloud"]["gpu"], "T4")
        self.assertFalse(modes["cloud"]["warm"])

    def test_both_bridge_on_a_computer_without_gpu(self) -> None:
        env = {"AUTOLABEL_DET2D_REMOTE_URL": "http://h:8777", "AUTOLABEL_DET2D_BACKEND": "local"}
        health = {
            "ok": True,
            "mode": "both",
            "targets": {
                "local": {"available": False, "reason": "no_gpu"},
                "colab": {"available": True, "gpu": "T4", "warm": True},
            },
        }
        default, modes = self._describe(env, health)
        self.assertEqual(default, "cpu")  # .env keeps the CPU as the default
        self.assertEqual(modes["gpu"]["reason"], rm.NO_GPU)
        self.assertTrue(modes["cloud"]["available"])


class BridgeMultiTargetTest(unittest.TestCase):
    def test_routes_by_target_and_loads_the_local_gpu_on_first_use(self) -> None:
        bridge = _load_bridge()
        local = mock.MagicMock()
        local.infer_tar_bytes.return_value = b"local"
        factory = mock.MagicMock(return_value=local)
        colab = mock.MagicMock()
        colab.infer_tar_bytes.return_value = b"colab"
        colab.status.return_value = {"ok": True, "mode": "colab", "gpu": "T4", "warm": False}
        with mock.patch.object(bridge, "local_gpu_name", return_value="Apple M2"):
            runner = bridge.MultiTargetRunner(local_factory=factory, local_device="mps", colab=colab)
        status = runner.status()
        self.assertEqual(status["mode"], "both")
        self.assertFalse(status["targets"]["local"]["loaded"])
        self.assertEqual(status["targets"]["local"]["device_name"], "Apple M2")
        self.assertEqual(status["targets"]["colab"]["gpu"], "T4")
        factory.assert_not_called()
        self.assertEqual(runner.infer_tar_bytes(b"x", target="local", imgsz=1280), b"local")
        self.assertEqual(runner.infer_tar_bytes(b"x", target="local"), b"local")
        factory.assert_called_once()
        self.assertEqual(runner.infer_tar_bytes(b"x", target="colab"), b"colab")
        with self.assertRaises(ValueError):
            runner.infer_tar_bytes(b"x", target="nope")

    def test_missing_targets_refuse_with_a_reason(self) -> None:
        bridge = _load_bridge()
        runner = bridge.MultiTargetRunner(local_factory=None, local_device=None, colab=None, colab_reason="no cli")
        status = runner.status()
        self.assertFalse(status["targets"]["local"]["available"])
        self.assertEqual(status["targets"]["local"]["reason"], "no_gpu")
        self.assertFalse(status["targets"]["colab"]["available"])
        with self.assertRaises(RuntimeError):
            runner.infer_tar_bytes(b"x", target="local")
        with self.assertRaises(RuntimeError):
            runner.infer_tar_bytes(b"x", target="colab")



class CloudStateTest(unittest.TestCase):
    ENV = {"AUTOLABEL_DET2D_REMOTE_URL": "http://h:8777", "AUTOLABEL_DET2D_BACKEND": "remote_http"}

    def _client(self, health):
        client = mock.MagicMock()
        client.return_value.health.return_value = health
        return client

    def _run(self, fn, health):
        client = self._client(health)
        with mock.patch.dict(os.environ, self.ENV, clear=False), mock.patch(
            "app.modules.lidar_3d.det2d_remote_client.RemoteDet2DClient", client
        ):
            return fn(), client

    def test_cloud_state_and_error_reach_the_dashboard(self) -> None:
        health = {"ok": True, "mode": "colab", "gpu": "T4", "warm": False, "state": "failed", "error": "no_gpu_free"}
        out, _ = self._run(rm.describe_run_modes, health)
        cloud = {m["id"]: m for m in out["modes"]}["cloud"]
        self.assertEqual((cloud["state"], cloud["error"]), ("failed", "no_gpu_free"))
        self.assertEqual(out["default"], "cpu")  # a cloud GPU that is not ready is never the default
        health = {"ok": True, "mode": "colab", "gpu": "T4", "warm": True, "state": "ready"}
        out, _ = self._run(rm.describe_run_modes, health)
        self.assertEqual(out["default"], "cloud")

    def test_older_bridge_without_state(self) -> None:
        out, _ = self._run(rm.describe_run_modes, {"ok": True, "mode": "colab", "gpu": "T4", "warm": True})
        self.assertEqual({m["id"]: m for m in out["modes"]}["cloud"]["state"], "ready")

    def test_start_cloud_gpu_asks_the_right_target(self) -> None:
        both = {"ok": True, "mode": "both", "targets": {"local": {"available": True}, "colab": {"available": True}}}
        _, client = self._run(rm.start_cloud_gpu, both)
        client.return_value.warm.assert_called_once_with("colab")
        _, client = self._run(rm.start_cloud_gpu, {"ok": True, "mode": "colab", "warm": False})
        client.return_value.warm.assert_called_once_with(None)

    def test_start_cloud_gpu_refusals(self) -> None:
        from app.modules.lidar_3d.det2d_remote_client import RemoteDet2DError

        with self.assertRaises(rm.CloudStartError) as ctx:
            self._run(rm.start_cloud_gpu, {"ok": True, "mode": "local-gpu", "device": "mps"})
        self.assertEqual(ctx.exception.reason, rm.NOT_SERVED)
        client = mock.MagicMock()
        client.return_value.health.side_effect = RemoteDet2DError("refused")
        with mock.patch.dict(os.environ, self.ENV, clear=False), mock.patch(
            "app.modules.lidar_3d.det2d_remote_client.RemoteDet2DClient", client
        ), self.assertRaises(rm.CloudStartError) as ctx:
            rm.start_cloud_gpu()
        self.assertEqual(ctx.exception.reason, rm.BRIDGE_DOWN)
        with mock.patch.dict(os.environ, {"AUTOLABEL_DET2D_REMOTE_URL": ""}, clear=False), self.assertRaises(
            rm.CloudStartError
        ) as ctx:
            rm.start_cloud_gpu()
        self.assertEqual(ctx.exception.reason, rm.NO_BRIDGE_URL)


class BridgeFindGpuTest(unittest.TestCase):
    def _runner(self, bridge):
        # idle_minutes=0: no watchdog thread; remote_model: no local file needed.
        runner = bridge.ColabSessionRunner(colab_bin="colab", session="t", gpu="T4", local_model=None,
                                           remote_model="m.pt", idle_minutes=0)
        runner._run_cli = mock.MagicMock()
        return runner

    def test_found_gpu_becomes_ready(self) -> None:
        bridge = _load_bridge()
        runner = self._runner(bridge)

        def start():
            runner._warm = True

        runner._start_session_locked = mock.MagicMock(side_effect=start)
        self.assertEqual(runner.status()["state"], "off")
        runner.start_warm()
        runner._warm_thread.join(5)
        self.assertEqual(runner.status()["state"], "ready")
        runner.start_warm()  # already ready: nothing new starts
        runner._start_session_locked.assert_called_once()

    def test_no_free_gpu_is_reported_and_the_half_session_stopped(self) -> None:
        bridge = _load_bridge()
        runner = self._runner(bridge)
        runner._start_session_locked = mock.MagicMock(side_effect=RuntimeError(
            "Command failed (1): colab new\n[colab] Allocation refused (precondition failed)."))
        runner.start_warm()
        runner._warm_thread.join(5)
        status = runner.status()
        self.assertEqual((status["state"], status["error"]), ("failed", "no_gpu_free"))
        runner._run_cli.assert_any_call(["stop", "-s", "t"], timeout=60.0, check=False)

    def test_error_codes(self) -> None:
        bridge = _load_bridge()
        self.assertEqual(bridge.warm_error_code(PermissionError("auth")), "sign_in_expired")
        self.assertEqual(bridge.warm_error_code(RuntimeError("[colab] Backend rejected accelerator 'T4'")),
                         "no_gpu_free")
        self.assertEqual(bridge.warm_error_code(RuntimeError("Failed preloading")), "start_failed")

    def test_a_restarted_bridge_stops_the_old_session_and_tells_a_missing_sign_in(self) -> None:
        bridge = _load_bridge()
        runner = self._runner(bridge)
        runner.release_leftover_session()
        runner._run_cli.assert_called_once_with(["stop", "-s", "t"], timeout=60.0)
        self.assertEqual(runner.status()["state"], "off")
        runner._run_cli.side_effect = RuntimeError("Command failed (1): colab stop\nno such session")
        runner.release_leftover_session()
        self.assertEqual(runner.status()["state"], "off")
        runner._run_cli.side_effect = PermissionError("Colab CLI auth expired")
        runner.release_leftover_session()
        status = runner.status()
        self.assertEqual((status["state"], status["error"]), ("failed", "sign_in_expired"))

    def test_a_colab_bridge_without_weights_says_so(self) -> None:
        bridge = _load_bridge()
        runner = bridge.MultiTargetRunner(local_factory=None, local_device=None, colab=None,
                                          colab_reason=bridge.WEIGHTS_MISSING)
        env = {"AUTOLABEL_DET2D_REMOTE_URL": "http://h:8777"}
        with mock.patch.dict(os.environ, env, clear=False), mock.patch(
            "app.modules.lidar_3d.det2d_remote_client.RemoteDet2DClient.health", return_value=runner.status()
        ):
            modes = {m["id"]: m for m in rm.describe_run_modes()["modes"]}
        self.assertEqual(modes["cloud"]["reason"], rm.NO_WEIGHTS)
        self.assertEqual(modes["gpu"]["reason"], rm.NO_GPU)

    def test_warm_route(self) -> None:
        from fastapi.testclient import TestClient

        bridge = _load_bridge()
        colab = mock.MagicMock()
        colab.status.return_value = {"ok": True, "mode": "colab", "gpu": "T4", "state": "starting"}
        runner = bridge.MultiTargetRunner(local_factory=None, local_device=None, colab=colab)
        client = TestClient(bridge.build_app(runner, token=None))
        resp = client.post("/warm", params={"target": "colab"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["targets"]["colab"]["state"], "starting")
        colab.start_warm.assert_called_once()
        self.assertEqual(client.post("/warm", params={"target": "local"}).status_code, 409)
        no_colab = bridge.MultiTargetRunner(local_factory=None, local_device=None, colab=None)
        self.assertEqual(TestClient(bridge.build_app(no_colab, token=None)).post("/warm").status_code, 409)

    def test_in_container_cuda_makes_gpu_mode_available(self) -> None:
        env = {"AUTOLABEL_DET2D_REMOTE_URL": "", "AUTOLABEL_DET2D_BACKEND": "local", "AUTOLABEL_DEVICE": "cuda"}
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
            rm, "in_container_cuda_gpu", return_value=("cuda:0", "NVIDIA Tesla T4")
        ):
            out = rm.describe_run_modes()
        modes = {m["id"]: m for m in out["modes"]}
        self.assertTrue(modes["gpu"]["available"])
        self.assertEqual(modes["gpu"]["device_name"], "NVIDIA Tesla T4")
        self.assertNotIn("reason", modes["gpu"])
        self.assertEqual(modes["cloud"]["reason"], rm.NO_BRIDGE_URL)

    def test_remote_local_gpu_proxy_in_multi_target_runner(self) -> None:
        bridge = _load_bridge()
        proxy = mock.MagicMock()
        proxy.probe_status.return_value = {
            "available": True,
            "device": "cuda:0",
            "device_name": "NVIDIA GeForce RTX 4090",
            "loaded": True,
        }
        proxy.infer_tar_bytes.return_value = b"proxied-gpu"
        colab = mock.MagicMock()
        colab.status.return_value = {"ok": True, "mode": "colab", "gpu": "T4", "state": "off", "warm": False}
        runner = bridge.MultiTargetRunner(local_factory=None, local_device=None, colab=colab, local_proxy=proxy)
        st = runner.status()
        self.assertTrue(st["targets"]["local"]["available"])
        self.assertEqual(st["targets"]["local"]["device_name"], "NVIDIA GeForce RTX 4090")
        self.assertTrue(st["targets"]["colab"]["available"])
        self.assertEqual(runner.infer_tar_bytes(b"tar", target="local"), b"proxied-gpu")
        proxy.infer_tar_bytes.assert_called_once()

        proxy.probe_status.return_value = {
            "available": False,
            "device": None,
            "device_name": None,
            "loaded": False,
            "reason": "helper_not_running",
        }
        st_off = runner.status()
        self.assertFalse(st_off["targets"]["local"]["available"])
        self.assertEqual(st_off["targets"]["local"]["reason"], "helper_not_running")
        self.assertTrue(st_off["targets"]["colab"]["available"])

    def test_colab_cli_auth_prompt_maps_to_sign_in_expired(self) -> None:
        bridge = _load_bridge()
        runner = bridge.ColabSessionRunner(
            colab_bin="colab", session="t", gpu="T4", local_model=None, remote_model="m.pt", idle_minutes=0
        )
        fake_res = mock.MagicMock(
            returncode=1,
            stdout="",
            stderr="To authorize colab-cli, visit this URL in any browser:\nEOFError: EOF when reading a line",
        )
        with mock.patch("subprocess.run", return_value=fake_res):
            with self.assertRaises(PermissionError) as ctx:
                runner._run_cli(["new", "-s", "t", "--gpu", "T4"])
        self.assertEqual(bridge.warm_error_code(ctx.exception), bridge.WARM_SIGN_IN_EXPIRED)



if __name__ == "__main__":
    unittest.main()
