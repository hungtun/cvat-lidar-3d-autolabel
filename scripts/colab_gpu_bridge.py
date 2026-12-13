#!/usr/bin/env python3
"""HTTP GPU service for ``RemoteDet2DClient`` (supports both Demo Colab CLI and Enterprise local GPU).

Endpoints:
- ``GET  /health``          -> status, mode, active session / GPU info (Colab ``state``: off / starting / ready /
                               failed, with ``error``)
- ``POST /warm``            -> start getting the Colab GPU ready in the background (dashboard "Find a T4")
- ``POST /infer/sequence``  -> body: uncompressed ``.tar`` of JPGs; returns ``vf_det2d_v1`` ``.json.gz``
- ``POST /stop``            -> immediately releases Colab session (saves compute units)

``--mode both`` serves the GPU of this computer and Colab from one bridge, so the person starting a run picks
where it goes (``/infer/sequence?target=local`` or ``target=colab``). The local GPU loads its models on the first
run; Colab starts a session only when a run asks for it and stops it after ``--idle-minutes``.

Demo mode (Mac host for Docker ``cvat_autolabel`` via ``host.docker.internal:8777``, or a server)::

    python scripts/colab_gpu_bridge.py \\
        --mode colab --gpu T4 --session vf-det2d \\
        --model weights/nuimages_10cls_yolo26x_seg.pt \\
        --pose-model yolo26x-pose.pt \\
        --idle-minutes 15 --token secret-dev-token

Note on headless Colab sessions: ``colab drivemount`` triggers an interactive browser OAuth prompt,
so passing a **local** ``--model`` file makes the bridge upload it once per warm session via
``colab upload`` (100% headless, zero Drive popup). If your session already mounted Drive, pass
``--remote-model /content/drive/MyDrive/.../best.pt`` instead.

Enterprise GPU mode (same protocol on an on-prem CUDA server)::

    python scripts/colab_gpu_bridge.py \\
        --mode local-gpu --host 0.0.0.0 --port 8777 \\
        --model weights/nuimages_10cls_yolo26x_seg.pt \\
        --pose-model weights/yolo26x-pose.pt \\
        --token prod-secret-token
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request, Response

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKER_SCRIPT = PROJECT_ROOT / "app" / "modules" / "lidar_3d" / "det2d_remote_worker.py"


def _default_colab_bin() -> str:
    sibling = Path(sys.executable).resolve().parent / "colab"
    if sibling.is_file():
        return str(sibling)
    return shutil.which("colab") or "/Library/Frameworks/Python.framework/Versions/3.13/bin/colab"


DEFAULT_COLAB_BIN = _default_colab_bin()

logger = logging.getLogger("colab_gpu_bridge")


# Why a Colab session could not be started (``status()["error"]``, worded by the dashboard).
WARM_NO_GPU_FREE = "no_gpu_free"
WARM_SIGN_IN_EXPIRED = "sign_in_expired"
WARM_FAILED = "start_failed"
# Why Colab is off on this bridge (``targets.colab.reason`` of ``/health``).
WEIGHTS_MISSING = "weights_missing"


def warm_error_code(exc: BaseException) -> str:
    """Sort a failed ``colab new`` / preload into a reason a person can act on."""
    if isinstance(exc, PermissionError):
        return WARM_SIGN_IN_EXPIRED
    text = str(exc)
    # colab CLI 0.8: 412 "Allocation refused" (no capacity / usage limit), 400 "Backend rejected accelerator".
    if "Allocation refused" in text or "rejected accelerator" in text:
        return WARM_NO_GPU_FREE
    return WARM_FAILED


class ColabSessionRunner:
    """Manages one warm Google Colab GPU session with file/thread locking, retry, and idle auto-stop."""

    def __init__(
        self,
        *,
        colab_bin: str,
        session: str,
        gpu: str,
        local_model: Optional[Path],
        remote_model: Optional[str],
        model_type: str = "auto",
        pose_model: Optional[str] = None,
        sam_model: Optional[str] = None,
        local_pose_model: Optional[Path] = None,
        local_sam_model: Optional[Path] = None,
        default_imgsz: int = 1280,
        default_conf: float = 0.05,
        default_max_det: int = 300,
        batch: int = 8,
        exec_timeout: float = 600.0,
        idle_minutes: float = 15.0,
        high_mem: bool = False,
        ultralytics_spec: str = "ultralytics>=8.4.210,<8.5",
    ) -> None:
        self.colab_bin = colab_bin
        self.session = session
        self.gpu = gpu
        self.local_model = local_model.expanduser().resolve() if local_model else None
        self.remote_model = remote_model
        if self.local_model is None and not self.remote_model:
            raise ValueError("Specify either --model (local file) or --remote-model (path/name on Colab).")
        if self.local_model is not None and not self.local_model.is_file():
            raise FileNotFoundError(f"Local --model not found: {self.local_model}")
        self.model_type = model_type
        self.pose_model = pose_model
        self.sam_model = sam_model
        self.local_pose_model = local_pose_model.expanduser().resolve() if local_pose_model else None
        self.local_sam_model = local_sam_model.expanduser().resolve() if local_sam_model else None
        self.default_imgsz = int(default_imgsz)
        self.default_conf = float(default_conf)
        self.default_max_det = int(default_max_det)
        self.batch = int(batch)
        self.exec_timeout = float(exec_timeout)
        self.idle_seconds = max(0.0, float(idle_minutes) * 60.0)
        self.high_mem = bool(high_mem)
        self.ultralytics_spec = ultralytics_spec

        self._lock = threading.Lock()
        self._warm = False
        self._last_used = 0.0
        self._remote_model_resolved: Optional[str] = None
        self._remote_pose_resolved: Optional[str] = None
        self._remote_sam_resolved: Optional[str] = None
        self._stop_event = threading.Event()
        # start_warm(): a background "find a GPU" started from the dashboard.
        self._warm_thread: Optional[threading.Thread] = None
        self._warm_start_lock = threading.Lock()
        self._warm_error: Optional[str] = None
        self._starting = False
        if self.idle_seconds > 0.0:
            t = threading.Thread(target=self._idle_loop, name="colab-idle-watchdog", daemon=True)
            t.start()

    def _run_cli(
        self,
        args: list[str],
        *,
        stdin_text: Optional[str] = None,
        timeout: Optional[float] = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self.colab_bin, *args]
        # Without input, stdin is closed: a colab command that asks for a sign-in fails at once instead of waiting.
        res = subprocess.run(
            cmd,
            input=stdin_text,
            stdin=subprocess.DEVNULL if stdin_text is None else None,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if check and res.returncode != 0:
            combined = (res.stdout + "\n" + res.stderr).strip()
            low = combined.lower()
            auth_markers = (
                "oauth",
                "unauthorized",
                "invalid_grant",
                "re-authenticate",
                "login",
                "authorize colab-cli",
                "enter the authorization code",
                "not authenticated",
            )
            if any(k in low for k in auth_markers):
                raise PermissionError(f"Colab CLI auth expired — re-authenticate on host:\n{combined[-600:]}")
            raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{combined[-800:]}")
        return res

    def _exec_py(self, code: str, *, timeout: Optional[float] = None) -> str:
        t = self.exec_timeout if timeout is None else float(timeout)
        wall = None if t <= 0 else t + 45.0
        res = self._run_cli(["exec", "-s", self.session, "--timeout", str(t)], stdin_text=code, timeout=wall)
        return res.stdout

    def _session_alive(self) -> bool:
        try:
            out = self._exec_py("print('VF_ALIVE_OK')", timeout=25.0)
            return "VF_ALIVE_OK" in out
        except Exception:
            return False

    def _upload_file(self, local_path: Path, remote_path: str, *, chunk_mb: int = 25) -> None:
        """Upload a file to Colab, automatically chunking files > ``chunk_mb`` MB to avoid proxy 100 MB PUT resets."""
        chunk_bytes = int(chunk_mb) * 1024 * 1024
        size = local_path.stat().st_size
        if size <= chunk_bytes:
            self._run_cli(["upload", "-s", self.session, str(local_path), remote_path], timeout=300.0)
            return
        remote_parts: list[str] = []
        with tempfile.TemporaryDirectory(prefix="vf_up_chunks_") as tmp:
            with local_path.open("rb") as fh:
                idx = 0
                while True:
                    buf = fh.read(chunk_bytes)
                    if not buf:
                        break
                    part_local = Path(tmp) / f"part_{idx:04d}.bin"
                    part_local.write_bytes(buf)
                    part_remote = f"{remote_path}.part{idx:04d}"
                    self._run_cli(["upload", "-s", self.session, str(part_local), part_remote], timeout=300.0)
                    remote_parts.append(part_remote)
                    idx += 1
        join_py = (
            "import os\n"
            f"dst = {remote_path!r}\n"
            f"parts = {remote_parts!r}\n"
            "os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
            "with open(dst, 'wb') as out:\n"
            "    for p in parts:\n"
            "        with open(p, 'rb') as fh:\n"
            "            out.write(fh.read())\n"
            "        os.remove(p)\n"
            "print('VF_JOIN_OK', os.path.getsize(dst))\n"
        )
        out = self._exec_py(join_py, timeout=180.0)
        if "VF_JOIN_OK" not in out:
            raise RuntimeError(f"Failed joining uploaded chunks for {remote_path}:\n{out[-500:]}")

    def _ensure_warm_locked(self) -> None:
        if self._warm and self._session_alive():
            return
        self._warm = False
        self._starting = True  # also when a run warms a cold session itself
        try:
            self._start_session_locked()
        finally:
            self._starting = False

    def _start_session_locked(self) -> None:
        logger.info("Starting warm Colab session %r (gpu=%s)...", self.session, self.gpu)
        # Clean up any stale handle before allocating a new session.
        self._run_cli(["stop", "-s", self.session], timeout=45.0, check=False)
        new_args = ["new", "-s", self.session, "--gpu", self.gpu]
        if self.high_mem:
            new_args.append("--high-mem")
        self._run_cli(new_args, timeout=180.0)

        # Install ultralytics once per VM lifecycle.
        boot_py = (
            "import os, subprocess, sys\n"
            "os.makedirs('/content/vf_work/weights', exist_ok=True)\n"
            "try:\n"
            "    import ultralytics\n"
            "    print('ultralytics:', ultralytics.__version__)\n"
            "except ImportError:\n"
            f"    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', {self.ultralytics_spec!r}])\n"
            "    import ultralytics\n"
            "    print('installed ultralytics:', ultralytics.__version__)\n"
        )
        self._exec_py(boot_py, timeout=300.0)

        # Upload standalone worker script.
        self._run_cli(["upload", "-s", self.session, str(WORKER_SCRIPT), "/content/vf_work/det2d_remote_worker.py"], timeout=60.0)

        # Resolve / upload primary detector weights (headless — no Drive prompt needed).
        if self.local_model is not None:
            dst = f"/content/vf_work/weights/{self.local_model.name}"
            logger.info("Uploading local weights %s -> %s...", self.local_model.name, dst)
            self._upload_file(self.local_model, dst)
            self._remote_model_resolved = dst
        else:
            self._remote_model_resolved = self.remote_model

        if self.local_pose_model is not None and self.local_pose_model.is_file():
            dst = f"/content/vf_work/weights/{self.local_pose_model.name}"
            self._upload_file(self.local_pose_model, dst)
            self._remote_pose_resolved = dst
        else:
            self._remote_pose_resolved = self.pose_model

        if self.local_sam_model is not None and self.local_sam_model.is_file():
            dst = f"/content/vf_work/weights/{self.local_sam_model.name}"
            self._upload_file(self.local_sam_model, dst)
            self._remote_sam_resolved = dst
        else:
            self._remote_sam_resolved = self.sam_model

        # Pre-load models into GPU VRAM inside the persistent Jupyter kernel.
        preload_py = (
            "import sys\n"
            "sys.path.insert(0, '/content/vf_work')\n"
            "import det2d_remote_worker as _w\n"
            "_VF_BUNDLE = _w.LoadedWorkerModels(\n"
            f"    {self._remote_model_resolved!r},\n"
            f"    model_type={self.model_type!r},\n"
            f"    pose_model_path={self._remote_pose_resolved!r},\n"
            f"    sam_model_path={self._remote_sam_resolved!r},\n"
            ")\n"
            "print('VF_PRELOAD_OK', _VF_BUNDLE.device)\n"
        )
        out = self._exec_py(preload_py, timeout=300.0)
        if "VF_PRELOAD_OK" not in out:
            raise RuntimeError(f"Failed preloading worker models on Colab:\n{out[-600:]}")
        self._warm = True
        self._warm_error = None
        self._last_used = time.monotonic()
        logger.info("Colab session %r warm and ready.", self.session)

    def infer_tar_bytes(
        self,
        tar_bytes: bytes,
        *,
        imgsz: Optional[int] = None,
        conf: Optional[float] = None,
        max_det: Optional[int] = None,
        enable_pose: bool = True,
    ) -> bytes:
        with self._lock:
            last_err: Optional[Exception] = None
            for attempt in (1, 2):
                try:
                    self._ensure_warm_locked()
                    return self._infer_once_locked(
                        tar_bytes,
                        imgsz=self.default_imgsz if imgsz is None else int(imgsz),
                        conf=self.default_conf if conf is None else float(conf),
                        max_det=self.default_max_det if max_det is None else int(max_det),
                        enable_pose=enable_pose,
                    )
                except PermissionError:
                    raise
                except Exception as exc:
                    last_err = exc
                    self._warm = False
                    if attempt == 1:
                        logger.warning("Colab inference failed (attempt 1), recreating session once: %s", exc)
            raise RuntimeError(f"Colab inference failed after retry: {last_err}") from last_err

    def _infer_once_locked(
        self,
        tar_bytes: bytes,
        *,
        imgsz: int,
        conf: float,
        max_det: int,
        enable_pose: bool,
    ) -> bytes:
        job_id = f"job_{int(time.time() * 1000)}"
        r_tar = f"/content/vf_work/{job_id}.tar"
        r_out = f"/content/vf_work/{job_id}.json.gz"
        with tempfile.TemporaryDirectory(prefix="vf_bridge_") as tmp:
            l_tar = Path(tmp) / f"{job_id}.tar"
            l_out = Path(tmp) / f"{job_id}.json.gz"
            l_tar.write_bytes(tar_bytes)
            self._upload_file(l_tar, r_tar)
            code = (
                "import os, tempfile\n"
                "from pathlib import Path\n"
                "_prev_pose = _VF_BUNDLE.pose_model\n"
                "try:\n"
                f"    if not {bool(enable_pose)!r}:\n"
                "        _VF_BUNDLE.pose_model = None\n"
                "    with tempfile.TemporaryDirectory(prefix='vf_ex_') as _td:\n"
                f"        _entries = _w.collect_tar_images(Path({r_tar!r}), Path(_td))\n"
                "        _payload = _VF_BUNDLE.infer_image_paths(\n"
                "            _entries,\n"
                f"            imgsz={imgsz!r}, conf={conf!r}, max_det={max_det!r}, batch={self.batch!r},\n"
                "        )\n"
                f"        _w.save_payload_gz(_payload, Path({r_out!r}))\n"
                "        print('VF_JOB_OK', _payload['meta'])\n"
                "finally:\n"
                "    _VF_BUNDLE.pose_model = _prev_pose\n"
                f"    if os.path.exists({r_tar!r}): os.remove({r_tar!r})\n"
            )
            out = self._exec_py(code, timeout=self.exec_timeout)
            if "VF_JOB_OK" not in out:
                raise RuntimeError(f"Worker did not report VF_JOB_OK:\n{out[-600:]}")
            self._run_cli(["download", "-s", self.session, r_out, str(l_out)], timeout=180.0)
            self._exec_py(f"import os\nif os.path.exists({r_out!r}): os.remove({r_out!r})\n", timeout=30.0)
            self._last_used = time.monotonic()
            return l_out.read_bytes()

    def _warming(self) -> bool:
        return self._starting or (self._warm_thread is not None and self._warm_thread.is_alive())

    def start_warm(self) -> Dict[str, Any]:
        """Ask Colab for a GPU and load the models, in the background; ``status()["state"]`` follows it.

        A run on a cold session warms it too; this lets a person get the GPU first and only then pick it. The
        idle watchdog stops a session nobody uses, counted from when it became ready.
        """
        with self._warm_start_lock:
            if not self._warm and not self._warming():
                self._warm_error = None
                self._warm_thread = threading.Thread(target=self._warm_in_background, name="colab-warm", daemon=True)
                self._warm_thread.start()
        return self.status()

    def _warm_in_background(self) -> None:
        with self._lock:
            try:
                self._ensure_warm_locked()
            except Exception as exc:  # noqa: BLE001 - every failure becomes a reason for the dashboard
                self._warm = False
                self._warm_error = warm_error_code(exc)
                logger.warning("Could not get a Colab %s (%s): %s", self.gpu, self._warm_error, exc)
                # Never leave a half-started session running up compute units.
                self._run_cli(["stop", "-s", self.session], timeout=60.0, check=False)

    def release_leftover_session(self) -> None:
        """Stop a session an earlier bridge process left running, so it does not use compute units unseen.

        A bridge that restarts (crash, reboot, new image) has forgotten the session it had open. The same call tells
        early when the colab tool is not signed in: the dashboard shows it before anyone asks for a GPU.
        """
        with self._lock:
            try:
                self._run_cli(["stop", "-s", self.session], timeout=60.0)
            except PermissionError:
                self._warm_error = WARM_SIGN_IN_EXPIRED
                logger.warning("The colab tool is not signed in, so Cloud GPU cannot start. Sign in with `colab usage` "
                               "(in Docker: docker exec -it cvat_det2d_bridge colab usage).")
            except Exception as exc:  # noqa: BLE001 - usually "no such session"
                logger.info("No earlier Colab session to stop (%s).", str(exc).strip().splitlines()[-1][:200])

    def stop(self) -> None:
        with self._lock:
            self._warm = False
            self._run_cli(["stop", "-s", self.session], timeout=60.0, check=False)
            logger.info("Stopped Colab session %r.", self.session)

    def status(self) -> Dict[str, Any]:
        idle_s = round(time.monotonic() - self._last_used, 1) if self._warm and self._last_used > 0 else None
        if self._warm:
            state = "ready"
        elif self._warming():
            state = "starting"
        elif self._warm_error:
            state = "failed"
        else:
            state = "off"
        return {
            "ok": True,
            "mode": "colab",
            "session": self.session,
            "gpu": self.gpu,
            "warm": self._warm,
            "state": state,
            "error": self._warm_error if state == "failed" else None,
            "idle_s": idle_s,
            "auto_stop_s": self.idle_seconds,
            "model": self.local_model.name if self.local_model else self.remote_model,
            "pose_model": self.pose_model,
            "sam_model": self.sam_model,
        }

    def _idle_loop(self) -> None:
        while not self._stop_event.wait(30.0):
            if self._warm and self._last_used > 0 and (time.monotonic() - self._last_used) >= self.idle_seconds:
                if self._lock.acquire(blocking=False):
                    try:
                        if self._warm and (time.monotonic() - self._last_used) >= self.idle_seconds:
                            logger.info("Colab session %r idle > %.0fs; stopping to save CU.", self.session, self.idle_seconds)
                            self._warm = False
                            self._run_cli(["stop", "-s", self.session], timeout=60.0, check=False)
                    finally:
                        self._lock.release()


class LocalGpuRunner:
    """In-process GPU runner for an enterprise on-prem CUDA server (same HTTP contract)."""

    def __init__(
        self,
        *,
        model: str,
        model_type: str = "auto",
        pose_model: Optional[str] = None,
        sam_model: Optional[str] = None,
        default_imgsz: int = 1280,
        default_conf: float = 0.05,
        default_max_det: int = 300,
        batch: int = 8,
        device: Optional[str] = None,
    ) -> None:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from app.modules.lidar_3d import det2d_remote_worker as worker_mod

        self._worker = worker_mod
        self._bundle = worker_mod.LoadedWorkerModels(
            model,
            model_type=model_type,
            pose_model_path=pose_model,
            sam_model_path=sam_model,
            device=device,
        )
        self.default_imgsz = int(default_imgsz)
        self.default_conf = float(default_conf)
        self.default_max_det = int(default_max_det)
        self.batch = int(batch)
        self._lock = threading.Lock()

    def infer_tar_bytes(
        self,
        tar_bytes: bytes,
        *,
        imgsz: Optional[int] = None,
        conf: Optional[float] = None,
        max_det: Optional[int] = None,
        enable_pose: bool = True,
    ) -> bytes:
        with self._lock, tempfile.TemporaryDirectory(prefix="vf_localgpu_") as tmp:
            tpath = Path(tmp) / "in.tar"
            opath = Path(tmp) / "out.json.gz"
            ex_dir = Path(tmp) / "imgs"
            tpath.write_bytes(tar_bytes)
            entries = self._worker.collect_tar_images(tpath, ex_dir)
            prev_pose = self._bundle.pose_model
            try:
                if not enable_pose:
                    self._bundle.pose_model = None
                payload = self._bundle.infer_image_paths(
                    entries,
                    imgsz=self.default_imgsz if imgsz is None else int(imgsz),
                    conf=self.default_conf if conf is None else float(conf),
                    max_det=self.default_max_det if max_det is None else int(max_det),
                    batch=self.batch,
                )
            finally:
                self._bundle.pose_model = prev_pose
            self._worker.save_payload_gz(payload, opath)
            return opath.read_bytes()

    def stop(self) -> None:
        pass

    def status(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "mode": "local-gpu",
            "device": self._bundle.device,
            "device_name": local_gpu_name(self._bundle.device),
            "model": Path(self._bundle.model_path).name,
            "pose_model": Path(self._bundle.pose_model_path).name if self._bundle.pose_model_path else None,
            "sam_model": Path(self._bundle.sam_model_path).name if self._bundle.sam_model_path else None,
        }


class RemoteLocalGpuProxyRunner:
    """Proxies ``target='local'`` to an external GPU bridge (e.g. a CUDA/MPS PC over SSH reverse tunnel)."""

    def __init__(
        self,
        base_url: str,
        *,
        token: Optional[str] = None,
        timeout_s: float = 900.0,
        health_timeout_s: float = 1.5,
    ) -> None:
        self.base_url = str(base_url).strip().rstrip("/")
        self.token = str(token).strip() if token else None
        self.timeout_s = float(timeout_s)
        self.health_timeout_s = float(health_timeout_s)

    def _auth_headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def probe_status(self) -> Dict[str, Any]:
        import httpx

        try:
            resp = httpx.get(
                f"{self.base_url}/health",
                headers=self._auth_headers(),
                timeout=self.health_timeout_s,
            )
            resp.raise_for_status()
            data = dict(resp.json())
        except Exception:
            return {
                "available": False,
                "device": None,
                "device_name": None,
                "loaded": False,
                "reason": "helper_not_running",
            }
        mode = str(data.get("mode") or "")
        if mode == "both":
            loc = dict((data.get("targets") or {}).get("local") or {})
            if loc.get("available"):
                return {
                    "available": True,
                    "device": loc.get("device"),
                    "device_name": loc.get("device_name") or loc.get("device"),
                    "loaded": bool(loc.get("loaded")),
                }
            return {
                "available": False,
                "device": loc.get("device"),
                "device_name": loc.get("device_name"),
                "loaded": False,
                "reason": loc.get("reason") or "no_gpu",
            }
        device = str(data.get("device") or "")
        if mode == "local-gpu" and device not in ("", "cpu"):
            return {
                "available": True,
                "device": device,
                "device_name": data.get("device_name") or device,
                "loaded": True,
            }
        return {
            "available": False,
            "device": device or None,
            "device_name": data.get("device_name"),
            "loaded": False,
            "reason": "no_gpu",
        }

    def infer_tar_bytes(
        self,
        tar_bytes: bytes,
        *,
        imgsz: Optional[int] = None,
        conf: Optional[float] = None,
        max_det: Optional[int] = None,
        enable_pose: bool = True,
    ) -> bytes:
        import httpx

        headers = {"Content-Type": "application/x-tar", **self._auth_headers()}
        params: Dict[str, Any] = {"enable_pose": "1" if enable_pose else "0", "target": "local"}
        if imgsz is not None:
            params["imgsz"] = int(imgsz)
        if conf is not None:
            params["conf"] = float(conf)
        if max_det is not None:
            params["max_det"] = int(max_det)
        with httpx.Client(timeout=httpx.Timeout(self.timeout_s, connect=15.0)) as client:
            resp = client.post(
                f"{self.base_url}/infer/sequence",
                content=tar_bytes,
                headers=headers,
                params=params,
            )
        if resp.status_code in (401, 403):
            raise PermissionError(f"Remote GPU worker auth failed (HTTP {resp.status_code}) at {self.base_url}.")
        if resp.status_code >= 400:
            raise RuntimeError(f"Remote GPU worker HTTP {resp.status_code} at {self.base_url}: {resp.text[:400]}")
        return bytes(resp.content)


def local_gpu_device() -> Optional[str]:
    """The GPU of this computer as a torch device ("cuda:0" / "mps"), or None when it has none."""
    try:
        import torch
    except Exception:
        return None
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return None


def local_gpu_name(device: Optional[str]) -> Optional[str]:
    """A name a person recognises: "NVIDIA GeForce RTX 4070", "Apple M2"."""
    if not device:
        return None
    try:
        if device.startswith("cuda"):
            import torch

            return str(torch.cuda.get_device_name(0))
        if device == "mps":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5
            )
            return out.stdout.strip() or "Apple GPU"
    except Exception:
        pass
    return device


def local_weight(name: Optional[str]) -> Optional[str]:
    """A bare weight name (``yolo26x-pose.pt``, which Colab downloads itself) found in ``weights/`` on this computer.

    Lets ``--mode both`` take one ``--pose-model`` for both targets without the local GPU downloading it again.
    """
    if not name or Path(name).parent != Path("."):
        return name
    here = PROJECT_ROOT / "weights" / name
    return str(here) if here.is_file() else name


class MultiTargetRunner:
    """The GPU of this computer (or a linked remote GPU worker) and a Colab session behind one bridge."""

    TARGETS = ("local", "colab")

    def __init__(
        self,
        *,
        local_factory: Optional[Any],
        local_device: Optional[str],
        colab: Optional[Any],
        colab_reason: str = "",
        local_proxy: Optional[Any] = None,
    ) -> None:
        self._local_factory = local_factory
        self._local_device = local_device
        self._local_name = local_gpu_name(local_device)
        self._local: Optional[Any] = None
        self._local_lock = threading.Lock()
        self._local_proxy = local_proxy
        self._colab = colab
        self._colab_reason = colab_reason

    def _local_runner(self) -> Any:
        with self._local_lock:
            if self._local is None:
                if self._local_factory is None:
                    raise RuntimeError("This computer has no GPU the bridge can use.")
                logger.info("Loading the 2D models on %s (%s)...", self._local_device, self._local_name)
                self._local = self._local_factory()
            return self._local

    def infer_tar_bytes(self, tar_bytes: bytes, *, target: Optional[str] = None, **kw: Any) -> bytes:
        if target is None:
            if self._local_factory is not None:
                target = "local"
            elif self._local_proxy is not None and self._local_proxy.probe_status().get("available"):
                target = "local"
            else:
                target = "colab"
        if target == "local":
            if self._local_factory is not None:
                return self._local_runner().infer_tar_bytes(tar_bytes, **kw)
            if self._local_proxy is not None:
                return self._local_proxy.infer_tar_bytes(tar_bytes, **kw)
            raise RuntimeError("This computer has no GPU the bridge can use.")
        if target == "colab":
            if self._colab is None:
                raise RuntimeError(f"Colab is not set up on this bridge. {self._colab_reason}".strip())
            return self._colab.infer_tar_bytes(tar_bytes, **kw)
        raise ValueError(f"Unknown target {target!r}; expected one of {self.TARGETS}.")

    def stop(self) -> None:
        if self._colab is not None:
            self._colab.stop()

    def start_warm(self, target: Optional[str] = None) -> Dict[str, Any]:
        if (target or "colab") != "colab":
            raise ValueError("Only the Colab target needs starting; the GPU here loads on its first run.")
        if self._colab is None:
            raise RuntimeError(f"Colab is not set up on this bridge. {self._colab_reason}".strip())
        self._colab.start_warm()
        return self.status()

    def status(self) -> Dict[str, Any]:
        if self._local_factory is not None:
            local: Dict[str, Any] = {
                "available": True,
                "device": self._local_device,
                "device_name": self._local_name,
                "loaded": self._local is not None,
            }
        elif self._local_proxy is not None:
            local = self._local_proxy.probe_status()
        else:
            local = {
                "available": False,
                "device": self._local_device,
                "device_name": self._local_name,
                "loaded": False,
                "reason": "no_gpu",
            }
        if self._colab is not None:
            colab = {"available": True, **{k: v for k, v in self._colab.status().items() if k not in ("ok", "mode")}}
        else:
            colab = {"available": False, "reason": self._colab_reason or "Colab is not set up on this bridge."}
        return {"ok": True, "mode": "both", "targets": {"local": local, "colab": colab}}


def build_app(runner: Any, token: Optional[str]) -> FastAPI:
    app = FastAPI(title="VF LiDAR Remote Det2D GPU Bridge", version="1.0.0")

    def _check_auth(authorization: Optional[str]) -> None:
        if not token:
            return
        expected = f"Bearer {token}"
        if not authorization or not hmac.compare_digest(authorization.strip(), expected):
            raise HTTPException(status_code=401, detail="Invalid or missing bearer token.")

    @app.get("/health")
    def health(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        _check_auth(authorization)
        return runner.status()

    @app.post("/stop")
    def stop_session(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        _check_auth(authorization)
        runner.stop()
        return {"ok": True, "stopped": True}

    @app.post("/warm")
    def warm(
        target: Optional[str] = Query(default=None, pattern="^(local|colab)$"),
        authorization: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        """Start getting a Colab GPU ready (returns at once; poll /health for ``state``)."""
        _check_auth(authorization)
        try:
            if isinstance(runner, MultiTargetRunner):
                return runner.start_warm(target)
            if isinstance(runner, ColabSessionRunner) and target in (None, "colab"):
                return runner.start_warm()
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        raise HTTPException(status_code=409, detail="This bridge has no Colab GPU to start.")

    @app.post("/infer/sequence")
    async def infer_sequence(
        request: Request,
        imgsz: Optional[int] = Query(default=None, ge=320, le=2560),
        conf: Optional[float] = Query(default=None, ge=0.001, le=0.99),
        max_det: Optional[int] = Query(default=None, ge=10, le=2000),
        enable_pose: int = Query(default=1),
        target: Optional[str] = Query(default=None, pattern="^(local|colab)$"),
        authorization: Optional[str] = Header(default=None),
    ) -> Response:
        _check_auth(authorization)
        kw: Dict[str, Any] = {}
        if isinstance(runner, MultiTargetRunner):
            kw["target"] = target
        elif target is not None and target != ("colab" if isinstance(runner, ColabSessionRunner) else "local"):
            raise HTTPException(status_code=409, detail=f"This bridge does not run target {target!r}.")
        body = await request.body()
        if not body:
            raise HTTPException(status_code=400, detail="Empty request body; expected uncompressed .tar archive.")
        try:
            out_gz = await asyncio.to_thread(
                runner.infer_tar_bytes,
                body,
                imgsz=imgsz,
                conf=conf,
                max_det=max_det,
                enable_pose=bool(enable_pose),
                **kw,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Inference failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return Response(
            content=out_gz,
            media_type="application/gzip",
            headers={"Content-Disposition": "attachment; filename=det2d_result.json.gz"},
        )

    return app


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    ap = argparse.ArgumentParser(description="HTTP GPU bridge for RemoteDet2DClient (Colab demo or local CUDA).")
    ap.add_argument("--mode", choices=["colab", "local-gpu", "both"], default="colab")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--token", default=os.environ.get("AUTOLABEL_DET2D_REMOTE_TOKEN", "").strip() or None)
    ap.add_argument("--model", type=Path, default=None, help="local .pt weights (uploaded once per warm Colab session)")
    ap.add_argument("--remote-model", default=None, help="Colab-side weight path/name (e.g. yolo26x-seg.pt or Drive path)")
    ap.add_argument("--model-type", choices=["auto", "yolo", "rtdetr"], default="auto")
    ap.add_argument("--pose-model", default="yolo26x-pose.pt", help="pose model name/path ('' to disable)")
    ap.add_argument("--local-pose-model", type=Path, default=None)
    ap.add_argument("--sam-model", default=None, help="optional SAM 2.1 model (e.g. sam2.1_b.pt / sam2.1_l.pt)")
    ap.add_argument("--local-sam-model", type=Path, default=None)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)
    ap.add_argument("--session", default="vf-det2d")
    ap.add_argument("--gpu", default="T4", choices=["T4", "L4", "G4", "A100", "H100"], help="Colab GPU (T4 is the easiest to get)")
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--exec-timeout", type=float, default=600.0)
    ap.add_argument("--idle-minutes", type=float, default=15.0)
    ap.add_argument("--device", default=None, help="local-gpu mode only (e.g. cuda:0)")
    ap.add_argument(
        "--local-gpu-url",
        default=os.environ.get("AUTOLABEL_LOCAL_GPU_URL", "").strip() or None,
        help="optional HTTP URL of a remote GPU worker for target=local when this host has no GPU (e.g. http://host.docker.internal:8778 via SSH reverse tunnel)",
    )
    ap.add_argument(
        "--local-gpu-token",
        default=os.environ.get("AUTOLABEL_LOCAL_GPU_TOKEN", "").strip() or None,
        help="optional bearer token for --local-gpu-url (defaults to --token when omitted)",
    )
    args = ap.parse_args()

    pose_arg = args.pose_model.strip() if args.pose_model else None

    def make_colab() -> Any:
        return ColabSessionRunner(
            colab_bin=args.colab_bin,
            session=args.session,
            gpu=args.gpu,
            local_model=args.model,
            remote_model=args.remote_model,
            model_type=args.model_type,
            pose_model=pose_arg,
            sam_model=args.sam_model,
            local_pose_model=args.local_pose_model,
            local_sam_model=args.local_sam_model,
            default_imgsz=args.imgsz,
            default_conf=args.conf,
            default_max_det=args.max_det,
            batch=args.batch,
            exec_timeout=args.exec_timeout,
            idle_minutes=args.idle_minutes,
            high_mem=args.high_mem,
        )

    def make_local(device: Optional[str]) -> Any:
        m = str(args.model) if args.model else args.remote_model
        if not m:
            raise SystemExit("--model is required for the local GPU")
        return LocalGpuRunner(
            model=m,
            model_type=args.model_type,
            pose_model=str(args.local_pose_model) if args.local_pose_model else local_weight(pose_arg),
            sam_model=str(args.local_sam_model) if args.local_sam_model else args.sam_model,
            default_imgsz=args.imgsz,
            default_conf=args.conf,
            default_max_det=args.max_det,
            batch=args.batch,
            device=device,
        )

    def make_local_proxy() -> Optional[Any]:
        if not args.local_gpu_url:
            return None
        logger.info("Configured remote local-GPU proxy for target=local -> %s", args.local_gpu_url)
        return RemoteLocalGpuProxyRunner(
            args.local_gpu_url,
            token=args.local_gpu_token or args.token,
            timeout_s=max(args.exec_timeout, 900.0),
        )

    if args.mode == "colab":
        local_proxy = make_local_proxy()
        try:
            colab_runner: Any = make_colab()
        except (FileNotFoundError, ValueError) as exc:
            # A service restarts a bridge that exits, so say what is missing instead of failing again and again.
            logger.error("Colab is off: %s", exc)
            runner: Any = MultiTargetRunner(
                local_factory=None,
                local_device=None,
                colab=None,
                colab_reason=WEIGHTS_MISSING,
                local_proxy=local_proxy,
            )
        else:
            threading.Thread(target=colab_runner.release_leftover_session, name="colab-leftover", daemon=True).start()
            if local_proxy is not None:
                runner = MultiTargetRunner(
                    local_factory=None,
                    local_device=None,
                    colab=colab_runner,
                    local_proxy=local_proxy,
                )
            else:
                runner = colab_runner
    elif args.mode == "local-gpu":
        runner = make_local(args.device)
    else:
        device = args.device or local_gpu_device()
        colab: Optional[Any] = None
        colab_reason = ""
        if not Path(args.colab_bin).exists():
            colab_reason = "The colab command line tool is not installed on this computer."
        else:
            try:
                colab = make_colab()
            except (FileNotFoundError, ValueError) as exc:
                logger.error("Colab is off: %s", exc)
                colab_reason = WEIGHTS_MISSING
            else:
                threading.Thread(target=colab.release_leftover_session, name="colab-leftover", daemon=True).start()
        runner = MultiTargetRunner(
            local_factory=(lambda: make_local(device)) if device else None,
            local_device=device,
            colab=colab,
            colab_reason=colab_reason,
            local_proxy=None if device else make_local_proxy(),
        )

    import uvicorn

    if args.host == "0.0.0.0" and not args.token:
        logger.warning("Listening on 0.0.0.0 without --token; set AUTOLABEL_DET2D_REMOTE_TOKEN for safety.")
    app = build_app(runner, args.token)
    logger.info("Starting det2d bridge (%s) on http://%s:%d", args.mode, args.host, args.port)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        runner.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
