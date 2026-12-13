"""Where the camera 2D detection of a run happens, as offered to the person who starts the run.

- ``cpu``: inside the sidecar on the processor (YOLO26m-seg, ``AUTOLABEL_DET2D_UNIFIED_MODEL``). Always there.
- ``gpu``: on the GPU of the computer that runs the GPU bridge (``scripts/colab_gpu_bridge.py``, mode
  ``local-gpu`` or ``both``), YOLO26x-seg. No cost.
- ``cloud``: on a Google Colab GPU through the same bridge (mode ``colab`` or ``both``), YOLO26x-seg. Uses Colab
  compute units from the moment a GPU is found; the bridge stops the session after its idle time (15 min), so
  runs started one after another share one GPU. The dashboard offers it once a GPU is found (``start_cloud_gpu``,
  the "Find a T4" button; ``state`` is off / starting / ready / failed).

The 3D part of a run is the same in every mode. ``describe_run_modes`` asks the bridge which modes it can serve,
so the dashboard only offers what will work; unavailable modes carry a reason code the dashboard words.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

RUN_MODES: Tuple[str, ...] = ("cpu", "gpu", "cloud")

# run_on -> (det2d backend, bridge target)
_MODE_BACKEND: Dict[str, Tuple[str, Optional[str]]] = {
    "cpu": ("local", None),
    "gpu": ("remote_http", "local"),
    "cloud": ("remote_http", "colab"),
}

# Reason codes for a mode that cannot run now (worded by the dashboard).
NO_BRIDGE_URL = "not_configured"
BRIDGE_DOWN = "helper_not_running"
NO_GPU = "no_gpu"
NOT_SERVED = "not_served"
NO_WEIGHTS = "weights_missing"     # the bridge has no detector weights to send to Colab


def in_container_cuda_gpu() -> Optional[Tuple[str, str]]:
    """Return ``(device, device_name)`` when this sidecar itself runs with NVIDIA CUDA enabled.

    Activated when ``AUTOLABEL_DEVICE`` starts with ``cuda`` (e.g. ``docker-compose.autolabel.gpu.yml``)
    and PyTorch detects a live CUDA device inside the container.
    """
    dev_env = os.environ.get("AUTOLABEL_DEVICE", "").strip().lower()
    if not dev_env.startswith("cuda"):
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        dev = "cuda:0" if dev_env == "cuda" else dev_env
        try:
            name = str(torch.cuda.get_device_name(0))
        except Exception:
            name = dev
        return dev, name
    except Exception:
        return None


def resolve_in_container_gpu_weights(project_root: Path | str) -> Tuple[Optional[str], Optional[str]]:
    """Preferred GPU 2D detector & pose weights when running ``run_on='gpu'`` directly on in-container CUDA."""
    wdir = Path(project_root).expanduser().resolve() / "weights"
    unified = wdir / "nuimages_10cls_yolo26x_seg.pt"
    pose = wdir / "yolo26x-pose.pt"
    return (
        str(unified) if unified.is_file() else None,
        str(pose) if pose.is_file() else None,
    )


def bridge_has_local_gpu(health_timeout_s: float = 1.5) -> bool:
    """True when the configured GPU bridge is reachable and serves ``target=local``."""
    url = os.environ.get("AUTOLABEL_DET2D_REMOTE_URL", "").strip()
    if not url:
        return False
    token = os.environ.get("AUTOLABEL_DET2D_REMOTE_TOKEN", "").strip() or None
    from app.modules.lidar_3d.det2d_remote_client import RemoteDet2DClient, RemoteDet2DError

    try:
        health = RemoteDet2DClient(url, token=token).health(timeout_s=health_timeout_s)
    except RemoteDet2DError:
        return False
    return bool(_bridge_targets(health)["local"].get("available"))


def resolve_run_on(params: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """``(backend_override, remote_target)`` for a run's params; ``(None, None)`` keeps the .env default.

    ``run_on`` is the dashboard's choice; the older ``det2d_backend`` (local / remote_http) still works.
    """
    run_on = str(params.get("run_on") or "auto").strip().lower()
    if run_on in _MODE_BACKEND:
        return _MODE_BACKEND[run_on]
    legacy = str(params.get("det2d_backend") or "auto").strip().lower()
    if legacy in ("local", "remote_http"):
        return legacy, None
    return None, None


def _env_backend() -> str:
    url = os.environ.get("AUTOLABEL_DET2D_REMOTE_URL", "").strip()
    env = os.environ.get("AUTOLABEL_DET2D_BACKEND", "").strip().lower()
    if env in ("local", "remote_http"):
        return env
    return "remote_http" if url else "local"


def _bridge_targets(health: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Per bridge target (local / colab): what the bridge's ``/health`` says about it."""
    mode = str(health.get("mode") or "")
    if mode == "both":
        targets = health.get("targets") or {}
        return {k: dict(targets.get(k) or {"available": False}) for k in ("local", "colab")}
    if mode == "local-gpu":
        device = str(health.get("device") or "")
        local = {"available": device not in ("", "cpu"), "device": device or None}
        if not local["available"]:
            local["reason"] = NO_GPU
        return {"local": local, "colab": {"available": False, "reason": NOT_SERVED}}
    if mode == "colab":
        colab = {"available": True, **{k: v for k, v in health.items() if k not in ("ok", "mode")}}
        return {"local": {"available": False, "reason": NOT_SERVED}, "colab": colab}
    return {"local": {"available": False, "reason": NOT_SERVED}, "colab": {"available": False, "reason": NOT_SERVED}}


def describe_run_modes(health_timeout_s: float = 2.0) -> Dict[str, Any]:
    """The run modes this sidecar can use now, and the one a new run starts with."""
    url = os.environ.get("AUTOLABEL_DET2D_REMOTE_URL", "").strip()
    token = os.environ.get("AUTOLABEL_DET2D_REMOTE_TOKEN", "").strip() or None
    gpu: Dict[str, Any] = {"id": "gpu", "available": False}
    cloud: Dict[str, Any] = {"id": "cloud", "available": False}
    if not url:
        gpu["reason"] = cloud["reason"] = NO_BRIDGE_URL
    else:
        from app.modules.lidar_3d.det2d_remote_client import RemoteDet2DClient, RemoteDet2DError

        try:
            health = RemoteDet2DClient(url, token=token).health(timeout_s=health_timeout_s)
        except RemoteDet2DError:
            health = None
        if health is None:
            gpu["reason"] = cloud["reason"] = BRIDGE_DOWN
        else:
            targets = _bridge_targets(health)
            local, colab = targets["local"], targets["colab"]
            gpu["available"] = bool(local.get("available"))
            if gpu["available"]:
                gpu["device_name"] = local.get("device_name") or local.get("device")
            else:
                # A "both" bridge on a computer without a GPU says so in words; the others carry a code.
                reason = local.get("reason")
                gpu["reason"] = reason if reason in (NO_GPU, NOT_SERVED, BRIDGE_DOWN) else NO_GPU
            cloud["available"] = bool(colab.get("available"))
            if cloud["available"]:
                cloud["gpu"] = colab.get("gpu")
                cloud["warm"] = bool(colab.get("warm"))
                # Bridges before the "Find a T4" button report only ``warm``.
                cloud["state"] = colab.get("state") or ("ready" if cloud["warm"] else "off")
                cloud["error"] = colab.get("error")
                cloud["auto_stop_s"] = colab.get("auto_stop_s")
            else:
                cloud["reason"] = NO_WEIGHTS if colab.get("reason") == NO_WEIGHTS else NOT_SERVED
    if not gpu["available"]:
        local_cuda = in_container_cuda_gpu()
        if local_cuda is not None:
            gpu["available"] = True
            gpu["device_name"] = local_cuda[1]
            gpu.pop("reason", None)
    cpu = {"id": "cpu", "available": True}

    if _env_backend() == "local":
        default = "cpu"
    elif gpu["available"]:
        default = "gpu"
    elif cloud["available"] and cloud.get("state") == "ready":
        default = "cloud"
    else:
        default = "cpu"
    return {"default": default, "modes": [cpu, gpu, cloud]}


class CloudStartError(RuntimeError):
    """The bridge could not be asked for a cloud GPU; ``reason`` is one of the codes above."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason


def start_cloud_gpu() -> Dict[str, Any]:
    """Ask the bridge to find a Colab GPU in the background; returns ``describe_run_modes()`` right after.

    The dashboard then polls ``/api/run-modes`` until the cloud ``state`` leaves ``starting``.
    """
    url = os.environ.get("AUTOLABEL_DET2D_REMOTE_URL", "").strip()
    if not url:
        raise CloudStartError(NO_BRIDGE_URL)
    from app.modules.lidar_3d.det2d_remote_client import RemoteDet2DClient, RemoteDet2DError

    token = os.environ.get("AUTOLABEL_DET2D_REMOTE_TOKEN", "").strip() or None
    client = RemoteDet2DClient(url, token=token)
    try:
        health = client.health(timeout_s=2.0)
    except RemoteDet2DError as exc:
        raise CloudStartError(BRIDGE_DOWN, str(exc)) from exc
    if not _bridge_targets(health)["colab"].get("available"):
        raise CloudStartError(NOT_SERVED)
    try:
        client.warm("colab" if health.get("mode") == "both" else None)
    except RemoteDet2DError as exc:
        raise CloudStartError(BRIDGE_DOWN, str(exc)) from exc
    return describe_run_modes()

