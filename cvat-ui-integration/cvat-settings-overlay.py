"""CVAT production settings overlay for reverse-proxy HTTPS + CSRF trusted origins."""

import os

from .production import *  # noqa: F401,F403

_origins: list[str] = list(globals().get("CSRF_TRUSTED_ORIGINS", []))

_host = os.environ.get("CVAT_HOST", "").strip().rstrip("/")
if _host:
    if _host.startswith(("http://", "https://")):
        _candidates = [_host]
    else:
        _candidates = [f"https://{_host}", f"http://{_host}", f"http://{_host}:8080"]
    for _origin in _candidates:
        if _origin not in _origins:
            _origins.append(_origin)

for _extra in os.environ.get("CVAT_CSRF_TRUSTED_ORIGINS", "").split(","):
    _extra = _extra.strip().rstrip("/")
    if _extra and _extra not in _origins:
        _origins.append(_extra)

CSRF_TRUSTED_ORIGINS = _origins
