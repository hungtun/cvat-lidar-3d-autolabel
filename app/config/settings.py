"""Application settings and model catalog loader.

Never logs raw secrets and never reads credentials from sub-repo ``.env`` files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from dotenv import dotenv_values, set_key
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "model_catalog.json"


def mask_secret(value: str | None) -> str:
    """Return a masked representation of a secret string for UI/logs."""
    if not value:
        return ""
    text = str(value).strip()
    if len(text) <= 4:
        return "*" * len(text)
    return "*" * (len(text) - 4) + text[-4:]


class AppSettings(BaseModel):
    """Runtime settings for CVAT and local inference."""

    project_root: Path = PROJECT_ROOT
    env_file: Path = DEFAULT_ENV_PATH
    workspaces_dir: Path = PROJECT_ROOT / "workspaces"
    weights_dir: Path = PROJECT_ROOT / "weights"

    cvat_host: str = "http://localhost:8080"
    cvat_username: str = ""
    cvat_password: str = ""
    cvat_token: str = ""
    cvat_org: str = ""
    cvat_verify_ssl: bool = True

    gemini_api_key: str = Field(default="", repr=False)  # reads the labeling guideline (app/guideline)

    autolabel_host: str = "127.0.0.1"
    autolabel_port: int = 8766
    device: str = "auto"
    cors_origins: List[str] = Field(default_factory=list)  # AUTOLABEL_CORS_ORIGINS: more web pages that may call the API

    def allowed_origins(self) -> List[str]:
        """Web origins besides the backend's own that may call the API: the CVAT UI and ``cors_origins``."""
        cvat = urlsplit(self.cvat_host)
        return [f"{cvat.scheme}://{cvat.netloc}", *self.cors_origins]

    def to_public_dict(self) -> Dict[str, Any]:
        """Serialize settings with all secrets masked (safe for frontend responses)."""
        return {
            "cvat_host": self.cvat_host,
            "cvat_username": self.cvat_username,
            "has_cvat_password": bool(self.cvat_password),
            "cvat_password_masked": mask_secret(self.cvat_password),
            "has_cvat_token": bool(self.cvat_token),
            "cvat_token_masked": mask_secret(self.cvat_token),
            "cvat_org": self.cvat_org,
            "cvat_verify_ssl": self.cvat_verify_ssl,
            "autolabel_host": self.autolabel_host,
            "autolabel_port": self.autolabel_port,
            "device": self.device,
            "workspaces_dir": str(self.workspaces_dir),
            "weights_dir": str(self.weights_dir),
        }


class CatalogDependency(BaseModel):
    """Auxiliary weight file required alongside a primary catalog model."""

    id: str
    name: str
    relative_path: str
    size_mb: float
    download_url: str = ""
    requires_download_confirm: bool = True


class CatalogModel(BaseModel):
    """Entry in ``model_catalog.json`` describing local weight metadata."""

    id: str
    name: str
    family: str
    methods: List[str]
    relative_path: str
    size_mb: float
    min_vram_gb: float = 1.0
    license: str = "Unknown"
    download_url: str = ""
    requires_download_confirm: bool = True
    bundled: bool = False
    preinstalled_source: str = ""
    notes: str = ""
    dependencies: List[CatalogDependency] = Field(default_factory=list)


def _resolve_dir(raw: str | None, default: Path, root: Path) -> Path:
    if not raw:
        return default
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (root / p).resolve()


def _parse_bool(raw: Any, default: bool = True) -> bool:
    if raw is None or raw == "":
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def load_settings(env_path: Optional[Path] = None, root_dir: Optional[Path] = None) -> AppSettings:
    """Load settings from environment variables overridden/backed by root ``.env``."""
    root = (root_dir or PROJECT_ROOT).resolve()
    if env_path is not None:
        env_file = env_path.resolve()
    else:
        env_override = os.environ.get("AUTOLABEL_ENV_FILE", "").strip()
        if env_override:
            env_candidate = Path(env_override).expanduser()
            env_file = env_candidate.resolve() if env_candidate.is_absolute() else (root / env_candidate).resolve()
        else:
            env_file = (root / ".env").resolve()
    file_vals: Dict[str, str] = {}
    if env_file.is_file():
        raw_vals = dotenv_values(str(env_file))
        file_vals = {k: str(v) for k, v in raw_vals.items() if v is not None}

    def get_val(key: str, default: str = "") -> str:
        env_v = os.environ.get(key)
        if env_v is not None and env_v != "":
            return env_v
        return file_vals.get(key, default)

    port_str = get_val("AUTOLABEL_PORT", "8766")
    try:
        port = int(port_str)
    except ValueError:
        port = 8766

    return AppSettings(
        project_root=root,
        env_file=env_file,
        workspaces_dir=_resolve_dir(get_val("AUTOLABEL_WORKSPACES_DIR"), root / "workspaces", root),
        weights_dir=_resolve_dir(get_val("AUTOLABEL_MODELS_DIR"), root / "weights", root),
        cvat_host=get_val("CVAT_HOST", "http://localhost:8080").rstrip("/"),
        cvat_username=get_val("CVAT_USERNAME", ""),
        cvat_password=get_val("CVAT_PASSWORD", ""),
        cvat_token=get_val("CVAT_TOKEN", ""),
        cvat_org=get_val("CVAT_ORG", "").strip(),
        cvat_verify_ssl=_parse_bool(get_val("CVAT_VERIFY_SSL", "true"), default=True),
        gemini_api_key=get_val("GEMINI_API_KEY", "").strip(),
        autolabel_host=get_val("AUTOLABEL_HOST", "127.0.0.1"),
        autolabel_port=port,
        device=get_val("AUTOLABEL_DEVICE", "auto"),
        cors_origins=[o.strip().rstrip("/") for o in get_val("AUTOLABEL_CORS_ORIGINS").split(",") if o.strip()],
    )


_ALLOWED_ENV_KEYS = {
    "cvat_host": "CVAT_HOST",
    "cvat_username": "CVAT_USERNAME",
    "cvat_password": "CVAT_PASSWORD",
    "cvat_token": "CVAT_TOKEN",
    "cvat_org": "CVAT_ORG",
    "cvat_verify_ssl": "CVAT_VERIFY_SSL",
    "device": "AUTOLABEL_DEVICE",
}


def save_settings(
    updates: Dict[str, Any],
    settings: Optional[AppSettings] = None,
) -> AppSettings:
    """Persist user-updated configuration to the root ``.env`` file and return fresh settings."""
    current = settings or load_settings()
    env_file = current.env_file
    env_file.parent.mkdir(parents=True, exist_ok=True)
    if not env_file.exists():
        env_file.touch(mode=0o600)

    for field_name, env_key in _ALLOWED_ENV_KEYS.items():
        if field_name not in updates:
            continue
        val = updates[field_name]
        if val is None:
            continue
        if isinstance(val, bool):
            val_str = "true" if val else "false"
        else:
            val_str = str(val).strip()
        if field_name == "cvat_host":
            val_str = val_str.rstrip("/")
        set_key(str(env_file), env_key, val_str)
        os.environ[env_key] = val_str

    return load_settings(env_path=env_file, root_dir=current.project_root)


def load_model_catalog(catalog_path: Optional[Path] = None) -> List[CatalogModel]:
    """Read and validate local model catalog entries from ``model_catalog.json``."""
    path = catalog_path or DEFAULT_CATALOG_PATH
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return [CatalogModel.model_validate(item) for item in data.get("models", [])]
