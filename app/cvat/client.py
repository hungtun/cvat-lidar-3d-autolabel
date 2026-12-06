"""Lightweight CVAT REST client with auth, pagination, compatibility checks, and chunked PATCH."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from app.core.exceptions import (
    CVATCompatibilityError,
    CVATConnectionError,
)

logger = logging.getLogger(__name__)

# CVAT version window verified against cvat-sdk==2.82.0 schemas.
SUPPORTED_SERVER_MIN = (2, 10, 0)
SUPPORTED_SERVER_MAX = (2, 99, 99)


def _parse_version(raw: str) -> tuple[int, ...]:
    parts: List[int] = []
    for token in raw.strip().lstrip("v").split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


class CVATClient:
    """Thin REST client targeting the CVAT v2 API without importing full SDK boilerplate per call.

    Intentionally omits ``PUT`` replacement, dataset import, and task-creation methods
    to guarantee existing CVAT tasks and human annotations cannot be overwritten.
    """

    def __init__(
        self,
        host: str,
        *,
        username: str = "",
        password: str = "",
        token: str = "",
        org: str = "",
        verify_ssl: bool = True,
        timeout: float = 30.0,
        adapter: Optional[HTTPAdapter] = None,
    ) -> None:
        self.host = host.rstrip("/")
        if not self.host:
            raise CVATConnectionError("CVAT_HOST is empty.")
        self.username = username
        self.password = password
        self.token = token
        self.org = org.strip()
        self.verify_ssl = verify_ssl
        self.timeout = timeout

        self._session = requests.Session()
        if adapter is not None:
            self._session.mount("http://", adapter)
            self._session.mount("https://", adapter)
        else:
            retry = Retry(
                total=3,
                backoff_factor=0.5,
                status_forcelist=(502, 503, 504),
                allowed_methods=frozenset({"GET", "HEAD"}),
            )
            http_adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
            self._session.mount("http://", http_adapter)
            self._session.mount("https://", http_adapter)
        self._authenticated = False

        if self.token:
            self._session.headers.update({"Authorization": f"Token {self.token}"})
            self._authenticated = True

    def close(self) -> None:
        self._session.close()

    def authenticate(self, force: bool = False) -> None:
        """Authenticate using Token or Username/Password against ``/api/auth/login``."""
        if self._authenticated and not force:
            return
        if self.token and not force:
            self._session.headers.update({"Authorization": f"Token {self.token}"})
            self._authenticated = True
            return
        if force and self.token:
            # Stale token rejected with 401; drop stale header before password login fallback.
            self._session.headers.pop("Authorization", None)
            self.token = ""
        if not self.username or not self.password:
            raise CVATConnectionError(
                "CVAT credentials rejected or not configured. Set a valid CVAT_TOKEN or CVAT_USERNAME and CVAT_PASSWORD."
            )

        url = f"{self.host}/api/auth/login"
        try:
            resp = self._session.post(
                url,
                json={"username": self.username, "password": self.password},
                timeout=self.timeout,
                verify=self.verify_ssl,
            )
        except requests.RequestException as exc:
            raise CVATConnectionError(f"Failed to connect to CVAT at {self.host}: {exc}") from exc

        if resp.status_code in (401, 403):
            raise CVATConnectionError(
                f"CVAT authentication failed (HTTP {resp.status_code}). Check credentials."
            )
        if not resp.ok:
            raise CVATConnectionError(
                f"CVAT login returned HTTP {resp.status_code}: {resp.text[:250]}"
            )

        key = ""
        try:
            data = resp.json()
            key = data.get("key") or data.get("token") or ""
        except ValueError:
            pass
        if key:
            self._session.headers.update({"Authorization": f"Token {key}"})

        csrf = self._session.cookies.get("csrftoken")
        if csrf:
            self._session.headers.update({"X-CSRFToken": csrf})
        self._authenticated = True

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        stream: bool = False,
        allow_not_found: bool = False,
    ) -> requests.Response:
        if not self._authenticated and (self.username or self.token):
            self.authenticate()

        url = path if path.startswith("http") else f"{self.host}{path}"
        csrf = self._session.cookies.get("csrftoken")
        headers = {"Referer": self.host}
        if csrf:
            headers["X-CSRFToken"] = csrf
        if self.org:
            headers["X-Organization"] = self.org

        try:
            resp = self._session.request(
                method=method,
                url=url,
                params=params,
                json=json_body,
                headers=headers,
                timeout=timeout or self.timeout,
                verify=self.verify_ssl,
                stream=stream,
            )
        except requests.RequestException as exc:
            raise CVATConnectionError(f"CVAT request error ({method} {path}): {exc}") from exc

        if resp.status_code == 401 and self.username and self.password:
            self.authenticate(force=True)
            retry_csrf = self._session.cookies.get("csrftoken")
            retry_headers = {"Referer": self.host}
            if retry_csrf:
                retry_headers["X-CSRFToken"] = retry_csrf
            if self.org:
                retry_headers["X-Organization"] = self.org
            try:
                resp = self._session.request(
                    method=method,
                    url=url,
                    params=params,
                    json=json_body,
                    headers=retry_headers,
                    timeout=timeout or self.timeout,
                    verify=self.verify_ssl,
                    stream=stream,
                )
            except requests.RequestException as exc:
                raise CVATConnectionError(f"CVAT retry failed ({method} {path}): {exc}") from exc

        if allow_not_found and resp.status_code == 404:
            return resp
        if resp.status_code == 401:
            raise CVATConnectionError("CVAT session unauthorized (HTTP 401).")
        if resp.status_code == 403:
            raise PermissionError(f"CVAT access forbidden for {method} {path} (HTTP 403).")
        if resp.status_code >= 400:
            raise CVATConnectionError(
                f"CVAT API error HTTP {resp.status_code} at {method} {path}: {resp.text[:300]}"
            )
        return resp

    def get_server_about(self) -> Dict[str, Any]:
        resp = self._request("GET", "/api/server/about")
        return resp.json()

    def check_compatibility(self) -> Dict[str, Any]:
        """Inspect server & SDK versions and report compatibility status."""
        sdk_version = "unknown"
        try:
            import cvat_sdk

            sdk_version = getattr(cvat_sdk, "__version__", "unknown")
        except ImportError:
            sdk_version = "not_installed"

        about = self.get_server_about()
        server_version = str(about.get("version") or "unknown")
        parsed = _parse_version(server_version)
        warnings: List[str] = []
        compatible = True
        if parsed:
            if parsed < SUPPORTED_SERVER_MIN:
                warnings.append(
                    f"CVAT server {server_version} is older than recommended {'.'.join(map(str, SUPPORTED_SERVER_MIN))}."
                )
            elif parsed > SUPPORTED_SERVER_MAX:
                warnings.append(
                    f"CVAT server {server_version} exceeds verified maximum; inspect upload schemas carefully."
                )
        else:
            warnings.append(f"Unrecognized CVAT server version string: {server_version!r}")

        if sdk_version == "not_installed":
            compatible = False
            warnings.append("cvat-sdk is missing; RLE mask encoding will be unavailable.")

        return {
            "compatible": compatible,
            "server_version": server_version,
            "sdk_version": sdk_version,
            "warnings": warnings,
        }

    def get_task(self, task_id: int) -> Dict[str, Any]:
        resp = self._request("GET", f"/api/tasks/{task_id}")
        return resp.json()

    def get_job(self, job_id: int) -> Dict[str, Any]:
        resp = self._request("GET", f"/api/jobs/{job_id}")
        return resp.json()

    def list_jobs(self, task_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """List accessible CVAT jobs (optionally filtered by ``task_id``)."""
        params: Dict[str, Any] = {"page_size": 100}
        if task_id is not None:
            params["task_id"] = task_id
        resp = self._request("GET", "/api/jobs", params=params)
        payload = resp.json()
        if isinstance(payload, list):
            return payload
        return list(payload.get("results") or [])

    def _get_paginated_labels(self, initial_url: str) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        next_url: Optional[str] = initial_url
        while next_url:
            resp = self._request("GET", next_url)
            payload = resp.json()
            if isinstance(payload, list):
                return payload
            results.extend(payload.get("results", []))
            next_url = payload.get("next")
            if next_url and next_url.startswith(self.host):
                next_url = next_url[len(self.host) :]
        return results

    def get_task_labels(self, task_id: int) -> List[Dict[str, Any]]:
        """Retrieve all task labels (including sublabels & attributes) with pagination."""
        return self._get_paginated_labels(f"/api/labels?task_id={task_id}&page_size=500")

    def get_job_labels(self, job_id: int) -> List[Dict[str, Any]]:
        """Retrieve all labels scoped to a specific job (Annotator-safe)."""
        return self._get_paginated_labels(f"/api/labels?job_id={job_id}&page_size=500")

    def get_task_data_meta(self, task_id: int) -> Dict[str, Any]:
        resp = self._request("GET", f"/api/tasks/{task_id}/data/meta")
        return resp.json()

    def get_job_data_meta(self, job_id: int) -> Dict[str, Any]:
        resp = self._request("GET", f"/api/jobs/{job_id}/data/meta")
        return resp.json()

    def get_task_annotations(self, task_id: int) -> Dict[str, Any]:
        resp = self._request("GET", f"/api/tasks/{task_id}/annotations")
        return resp.json()

    def get_job_annotations(self, job_id: int) -> Dict[str, Any]:
        resp = self._request("GET", f"/api/jobs/{job_id}/annotations")
        return resp.json()

    def download_frame(
        self,
        task_id: int,
        frame_idx: int,
        *,
        quality: str = "original",
        timeout: float = 45.0,
    ) -> bytes:
        """Download a single frame payload via ``/api/tasks/{id}/data``."""
        resp = self._request(
            "GET",
            f"/api/tasks/{task_id}/data",
            params={"type": "frame", "number": frame_idx, "quality": quality},
            timeout=timeout,
        )
        return resp.content

    def download_job_frame(
        self,
        job_id: int,
        frame_idx: int,
        *,
        quality: str = "original",
        timeout: float = 45.0,
    ) -> bytes:
        """Download a single frame payload via ``/api/jobs/{id}/data`` (Annotator-safe)."""
        resp = self._request(
            "GET",
            f"/api/jobs/{job_id}/data",
            params={"type": "frame", "number": frame_idx, "quality": quality},
            timeout=timeout,
        )
        return resp.content

    def download_job_chunk(
        self,
        job_id: int,
        index: int,
        *,
        quality: str = "original",
        timeout: float = 120.0,
    ) -> bytes:
        """Download one data chunk of a job (a zip of ``chunk_size`` frames) via ``/api/jobs/{id}/data``."""
        resp = self._request(
            "GET",
            f"/api/jobs/{job_id}/data",
            params={"type": "chunk", "index": index, "quality": quality},
            timeout=timeout,
        )
        return resp.content

    def download_context_image(
        self,
        task_id: int,
        frame_idx: int,
        *,
        timeout: float = 45.0,
    ) -> Optional[bytes]:
        """Download optional 3D related/context image payload via ``/api/tasks/{id}/data``."""
        resp = self._request(
            "GET",
            f"/api/tasks/{task_id}/data",
            params={"type": "context_image", "number": frame_idx},
            timeout=timeout,
            allow_not_found=True,
        )
        if resp.status_code == 404 or not resp.content:
            return None
        return resp.content

    def download_job_context_image(
        self,
        job_id: int,
        frame_idx: int,
        *,
        timeout: float = 45.0,
    ) -> Optional[bytes]:
        """Download optional 3D related/context image payload via ``/api/jobs/{id}/data``."""
        resp = self._request(
            "GET",
            f"/api/jobs/{job_id}/data",
            params={"type": "context_image", "number": frame_idx},
            timeout=timeout,
            allow_not_found=True,
        )
        if resp.status_code == 404 or not resp.content:
            return None
        return resp.content

    def patch_task_annotations(
        self,
        task_id: int,
        action: Literal["create", "delete", "update"],
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Apply incremental PATCH annotations (only sanctioned mutation path)."""
        if action not in {"create", "delete", "update"}:
            raise CVATCompatibilityError(f"Unsupported PATCH action: {action}")
        resp = self._request(
            "PATCH",
            f"/api/tasks/{task_id}/annotations",
            params={"action": action},
            json_body=payload,
            timeout=60.0,
        )
        return resp.json()

    def patch_job_annotations(
        self,
        job_id: int,
        action: Literal["create", "delete", "update"],
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Apply incremental PATCH annotations at job scope (Annotator-safe)."""
        if action not in {"create", "delete", "update"}:
            raise CVATCompatibilityError(f"Unsupported PATCH action: {action}")
        resp = self._request(
            "PATCH",
            f"/api/jobs/{job_id}/annotations",
            params={"action": action},
            json_body=payload,
            timeout=60.0,
        )
        return resp.json()
