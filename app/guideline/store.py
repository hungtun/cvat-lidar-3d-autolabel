"""Uploaded guidelines on disk: ``<workspaces>/guidelines/<id>/`` with the file and what the VLM understood.

Reading takes minutes, so it runs on a thread of its own, one guideline at a time, and never holds up pre-labeling.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePath
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, ValidationError

from app.core.exceptions import AutoLabelError, ConfigurationError
from app.guideline.reader import read_document
from app.guideline.settings import Understanding
from app.guideline.vlm import gemini_client, read_guideline

logger = logging.getLogger(__name__)

_ID = re.compile(r"[0-9a-f]{12}")
MAX_NAME = 200


class GuidelineRecord(BaseModel):
    id: str  # from the content of the file: the same file is the same guideline
    name: str
    suffix: str = ".docx"  # of the uploaded file, which is kept as source<suffix>
    uploaded_at: str
    warnings: List[str] = []
    error: str = ""  # why the last reading failed
    understanding: Optional[Understanding] = None


class GuidelineStore:
    def __init__(self, root: Path, api_key: Callable[[], str]) -> None:
        self.root = root
        self._api_key = api_key
        self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="guideline")
        self._reading: Dict[str, float] = {}  # id -> when it was queued
        self._lock = threading.RLock()

    def list(self) -> List[Dict[str, Any]]:
        """Every guideline, the last uploaded first."""
        with self._lock:  # on Windows a record that is open for reading cannot be replaced by _save
            records = [self._load(p.parent.name) for p in self.root.glob("*/record.json")]
            found = sorted((r for r in records if r is not None), key=lambda r: r.uploaded_at, reverse=True)
            return [self._view(r) for r in found]

    def add(self, name: str, data: bytes) -> Dict[str, Any]:
        """Keep a guideline file and have it read. A file that was read before is not sent again."""
        document = read_document(name, data)
        gid = hashlib.sha256(data).hexdigest()[:12]
        with self._lock:
            known = self._load(gid)
            record = GuidelineRecord(
                id=gid, name=name.strip()[:MAX_NAME], suffix=PurePath(name).suffix.lower(), warnings=document.warnings,
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                understanding=known.understanding if known else None)
            (self.root / gid).mkdir(parents=True, exist_ok=True)
            (self.root / gid / f"source{record.suffix}").write_bytes(data)
            self._save(record)
            if record.understanding is None:
                self._queue(gid)
            return self._view(record)

    def read_again(self, gid: str) -> Dict[str, Any]:
        with self._lock:
            record = self._get(gid)
            self._queue(gid)
            return self._view(record)

    def ready(self, gid: str) -> GuidelineRecord:
        """The guideline for a run. Refuses one that is not read yet: the run must not fall back to other rules."""
        with self._lock:
            record = self._get(gid)
            if gid in self._reading:
                raise ConfigurationError(f"The guideline {record.name!r} is still being read")
            if record.understanding is None:
                raise ConfigurationError(f"The guideline {record.name!r} could not be read: read it again or choose another")
            return record

    # ---------------------------------------------------------------- reading

    def _queue(self, gid: str) -> None:
        if gid not in self._reading:
            self._reading[gid] = time.monotonic()
            self._reader.submit(self._read, gid)

    def _read(self, gid: str) -> None:
        understanding: Optional[Understanding] = None
        error = ""
        try:
            source = self.root / gid / f"source{self._get(gid).suffix}"
            document = read_document(source.name, source.read_bytes())
            understanding = read_guideline(document, gemini_client(self._api_key()))
        except AutoLabelError as exc:
            error = str(exc)
        except Exception:
            logger.exception("Reading guideline %s failed", gid)
            error = "Reading the guideline failed unexpectedly, see the server log"
        with self._lock:
            try:
                record = self._get(gid)
                # A failed second reading keeps the result of the first.
                self._save(record.model_copy(update={
                    "error": error, "understanding": understanding or record.understanding}))
            except (AutoLabelError, OSError):
                logger.exception("Result of guideline %s was not saved", gid)
            finally:
                del self._reading[gid]

    # ---------------------------------------------------------------- files

    def _view(self, record: GuidelineRecord) -> Dict[str, Any]:
        queued = self._reading.get(record.id)
        state = "reading" if queued is not None else "ready" if record.understanding else "failed"
        error = record.error
        if state == "failed" and not error:
            error = "Reading was interrupted: read it again"  # the server stopped meanwhile
        return {**record.model_dump(), "state": state, "error": "" if state == "reading" else error,
                "reading_seconds": int(time.monotonic() - queued) if queued is not None else None}

    def _get(self, gid: str) -> GuidelineRecord:
        record = self._load(gid)
        if record is None:
            raise ConfigurationError(f"There is no guideline {gid!r}")
        return record

    def _load(self, gid: str) -> Optional[GuidelineRecord]:
        path = self.root / gid / "record.json"
        if not _ID.fullmatch(gid) or not path.is_file():
            return None
        try:
            return GuidelineRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except (ValidationError, ValueError, OSError) as exc:
            logger.warning("Guideline record %s is not readable: %s", path, type(exc).__name__)
            return None

    def _save(self, record: GuidelineRecord) -> None:
        path = self.root / record.id / "record.json"
        part = path.with_suffix(".part")
        part.write_text(record.model_dump_json(indent=1), encoding="utf-8")
        os.replace(part, path)
