"""Uploaded guidelines on disk: ``<workspaces>/guidelines/<id>/`` with the file and what the VLM understood.

Reading takes minutes, so it runs on a thread of its own, one guideline at a time, and never holds up pre-labeling.
A person checks the notes of the reading (QC) and corrects them; the settings are then taken again from the notes.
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
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from pydantic import BaseModel, ValidationError

from app.core.exceptions import AutoLabelError, ConfigurationError
from app.guideline.reader import read_document
from app.guideline.reading import Item, Reading, Source
from app.guideline.settings import Understanding, Value, hand_value
from app.guideline.vlm import gemini_client, read_every_line, read_settings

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
    reading: Optional[Reading] = None  # the notes the settings are taken from; None if read before notes were kept
    changed: bool = False  # the notes changed after the settings were taken from them
    # {setting: {class: value}} a person set for pre-label, over what the guideline says; kept when it is read again
    by_hand: Dict[str, Dict[str, Value]] = {}

    def rules(self) -> Dict[str, Dict[str, Value]]:
        """What a run follows: the guideline's settings, with the values set by hand over them."""
        out = self.understanding.by_class() if self.understanding else {}
        return {name: {**out.get(name, {}), **self.by_hand.get(name, {})} for name in {*out, *self.by_hand}}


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
                **({k: getattr(known, k) for k in ("understanding", "reading", "changed", "by_hand")} if known else {}))
            (self.root / gid).mkdir(parents=True, exist_ok=True)
            (self.root / gid / f"source{record.suffix}").write_bytes(data)
            self._save(record)
            if record.understanding is None:
                self._queue(gid)
            return self._view(record)

    def read_again(self, gid: str) -> Dict[str, Any]:
        """Takes the settings again from notes that changed since (corrected, or the settings failed); otherwise reads
        the whole guideline again."""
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
            if record.reading is None:
                raise ConfigurationError(f"The guideline {record.name!r} was read by an older version: read it again")
            open_ = sum(1 for i in record.reading.items if i.unsure) + len(record.reading.problems)
            if open_:
                raise ConfigurationError(f"The guideline {record.name!r} has {open_} unsure notes or lines to check: "
                                         "decide them first")
            if record.changed:
                raise ConfigurationError(f"The notes of the guideline {record.name!r} changed: apply the changes first")
            return record

    # ---------------------------------------------------------------- QC

    def change_note(self, gid: str, number: int, meaning: str, labels: List[str], values: List[str]) -> Dict[str, Any]:
        """A person's correction of note ``number`` (from 1). It settles the note if it was unsure."""
        with self._lock:
            record, reading = self._notes(gid)
            if not 0 < number <= len(reading.items):
                raise ConfigurationError(f"There is no note {number}")
            old = reading.items[number - 1]
            note = old.model_copy(update={"meaning": meaning, "labels": labels, "values": values, "unsure": "",
                                          "edited": True})
            if note.model_copy(update={"edited": old.edited}) == old:
                return self._view(record)  # nothing to take the settings again for
            return self._change(record, reading.model_copy(update={
                "items": [*reading.items[:number - 1], note, *reading.items[number:]]}), labels)

    def add_note(self, gid: str, unit: str, meaning: str, labels: List[str], values: List[str]) -> Dict[str, Any]:
        """A note for a line the reading may have missed; the line's problems are settled with it."""
        with self._lock:
            record, reading = self._notes(gid)
            found = [p for p in reading.problems if p.unit == unit]
            if not unit or not found:
                raise ConfigurationError(f"Line {unit} has nothing to check")
            note = Item(sources=[Source(unit=unit, quote=found[0].line)], labels=labels, meaning=meaning, values=values,
                        unsure="", edited=True)
            return self._change(record, reading.model_copy(update={
                "items": [*reading.items, note], "problems": [p for p in reading.problems if p.unit != unit]}), labels)

    def check_line(self, gid: str, unit: str, what: str) -> Dict[str, Any]:
        """A person looked at the line and found it read right."""
        with self._lock:
            record, reading = self._notes(gid)
            left = [p for p in reading.problems if (p.unit, p.what) != (unit, what)]
            if len(left) == len(reading.problems):
                raise ConfigurationError("There is no such problem")
            return self._change(record, reading.model_copy(update={"problems": left}))

    def set_by_hand(self, gid: str, setting: str, cls: str, value: Value) -> Dict[str, Any]:
        """Pre-label uses ``value`` for ``setting`` of ``cls`` whatever the guideline says, until it is reset."""
        try:
            value = hand_value(setting, cls, value)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from None
        with self._lock:
            record = self._get(gid)
            by_hand = {**record.by_hand, setting: {**record.by_hand.get(setting, {}), cls: value}}
            return self._keep(record.model_copy(update={"by_hand": by_hand}))

    def reset_by_hand(self, gid: str, setting: str, cls: str) -> Dict[str, Any]:
        """Back to what the guideline says for ``setting`` of ``cls``."""
        with self._lock:
            record = self._get(gid)
            rest = {c: v for c, v in record.by_hand.get(setting, {}).items() if c != cls}
            by_hand = {name: values for name, values in {**record.by_hand, setting: rest}.items() if values}
            return self._keep(record.model_copy(update={"by_hand": by_hand}))

    def _keep(self, record: GuidelineRecord) -> Dict[str, Any]:
        self._save(record)
        return self._view(record)

    def _notes(self, gid: str) -> Tuple[GuidelineRecord, Reading]:
        record = self._get(gid)
        if gid in self._reading:
            raise ConfigurationError(f"The guideline {record.name!r} is still being read")
        if record.reading is None:
            raise ConfigurationError(f"The guideline {record.name!r} was read by an older version: read it again")
        return record, record.reading

    def _change(self, record: GuidelineRecord, reading: Reading, labels: Iterable[str] = ()) -> Dict[str, Any]:
        """No run starts until the settings are taken again from these notes. A label a person writes in a note
        becomes one of the guideline's labels, so a note may rename a class to it."""
        reading = reading.model_copy(update={"labels": list(dict.fromkeys([*reading.labels, *labels]))})
        return self._keep(record.model_copy(update={"reading": reading, "changed": True}))

    # ---------------------------------------------------------------- reading

    def _queue(self, gid: str) -> None:
        if gid not in self._reading:
            self._reading[gid] = time.monotonic()
            self._reader.submit(self._read, gid)

    def _read(self, gid: str) -> None:
        understanding: Optional[Understanding] = None
        error = ""
        try:
            with self._lock:
                record = self._get(gid)
            source = self.root / gid / f"source{record.suffix}"
            document = read_document(source.name, source.read_bytes())
            client = gemini_client(self._api_key())
            reading = record.reading if record.changed else None
            if reading is None:
                reading = read_every_line(document, client)
                with self._lock:  # kept even if the settings fail; the earlier result numbers other notes
                    self._save(self._get(gid).model_copy(update={
                        "reading": reading, "changed": True, "understanding": None}))
            understanding = read_settings(reading, document, client)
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
                    "error": error, "understanding": understanding or record.understanding,
                    "changed": record.changed and understanding is None}))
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
