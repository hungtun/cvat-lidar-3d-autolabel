"""Settings whose weights are 1-byte placeholders, for tests that check gating and preflight, not inference.

The real weights are not in git (and the nuImages ones are not published), so these tests would fail on a fresh
clone. Every file of ``app/config/model_catalog.json`` gets a placeholder under a temporary project root.
"""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config.settings import AppSettings, load_model_catalog, load_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@contextmanager
def placeholder_weight_settings() -> Iterator[AppSettings]:
    settings = load_settings(root_dir=PROJECT_ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for entry in load_model_catalog():
            for rel in [entry.relative_path, *(dep.relative_path for dep in entry.dependencies)]:
                if Path(rel).is_absolute():
                    continue
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"0")
        yield settings.model_copy(update={"project_root": root, "weights_dir": root / "weights"})
