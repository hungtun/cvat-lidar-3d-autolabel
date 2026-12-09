#!/usr/bin/env python3
"""Show what the VLM understands from a guideline. Changes nothing in CVAT.

Sends the file to the Gemini API, which costs money (GEMINI_API_KEY in the environment or .env).

    python scripts/read_guideline.py tests/fixtures/guideline/v2.docx
    python scripts/read_guideline.py docs/guidelines/project/guideline.md --every-line reading.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import load_settings  # noqa: E402
from app.core.exceptions import AutoLabelError  # noqa: E402
from app.guideline.reader import read_document  # noqa: E402
from app.guideline.vlm import gemini_client, read_every_line, read_guideline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("guideline", type=Path, help="Word (.docx), PDF, HTML or Markdown file")
    ap.add_argument("--every-line", type=Path, metavar="FILE", help="write what every line means to this JSON file instead")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("app.guideline").setLevel(logging.INFO)  # shows the tokens used
    try:
        document = read_document(args.guideline.name, args.guideline.read_bytes())
        for warning in document.warnings:
            print(f"! {warning}")
        client = gemini_client(load_settings().gemini_api_key)
        if args.every_line:
            reading = read_every_line(document, client)
            args.every_line.write_text(reading.model_dump_json(indent=1), encoding="utf-8")
            print(f"{len(reading.items)} items, {len(reading.problems)} problems left: {args.every_line}")
            return 0
        result = read_guideline(document, client)
    except (AutoLabelError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print("Applied:")
    for a in result.applied:
        print(f"  {', '.join(a.classes)}: {a.setting} = {a.value}\n      [{a.section}] \"{a.quote}\"")
    print("Not applied, left to annotators:")
    for n in result.not_applied:
        print(f"  {n.rule}\n      {n.reason}\n      [{n.section or 'quote not found'}] \"{n.quote}\"")
    print("Sections no rule was quoted from, please check them yourself:")
    for heading in result.silent_sections:
        print(f"  {heading}")
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # the Windows console cannot print Vietnamese otherwise
    raise SystemExit(main())
