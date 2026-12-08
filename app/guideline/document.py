"""A guideline as text with its images in place, and the reader for Word files (.docx).

What cannot be read becomes a warning, never a silent gap. Page headers and footers are left out: they repeat on
every page.
"""

from __future__ import annotations

import hashlib
import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from dataclasses import dataclass
from typing import Dict, Iterator, List

from app.core.exceptions import ConfigurationError

IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
IMAGE_MARK = re.compile(r"\[image ([0-9a-f]{12}\.\w+)\]")
MAX_UNPACKED_BYTES = 200_000_000  # a .docx is a zip: a small upload can unpack to gigabytes
MAX_XML_BYTES = 30_000_000  # parsed XML takes many times its size in memory

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_V = "{urn:schemas-microsoft-com:vml}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_NOT_READ = {
    _W + "footnoteReference": "footnotes", _W + "endnoteReference": "endnotes", _W + "commentReference": "comments",
    _W + "ins": "tracked changes", _W + "del": "tracked changes", _W + "moveFrom": "tracked changes",
    _W + "sym": "symbol characters", _M + "oMath": "equations",
}


@dataclass(frozen=True)
class Document:
    text: str  # one paragraph or table row per line; headings as "## ...", images as "[image <name>]"
    images: Dict[str, bytes]  # by content name: <first 12 hex of sha256>.<ext>
    warnings: List[str]


class DocumentBuilder:
    """Collects the lines and images every reader finds."""

    def __init__(self) -> None:
        self.lines: List[str] = []
        self.images: Dict[str, bytes] = {}
        self.warnings: List[str] = []

    def add(self, line: str) -> None:
        if line.strip():
            self.lines.append(line.strip())

    def heading(self, text: str) -> None:
        self.add(f"## {text}" if text.strip() else "")

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def image(self, data: bytes, suffix: str) -> str:
        """Keep the image and return its mark for the text."""
        key = hashlib.sha256(data).hexdigest()[:12] + suffix
        self.images[key] = data
        return f"[image {key}]"

    def build(self) -> Document:
        if not self.lines:
            raise ConfigurationError("The guideline has no text and no images")
        if not any(line.startswith("## ") for line in self.lines):
            self.warn("No headings found: sections the VLM passes over cannot be listed")
        return Document(text="\n".join(self.lines), images=self.images, warnings=self.warnings)


def read_docx(data: bytes) -> Document:
    try:
        return _WordReader(data).read()
    except (zipfile.BadZipFile, zlib.error, LookupError, ValueError, ET.ParseError, RuntimeError) as exc:
        raise ConfigurationError(f"Not a readable Word file (.docx): {exc}") from exc


class _WordReader:
    def __init__(self, data: bytes) -> None:
        self.out = DocumentBuilder()
        self.chars_read = 0
        self.zip = zipfile.ZipFile(io.BytesIO(data))
        parts = self.zip.infolist()
        if (sum(i.file_size for i in parts) > MAX_UNPACKED_BYTES
                or any(i.file_size > MAX_XML_BYTES for i in parts if i.filename.endswith((".xml", ".rels")))):
            raise ConfigurationError("The guideline is too large when unpacked")
        self.root = ET.fromstring(self.zip.read("word/document.xml"))
        styles = ET.fromstring(self.zip.read("word/styles.xml"))
        rels = ET.fromstring(self.zip.read("word/_rels/document.xml.rels"))
        # Style ids depend on the language of Word, style names do not.
        names = {s.get(_W + "styleId"): s.find(_W + "name") for s in styles.iter(_W + "style")}
        self.heading_styles = {i for i, n in names.items()
                               if n is not None and re.fullmatch(r"title|heading \d", n.get(_W + "val", "").lower())}
        self.targets = {r.get("Id"): r.get("Target", "") for r in rels if r.get("TargetMode") != "External"}

    def read(self) -> Document:
        with self.zip:
            for body in self.root.iter(_W + "body"):
                for block in self._blocks(body):
                    for line in block.split("\n"):
                        self.out.add(line)
        for el in self.root.iter():
            if el.tag in _NOT_READ:
                self.out.warn(f"Not read: {_NOT_READ[el.tag]}")
        missed = sum(len(t.text or "") for t in self.root.iter(_W + "t")) - self.chars_read
        if missed:
            self.out.warn(f"Not read: {missed} characters of text (text boxes or shapes)")
        return self.out.build()

    def _children(self, node: ET.Element) -> Iterator[ET.Element]:
        """Child elements, looking through content controls (``w:sdt``)."""
        for el in node:
            if el.tag == _W + "sdt":
                content = el.find(_W + "sdtContent")
                yield from self._children(content) if content is not None else ()
            else:
                yield el

    def _blocks(self, node: ET.Element) -> Iterator[str]:
        """Text of each paragraph and table row."""
        for el in self._children(node):
            if el.tag == _W + "p":
                text = self._inline(el).strip()
                style = el.find(f"{_W}pPr/{_W}pStyle")
                if style is not None and style.get(_W + "val") in self.heading_styles and IMAGE_MARK.sub("", text).strip():
                    yield f"## {text}"
                elif text and el.find(f"{_W}pPr/{_W}numPr") is not None:
                    yield f"- {text}"
                else:
                    yield text
            elif el.tag == _W + "tbl":
                yield from self._rows(el)

    def _rows(self, table: ET.Element) -> Iterator[str]:
        """Rows as "a | b | c"; a cell merged downwards is repeated, so that each row can be read alone."""
        above: Dict[int, str] = {}
        for row in (el for el in self._children(table) if el.tag == _W + "tr"):
            cells: List[str] = []
            column = 0
            for cell in (el for el in self._children(row) if el.tag == _W + "tc"):
                text = " / ".join(t.replace("\n", " / ") for t in self._blocks(cell) if t)
                merge = cell.find(f"{_W}tcPr/{_W}vMerge")
                if merge is not None and merge.get(_W + "val") != "restart":
                    text = above.get(column, "")
                above[column] = text
                cells.append(text)
                span = cell.find(f"{_W}tcPr/{_W}gridSpan")
                column += int(span.get(_W + "val", "1")) if span is not None else 1
            yield " | ".join(cells)

    def _inline(self, node: ET.Element) -> str:
        out: List[str] = []
        for el in node:
            if el.tag == _W + "t":
                self.chars_read += len(el.text or "")
                out.append(el.text or "")
            elif el.tag == _W + "tab":
                out.append(" ")
            elif el.tag in (_W + "br", _W + "cr"):
                out.append("\n")
            elif el.tag in (_W + "drawing", _W + "pict", _W + "object"):
                out.append(self._pictures(el))
            elif el.tag not in (_W + "pPr", _W + "rPr", _MC + "Fallback"):  # runs, links, insertions, controls
                out.append(self._inline(el))
        return "".join(out)

    def _pictures(self, drawing: ET.Element) -> str:
        ids = [b.get(_R + "embed") or b.get(_R + "link") or "" for b in drawing.iter(_A + "blip")]
        ids += [v.get(_R + "id") or "" for v in drawing.iter(_V + "imagedata")]
        if not ids:
            self.out.warn("Not read: a drawing without a picture (text box, chart or shape)")
        return " ".join(filter(None, (self._picture(rel_id) for rel_id in ids)))

    def _picture(self, rel_id: str) -> str:
        """Keep the image and return its mark for the text."""
        name = posixpath.normpath(posixpath.join("word", self.targets.get(rel_id, ""))).lstrip("/")
        suffix = posixpath.splitext(name)[1].lower()
        if name not in self.zip.namelist():
            self.out.warn(f"Not read: missing image {self.targets.get(rel_id) or rel_id}")
            return ""
        if suffix not in IMAGE_TYPES:
            self.out.warn(f"Not read: image {posixpath.basename(name)} (only PNG, JPEG and WebP)")
            return ""
        return self.out.image(self.zip.read(name), suffix)
