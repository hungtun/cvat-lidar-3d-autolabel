"""Read a guideline from a PDF.

A PDF only says where each piece of text stands. Tables come from their drawn lines, headings from their size or from a
bold section number, and paragraphs are put together from their lines. A picture of every page goes along, so figures
are seen, and the layout where the text alone is not clear.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, List, NamedTuple, Optional, Sequence

from app.core.exceptions import ConfigurationError
from app.guideline.document import Document, DocumentBuilder

logger = logging.getLogger(__name__)

MAX_PAGES = 100
PAGE_DPI = 110
MIN_CHARS_PER_PAGE = 20  # fewer on average: pictures of text
_BOLD = 16  # flag of a span
_BULLET = re.compile(r"[•·▪●○◦‣]\s*")
_ITEM = re.compile(r"(?:- |\d+(?:\.\d+)*[.)]\s|[a-zA-Z][.)]\s|[☐✓])")
_SECTION_NUMBER = re.compile(r"\d+(?:\.\d+)*\.?\s+\S")


class _Char(NamedTuple):
    text: str
    x0: float
    x1: float
    y: float  # baseline
    size: float
    bold: bool


@dataclass(frozen=True)
class _Line:
    text: str
    x0: float
    x1: float
    y: float  # baseline
    size: float
    bold: bool


def read_pdf(data: bytes) -> Document:
    import pymupdf

    if b"%PDF-" not in data[:1024]:  # the library would also open other kinds of files
        raise ConfigurationError("Not a readable PDF file")
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            return _read(pdf)
    except ConfigurationError:
        raise
    except Exception as exc:  # the library raises many kinds of errors on damaged files
        logger.warning("Guideline PDF is not readable: %s", type(exc).__name__)
        raise ConfigurationError("Not a readable PDF file") from exc


def _read(pdf: Any) -> Document:
    if pdf.needs_pass:
        raise ConfigurationError("The PDF is protected by a password")
    if pdf.page_count > MAX_PAGES:
        raise ConfigurationError(f"The PDF has {pdf.page_count} pages, at most {MAX_PAGES} can be read")
    out = DocumentBuilder()
    pages = [_page_parts(page) for page in pdf]
    lines = [p for parts in pages for p in parts if isinstance(p, _Line)]
    characters = sum(len(p.text) if isinstance(p, _Line) else len(p[1]) for parts in pages for p in parts)
    if characters < MIN_CHARS_PER_PAGE * pdf.page_count:
        raise ConfigurationError("The PDF has no text, only pictures of it: export it again from Word or the original program")
    sizes = Counter()
    for line in lines:
        sizes[round(line.size)] += len(line.text)
    body = sizes.most_common(1)[0][0] if sizes else 11
    repeated = _running_titles(pages)
    for page, parts in zip(pdf, pages):
        right = page.rect.width - min((p.x0 for p in parts if isinstance(p, _Line)), default=0)
        for text, is_heading in _paragraphs([p for p in parts if not _is_running_title(p, repeated)], body, right):
            (out.heading if is_heading else out.add)(text)
        out.add(out.image(page.get_pixmap(dpi=PAGE_DPI).tobytes("jpeg"), ".jpg"))
    return out.build()


# ---------------------------------------------------------------- one page


def _page_parts(page: Any) -> List[Any]:
    """Lines and table rows ``(y, text)`` from top to bottom."""
    tables = [t for t in page.find_tables().tables if t.row_count > 1 or t.col_count > 1]
    chars = [[_Char(c["c"], c["bbox"][0], c["bbox"][2], c["origin"][1], span["size"], bool(span["flags"] & _BOLD))
              for span in line["spans"] for c in span["chars"]]
             for block in page.get_text("rawdict")["blocks"] for line in block.get("lines", [])]
    rows = [row for table in tables for row in _rows(table, chars)]
    lines = [line for line in _lines(chars) if not any(_inside(line, t.bbox) for t in tables)]
    return sorted([*lines, *rows], key=lambda p: p.y if isinstance(p, _Line) else p[0])


def _join(chars: Sequence[_Char]) -> str:
    """Text of a line. Some word processors leave only a gap, without a space, after Vietnamese letters."""
    out = ""
    last: Optional[_Char] = None
    for c in chars:
        if last is not None and c.x0 - last.x1 > 0.12 * c.size:
            out += " "
        out += c.text
        last = c
    return " ".join(out.split())


def _inside(item: Any, box: Any) -> bool:
    middle = item.y - 0.3 * item.size  # the baseline can be right on the lower border
    return box[0] <= (item.x0 + item.x1) / 2 <= box[2] and box[1] <= middle <= box[3]


def _cell_text(box: Any, chars: List[List[_Char]]) -> str:
    pieces = [[c for c in line if _inside(c, box)] for line in chars]
    return " ".join(_join(p) for p in sorted((p for p in pieces if p), key=lambda p: (round(p[0].y), p[0].x0))).strip()


def _rows(table: Any, chars: List[List[_Char]]) -> List[Any]:
    """Table rows as "a | b | c"; a cell merged downwards is repeated, so that each row can be read alone."""
    out = []
    above: List[Optional[Any]] = [None] * table.col_count  # (box, text) of the cell last seen in each column
    near = [line for line in chars if any(_inside(c, table.bbox) for c in line)]
    for row in table.rows:
        cells = []
        for column, box in enumerate(row.cells):
            if box is not None:
                above[column] = (box, _cell_text(box, near))
            elif above[column] is not None and above[column][0][3] <= row.bbox[1] + 1:
                above[column] = None  # it ended above: this cell belongs to the one on its left
            cells.append(above[column][1] if above[column] else "")
        if any(cells):
            out.append((row.bbox[1], " | ".join(cells)))
    return out


def _lines(chars: List[List[_Char]]) -> List[_Line]:
    """Lines of text; pieces on one baseline, such as a bullet and its text, are one line."""
    pieces = []
    for line in chars:
        seen = [c for c in line if c.text.strip()]
        if seen:
            pieces.append(_Line(text=_join(line), x0=seen[0].x0, x1=seen[-1].x1, y=seen[0].y,
                                size=max(c.size for c in seen), bold=all(c.bold for c in seen)))
    out: List[_Line] = []
    for piece in sorted(pieces, key=lambda p: (round(p.y / 2), p.x0)):
        last = out[-1] if out else None
        if last is not None and abs(last.y - piece.y) <= 2 and piece.x0 >= last.x1 - 1:
            is_bullet = _BULLET.fullmatch(last.text) is not None
            out[-1] = replace(
                last, text=f"{last.text} {piece.text}", x1=piece.x1, size=piece.size if is_bullet else max(last.size, piece.size),
                bold=piece.bold if is_bullet else last.bold and piece.bold)
        else:
            out.append(piece)
    return [replace(p, text="- " + _BULLET.sub("", p.text, count=1)) if _BULLET.match(p.text) else p for p in out]


def _paragraphs(parts: List[Any], body: float, right: float) -> List[Any]:
    """(text, is a heading). A line that goes on from the one before, which ran to the right margin, is joined to it."""
    out: List[Any] = []
    last: Optional[_Line] = None
    for part in parts:
        if not isinstance(part, _Line):
            out.append((part[1], False))
            last = None
            continue
        heading = part.size >= 1.12 * body or (part.bold and _SECTION_NUMBER.match(part.text) is not None)
        goes_on = (
            last is not None and out[-1][1] == (heading or (out[-1][1] and part.bold and last.bold))
            and abs(part.size - last.size) < 0.6 and part.y - last.y <= 2.0 * last.size
            and last.x1 >= right - 0.15 * right and not _ITEM.match(part.text))
        if goes_on:
            out[-1] = (f"{out[-1][0]} {part.text}", out[-1][1])
        else:
            out.append((part.text, heading))
        last = part
    return out


# ---------------------------------------------------------------- page headers and footers


def _title_key(text: str) -> str:
    return re.sub(r"\d+", "#", text)


def _running_titles(pages: List[List[Any]]) -> set:
    """Text of first and last lines that stand on most pages, page numbers apart."""
    if len(pages) < 3:
        return set()
    seen = Counter()
    for parts in pages:
        ends = {_title_key(p.text) for p in (*parts[:1], *parts[-1:]) if isinstance(p, _Line)}
        seen.update(ends)
    return {text for text, n in seen.items() if n > len(pages) / 2}


def _is_running_title(part: Any, repeated: set) -> bool:
    return isinstance(part, _Line) and _title_key(part.text) in repeated
