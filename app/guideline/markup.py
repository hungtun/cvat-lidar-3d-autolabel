"""Read a guideline written as HTML or Markdown."""

from __future__ import annotations

import base64
import binascii
import re
from html.parser import HTMLParser
from typing import Dict, List, Optional, Tuple

from app.core.exceptions import ConfigurationError
from app.guideline.document import Document, DocumentBuilder

_DATA_URI = re.compile(r"data:image/(png|jpe?g|webp);base64,(.+)", re.IGNORECASE | re.DOTALL)
_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([\w-]+)""", re.IGNORECASE)


def _decode(data: bytes, charset: str = "utf-8") -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        charset = "utf-16"
    elif data[:3] == b"\xef\xbb\xbf":
        charset = "utf-8-sig"
    try:
        return data.decode(charset)
    except (UnicodeDecodeError, LookupError) as exc:
        raise ConfigurationError(f"The guideline is not {charset} text: save it as UTF-8") from exc


def _image(source: str, alt: str, out: DocumentBuilder) -> str:
    """Mark of an image that is inside the file. A link to another file cannot be followed: only one is uploaded."""
    found = _DATA_URI.match(source.strip())
    mark = ""
    if found is None:
        out.warn(f"Not read: image {source[:80] or '(no address)'} is not inside the file")
    else:
        try:
            mark = out.image(base64.b64decode("".join(found.group(2).split()), validate=True), f".{found.group(1).lower()}")
        except binascii.Error:
            out.warn("Not read: a damaged image")
    return f"{mark} {alt}".strip()


# ---------------------------------------------------------------- HTML

_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_SKIPPED = {"script", "style", "head", "template", "noscript"}
_BLOCKS = {"p", "div", "section", "article", "header", "footer", "main", "ul", "ol", "dl", "dt", "dd", "blockquote", "pre",
           "figure", "figcaption", "hr", "caption", "body"} | _HEADINGS


class _Table:
    def __init__(self) -> None:
        self.rows: List[str] = []
        self.row: Optional[List[str]] = None
        self.cell: Optional[List[str]] = None  # pieces of text of the open cell
        self.spans: Tuple[int, int] = (1, 1)  # rows, columns of the open cell
        self.from_above: Dict[int, Tuple[str, int]] = {}  # column -> text of a cell that reaches down, rows left

    def _fill_from_above(self) -> None:
        while self.row is not None and len(self.row) in self.from_above:
            column = len(self.row)
            text, left = self.from_above.pop(column)
            self.row.append(text)
            if left > 1:
                self.from_above[column] = (text, left - 1)

    def open_row(self) -> None:
        self.close_row()
        self.row = []

    def open_cell(self, rows: int, columns: int) -> None:
        self.close_cell()
        if self.row is None:
            self.row = []
        self._fill_from_above()
        self.cell, self.spans = [], (rows, columns)

    def close_cell(self) -> None:
        if self.cell is None or self.row is None:
            return
        text = " / ".join(self.cell)
        rows, columns = self.spans
        for i in range(columns):
            if rows > 1:
                self.from_above[len(self.row)] = (text if i == 0 else "", rows - 1)
            self.row.append(text if i == 0 else "")
        self.cell = None

    def close_row(self) -> None:
        self.close_cell()
        if self.row is not None:
            self._fill_from_above()
            if any(self.row):
                self.rows.append(" | ".join(self.row))
        self.row = None


def _span(value: Optional[str]) -> int:
    return min(max(int(value), 1), 100) if value and value.strip().isdigit() else 1


class _HtmlReader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out = DocumentBuilder()
        self.text: List[str] = []
        self.prefix = ""
        self.skipping: List[str] = []
        self.tables: List[_Table] = []

    def _end_line(self) -> None:
        line = " ".join("".join(self.text).split())
        self.text = []
        if line:
            table = self.tables[-1] if self.tables else None
            if table is not None and table.cell is not None:
                table.cell.append(line)
            else:
                self.out.add(self.prefix + line)
            self.prefix = ""

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if self.skipping:
            return
        if tag in _SKIPPED:
            self.skipping.append(tag)
            return
        values = dict(attrs)
        if tag == "br":
            self.text.append(" ")
        elif tag == "img":
            self.text.append(f" {_image(values.get('src') or '', values.get('alt') or '', self.out)} ")
        elif tag in _BLOCKS or tag in ("li", "table", "tr", "td", "th"):
            self._end_line()
            self.prefix = "## " if tag in _HEADINGS else "- " if tag == "li" else self.prefix if tag == "p" else ""
            if tag == "table":
                self.tables.append(_Table())
            elif self.tables and tag == "tr":
                self.tables[-1].open_row()
            elif self.tables and tag in ("td", "th"):
                self.tables[-1].open_cell(_span(values.get("rowspan")), _span(values.get("colspan")))

    def handle_endtag(self, tag: str) -> None:
        if self.skipping:
            if tag == self.skipping[-1]:
                self.skipping.pop()
            return
        if tag in _BLOCKS or tag in ("li", "table", "tr", "td", "th"):
            self._end_line()
            self.prefix = ""
        if self.tables and tag in ("td", "th"):
            self.tables[-1].close_cell()
        elif self.tables and tag == "tr":
            self.tables[-1].close_row()
        elif self.tables and tag == "table":
            table = self.tables.pop()
            table.close_row()
            if self.tables and self.tables[-1].cell is not None:
                self.tables[-1].cell.extend(table.rows)
            else:
                for row in table.rows:
                    self.out.add(row)

    def handle_data(self, data: str) -> None:
        if not self.skipping:
            self.text.append(data)

    def finish(self) -> Document:
        self.close()
        while self.tables:  # a file that ends inside a table
            self.handle_endtag("table")
        self._end_line()
        return self.out.build()


def read_html(data: bytes) -> Document:
    charset = _CHARSET.search(data[:4096])
    reader = _HtmlReader()
    reader.feed(_decode(data, charset.group(1).decode("ascii") if charset else "utf-8"))
    return reader.finish()


# ---------------------------------------------------------------- Markdown

_MD_HEADING = re.compile(r" {0,3}#{1,6}[ \t]+(.+?)[ \t]*#*")
_MD_UNDERLINE = re.compile(r" {0,3}(?:=+|-{2,})[ \t]*")
_MD_ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+")
_MD_TABLE_RULE = re.compile(r"\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*")
_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\(\s*<?([^)\s>]*)>?[^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_STRONG = re.compile(r"\*\*(.+?)\*\*|(?<!\w)__(.+?)__(?!\w)|(?<![\w*])\*(?![\s*])(.+?)(?<!\s)\*(?![\w*])|`([^`]+)`")


def _md_inline(text: str, out: DocumentBuilder) -> str:
    text = _MD_IMAGE.sub(lambda m: f" {_image(m.group(2), m.group(1), out)} ", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _MD_STRONG.sub(lambda m: next(g for g in m.groups() if g is not None), text)
    text = re.sub(r"<br\s*/?>", " / ", text, flags=re.IGNORECASE)
    return " ".join(re.sub(r"\\([\\`*_{}\[\]()#+\-.!|<>])", r"\1", text).split())


def read_markdown(data: bytes) -> Document:
    out = DocumentBuilder()
    open_lines: List[str] = []  # a paragraph or list item may run over several lines of the file

    def end() -> None:
        if open_lines:
            first = _MD_ITEM.match(open_lines[0])
            numbered = first is not None and first.group().strip()[0].isdigit()
            body = " ".join([open_lines[0] if first is None or numbered else open_lines[0][first.end():], *open_lines[1:]])
            out.add(("- " if first is not None and not numbered else "") + _md_inline(body, out))
            open_lines.clear()

    for line in _decode(data).splitlines():
        heading = _MD_HEADING.fullmatch(line)
        if heading is not None:
            end()
            out.heading(_md_inline(heading.group(1), out))
        elif _MD_UNDERLINE.fullmatch(line) and open_lines and not _MD_ITEM.match(open_lines[0]):
            title = " ".join(open_lines)
            open_lines.clear()
            out.heading(_md_inline(title, out))
        elif not line.strip() or _MD_TABLE_RULE.fullmatch(line):
            end()
        elif line.lstrip().startswith("|"):
            end()
            cells = re.split(r"(?<!\\)\|", line.strip().removeprefix("|").removesuffix("|"))
            out.add(" | ".join(_md_inline(cell, out) for cell in cells))
        else:
            if _MD_ITEM.match(line):
                end()
            open_lines.append(line)
    end()
    return out.build()
