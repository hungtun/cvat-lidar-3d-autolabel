"""What the VLM understood from every line and image of a guideline, and the check that nothing was left out.

Each line and image has a number. The VLM says for each what it means and quotes the words it took that from. Code then
puts the quotes back together: words in no quote, numbers in no meaning and lines nobody mentioned are what was missed;
quotes and numbers that are not in the line are what was made up. Whether a meaning is right only a person can tell.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from typing import Dict, FrozenSet, Iterable, List, Set, Tuple

from app.guideline.document import IMAGE_MARK, Document
from app.guideline.settings import Record, flat, json_object

_NUMBER = re.compile(r"(?<![A-Z\d])\d+(?:[.,]\d+)?(?!\d|[.,]\d|D\b)")  # not the 2 of "V2" or the 3 of "3D"
_COPIED_MARK = re.compile(r"^\s*\[\d+\]|\[A\d+\]")  # the numbers number_lines adds
_PREFIX = re.compile(r"(?:## |- )?(?:\d+(?:\.\d+)*[.)]\s+|\d+(?:\.\d+)+\s+)?")  # list and section numbers
_JOINING = {"và", "hoặc", "and", "or"}  # may be in no quote: they only join two things


class Source(Record):
    unit: str  # number of the line, or A and the number of the image
    quote: str


class Item(Record):
    sources: List[Source]
    labels: List[str]  # empty: no label in particular
    meaning: str
    values: List[str]
    unsure: str  # why a person has to decide; empty if it is clear
    edited: bool = False  # written or corrected by a person on the QC screen


class SetAside(Record):
    unit: str
    reason: str


class Problem(Record):
    unit: str  # empty if it belongs to no line
    what: str
    line: str = ""  # its text, for the person who checks it


class Reading(Record):
    labels: List[str]
    items: List[Item]
    set_aside: List[SetAside]
    problems: List[Problem] = []  # found by code and still there after asking again


_TEXT = {"type": "string"}
READING_SCHEMA = json_object(
    labels={"type": "array", "items": _TEXT},
    items={"type": "array", "items": json_object(
        sources={"type": "array", "items": json_object(unit=_TEXT, quote=_TEXT)},
        labels={"type": "array", "items": _TEXT}, meaning=_TEXT, values={"type": "array", "items": _TEXT}, unsure=_TEXT)},
    set_aside={"type": "array", "items": json_object(unit=_TEXT, reason=_TEXT)},
)


def number_lines(document: Document) -> Tuple[Document, Dict[str, str]]:
    """The guideline with a number before each line and image, and {number: text} (images have no text)."""
    units: Dict[str, str] = {}
    names: Dict[str, str] = {}
    lines: List[str] = []

    def mark(found: "re.Match[str]") -> str:
        name = found.group(1)
        if name not in document.images:  # the guideline's own words happen to look like a mark
            return found.group(0)
        unit = names.setdefault(name, f"A{len(names) + 1}")
        units.setdefault(unit, "")
        return f"[{unit}] {found.group(0)}"

    for n, line in enumerate(document.text.splitlines(), start=1):
        units[str(n)] = _plain(line)
        lines.append(f"[{n}] {IMAGE_MARK.sub(mark, line)}")
    return replace(document, text="\n".join(lines)), units


def find_problems(reading: Reading, units: Dict[str, str], confirmed: FrozenSet[str] = frozenset()) -> List[Problem]:
    """What code can tell is missing or made up. ``confirmed``: lines that may be set aside, they were asked about twice."""
    out = [Problem(unit=unit, what=what) for item in reading.items for unit, what in _item_problems(item, reading, units)]
    aside = {s.unit for s in reading.set_aside}
    for unit, text in units.items():
        citing = [item for item in reading.items if any(s.unit == unit for s in item.sources)]
        if citing:
            out += [Problem(unit=unit, what=what) for what in _lost(unit, text, citing)]
        elif not unit.startswith("A") and not any(c.isalnum() for c in text):
            continue  # a line of dashes
        elif unit not in aside:
            out.append(Problem(unit=unit, what="not in the answer"))
        elif unit not in confirmed and (not text.startswith("## ") or _numbers(_body(text))):
            out.append(Problem(unit=unit, what="set aside although it is more than a heading: give its items, or set it "
                                               "aside again if it really says nothing"))
    return [p.model_copy(update={"line": units.get(p.unit, "")}) for p in out]


def units_to_ask(reading: Reading, problems: Iterable[Problem]) -> FrozenSet[str]:
    """The lines with a problem, and the other lines of the items that will be replaced with them."""
    asked: Set[str] = {p.unit for p in problems if p.unit}
    while True:
        more = {s.unit for item in _touching(reading.items, asked) for s in item.sources} - asked
        if not more:
            return frozenset(asked)
        asked |= more


def merge(first: Reading, second: Reading, asked: FrozenSet[str], units: Dict[str, str]) -> Reading:
    """The first answer with the lines that were asked again taken from the second."""
    again = _touching(first.items, asked)
    order = {unit: i for i, unit in enumerate(units)}
    items = [i for i in first.items if i not in again] + _touching(second.items, asked)
    return Reading(
        labels=list(dict.fromkeys(first.labels + second.labels)),
        items=sorted(items, key=lambda i: min((order.get(s.unit, len(order)) for s in i.sources), default=len(order))),
        set_aside=[s for s in first.set_aside if s.unit not in asked] + [s for s in second.set_aside if s.unit in asked])


def _touching(items: Iterable[Item], asked: Iterable[str]) -> List[Item]:
    return [i for i in items if any(s.unit in asked for s in i.sources)]


def _item_problems(item: Item, reading: Reading, units: Dict[str, str]) -> Iterable[Tuple[str, str]]:
    if not item.sources:
        yield "", f"no line is given for: {item.meaning}"
        return
    where = item.sources[0].unit
    if not item.meaning.strip():
        yield where, "an item has no meaning"
    for s in item.sources:
        if s.unit not in units:
            yield s.unit, "there is no such line"
        elif not s.unit.startswith("A") and not _in(s.quote, units[s.unit]):
            others = [u for u, text in units.items() if _in(s.quote, text)]
            yield s.unit, f'the quote "{s.quote}" is not in this line' + (f", but in line {others[0]}" if others else "")
    for label in item.labels:
        if label not in reading.labels:
            yield where, f'the label "{label}" is not in "labels"'
        elif not any(_in(label, text) for text in units.values()):
            yield where, f'the label "{label}" is not a word of the guideline'
    given = [s.quote if s.unit.startswith("A") else _body(units.get(s.unit, "")) for s in item.sources]
    made_up = _numbers(_said([item])) - _numbers(" ; ".join(given))
    if made_up:
        yield where, f"not in the line: the number {_list(made_up)}"


def _lost(unit: str, text: str, citing: List[Item]) -> Iterable[str]:
    """Words of a line that are in no quote, and numbers that are in no meaning."""
    if unit.startswith("A"):
        return
    for part in _unquoted(text, [s.quote for item in citing for s in item.sources if s.unit == unit]):
        yield f'in no quote: "{part}"'
    lost = _numbers(_body(text)) - _numbers(_said(citing))
    if lost:
        yield f"in no meaning or value: the number {_list(lost)}"


def _unquoted(text: str, quotes: Iterable[str]) -> List[str]:
    """The pieces of a line that no quote covers."""
    chars = [(c, i) for i, char in enumerate(text) if not char.isspace() for c in char.casefold()]
    joined = "".join(c for c, _ in chars)
    covered = set(range(_PREFIX.match(text).end()))
    for quote in filter(None, map(_flat_quote, quotes)):
        start = joined.find(quote)
        while start >= 0:
            covered |= {i for _, i in chars[start:start + len(quote)]}
            start = joined.find(quote, start + 1)
    pieces = "".join("\0" if i in covered else char for i, char in enumerate(text)).split("\0")
    return [p.strip() for p in pieces if set(re.findall(r"\w+", p.casefold())) - _JOINING]


def _plain(text: str) -> str:
    """Without image marks and without the invisible characters that text from a PDF or a web page can contain."""
    text = unicodedata.normalize("NFC", IMAGE_MARK.sub(" ", text))
    return "".join(c for c in text if unicodedata.category(c) != "Cf").strip()


def _body(text: str) -> str:
    return text[_PREFIX.match(text).end():]


def _flat_quote(quote: str) -> str:
    return flat(_COPIED_MARK.sub(" ", _plain(quote)))


def _in(quote: str, text: str) -> bool:
    return bool(_flat_quote(quote)) and _flat_quote(quote) in flat(text)


def _said(items: Iterable[Item]) -> str:
    return " ; ".join(" ; ".join([item.meaning, *item.values]) for item in items)


def _numbers(text: str) -> Set[float]:
    return {float(n.replace(",", ".")) for n in _NUMBER.findall(text)}


def _list(numbers: Iterable[float]) -> str:
    return ", ".join(f"{n:g}" for n in sorted(numbers))
