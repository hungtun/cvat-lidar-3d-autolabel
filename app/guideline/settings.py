"""The pre-label settings a guideline may change, and the check of what the VLM says about them.

The VLM first writes down everything the guideline says as numbered notes (reading.py), then says which note sets which
setting. Code checks: the class and the value must be ones the pipeline can handle, and the note must contain the value.
Whatever fails, and every note that sets nothing, is listed as not applied with the reason: no note is dropped.

A new setting is one entry in SETTINGS plus the pipeline code that follows it.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union

from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr, create_model

from app.guideline.document import IMAGE_MARK, Document
from app.modules.lidar_3d.nuscenes_profile import NUSC_DET_CLASSES

if TYPE_CHECKING:  # reading.py imports this module
    from app.guideline.reading import Item, Reading

Value = Union[StrictBool, StrictInt, StrictFloat, StrictStr]
TWO_WHEELERS = ("motorcycle", "bicycle")
NO_SETTING = "Pre-label has no setting for this: annotators follow it"
NO_HEADING = "(before the first heading)"


class Setting(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str  # JSON schema type of the value
    meaning: str  # told to the VLM
    classes: Tuple[str, ...] = tuple(NUSC_DET_CLASSES)
    low: float = 0.0  # numbers only
    high: float = 0.0


SETTINGS: Dict[str, Setting] = {
    "max_distance_m": Setting(
        type="number", low=1, high=60,  # the pipeline drops LiDAR points beyond 60 m
        meaning="greatest distance from the LiDAR, in metres, at which the class is labelled"),
    "max_gap_frames": Setting(
        type="integer", low=0, high=6,
        meaning="when an object disappears and the same object is seen again, the largest number of missing frames in "
                "between that still get an interpolated box"),
    "label_name": Setting(
        type="string", meaning="the guideline's own name for the class, spelled as in its class list; several classes "
                               "may share one name"),
    "skip": Setting(
        type="boolean", meaning="true if objects of the class get no box at all, also when the guideline allows only "
                                "the classes in its list and the class belongs to none of them"),
    "rider_in_box": Setting(
        type="boolean", classes=TWO_WHEELERS,
        meaning="true if a rider and the two-wheeler share one box, false if the rider gets a separate box"),
}


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Applied(Record):
    setting: str
    classes: List[str]
    value: Value
    quote: str
    section: str = ""  # heading the quote stands under, found by code
    item: int = 0  # number of the note it comes from, from 1; 0 if none


class NotApplied(Record):
    rule: str
    reason: str
    quote: str
    section: str = ""  # as in Applied; empty if the quote is not in the text
    item: int = 0  # as in Applied


class _Proposal(Record):
    classes: List[str]
    value: Value
    item: int  # number of the note, from 1


_Answer = create_model("_Answer", __base__=Record, **{name: (List[_Proposal], ...) for name in SETTINGS})


class Understanding(Record):
    """What pre-label will follow, and what is left to the annotators."""

    applied: List[Applied]
    not_applied: List[NotApplied]
    silent_sections: List[str] = []  # only in readings stored before every line was read

    def by_class(self) -> Dict[str, Dict[str, Value]]:
        """{setting: {class: value}}, the form the adapter takes as ``params["guideline"]``."""
        out: Dict[str, Dict[str, Value]] = {}
        for a in self.applied:
            out.setdefault(a.setting, {}).update({c: a.value for c in a.classes})
        return out


def json_object(**properties: Any) -> Dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _proposals(setting: Setting) -> Dict[str, Any]:
    return {"type": "array", "items": json_object(
        classes={"type": "array", "items": {"type": "string", "enum": list(setting.classes)}},
        value={"type": setting.type}, item={"type": "integer"})}


ANSWER_SCHEMA = json_object(**{name: _proposals(setting) for name, setting in SETTINGS.items()})


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", IMAGE_MARK.sub(" ", text)).casefold().split())


def flat(text: str) -> str:
    """Text without any spaces: text taken from a PDF lacks some that a person, or the VLM, sees."""
    return _norm(text).replace(" ", "")


def _headings(document: Document) -> List[str]:
    """The heading each line of the guideline stands under, by line number minus one."""
    out: List[str] = []
    heading = NO_HEADING
    for line in document.text.splitlines():
        if line.startswith("## "):
            heading = IMAGE_MARK.sub("", line[3:]).strip()
        out.append(heading)
    return out


def _where(units: List[str], document: Document, headings: List[str]) -> Tuple[str, str]:
    """(text, heading) of the first of these lines; images have neither."""
    lines = [int(u) for u in units if u.isascii() and u.isdigit() and 0 < int(u) <= len(headings)]
    return (document.text.splitlines()[lines[0] - 1], headings[lines[0] - 1]) if lines else ("", "")


def _problem(setting: Setting, p: _Proposal, item: Optional["Item"], labels: List[str]) -> str:
    """Why the pipeline cannot follow the proposal; empty if it can."""
    if item is None:
        return "There is no such note"
    if not p.classes or not set(p.classes) <= set(setting.classes):
        return "Pre-label has no such class for this rule"
    if item.unsure:
        return f"Unsure, a person decides: {item.unsure}"
    note = _norm(" ; ".join([item.meaning, *item.values]))
    if setting.type == "boolean":
        return "" if isinstance(p.value, bool) else "The value is not yes or no"
    if setting.type == "string":
        name = _norm(p.value) if isinstance(p.value, str) else ""
        if name not in labels:
            return "The name is not one of the guideline's labels"
        return "" if name in note or name in map(_norm, item.labels) else "The name is not in the note"
    out = _out_of_range(setting, p.value)
    if out:
        return out
    numbers = [float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", note)]
    return "" if float(p.value) in numbers else "The number is not in the note"


def _out_of_range(setting: Setting, value: Value) -> str:
    """Why a number setting cannot take ``value``; empty if it can."""
    if isinstance(value, (bool, str)):
        return "The value is not a number"
    if not setting.low <= value <= setting.high or (setting.type == "integer" and value != int(value)):
        whole = "whole numbers from " if setting.type == "integer" else ""
        return f"Pre-label can only do {whole}{setting.low:g} to {setting.high:g}"
    return ""


def hand_value(name: str, cls: str, value: Value) -> Value:
    """A value a person sets for one class, as the pipeline takes it. Raises ValueError saying why it cannot be."""
    setting = SETTINGS.get(name)
    if setting is None:
        raise ValueError(f"Pre-label has no setting {name!r}")
    if cls not in setting.classes:
        raise ValueError(f"The setting {name!r} is not for the class {cls!r}")
    if setting.type == "boolean":
        if not isinstance(value, bool):
            raise ValueError("The value is not yes or no")
        return value
    if setting.type == "string":
        if not isinstance(value, str) or not value.strip():
            raise ValueError("The name is empty")
        return value.strip()
    out = _out_of_range(setting, value)
    if out:
        raise ValueError(out)
    return int(value) if setting.type == "integer" else value


def check_answer(answer_json: str, reading: "Reading", document: Document) -> Understanding:
    """Turn the VLM's answer (ANSWER_SCHEMA) about the notes of ``reading`` into settings. Raises pydantic's
    ValidationError if it has another form."""
    answer = _Answer.model_validate_json(answer_json)
    labels = [_norm(label) for label in reading.labels]
    headings = _headings(document)

    def source(item: "Item") -> Dict[str, str]:
        quote = " … ".join(s.quote for s in item.sources if s.quote)
        return {"quote": quote, "section": _where([s.unit for s in item.sources], document, headings)[1]}

    not_applied: List[NotApplied] = []
    good: List[Applied] = []
    named: Set[int] = set()
    for name, setting in SETTINGS.items():
        for p in getattr(answer, name):
            item = reading.items[p.item - 1] if 0 < p.item <= len(reading.items) else None
            where = {**source(item), "item": p.item} if item else {"quote": "", "section": ""}
            named.add(p.item)
            problem = _problem(setting, p, item, labels)
            if problem:
                not_applied.append(NotApplied(rule=_describe(name, p.classes, p.value), reason=problem, **where))
            else:
                value = int(p.value) if setting.type == "integer" else p.value  # 3.0 is a valid JSON integer
                good.append(Applied(setting=name, classes=p.classes, value=value, **where))
    applied, clashes = _settle(good)
    rest = [NotApplied(rule=item.meaning, reason=f"Unsure, a person decides: {item.unsure}" if item.unsure else NO_SETTING,
                       item=n, **source(item)) for n, item in enumerate(reading.items, start=1) if n not in named]
    doubtful = []
    for p in reading.problems:
        quote, section = _where([p.unit], document, headings)
        doubtful.append(NotApplied(rule=f"Line {p.unit}: {p.what}" if p.unit else p.what, quote=quote, section=section,
                                   reason="The reading may have missed or made up something here: check the line"))
    return Understanding(applied=applied, not_applied=not_applied + clashes + rest + doubtful)


def _describe(name: str, classes: List[str], value: Value) -> str:
    return f"{', '.join(classes) or 'no class'}: {name} = {value}"


def _settle(good: List[Applied]) -> Tuple[List[Applied], List[NotApplied]]:
    """One value per setting and class. Where the guideline gives two, neither is used: code cannot know which counts."""
    values: Dict[Tuple[str, str], set] = {}
    for a in good:
        for c in a.classes:
            values.setdefault((a.setting, c), set()).add(a.value)
    applied: List[Applied] = []
    clashes: List[NotApplied] = []
    for a in good:
        clashing = [c for c in a.classes if len(values[a.setting, c]) > 1]
        if clashing:
            clashes.append(NotApplied(rule=_describe(a.setting, clashing, a.value),
                                      reason="The guideline gives different values for this", quote=a.quote,
                                      section=a.section, item=a.item))
        keep = a.model_copy(update={"classes": [c for c in dict.fromkeys(a.classes) if c not in clashing]})
        # Two notes that agree are both shown; only the same proposal twice is listed once.
        if keep.classes and keep not in applied:
            applied.append(keep)
    return applied, clashes
