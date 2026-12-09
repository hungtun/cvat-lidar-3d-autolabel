"""The pre-label settings a guideline may change, and the check of what the VLM says about them.

The VLM proposes, code checks: the class and the value must be ones the pipeline can handle, and the quoted sentence
must be in the guideline and contain the value. Whatever fails is listed as not applied, with the reason.

A new setting is one entry in SETTINGS plus the pipeline code that follows it.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr, create_model

from app.guideline.document import IMAGE_MARK, Document
from app.modules.lidar_3d.nuscenes_profile import NUSC_DET_CLASSES

Value = Union[StrictBool, StrictInt, StrictFloat, StrictStr]
TWO_WHEELERS = ("motorcycle", "bicycle")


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


class NotApplied(Record):
    rule: str
    reason: str
    quote: str
    section: str = ""  # as in Applied; empty if the quote is not in the text


class _Proposal(Record):
    classes: List[str]
    value: Value
    quote: str


_Answer = create_model("_Answer", __base__=Record, not_applied=(List[NotApplied], ...),
                       **{name: (List[_Proposal], ...) for name in SETTINGS})


class Understanding(Record):
    """What pre-label will follow, and what is left to the annotators."""

    applied: List[Applied]
    not_applied: List[NotApplied]
    silent_sections: List[str] = []  # headings of sections no rule was quoted from: a person should look at them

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
        value={"type": setting.type}, quote={"type": "string"})}


ANSWER_SCHEMA = json_object(
    **{name: _proposals(setting) for name, setting in SETTINGS.items()},
    not_applied={"type": "array", "items": json_object(
        rule={"type": "string"}, reason={"type": "string"}, quote={"type": "string"})},
)


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", IMAGE_MARK.sub(" ", text)).casefold().split())


def flat(text: str) -> str:
    """Text without any spaces: text taken from a PDF lacks some that a person, or the VLM, sees."""
    return _norm(text).replace(" ", "")


def _sections(document: Document) -> List[Tuple[str, List[str]]]:
    """(heading, lines with the heading first) for each part of the guideline that has something under its heading."""
    out: List[Tuple[str, List[str]]] = [("(before the first heading)", [""])]
    for line in document.text.splitlines():
        if line.startswith("## "):
            out.append((IMAGE_MARK.sub("", line[3:]).strip(), [flat(line[3:])]))
        else:
            out[-1][1].append(flat(line))
    return [(heading, lines) for heading, lines in out if len(lines) > 1]


def _source(quote: str, sections: List[Tuple[str, List[str]]]) -> Optional[int]:
    """Index of the first section that holds the quote. Only the first: a short quote found in many sections must not
    make them all look read."""
    wanted = flat(quote)
    return next((i for i, (_h, lines) in enumerate(sections) if wanted and any(wanted in line for line in lines)), None)


def _problem(setting: Setting, p: _Proposal, lines: List[str]) -> str:
    """Why the pipeline cannot follow the proposal; empty if it can."""
    if not p.classes or not set(p.classes) <= set(setting.classes):
        return "Pre-label has no such class for this rule"
    quote = _norm(p.quote)
    if not quote or not any(flat(quote) in line for line in lines):  # in one line: a number next door is another rule's
        return "The quoted sentence is not in the text of the guideline"
    if setting.type == "boolean":
        return "" if isinstance(p.value, bool) else "The value is not yes or no"
    if setting.type == "string":
        name = _norm(p.value) if isinstance(p.value, str) else ""
        return "" if name and name in quote else "The class name is not in the quoted sentence"
    if isinstance(p.value, (bool, str)):
        return "The value is not a number"
    if not setting.low <= p.value <= setting.high or (setting.type == "integer" and p.value != int(p.value)):
        whole = "whole numbers from " if setting.type == "integer" else ""
        return f"Pre-label can only do {whole}{setting.low:g} to {setting.high:g}"
    numbers = [float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", quote)]
    return "" if float(p.value) in numbers else "The number is not in the quoted sentence"


def check_answer(answer_json: str, document: Document) -> Understanding:
    """Turn the VLM's answer (ANSWER_SCHEMA) into settings. Raises pydantic's ValidationError if it has another form."""
    answer = _Answer.model_validate_json(answer_json)
    lines = [flat(line) for line in document.text.splitlines()]
    not_applied = list(answer.not_applied)
    good: List[Applied] = []
    for name, setting in SETTINGS.items():
        for p in getattr(answer, name):
            problem = _problem(setting, p, lines)
            if problem:
                not_applied.append(NotApplied(rule=_describe(name, p.classes, p.value), reason=problem, quote=p.quote))
            else:
                value = int(p.value) if setting.type == "integer" else p.value  # 3.0 is a valid JSON integer
                good.append(Applied(setting=name, classes=p.classes, value=value, quote=p.quote))
    applied, clashes = _settle(good)
    sections = _sections(document)

    def with_section(item: Any) -> Any:
        i = _source(item.quote, sections)
        return item if i is None else item.model_copy(update={"section": sections[i][0]})

    proposals = [p for name in SETTINGS for p in getattr(answer, name)]
    quoted = {_source(p.quote, sections) for p in [*proposals, *answer.not_applied]}
    return Understanding(
        applied=[with_section(a) for a in applied],
        not_applied=[with_section(n) for n in not_applied + clashes],
        silent_sections=[heading for i, (heading, _lines) in enumerate(sections) if i not in quoted],
    )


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
    done: set = set()
    for a in good:
        clashing = [c for c in a.classes if len(values[a.setting, c]) > 1]
        if clashing:
            clashes.append(NotApplied(rule=_describe(a.setting, clashing, a.value),
                                      reason="The guideline gives different values for this", quote=a.quote))
        fresh = [c for c in dict.fromkeys(a.classes) if c not in clashing and (a.setting, c) not in done]
        done.update((a.setting, c) for c in fresh)
        if fresh:
            applied.append(a.model_copy(update={"classes": fresh}))
    return applied, clashes
