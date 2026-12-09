"""Guideline (.docx) -> pre-label settings. Gemini is replaced by canned answers: this tests the code, not the VLM."""

from __future__ import annotations

import io
import json
import re
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app.config.settings import AppSettings
from app.core.exceptions import ConfigurationError, InferenceError
from app.guideline import document as document_module
from app.guideline.document import Document, read_docx
from app.guideline.reading import Problem, Reading
from app.guideline.settings import NO_SETTING, SETTINGS, check_answer, flat
from app.guideline.vlm import gemini_client, read_guideline

FIXTURES = Path(__file__).parent / "fixtures" / "guideline"
VEHICLES = ["car", "truck", "bus"]
LABELS = ["Car", "Truck", "Bus", "Pedestrian", "Two_wheels", "Barrier"]  # of the simulated guidelines
IMAGE = r"\[image \w+\.\w+\]"


def rule(classes, value, item):
    return {"classes": classes, "value": value, "item": item}


def answer(**settings):
    return json.dumps({**{name: [] for name in SETTINGS}, **settings})


def sent_text(request):
    """What follows the prompt in a request."""
    return "".join(p["text"] for p in request["input"][1:] if p["type"] == "text")


def read_perfectly(request):
    """What a VLM that reads correctly answers to the reading question: a note for each line, which it quotes whole.
    An image goes with the line before it; a heading without a number of its own is set aside."""
    items, aside = [], []
    for line in sent_text(request).splitlines():
        unit, text = re.match(r"\[(\d+)\] ?(.*)", line).groups()
        images = [{"unit": a, "quote": ""} for a in re.findall(rf"\[(A\d+)\] {IMAGE}", text)]
        words = re.sub(rf"(\[A\d+\] )?{IMAGE}", "", text).strip()
        body = re.sub(r"^(## |- )?(\d+\. )?", "", words)
        if not words:
            items[-1]["sources"] += images
        elif words.startswith("## ") and not re.search(r"\d", body):
            aside.append({"unit": unit, "reason": "Tiêu đề"})
        else:
            items.append({"sources": [{"unit": unit, "quote": words}, *images], "labels": [], "meaning": body,
                          "values": [], "unsure": ""})
    return json.dumps({"labels": LABELS, "items": items, "set_aside": aside})


def settings_from(**settings):
    """The answer to the settings question. Each rule is (classes, value, words of the note that says it); the
    number of that note is looked up, or 0 if no note has the words."""
    def reply(request):
        notes = [json.loads(line) for line in sent_text(request).splitlines()]

        def number(words):
            return next((n["item"] for n in notes if flat(words) in flat(n["meaning"])), 0)
        return answer(**{name: [rule(c, v, number(w)) for c, v, w in rules] for name, rules in settings.items()})
    return reply


def canned(barrier_m, gap):
    """What a VLM that reads correctly answers for the simulated guidelines: the reading, then the settings."""
    rows = [("car", 50, "Car |"), ("truck", 50, "Truck |"), ("bus", 50, "Bus |"), ("pedestrian", 40, "Pedestrian |")]
    return [read_perfectly, settings_from(
        max_distance_m=[([c], m, w) for c, m, w in rows] + [(["motorcycle", "bicycle"], 40, "Two_wheels |"),
                                                           (["barrier"], barrier_m, "đặt trên đường |")],
        max_gap_frames=[(["car"], gap, "Xe con mất dấu tối đa")],
        label_name=[(["motorcycle", "bicycle"], "Two_wheels", "Two_wheels |")],
        skip=[(["traffic_cone"], True, "Không gán cọc tiêu giao thông.")],
        rider_in_box=[(["motorcycle", "bicycle"], True, "một hộp gồm cả xe và người trên xe")],
    )]


class FakeGemini:
    """Gives the next item per request: text as the answer, a function of the request gives the answer, an exception
    is raised."""

    def __init__(self, *items):
        self.items, self.requests = list(items), []
        self.interactions = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(request)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(status="completed", output_text=item(request) if callable(item) else item, usage=None)


def values(understanding):
    return {(a.setting, c): a.value for a in understanding.applied for c in a.classes}


class SimulatedGuidelineTests(unittest.TestCase):
    def _read(self, name, replies):
        client = FakeGemini(*replies)
        return read_guideline(read_docx((FIXTURES / name).read_bytes()), client), client

    def test_v1_and_v2_differ_only_where_the_guideline_changed(self) -> None:
        v1, _ = self._read("v1.docx", canned(30, 2))
        v2, _ = self._read("v2.docx", canned(40, 3))
        common = {
            **{("max_distance_m", c): 50 for c in VEHICLES}, ("skip", "traffic_cone"): True,
            **{("max_distance_m", c): 40 for c in ("pedestrian", "motorcycle", "bicycle")},
            **{("label_name", c): "Two_wheels" for c in ("motorcycle", "bicycle")},
            **{("rider_in_box", c): True for c in ("motorcycle", "bicycle")}}
        self.assertEqual(values(v1), {**common, ("max_distance_m", "barrier"): 30, ("max_gap_frames", "car"): 2})
        self.assertEqual(values(v2), {**common, ("max_distance_m", "barrier"): 40, ("max_gap_frames", "car"): 3})
        self.assertEqual({n.reason for n in v1.not_applied + v2.not_applied}, {NO_SETTING})
        start = ["Tài liệu giả lập để kiểm tra phần mềm, không dùng để gán nhãn thật.", "Lớp | Gồm những vật nào | Phạm vi",
                 "Ví dụ rào chắn tạm:"]
        self.assertEqual([n.rule for n in v1.not_applied],
                         ["Guideline giả lập, bản 1", *start, "Hộp ôm sát vật, đáy hộp chạm mặt đường."])
        self.assertEqual([(n.rule, n.section) for n in v2.not_applied], [
            ("Guideline giả lập, bản 2", "Guideline giả lập, bản 2"), (start[0], "Guideline giả lập, bản 2"),
            *[(r, "1. Các lớp và khoảng cách") for r in start[1:]],
            ("Công nhân công trường gán lớp riêng Worker, không gán Pedestrian.", "1. Các lớp và khoảng cách"),
            ("Xe tải khuất ngắn thì giữ hộp.", "2. Vật bị che"),
            ("Hộp ôm sát vật, đáy hộp chạm mặt đường.", "3. Cách vẽ hộp")])

    def test_every_setting_names_its_line_and_section(self) -> None:
        v2, _ = self._read("v2.docx", canned(40, 3))
        where = {(a.setting, tuple(a.classes)): (a.quote, a.section) for a in v2.applied}
        self.assertEqual(where["max_distance_m", ("barrier",)],
                         ("Barrier | Rào chắn tạm đặt trên đường | đến 40 m", "1. Các lớp và khoảng cách"))
        self.assertEqual(where["max_gap_frames", ("car",)][1], "2. Vật bị che")

    def test_an_answer_for_the_old_version_is_not_believed(self) -> None:
        v2, _ = self._read("v2.docx", canned(30, 2))
        self.assertNotIn(("max_distance_m", "barrier"), values(v2))
        self.assertNotIn(("max_gap_frames", "car"), values(v2))
        refused = {n.rule: n.reason for n in v2.not_applied if n.reason != NO_SETTING}
        self.assertEqual(refused, {"barrier: max_distance_m = 30": "The number is not in the note",
                                   "car: max_gap_frames = 2": "The number is not in the note"})

    def test_the_whole_guideline_and_its_image_are_read_and_only_the_notes_are_sent_for_the_settings(self) -> None:
        _, client = self._read("v2.docx", canned(40, 3))
        reading, settings = client.requests
        self.assertFalse(reading["store"] or settings["store"])
        self.assertEqual([p["type"] for p in reading["input"]], ["text", "text", "image", "text"])
        for line in ("[5] Car |", "đến 40 m", "Xe tải khuất ngắn thì giữ hộp.", "đáy hộp chạm mặt đường"):
            self.assertIn(line, sent_text(reading))
        self.assertEqual([p["type"] for p in settings["input"]], ["text", "text"])
        self.assertIn("The guideline's labels: Car, Truck, Bus, Pedestrian, Two_wheels, Barrier.", settings["input"][0]["text"])
        for name in SETTINGS:
            self.assertIn(name, settings["input"][0]["text"])
        self.assertIn('{"item": 4, "labels": [], "meaning": "Car | Xe con, SUV, xe van chở người | đến 50 m"',
                      sent_text(settings))


def note(meaning, values=(), unsure=""):
    return {"sources": [], "labels": [], "meaning": meaning, "values": list(values), "unsure": unsure}


class CheckAnswerTests(unittest.TestCase):
    lines = ["## Khoảng cách", "Barrier | đến 40 m", "Xe con: tối đa 3 frame", "Xe: 2,5 m", "Giữ hộp 10 frame",
             "Barrier đến 30 m", "Khuất 3 giây thì giữ hộp", "Xe máy 40 m", "Hình [image 0123456789ab.png]"]
    doc = Document(text="\n".join(lines), images={"0123456789ab.png": b"png"}, warnings=[])
    reading = Reading(labels=["Barrier", "Xe con"], set_aside=[{"unit": "1", "reason": "Tiêu đề"}], items=[
        {**note(text, ["≤ 40 m"] if n == 2 else []), "sources": [{"unit": str(n), "quote": text}]}
        for n, text in enumerate(lines[1:-2], start=2)]
        + [{**note("Xe máy 40 m", unsure="Không rõ là xe máy hay xe đạp"), "sources": [{"unit": "8", "quote": "Xe máy 40 m"}]},
           {**note("Hình xe"), "sources": [{"unit": "A1", "quote": ""}]}])

    def _check(self, reading=None, **settings):
        return check_answer(answer(**settings), reading or self.reading, self.doc)

    def _refused(self, setting, proposal, reason):
        result = self._check(**{setting: [proposal]})
        self.assertEqual(result.applied, [])
        self.assertIn(reason, result.not_applied[0].reason)

    def test_spacing_case_and_decimal_comma_do_not_matter(self) -> None:
        result = self._check(max_distance_m=[rule(["barrier"], 40, 1), rule(["car"], 2.5, 3)])
        self.assertEqual(values(result), {("max_distance_m", "barrier"): 40, ("max_distance_m", "car"): 2.5})

    def test_what_the_pipeline_or_the_note_does_not_support_is_not_applied(self) -> None:
        self._refused("max_gap_frames", rule(["car"], 10, 4), "whole numbers from 0 to 6")
        self._refused("max_gap_frames", rule(["car"], 2.5, 3), "whole numbers")
        self._refused("max_gap_frames", rule(["car"], 6, 6), "number is not in the note")
        self._refused("max_distance_m", rule(["barrier"], 35, 1), "number is not in the note")
        self._refused("max_distance_m", rule(["barrier"], 40, 2), "number is not in the note")
        for missing in (0, -1, 99):
            self._refused("max_distance_m", rule(["barrier"], 40, missing), "no such note")
        self._refused("max_distance_m", rule(["barrier"], float("nan"), 1), "can only do 1 to 60")
        self._refused("max_distance_m", rule(["barrier"], "40", 1), "not a number")
        self._refused("max_distance_m", rule(["worker"], 40, 1), "no such class")
        self._refused("max_distance_m", rule([], 40, 1), "no such class")
        self._refused("max_distance_m", rule(["motorcycle"], 40, 7), "Unsure, a person decides: Không rõ là xe máy")
        self._refused("rider_in_box", rule(["car"], True, 2), "no such class")
        self._refused("skip", rule(["barrier"], 1, 1), "not yes or no")
        self._refused("label_name", rule(["barrier"], "Fence", 1), "not one of the guideline's labels")
        self._refused("label_name", rule(["car"], "Xe con", 1), "name is not in the note")

    def test_the_limits_themselves_are_allowed(self) -> None:
        reading = Reading(labels=[], set_aside=[], items=[note("1 m, 60 m"), note("0 frame, 6 frame")])
        for setting, item, allowed in (("max_distance_m", 1, (1, 60)), ("max_gap_frames", 2, (0, 6.0))):
            for value in allowed:
                with self.subTest(setting=setting, value=value):
                    [a] = self._check(reading, **{setting: [rule(["car"], value, item)]}).applied
                    self.assertEqual((a.value, type(a.value)), (value, int))

    def test_two_values_for_one_class_are_both_left_out(self) -> None:
        result = self._check(max_distance_m=[rule(["barrier", "car"], 40, 1), rule(["barrier"], 30, 5)])
        self.assertEqual(values(result), {("max_distance_m", "car"): 40})
        self.assertEqual([n.rule for n in result.not_applied[:2]],
                         ["barrier: max_distance_m = 40", "barrier: max_distance_m = 30"])

    def test_every_note_is_applied_or_listed_once_with_where_it_stands(self) -> None:
        reading = self.reading.model_copy(update={"problems": [Problem(unit="5", what='in no quote: "frame"'),
                                                               Problem(unit="", what="no line is given for: x")]})
        result = self._check(reading, max_distance_m=[rule(["barrier"], 40, 1)], max_gap_frames=[rule(["car"], 10, 2)])
        [a] = result.applied
        self.assertEqual((a.quote, a.section), ("Barrier | đến 40 m", "Khoảng cách"))
        self.assertEqual([(n.rule, n.reason, n.quote) for n in result.not_applied], [
            ("car: max_gap_frames = 10", "Pre-label can only do whole numbers from 0 to 6", "Xe con: tối đa 3 frame"),
            *[(text, NO_SETTING, text) for text in self.lines[3:7]],
            ("Xe máy 40 m", "Unsure, a person decides: Không rõ là xe máy hay xe đạp", "Xe máy 40 m"),
            ("Hình xe", NO_SETTING, ""),
            ('Line 5: in no quote: "frame"', "The reading may have missed or made up something here: check the line",
             "Giữ hộp 10 frame"),
            ("no line is given for: x", "The reading may have missed or made up something here: check the line", "")])
        self.assertEqual({n.section for n in result.not_applied}, {"Khoảng cách", ""})

    def test_the_same_rule_twice_is_listed_once_and_two_notes_that_agree_both(self) -> None:
        proposal = rule(["barrier"], 40, 1)
        result = self._check(max_distance_m=[proposal, proposal])
        self.assertEqual((len(result.applied), len(result.not_applied)), (1, len(self.reading.items) - 1))
        reading = Reading(labels=[], set_aside=[], items=[
            {**note(text), "sources": [{"unit": f"A{n}", "quote": text}]}
            for n, text in enumerate(["Barrier 40 m", "Rào chắn đến 40 m"], start=1)])
        result = self._check(reading, max_distance_m=[proposal, rule(["barrier"], 40, 2)])
        self.assertEqual([a.quote for a in result.applied], ["Barrier 40 m", "Rào chắn đến 40 m"])
        self.assertEqual(result.not_applied, [])


class GeminiTests(unittest.TestCase):
    doc = Document(text="Barrier | đến 40 m", images={}, warnings=[])
    good = answer(max_distance_m=[rule(["barrier"], 40, 1)])

    def test_a_failed_or_malformed_answer_is_asked_again_once(self) -> None:
        for first in (TimeoutError("secret text"), "not json", "[]", "{}", ""):
            with self.subTest(first=first):
                client = FakeGemini(read_perfectly, first, self.good)
                self.assertEqual(len(read_guideline(self.doc, client).applied), 1)
                self.assertEqual(len(client.requests), 3)

    def test_two_failures_are_an_error_without_the_request_text(self) -> None:
        for before in ([], [read_perfectly]):
            with self.subTest(before=before), self.assertRaises(InferenceError) as ctx:
                read_guideline(self.doc, FakeGemini(*before, TimeoutError("secret"), TimeoutError("secret"), self.good))
            self.assertIn("TimeoutError", str(ctx.exception))
            self.assertNotIn("secret", str(ctx.exception))

    def test_a_missing_key_is_an_error_and_the_key_is_never_shown(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "GEMINI_API_KEY"):
            gemini_client("")
        settings = AppSettings(gemini_api_key="k-123456")
        self.assertNotIn("123456", repr(settings) + json.dumps(settings.to_public_dict()))

    def test_text_that_looks_like_an_image_mark_is_sent_as_text(self) -> None:
        client = FakeGemini(read_perfectly, answer())
        read_guideline(Document(text="[image 0123456789ab.png] x", images={}, warnings=[]), client)
        self.assertEqual([p["type"] for p in client.requests[0]["input"]], ["text", "text"])


def _p(text="", style="", extra=""):
    props = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{props}<w:r><w:t>{text}</w:t></w:r>{extra}</w:p>"


def _docx(body, media=None, xml=""):
    rels = "".join(f'<Relationship Id="rId{i}" Target="media/{name}"/>' for i, name in enumerate(media or {}, start=1))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", (
            f'{xml}<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f"<w:body>{body}</w:body></w:document>"))
        z.writestr("word/styles.xml", (
            '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:style w:styleId="u1"><w:name w:val="heading 1"/></w:style></w:styles>'))
        z.writestr("word/_rels/document.xml.rels", f"<Relationships>{rels}</Relationships>")
        for name, data in (media or {}).items():
            z.writestr(f"word/media/{name}", data)
    return buf.getvalue()


def _picture(rel_id):
    return f'<w:r><w:drawing><a:blip r:embed="{rel_id}"/></w:drawing></w:r>'


class ReadDocxTests(unittest.TestCase):
    def test_a_cell_merged_downwards_is_repeated_in_each_row(self) -> None:
        def cell(text, merge=""):
            return f"<w:tc><w:tcPr>{merge}</w:tcPr>{_p(text)}</w:tc>"
        table = ("<w:tbl><w:tr>" + cell("Xe, đến 50 m", '<w:vMerge w:val="restart"/>') + cell("car") + "</w:tr><w:tr>"
                 + cell("", "<w:vMerge/>") + cell("truck") + "</w:tr></w:tbl>")
        self.assertEqual(read_docx(_docx(_p("1. Lớp", "u1") + table)).text,
                         "## 1. Lớp\nXe, đến 50 m | car\nXe, đến 50 m | truck")

    def test_what_cannot_be_read_gives_a_warning(self) -> None:
        text_box = "<w:r><w:drawing><w:txbxContent>" + _p("khung") + "</w:txbxContent></w:drawing></w:r>"
        doc = read_docx(_docx(
            _p("a", extra=text_box) + _p("b", extra='<w:r><w:footnoteReference w:id="2"/></w:r>')
            + _p("c", extra=_picture("rId1")) + _p("d", extra=_picture("rId9")), {"image1.emf": b"EMF"}))
        self.assertEqual((doc.text, doc.images), ("a\nb\nc\nd", {}))
        for part in ("5 characters", "footnotes", "image1.emf", "missing image rId9", "drawing without a picture"):
            self.assertTrue(any(part in w for w in doc.warnings), part)

    def test_a_guideline_without_headings_gives_a_warning(self) -> None:
        self.assertTrue(any("No headings" in w for w in read_docx(_docx(_p("a"))).warnings))
        self.assertEqual(read_docx(_docx(_p("1. A", "u1") + _p("a"))).warnings, [])

    def test_unusable_files_are_refused(self) -> None:
        bad_span = f'<w:tbl><w:tr><w:tc><w:tcPr><w:gridSpan w:val="x"/></w:tcPr>{_p("a")}</w:tc></w:tr></w:tbl>'
        bad_encoding = _docx(_p("a"), xml='<?xml version="1.0" encoding="UTF-es"?>')
        for data in (b"%PDF-1.7", b"", _docx(_p("a"))[:200], _docx("<w:p>"), _docx(""), _docx(bad_span), bad_encoding):
            with self.subTest(data=data[:10]), self.assertRaises(ConfigurationError):
                read_docx(data)

    def test_a_file_that_unpacks_too_large_is_refused(self) -> None:
        for limit in ("MAX_UNPACKED_BYTES", "MAX_XML_BYTES"):
            with self.subTest(limit), mock.patch.object(document_module, limit, 1000), \
                    self.assertRaisesRegex(ConfigurationError, "too large"):
                read_docx(_docx(_p("a" * 5000)))


if __name__ == "__main__":
    unittest.main()
