"""Guideline (.docx) -> pre-label settings. Gemini is replaced by canned answers: this tests the code, not the VLM."""

from __future__ import annotations

import io
import json
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app.config.settings import AppSettings
from app.core.exceptions import ConfigurationError, InferenceError
from app.guideline import document as document_module
from app.guideline.document import Document, read_docx
from app.guideline.settings import SETTINGS, check_answer
from app.guideline.vlm import gemini_client, read_guideline

FIXTURES = Path(__file__).parent / "fixtures" / "guideline"
VEHICLES = ["car", "truck", "bus"]
NO_CONES = "Không gán cọc tiêu giao thông."


def rule(classes, value, quote):
    return {"classes": classes, "value": value, "quote": quote}


def answer(**settings):
    return json.dumps({**{name: [] for name in SETTINGS}, "not_applied": [], **settings})


def canned(barrier_m, gap, not_applied=()):
    """What a VLM that reads correctly answers for the simulated guidelines."""
    return answer(
        max_distance_m=[rule([c], 50, f"{name} | {what} | đến 50 m") for c, name, what in (
            ("car", "Car", "Xe con, SUV, xe van chở người"), ("truck", "Truck", "Xe tải, xe bán tải, đầu kéo"),
            ("bus", "Bus", "Xe buýt, xe khách"))] + [rule(["barrier"], barrier_m, f"đặt trên đường | đến {barrier_m} m")],
        max_gap_frames=[rule(["car"], gap, f"Xe con mất dấu tối đa {gap} frame rồi hiện lại")],
        label_name=[rule(["motorcycle", "bicycle"], "Two_wheels", "Two_wheels | Xe máy, xe đạp")],
        skip=[rule(["traffic_cone"], True, NO_CONES)],
        rider_in_box=[rule(["motorcycle", "bicycle"], True, "một hộp gồm cả xe và người trên xe")],
        not_applied=list(not_applied),
    )


class FakeGemini:
    """Gives the next item per request; an exception is raised."""

    def __init__(self, *items):
        self.items, self.requests = list(items), []
        self.interactions = SimpleNamespace(create=self._create)

    def _create(self, **request):
        self.requests.append(request)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(status="completed", output_text=item, usage=None)


def values(understanding):
    return {(a.setting, c): a.value for a in understanding.applied for c in a.classes}


class SimulatedGuidelineTests(unittest.TestCase):
    def _read(self, name, reply):
        client = FakeGemini(reply)
        return read_guideline(read_docx((FIXTURES / name).read_bytes()), client), client

    def test_v1_and_v2_differ_only_where_the_guideline_changed(self) -> None:
        worker = {"rule": "Công nhân có lớp riêng", "reason": "Không có lớp này",
                  "quote": "Công nhân công trường gán lớp riêng Worker"}
        v1, _ = self._read("v1.docx", canned(30, 2))
        v2, _ = self._read("v2.docx", canned(40, 3, [worker]))
        common = {
            **{("max_distance_m", c): 50 for c in VEHICLES}, ("skip", "traffic_cone"): True,
            **{("label_name", c): "Two_wheels" for c in ("motorcycle", "bicycle")},
            **{("rider_in_box", c): True for c in ("motorcycle", "bicycle")}}
        self.assertEqual(values(v1), {**common, ("max_distance_m", "barrier"): 30, ("max_gap_frames", "car"): 2})
        self.assertEqual(values(v2), {**common, ("max_distance_m", "barrier"): 40, ("max_gap_frames", "car"): 3})
        self.assertEqual(v1.not_applied, [])
        self.assertEqual([n.model_dump() for n in v2.not_applied], [{**worker, "section": "1. Các lớp và khoảng cách"}])

    def test_every_rule_names_its_section_and_the_silent_ones_are_listed(self) -> None:
        v2, _ = self._read("v2.docx", canned(40, 3))
        sections = {a.setting: a.section for a in v2.applied}
        self.assertEqual((sections["max_distance_m"], sections["max_gap_frames"]),
                         ("1. Các lớp và khoảng cách", "2. Vật bị che"))
        self.assertEqual(v2.silent_sections, ["Guideline giả lập, bản 2", "3. Cách vẽ hộp"])
        box = {"rule": "Hộp ôm sát", "reason": "Không có thông số", "quote": "Hộp ôm sát vật"}
        made_up = {"rule": "x", "reason": "y", "quote": "câu không có trong tài liệu"}
        v2, _ = self._read("v2.docx", canned(40, 3, [box, made_up]))
        self.assertEqual([n.section for n in v2.not_applied], ["3. Cách vẽ hộp", ""])
        self.assertEqual(v2.silent_sections, ["Guideline giả lập, bản 2"])

    def test_an_answer_for_the_old_version_is_not_believed(self) -> None:
        v2, _ = self._read("v2.docx", canned(30, 2))
        self.assertNotIn(("max_distance_m", "barrier"), values(v2))
        self.assertNotIn(("max_gap_frames", "car"), values(v2))
        self.assertEqual({n.reason for n in v2.not_applied}, {"The quoted sentence is not in the text of the guideline"})

    def test_the_whole_guideline_and_its_image_are_sent(self) -> None:
        _, client = self._read("v2.docx", canned(40, 3))
        request = client.requests[0]
        self.assertFalse(request["store"])
        self.assertEqual([p["type"] for p in request["input"]], ["text", "text", "image", "text"])
        text = "".join(p.get("text", "") for p in request["input"])
        for line in ("Two_wheels", "đến 40 m", "Xe tải khuất ngắn thì giữ hộp.", "đáy hộp chạm mặt đường", *SETTINGS):
            self.assertIn(line, text)


class CheckAnswerTests(unittest.TestCase):
    doc = Document(text="Barrier | đến 40 m\nXe con: tối đa 3 frame\nXe: 2,5 m\nGiữ hộp 10 frame\nBarrier đến 30 m\n"
                        "Khuất 3 giây thì giữ hộp", images={}, warnings=[])

    def _check(self, **settings):
        return check_answer(answer(**settings), self.doc)

    def _refused(self, setting, item, reason):
        result = self._check(**{setting: [item]})
        self.assertEqual(result.applied, [])
        self.assertEqual(len(result.not_applied), 1)
        self.assertIn(reason, result.not_applied[0].reason)

    def test_spacing_case_and_decimal_comma_do_not_matter(self) -> None:
        result = self._check(max_distance_m=[rule(["barrier"], 40, "barrier |  ĐẾN 40 m"), rule(["car"], 2.5, "Xe: 2,5 m")])
        self.assertEqual(values(result), {("max_distance_m", "barrier"): 40, ("max_distance_m", "car"): 2.5})

    def test_what_the_pipeline_or_the_text_does_not_support_is_not_applied(self) -> None:
        self._refused("max_gap_frames", rule(["car"], 10, "Giữ hộp 10 frame"), "whole numbers from 0 to 6")
        self._refused("max_gap_frames", rule(["car"], 2.5, "Xe: 2,5 m"), "whole numbers")
        self._refused("max_gap_frames", rule(["car"], 6, "Khuất 3 giây thì giữ hộp"), "number is not in the quoted")
        self._refused("max_distance_m", rule(["barrier"], 35, "Barrier | đến 40 m"), "number is not in the quoted")
        self._refused("max_distance_m", rule(["barrier"], 40, "đến 40 mét"), "not in the text")
        self._refused("max_distance_m", rule(["barrier"], 40, " "), "not in the text")
        self._refused("max_distance_m", rule(["car"], 40, "Barrier | đến 40 m\nXe con"), "not in the text")
        self._refused("max_distance_m", rule(["barrier"], float("nan"), "Barrier | đến 40 m"), "can only do 1 to 60")
        self._refused("max_distance_m", rule(["barrier"], "40", "Barrier | đến 40 m"), "not a number")
        self._refused("max_distance_m", rule(["worker"], 40, "Barrier | đến 40 m"), "no such class")
        self._refused("max_distance_m", rule([], 40, "Barrier | đến 40 m"), "no such class")
        self._refused("rider_in_box", rule(["car"], True, "Xe con"), "no such class")
        self._refused("skip", rule(["barrier"], 1, "Barrier"), "not yes or no")
        self._refused("label_name", rule(["barrier"], "Fence", "Barrier"), "class name is not")

    def test_the_limits_themselves_are_allowed(self) -> None:
        doc = Document(text="1 m, 60 m\n0 frame, 6 frame", images={}, warnings=[])
        for setting, quote, allowed in (("max_distance_m", "1 m, 60 m", (1, 60)),
                                        ("max_gap_frames", "0 frame, 6 frame", (0, 6.0))):
            for value in allowed:
                with self.subTest(setting=setting, value=value):
                    [a] = check_answer(answer(**{setting: [rule(["car"], value, quote)]}), doc).applied
                    self.assertEqual((a.value, type(a.value)), (value, int))

    def test_two_values_for_one_class_are_both_left_out(self) -> None:
        result = self._check(max_distance_m=[rule(["barrier", "car"], 40, "Barrier | đến 40 m"),
                                             rule(["barrier"], 30, "Barrier đến 30 m")])
        self.assertEqual(values(result), {("max_distance_m", "car"): 40})
        self.assertEqual([n.rule for n in result.not_applied],
                         ["barrier: max_distance_m = 40", "barrier: max_distance_m = 30"])

    def test_silent_sections(self) -> None:
        doc = Document(text="mở đầu\n## A\nBarrier 40 m\n## Nhóm\n## Lưu ý\nx\n## Lưu ý\nBarrier: 40 m\n## Car 50 m\ny",
                       images={}, warnings=[])

        def silent(*quotes):
            return check_answer(answer(not_applied=[{"rule": "", "reason": "", "quote": q} for q in quotes]), doc).silent_sections
        # "Nhóm" has nothing under it; two sections of one name are told apart; a heading can be the rule itself.
        self.assertEqual(silent(), ["(before the first heading)", "A", "Lưu ý", "Lưu ý", "Car 50 m"])
        self.assertEqual(silent("mở đầu", "Barrier: 40 m", "Car 50 m"), ["A", "Lưu ý"])
        # A word found in many sections counts for one of them only; an empty quote for none.
        self.assertEqual(silent("Barrier", ""), ["(before the first heading)", "Lưu ý", "Lưu ý", "Car 50 m"])
        # A rule said twice is applied once, but both places were read.
        twice = check_answer(answer(max_distance_m=[rule(["barrier"], 40, "Barrier 40 m"), rule(["barrier"], 40, "Barrier: 40 m")]), doc)
        self.assertEqual((len(twice.applied), twice.silent_sections), (1, ["(before the first heading)", "Lưu ý", "Car 50 m"]))

    def test_the_same_rule_twice_is_listed_once(self) -> None:
        item = rule(["barrier"], 40, "Barrier | đến 40 m")
        self.assertEqual(len(self._check(max_distance_m=[item, item]).applied), 1)


class GeminiTests(unittest.TestCase):
    doc = Document(text="Barrier | đến 40 m", images={}, warnings=[])
    good = answer(max_distance_m=[rule(["barrier"], 40, "Barrier | đến 40 m")])

    def test_a_failed_or_malformed_answer_is_asked_again_once(self) -> None:
        for first in (TimeoutError("secret text"), "not json", "[]", "{}", ""):
            with self.subTest(first=first):
                client = FakeGemini(first, self.good)
                self.assertEqual(len(read_guideline(self.doc, client).applied), 1)
                self.assertEqual(len(client.requests), 2)

    def test_two_failures_are_an_error_without_the_request_text(self) -> None:
        with self.assertRaises(InferenceError) as ctx:
            read_guideline(self.doc, FakeGemini(TimeoutError("secret"), TimeoutError("secret"), self.good))
        self.assertIn("TimeoutError", str(ctx.exception))
        self.assertNotIn("secret", str(ctx.exception))

    def test_a_missing_key_is_an_error_and_the_key_is_never_shown(self) -> None:
        with self.assertRaisesRegex(ConfigurationError, "GEMINI_API_KEY"):
            gemini_client("")
        settings = AppSettings(gemini_api_key="k-123456")
        self.assertNotIn("123456", repr(settings) + json.dumps(settings.to_public_dict()))

    def test_text_that_looks_like_an_image_mark_is_sent_as_text(self) -> None:
        client = FakeGemini(answer())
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
