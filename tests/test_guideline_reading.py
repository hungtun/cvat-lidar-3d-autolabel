"""Reading every line of a guideline. Gemini is replaced by canned answers: this tests the code, not the VLM."""

from __future__ import annotations

import json
import unittest

from app.core.exceptions import InferenceError
from app.guideline.document import Document
from app.guideline.reading import Reading, find_problems, number_lines
from app.guideline.vlm import read_every_line
from tests.test_guideline import FakeGemini

IMAGE = "0123456789ab.png"
DOC = Document(
    text="## 1. Lớp\ncar | Xe con, SUV\n- Gán car tối đa 50 m. Không gán xe đồ chơi.\n"
         f"- Đáy hộp lệch ít hơn 0,3 m, xem hình [image {IMAGE}]\n- - -",
    images={IMAGE: b"png"}, warnings=[])


def item(meaning, *sources, labels=(), values=(), unsure=""):
    return {"sources": [{"unit": u, "quote": q} for u, q in sources], "labels": list(labels), "meaning": meaning,
            "values": list(values), "unsure": unsure}


HEADING = {"unit": "1", "reason": "Tiêu đề"}
CAR = item("car là xe con, SUV", ("2", "car | Xe con, SUV"), labels=["car"])
FAR = item("Gán car tối đa 50 m", ("3", "Gán car tối đa 50 m."), labels=["car"], values=["≤ 50 m"])
TOY = item("Không gán xe đồ chơi", ("3", "Không gán xe đồ chơi."))
FLOOR = item("Đáy hộp lệch ít hơn 0,3 m", ("4", "Đáy hộp lệch ít hơn 0,3 m, xem hình"), ("A1", ""), values=["< 0,3 m"])


def reading(*items, set_aside=(HEADING,), labels=("car",)):
    return {"labels": list(labels), "items": list(items), "set_aside": list(set_aside)}


def problems(answer, document=DOC, confirmed=()):
    units = number_lines(document)[1]
    return [(p.unit, p.what) for p in find_problems(Reading.model_validate(answer), units, frozenset(confirmed))]


class NumberLinesTests(unittest.TestCase):
    def test_lines_and_images_get_a_number_each(self) -> None:
        numbered, units = number_lines(DOC)
        self.assertEqual(list(units), ["1", "2", "3", "4", "A1", "5"])
        self.assertIn("[2] car | Xe con, SUV\n[3] - Gán car", numbered.text)
        self.assertIn(f"xem hình [A1] [image {IMAGE}]", numbered.text)
        self.assertEqual(numbered.images, DOC.images)

    def test_the_same_image_twice_has_one_number_and_a_lookalike_none(self) -> None:
        doc = Document(text=f"a [image {IMAGE}]\nb [image {IMAGE}]\nc [image ffffffffffff.png]", images={IMAGE: b"x"}, warnings=[])
        numbered, units = number_lines(doc)
        self.assertEqual([u for u in units if u.startswith("A")], ["A1"])
        self.assertEqual(numbered.text.count("[A1]"), 2)


class FindProblemsTests(unittest.TestCase):
    def _only(self, answer, unit, part, **kw):
        found = problems(answer, **kw)
        self.assertEqual([u for u, _ in found], [unit], found)
        self.assertIn(part, found[0][1])

    def test_a_complete_and_correct_reading_has_none(self) -> None:
        self.assertEqual(problems(reading(CAR, FAR, TOY, FLOOR)), [])

    def test_a_line_or_an_image_left_out_is_found(self) -> None:
        self._only(reading(FAR, TOY, FLOOR), "2", "not in the answer")
        without_image = {**FLOOR, "sources": FLOOR["sources"][:1]}
        self._only(reading(CAR, FAR, TOY, without_image), "A1", "not in the answer")

    def test_half_a_line_left_out_is_found(self) -> None:
        self._only(reading(CAR, FAR, FLOOR), "3", "Không gán xe đồ chơi")

    def _one_line(self, text, quote, meaning, images=None):
        doc = Document(text=text, images=images or {}, warnings=[])
        sources = [("1", quote)] + [("A1", "")] * bool(images)
        return [what for _, what in problems(reading(item(meaning, *sources), set_aside=()), document=doc)]

    def test_one_lost_word_is_found_but_not_a_lost_and(self) -> None:
        self.assertEqual(self._one_line("Không gán xe đồ chơi", "gán xe đồ chơi", "Gán xe đồ chơi"), ['in no quote: "Không"'])
        self.assertEqual(len(self._one_line("Gáncartốiđa Khônggánxeđồchơi", "Gáncartốiđa", "Gán car")), 1)  # PDF without spaces
        doc = Document(text="Gán xe và người", images={}, warnings=[])
        both = [item("Gán xe", ("1", "Gán xe")), item("Gán người", ("1", "người"))]
        self.assertEqual(problems(reading(*both, set_aside=()), document=doc), [])

    def test_numbers_stuck_to_letters(self) -> None:
        whole = "Gán car tối đa50 m"
        self.assertEqual(self._one_line(whole, whole, "Gán car"), ["in no meaning or value: the number 50"])
        self.assertEqual(self._one_line("Gán car", "Gán car", "Gán car tối đa50 m"), ["not in the line: the number 50"])
        self.assertEqual(self._one_line("Hộp 3D, ảnh 2D", "Hộp 3D, ảnh 2D", "Hộp 30D, xem A7"), [])  # names, not values
        self.assertEqual(self._one_line("3. Gán car", "Gán car", "Gán car trong 3 frame"), ["not in the line: the number 3"])

    def test_numbers_from_an_image_must_be_quoted_from_it(self) -> None:
        line = f"Đáy lệch 0,3 m [image {IMAGE}]"
        found = self._one_line(line, "Đáy lệch 0,3 m", "Đáy lệch 0,3 m và 99 frame", {IMAGE: b"x"})
        self.assertEqual(found, ["not in the line: the number 99"])
        read = item("Xe cao 7 m", ("1", "Xe"), ("A1", "cao 7 m"))
        doc = Document(text=f"Xe [image {IMAGE}]", images={IMAGE: b"x"}, warnings=[])
        self.assertEqual(problems(reading(read, set_aside=()), document=doc), [])

    def test_hidden_characters_and_references_do_not_matter(self) -> None:
        self.assertEqual(self._one_line("Gán\u200b xe\u00ad con", "Gán xe con", "Gán xe con"), [])
        line = "Theo tài liệu [1], gán xe con"
        self.assertEqual(self._one_line(line, "[1] " + line, "Theo tài liệu [1], gán xe con"), [])

    def test_a_number_lost_or_made_up_is_found(self) -> None:
        lost = {**FAR, "meaning": "Gán car ở gần", "values": []}
        self._only(reading(CAR, lost, TOY, FLOOR), "3", "50")
        made_up = {**FAR, "meaning": "Gán car tối đa 50 m, tức 100 frame"}
        self._only(reading(CAR, made_up, TOY, FLOOR), "3", "100")
        self.assertEqual(problems(reading(CAR, FAR, TOY, {**FLOOR, "values": ["< 0.3 m"]})), [])  # 0.3 is 0,3

    def test_a_quote_from_another_line_or_from_nowhere_is_found(self) -> None:
        wrong_line = {**CAR, "sources": [{"unit": "4", "quote": "car | Xe con, SUV"}]}
        found = dict(problems(reading(wrong_line, FAR, TOY, FLOOR)))
        self.assertIn("line 2", found["4"])
        self.assertIn("not in the answer", found["2"])
        nowhere = {**TOY, "sources": [{"unit": "3", "quote": "Không gán xe đạp."}]}
        self.assertTrue(any("not in this line" in w for _, w in problems(reading(CAR, FAR, nowhere, FLOOR))))
        self.assertTrue(any(u == "99" for u, _ in problems(reading(CAR, FAR, TOY, FLOOR, item("x", ("99", "x"))))))

    def test_spacing_case_and_copied_marks_do_not_matter(self) -> None:
        loose = {**CAR, "sources": [{"unit": "2", "quote": "[2] CAR |  Xe con,SUV"}]}
        self.assertEqual(problems(reading(loose, FAR, TOY, FLOOR)), [])

    def test_a_label_the_guideline_does_not_have_is_found(self) -> None:
        self._only(reading({**CAR, "labels": ["xe hơi"]}, FAR, TOY, FLOOR), "2", "xe hơi")
        self._only(reading({**CAR, "labels": ["vehicle"]}, FAR, TOY, FLOOR, labels=["car", "vehicle"]), "2", "vehicle")

    def test_setting_aside_more_than_a_heading_must_be_confirmed(self) -> None:
        aside = [HEADING, {"unit": "2", "reason": "Không có quy tắc"}]
        self._only(reading(FAR, TOY, FLOOR, set_aside=aside), "2", "set aside")
        self.assertEqual(problems(reading(FAR, TOY, FLOOR, set_aside=aside), confirmed=["2"]), [])
        for rule in ("1.2 Car 50 m", "50 m đầu tiên"):  # a heading can be the rule itself
            doc = Document(text=f"## {rule}\n## 2. Hộp", images={}, warnings=[])
            both = [{"unit": u, "reason": "Tiêu đề"} for u in ("1", "2")]
            self._only(reading(set_aside=both), "1", "set aside", document=doc)

    def test_an_item_without_a_source_or_a_meaning_is_found(self) -> None:
        self._only(reading(CAR, FAR, TOY, FLOOR, item("Từ đâu ra")), "", "Từ đâu ra")
        self.assertIn(("3", "an item has no meaning"), problems(reading(CAR, FAR, {**TOY, "meaning": " "}, FLOOR)))


class ReadEveryLineTests(unittest.TestCase):
    def _read(self, *answers):
        client = FakeGemini(*[a if isinstance(a, (str, Exception)) else json.dumps(a) for a in answers])
        return read_every_line(DOC, client), client

    def test_a_good_answer_is_not_asked_again(self) -> None:
        result, client = self._read(reading(CAR, FAR, TOY, FLOOR))
        self.assertEqual((len(result.items), result.problems, len(client.requests)), (4, [], 1))
        self.assertFalse(client.requests[0]["store"])
        self.assertEqual([p["type"] for p in client.requests[0]["input"]], ["text", "text", "image", "text"])

    def test_only_the_lines_with_a_problem_are_replaced(self) -> None:
        other = {**CAR, "meaning": "car khác"}  # line 2 was fine: what the second answer says about it is not used
        result, client = self._read(reading(CAR, FAR, FLOOR), reading(FAR, TOY, other))
        self.assertEqual([i.meaning for i in result.items], [i["meaning"] for i in (CAR, FAR, TOY, FLOOR)])
        self.assertEqual((result.problems, [s.unit for s in result.set_aside]), ([], ["1"]))
        again = client.requests[1]["input"][0]["text"]
        self.assertIn("Không gán xe đồ chơi", again)
        self.assertIn("only for these numbers: 3\n", again)

    def test_an_item_from_two_lines_is_asked_again_for_both(self) -> None:
        wide = {**FLOOR, "sources": [{"unit": "3", "quote": "Gán car tối đa 50 m."}, *FLOOR["sources"]], "values": ["< 0,3 m", "≤ 50 m"]}
        result, client = self._read(reading(CAR, wide), reading(FAR, TOY, FLOOR))
        self.assertIn("only for these numbers: 3, 4, A1\n", client.requests[1]["input"][0]["text"])
        self.assertEqual((len(result.items), result.problems), (4, []))

    def test_labels_the_second_answer_leaves_out_are_kept(self) -> None:
        result, _ = self._read(reading(CAR, FAR, FLOOR, labels=["SUV", "car"]), reading(FAR, TOY, labels=["car"]))
        self.assertEqual((result.labels, result.problems), (["SUV", "car"], []))

    def test_nothing_is_asked_again_when_no_line_is_concerned(self) -> None:
        for stray in (item("Từ đâu ra"), item("Từ đâu ra", ("99", "x"))):
            result, client = self._read(reading(CAR, FAR, TOY, FLOOR, stray))
            self.assertEqual((len(client.requests), len(result.items), len(result.problems)), (1, 5, 1))

    def test_what_is_still_wrong_is_kept_and_listed(self) -> None:
        result, client = self._read(reading(CAR, FAR, FLOOR), reading(FAR))
        self.assertEqual(([p.unit for p in result.problems], len(result.items), len(client.requests)), (["3"], 3, 2))

    def test_a_worse_or_failed_second_answer_does_not_lose_the_first(self) -> None:
        for second in ([reading()], [TimeoutError("x"), TimeoutError("x")]):
            with self.subTest(second=second):
                result, _ = self._read(reading(CAR, FAR, FLOOR), *second)
                self.assertEqual(([p.unit for p in result.problems], len(result.items)), (["3"], 3))

    def test_no_answer_at_all_is_an_error(self) -> None:
        with self.assertRaises(InferenceError):
            self._read(TimeoutError("x"), "not json")


if __name__ == "__main__":
    unittest.main()
