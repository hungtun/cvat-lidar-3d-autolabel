"""Guidelines as PDF, HTML and Markdown. v2.* in the fixtures is one guideline in every format; v2.pdf was exported by a word processor."""

from __future__ import annotations

import base64
import re
import unittest
from unittest.mock import patch

import pymupdf

from app.core.exceptions import ConfigurationError
from app.guideline import pdf as pdf_module
from app.guideline.markup import read_html, read_markdown
from app.guideline.pdf import read_pdf
from app.guideline.reader import read_document
from app.guideline.vlm import read_guideline
from tests.test_guideline import FIXTURES, FakeGemini, canned, values

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
PNG_URI = "data:image/png;base64," + base64.b64encode(PNG).decode("ascii")


def html(body: str) -> str:
    return read_html(body.encode("utf-8")).text


def markdown(*lines: str) -> str:
    return read_markdown("\n".join(lines).encode("utf-8")).text


class AllFormatsTests(unittest.TestCase):
    def test_every_format_gives_the_same_settings(self) -> None:
        results = {}
        for suffix in ("docx", "pdf", "html", "md"):
            document = read_document(f"v2.{suffix}", (FIXTURES / f"v2.{suffix}").read_bytes())
            self.assertEqual((document.warnings, len(document.images)), ([], 1), suffix)
            result = read_guideline(document, FakeGemini(canned(40, 3)))
            self.assertEqual(result.not_applied, [], suffix)
            results[suffix] = (values(result), [a.section for a in result.applied], result.silent_sections)
        self.assertEqual(results["docx"][0]["max_distance_m", "barrier"], 40)
        for suffix, result in results.items():
            self.assertEqual(result, results["docx"], suffix)

    def test_other_files_are_refused_by_name(self) -> None:
        for name in ("old.doc", "notes.txt", "noextension", "", "v2.docx.exe"):
            with self.subTest(name), self.assertRaisesRegex(ConfigurationError, "Word .* PDF, HTML and Markdown"):
                read_document(name, b"x")
        # The name decides, not the content.
        with self.assertRaises(ConfigurationError):
            read_document("v2.PDF", (FIXTURES / "v2.docx").read_bytes())


class HtmlTests(unittest.TestCase):
    def test_headings_lists_paragraphs_and_hidden_parts(self) -> None:
        self.assertEqual(html(
            "<head><title>t</title><style>p{}</style></head><body><h1>1. <b>Lớp</b></h1><p>Xe con &le; 50&nbsp;m<br>và xe tải"
            "<script>alert('x')</script><ul><li>một<li><p>hai</p></ul>cuối</body>"),
            "## 1. Lớp\nXe con ≤ 50 m và xe tải\n- một\n- hai\ncuối")

    def test_tables(self) -> None:
        self.assertEqual(html(
            "<table><tr><th>Nhóm<th>Lớp<th>Phạm vi<tr><td rowspan=2>Xe<td>Car<td>50 m<tr><td>Truck<td><p>40 m</p><p>đêm: 30 m</p>"
            "<tr><td colspan=2>Khác<td>không gán</table>sau"),
            "Nhóm | Lớp | Phạm vi\nXe | Car | 50 m\nXe | Truck | 40 m / đêm: 30 m\nKhác |  | không gán\nsau")
        self.assertEqual(html("<table><tr><td>a</td><td><table><tr><td>b<td>c<tr><td>d<td>e</table></td></tr></table>"),
                         "a | b | c / d | e")
        self.assertEqual(html("<table><tr><td>cut off"), "cut off")

    def test_images_inside_the_file_are_kept_and_links_reported(self) -> None:
        doc = read_html(f'<h2>A</h2><p><img src="{PNG_URI}" alt="Rào"><img src="x/y.png"></p>'.encode())
        self.assertRegex(doc.text, r"^## A\n\[image [0-9a-f]{12}\.png\] Rào$")
        self.assertEqual(list(doc.images.values()), [PNG])
        self.assertEqual(doc.warnings, ["Not read: image x/y.png is not inside the file"])

    def test_encodings(self) -> None:
        self.assertEqual(read_html("<meta charset='windows-1252'><p>café".encode("cp1252")).text, "café")
        self.assertEqual(read_html("<p>đến 40 m".encode("utf-16")).text, "đến 40 m")
        for data in (b"<p>\xff\xff", b"<meta charset=nonsense><p>a"):
            with self.assertRaisesRegex(ConfigurationError, "UTF-8"):
                read_html(data)


class MarkdownTests(unittest.TestCase):
    def test_headings_wrapped_lines_and_lists(self) -> None:
        self.assertEqual(markdown(
            "Tiêu đề", "=======", "Một đoạn dài", "xuống dòng.", "", "## 1. Lớp ##", "- xe con tối đa", "  3 frame", "* xe tải",
            "1. thứ nhất", "2) thứ hai", "", "Mục", "---", "cuối"),
            "## Tiêu đề\nMột đoạn dài xuống dòng.\n## 1. Lớp\n- xe con tối đa 3 frame\n- xe tải\n1. thứ nhất\n2) thứ hai\n## Mục\ncuối")

    def test_tables_and_inline_marks(self) -> None:
        self.assertEqual(markdown("| Lớp | Phạm vi |", "|:---|---:|", "| **Two\\_wheels** | đến `40 m`<br>đêm 30 m |", "| a\\|b | [x](http://y) |"),
                         "Lớp | Phạm vi\nTwo_wheels | đến 40 m / đêm 30 m\na|b | x")
        self.assertEqual(markdown("Two_wheels và __car__, *xe* 2 * 3 * 4"), "Two_wheels và car, xe 2 * 3 * 4")

    def test_images(self) -> None:
        doc = read_markdown(f"# A\n![Rào]({PNG_URI})\n\n![](barrier.png)\nchữ".encode())
        self.assertRegex(doc.text, r"^## A\n\[image [0-9a-f]{12}\.png\] Rào\nchữ$")
        self.assertEqual(doc.warnings, ["Not read: image barrier.png is not inside the file"])
        self.assertEqual(read_markdown(b"\xef\xbb\xbfabc").warnings, ["No headings found: sections the VLM passes over cannot be listed"])
        with self.assertRaisesRegex(ConfigurationError, "no text"):
            read_markdown(b" \n")


def _pdf(pages, **save) -> bytes:
    """Pages as lists of (x, y, size, font, text)."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page(width=600, height=800)
        for x, y, size, font, text in lines:
            page.insert_text((x, y), text, fontsize=size, fontname=font)
    return doc.tobytes(**save)


BODY = "This sentence is long enough to run up to the right margin of the page, and then it goes"


class PdfTests(unittest.TestCase):
    def _text(self, pages) -> str:
        return re.sub(r"\n?\[image [0-9a-f]{12}\.jpg\]", "", read_pdf(_pdf(pages)).text)

    def test_headings_and_paragraphs(self) -> None:
        self.assertEqual(self._text([[
            (50, 60, 16, "helv", "Guideline"), (50, 90, 11, "hebo", "1. Classes"), (50, 110, 11, "helv", BODY),
            (50, 125, 11, "helv", "on here."), (50, 140, 11, "helv", "A short line."), (50, 155, 11, "helv", "Another one."),
            (50, 185, 11, "hebo", "Bold words are not a heading"), (50, 205, 11, "helv", BODY), (50, 220, 11, "helv", "2. not bold")]]),
            f"## Guideline\n## 1. Classes\n{BODY} on here.\nA short line.\nAnother one.\nBold words are not a heading\n{BODY}\n2. not bold")

    def test_page_headers_and_numbers_are_left_out(self) -> None:
        pages = [[(50, 30, 9, "helv", "Team guideline"), (50, 100, 11, "helv", f"Text of sheet {n}, with words."), (300, 780, 9, "helv", f"Page {n}")]
                 for n in ("one", "two", "three", "four")]
        for i, page in enumerate(pages, start=1):
            page[2] = (300, 780, 9, "helv", f"Page {i} of 4")
        self.assertEqual(self._text(pages).splitlines(), [f"Text of sheet {n}, with words." for n in ("one", "two", "three", "four")])

    def test_unusable_files_are_refused(self) -> None:
        locked = _pdf([[(50, 60, 11, "helv", "x" * 50)]], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="a", owner_pw="b")
        for data, reason in ((b"", "Not a readable PDF"), (b"%PDF-1.7 cut", "Not a readable PDF"), (locked, "password"),
                             (_pdf([[]]), "only pictures")):
            with self.subTest(reason), self.assertRaisesRegex(ConfigurationError, reason):
                read_pdf(data)
        with patch.object(pdf_module, "MAX_PAGES", 1), self.assertRaisesRegex(ConfigurationError, "at most 1"):
            read_pdf(_pdf([[], []]))


if __name__ == "__main__":
    unittest.main()
