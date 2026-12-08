"""Read a guideline file by its extension."""

from __future__ import annotations

from pathlib import PurePath

from app.core.exceptions import ConfigurationError
from app.guideline.document import Document, read_docx
from app.guideline.markup import read_html, read_markdown
from app.guideline.pdf import read_pdf

# The dashboard's file picker (app/ui/index.html) offers the same extensions.
READERS = {
    ".docx": read_docx, ".pdf": read_pdf, ".html": read_html, ".htm": read_html, ".md": read_markdown, ".markdown": read_markdown,
}


def read_document(name: str, data: bytes) -> Document:
    reader = READERS.get(PurePath(name).suffix.lower())
    if reader is None:
        raise ConfigurationError("Only Word (.docx), PDF, HTML and Markdown (.md) files can be read")
    return reader(data)
