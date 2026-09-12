"""
Text extraction for uploaded documents.

Supports .docx (via python-docx) and .pdf with a real, selectable text
layer (via pypdf) — the common case for anything exported from Word,
Google Docs, or LaTeX.

Scanned PDFs (a photo or image of a page, with no underlying text) are
intentionally NOT supported. Reading those requires OCR (e.g.
Tesseract), which is a meaningfully heavier, slower, and less reliable
addition than extracting text that's already embedded in the file — out
of scope here. A scanned PDF fails clearly with NoExtractableText rather
than silently indexing nothing.
"""

import io

from docx import Document as DocxDocument
from pypdf import PdfReader


class UnsupportedFileType(ValueError):
    """Raised for any file extension other than .docx or .pdf."""


class NoExtractableText(ValueError):
    """
    Raised when a file has no usable text layer — most commonly a
    scanned PDF (image-only pages) or a corrupt/empty file.
    """


def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = DocxDocument(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(t for t in pages_text if t.strip())


def extract_text(filename: str, file_bytes: bytes) -> str:
    """
    Extract plain text from an uploaded file, dispatching on its
    extension. Raises UnsupportedFileType for anything other than
    .docx/.pdf, and NoExtractableText if nothing usable was found
    (a scanned PDF is the most common way to hit this).
    """
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if ext == "docx":
        text = extract_text_from_docx(file_bytes)
    elif ext == "pdf":
        text = extract_text_from_pdf(file_bytes)
    else:
        raise UnsupportedFileType(
            f"Unsupported file type: .{ext or 'unknown'}. Only .docx and .pdf are supported."
        )

    if not text.strip():
        raise NoExtractableText(
            "No extractable text found in this file. If it's a scanned PDF "
            "(a photo or image of a page rather than real, selectable text), "
            "that isn't supported — only PDFs and Word documents with an "
            "actual text layer can be indexed."
        )
    return text