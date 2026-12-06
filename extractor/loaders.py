"""Text extraction from uploaded documents (.txt, .pdf, .docx).

All loaders return plain text normalised the same way, so the character
offsets reported by langextract always refer to exactly the text the user
sees in the app.
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

# pypdf logs every malformed-PDF detail; the UI already shows a clear error.
logging.getLogger("pypdf").setLevel(logging.ERROR)

SUPPORTED_EXTENSIONS = ("txt", "pdf", "docx")

# Upper bound on characters sent to the model (keeps cost and latency sane).
MAX_DOCUMENT_CHARS = 60_000


class DocumentLoadError(Exception):
    """Raised when an uploaded file cannot be turned into usable text."""


def normalize_text(text: str) -> str:
    """Normalise line endings and whitespace noise without altering content.

    * CRLF / CR -> LF
    * strips NUL and other non-printing control characters (except \\n, \\t)
    * trims trailing spaces on each line
    * collapses 3+ consecutive blank lines into 2
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_txt(data: bytes) -> str:
    """Decode text bytes, trying UTF-8 first and common fallbacks after."""
    for encoding in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            decoded = data.decode(encoding)
        except UnicodeError:  # includes UnicodeDecodeError
            continue
        # utf-16 will "succeed" on almost anything; require a BOM for it.
        if encoding == "utf-16" and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
            continue
        return decoded
    raise DocumentLoadError("Could not decode the text file.")


def _read_pdf(data: bytes) -> str:
    """Extract text from every page of a PDF with pypdf."""
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            # Many "protected" PDFs open with an empty user password.
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001 - surface a clear message
                raise DocumentLoadError(
                    "This PDF is password-protected and cannot be read."
                ) from exc
        pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as exc:
        raise DocumentLoadError(f"Invalid or corrupted PDF: {exc}") from exc

    text = "\n\n".join(p.strip() for p in pages if p.strip())
    if not text:
        raise DocumentLoadError(
            "No selectable text found in this PDF. It may be a scanned image; "
            "run OCR first or paste the text instead."
        )
    return text


def _read_docx(data: bytes) -> str:
    """Extract paragraph and table text from a Word document."""
    from docx import Document
    from docx.opc.exceptions import PackageNotFoundError

    try:
        document = Document(io.BytesIO(data))
    except (PackageNotFoundError, KeyError, ValueError) as exc:
        raise DocumentLoadError(f"Invalid or corrupted .docx file: {exc}") from exc

    blocks: list[str] = [p.text for p in document.paragraphs]

    # Tables are common in contracts (fee schedules) and discharge summaries
    # (medication lists); flatten each row as " | "-separated cells.
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                blocks.append(" | ".join(cells))

    return "\n".join(blocks)


def load_uploaded_file(filename: str, data: bytes) -> str:
    """Return normalised text for an uploaded file.

    Raises:
        DocumentLoadError: unsupported type, unreadable file, or no text.
    """
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(
            f"Unsupported file type '.{extension}'. Use .txt, .pdf or .docx."
        )
    if not data:
        raise DocumentLoadError("The uploaded file is empty.")

    readers = {"txt": _read_txt, "pdf": _read_pdf, "docx": _read_docx}
    text = normalize_text(readers[extension](data))
    if not text:
        raise DocumentLoadError("No readable text was found in the file.")
    return text


def load_sample(path: Path) -> str:
    """Load a bundled sample document from disk."""
    return normalize_text(path.read_text(encoding="utf-8"))
