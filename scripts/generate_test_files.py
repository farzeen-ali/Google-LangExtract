"""Generate .pdf and .docx copies of the bundled samples for upload testing.

Usage (from the project root, with the venv active):
    python scripts/generate_test_files.py

Output: samples/test_uploads/<sample>.pdf and <sample>.docx

The PDF writer below is intentionally tiny and dependency-free: it produces a
standard text-based PDF (Helvetica, US Letter) that pypdf can read back.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
OUT_DIR = SAMPLES / "test_uploads"

# US Letter page geometry (points).
PAGE_W, PAGE_H = 612, 792
MARGIN = 54
FONT_SIZE = 10
LEADING = 13
WRAP_CHARS = 98
LINES_PER_PAGE = (PAGE_H - 2 * MARGIN) // LEADING


def _pdf_escape(line: str) -> str:
    return line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_pdf(text: str, path: Path) -> None:
    """Write ``text`` to a minimal multi-page PDF."""
    lines: list[str] = []
    for raw in text.splitlines():
        lines.extend(textwrap.wrap(raw, WRAP_CHARS) or [""])
    pages = [
        lines[i : i + LINES_PER_PAGE] for i in range(0, len(lines), LINES_PER_PAGE)
    ] or [[""]]

    objects: list[bytes] = []
    # 1: catalog, 2: page tree, 3: font, then (page, content) pairs.
    page_ids = [4 + 2 * i for i in range(len(pages))]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
        b"/Encoding /WinAnsiEncoding >>"
    )
    for i, page_lines in enumerate(pages):
        content_id = page_ids[i] + 1
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode()
        )
        body = [f"BT /F1 {FONT_SIZE} Tf {LEADING} TL {MARGIN} {PAGE_H - MARGIN} Td"]
        body += [f"({_pdf_escape(ln)}) Tj T*" for ln in page_lines]
        body.append("ET")
        stream = "\n".join(body).encode("cp1252", errors="replace")
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(out))


def write_docx(text: str, path: Path) -> None:
    """Write ``text`` to a Word document, one paragraph per line."""
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    lines = text.splitlines()
    if lines:
        doc.add_heading(lines[0], level=1)
    for line in lines[1:]:
        doc.add_paragraph(line)
    doc.save(str(path))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sample in sorted(SAMPLES.glob("*.txt")):
        text = sample.read_text(encoding="utf-8")
        pdf_path = OUT_DIR / f"{sample.stem}.pdf"
        docx_path = OUT_DIR / f"{sample.stem}.docx"
        write_pdf(text, pdf_path)
        write_docx(text, docx_path)
        print(f"created {pdf_path.relative_to(ROOT)}")
        print(f"created {docx_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
