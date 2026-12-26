"""Render the Sootra demo knowledge base to data/corpus/ (PDF + TXT + manifest).

Usage:
    python scripts/build_kb.py

The document text lives in scripts/kb_docs.py. PDFs are typeset with ReportLab
(Arial TTF when available, built-in Helvetica otherwise); TXT files are UTF-8.
The manifest records a SHA-256 hash, page count and character count per file so
the ingestion step can be checked for reproducibility.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.kb_docs import DISCLAIMER, DOCUMENTS  # noqa: E402

CORPUS_DIR = ROOT / "data" / "corpus"

INK = colors.HexColor("#14231F")
GREEN = colors.HexColor("#1D4B40")
ACCENT = colors.HexColor("#B85C1E")
MUTED = colors.HexColor("#5E6B66")
RULE = colors.HexColor("#C9C2B4")
PALE = colors.HexColor("#F2EEE4")


def register_fonts() -> tuple[str, str]:
    """Register Arial if present; fall back to built-in Helvetica."""
    fonts = Path(r"C:\Windows\Fonts")
    regular, bold = fonts / "arial.ttf", fonts / "arialbd.ttf"
    if regular.exists() and bold.exists():
        try:
            pdfmetrics.registerFont(TTFont("Body", str(regular)))
            pdfmetrics.registerFont(TTFont("Body-Bold", str(bold)))
            pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")
            return "Body", "Body-Bold"
        except Exception:  # pragma: no cover - defensive
            pass
    return "Helvetica", "Helvetica-Bold"


def styles_for(body_font: str, bold_font: str) -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "eyebrow": ParagraphStyle(
            "Eyebrow", parent=base["Normal"], fontName=bold_font, fontSize=7.5, leading=10,
            textColor=ACCENT, spaceAfter=10,
        ),
        "title": ParagraphStyle(
            "Title", parent=base["Title"], fontName=bold_font, fontSize=23, leading=27,
            textColor=INK, alignment=TA_LEFT, spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle", parent=base["Normal"], fontName=body_font, fontSize=11, leading=15.5,
            textColor=MUTED, spaceAfter=12,
        ),
        "disclaimer": ParagraphStyle(
            "Disclaimer", parent=base["Normal"], fontName=body_font, fontSize=7.8, leading=11,
            textColor=MUTED, backColor=PALE, borderPadding=(6, 7, 6, 7), spaceBefore=2, spaceAfter=16,
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName=bold_font, fontSize=14.5, leading=18.5,
            textColor=GREEN, spaceBefore=15, spaceAfter=6, keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName=bold_font, fontSize=10.8, leading=14,
            textColor=INK, spaceBefore=10, spaceAfter=3, keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "BodyText", parent=base["BodyText"], fontName=body_font, fontSize=9.7, leading=14.4,
            textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6.5,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=base["BodyText"], fontName=body_font, fontSize=9.7, leading=14.2,
            textColor=INK, alignment=TA_LEFT, leftIndent=14, bulletIndent=3, spaceAfter=4.5,
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontName=body_font, fontSize=8.3, leading=11.4, textColor=INK,
        ),
        "cell_head": ParagraphStyle(
            "CellHead", parent=base["Normal"], fontName=bold_font, fontSize=8.0, leading=10.8,
            textColor=colors.white,
        ),
    }


def escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )


def render_pdf(doc: dict, out_path: Path, st: dict[str, ParagraphStyle]) -> int:
    body_width = A4[0] - 4.4 * cm
    doc_label = doc["filename"][:2]

    def on_page(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Body", 7.4)
        canvas.setFillColor(MUTED)
        canvas.drawString(2.2 * cm, A4[1] - 1.35 * cm, "SOOTRA  ·  TEXTILE KNOWLEDGE HANDBOOK")
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(2.2 * cm, A4[1] - 1.5 * cm, A4[0] - 2.2 * cm, A4[1] - 1.5 * cm)
        canvas.line(2.2 * cm, 1.45 * cm, A4[0] - 2.2 * cm, 1.45 * cm)
        canvas.drawString(
            2.2 * cm, 1.05 * cm, "Sootra demo corpus  ·  LabhTex AI/ML assignment, Project 2  ·  illustrative content, not legal advice"
        )
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.05 * cm, f"Document {doc_label}  ·  Page {canvas.getPageNumber()}")
        canvas.restoreState()

    template = BaseDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.05 * cm,
        bottomMargin=1.95 * cm,
        title=doc["title"],
        author="Sootra demo corpus (LabhTex AI/ML assignment, Project 2)",
        subject=doc["subtitle"],
    )
    frame = Frame(template.leftMargin, template.bottomMargin, body_width, A4[1] - template.topMargin - template.bottomMargin, id="body", showBoundary=0)
    template.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=on_page)])

    story: list = []
    number = doc["filename"][:2]
    story.append(Paragraph(f"KNOWLEDGE HANDBOOK  ·  DOCUMENT {number}", st["eyebrow"]))
    story.append(Paragraph(escape(doc["title"]), st["title"]))
    story.append(Paragraph(escape(doc["subtitle"]), st["subtitle"]))
    story.append(Paragraph(escape(DISCLAIMER), st["disclaimer"]))

    for index, block in enumerate(doc["blocks"]):
        kind = block[0]
        if kind == "h1":
            story.append(Paragraph(escape(block[1]), st["h1"]))
        elif kind == "h2":
            story.append(Paragraph(escape(block[1]), st["h2"]))
        elif kind == "p":
            story.append(Paragraph(escape(block[1]), st["body"]))
        elif kind == "bullets":
            for item in block[1]:
                story.append(Paragraph(escape(item), st["bullet"], bulletText="•"))
            story.append(Spacer(1, 3))
        elif kind == "table":
            rows = block[1]
            ncols = len(rows[0])
            if ncols == 2:
                widths = [0.36 * body_width, 0.64 * body_width]
            elif ncols == 3:
                widths = [0.23 * body_width, 0.31 * body_width, 0.46 * body_width]
            else:
                widths = [body_width / ncols] * ncols
            # give the first column a little more room in 3-column tables when it holds long labels
            data = []
            for r_index, row in enumerate(rows):
                style = st["cell_head"] if r_index == 0 else st["cell"]
                data.append([Paragraph(escape(str(cell)), style) for cell in row])
            table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            commands = [
                ("BACKGROUND", (0, 0), (-1, 0), GREEN),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
                ("BOX", (0, 0), (-1, -1), 0.5, RULE),
            ]
            for r_index in range(1, len(rows)):
                if r_index % 2 == 0:
                    commands.append(("BACKGROUND", (0, r_index), (-1, r_index), PALE))
            table.setStyle(TableStyle(commands))
            story.append(Spacer(1, 4))
            story.append(table)
            story.append(Spacer(1, 8))
        else:  # pragma: no cover
            raise ValueError(f"Unknown block kind: {kind}")

    template.build(story)

    from pypdf import PdfReader

    return len(PdfReader(str(out_path)).pages)


def render_txt(doc: dict, out_path: Path) -> int:
    lines: list[str] = [doc["title"], "=" * len(doc["title"]), "", doc["subtitle"], "", DISCLAIMER, ""]
    for block in doc["blocks"]:
        kind = block[0]
        if kind == "h1":
            lines += ["", f"## {block[1]}", ""]
        elif kind == "h2":
            lines += ["", f"### {block[1]}", ""]
        elif kind == "p":
            lines += [block[1], ""]
        elif kind == "bullets":
            lines += [f"- {item}" for item in block[1]] + [""]
        elif kind == "table":
            for row in block[1]:
                lines.append(" | ".join(str(c) for c in row))
            lines.append("")
        else:  # pragma: no cover
            raise ValueError(f"Unknown block kind: {kind}")
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return 1


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    for old in CORPUS_DIR.glob("*"):
        if old.is_file() and old.suffix.lower() in {".pdf", ".txt"}:
            old.unlink()

    body_font, bold_font = register_fonts()
    st = styles_for(body_font, bold_font)
    manifest_docs = []
    total_chars = 0
    for index, doc in enumerate(DOCUMENTS, start=1):
        out_path = CORPUS_DIR / doc["filename"]
        if doc["kind"] == "pdf":
            pages = render_pdf(doc, out_path, st)
        else:
            pages = render_txt(doc, out_path)
        raw = out_path.read_bytes()
        text_chars = sum(len(block[1]) if isinstance(block[1], str) else sum(len(str(c)) for row in block[1] for c in row) for block in doc["blocks"])
        total_chars += text_chars
        manifest_docs.append(
            {
                "id": doc["id"],
                "number": index,
                "filename": doc["filename"],
                "title": doc["title"],
                "subtitle": doc["subtitle"],
                "format": doc["kind"],
                "bytes": len(raw),
                "pages": pages,
                "source_chars": text_chars,
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        )
        print(f"{index:02d} {doc['filename']:<46s} {doc['kind']}  {pages:>2} page(s)  {len(raw)/1024:6.1f} KB")

    manifest = {
        "name": "Sootra Textile Knowledge Handbook (demo corpus)",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "disclaimer": DISCLAIMER,
        "documents": len(manifest_docs),
        "pdf_documents": sum(1 for d in manifest_docs if d["format"] == "pdf"),
        "txt_documents": sum(1 for d in manifest_docs if d["format"] == "txt"),
        "source_chars": total_chars,
        "files": manifest_docs,
    }
    (CORPUS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(manifest_docs)} documents, {total_chars:,} source characters -> {CORPUS_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
