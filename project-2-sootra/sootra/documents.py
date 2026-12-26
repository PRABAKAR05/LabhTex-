"""Document ingestion: read the corpus (PDF + TXT), clean boilerplate and split into blocks.

The output is a list of SourceDocument objects. Each document holds a flat list of
Blocks: ("h1", ...), ("h2", ...) and ("text", ...), each tagged with the 1-based page
it came from (TXT files are page 1).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from sootra.config import CORPUS_DIR, MANIFEST_PATH

PDF_HEADING_RE = re.compile(r"^\d+(?:\.\d+){0,2}\.?\s+[A-Z][^\n]{1,80}$")
BOILERPLATE_RES = [
    re.compile(r"^SOOTRA\s*·\s*TEXTILE KNOWLEDGE HANDBOOK$"),
    re.compile(r"^Sootra demo corpus\s*·.*$"),
    re.compile(r"^Document \d+\s*·\s*Page \d+(?: of \d+)?$"),
    re.compile(r"^KNOWLEDGE HANDBOOK\s*·\s*DOCUMENT \d+$"),
]
BULLET_CHARS = {"\x7f": "•", "\uf0b7": "•", "\uf0a7": "•", "\u2022": "•"}


@dataclass
class Block:
    kind: str  # "h1" | "h2" | "text"
    text: str
    page: int = 1


@dataclass
class SourceDocument:
    id: str
    number: int
    filename: str
    title: str
    subtitle: str
    format: str  # "pdf" | "txt"
    page_count: int
    blocks: list[Block] = field(default_factory=list)
    path: str = ""

    @property
    def full_text(self) -> str:
        return "\n".join(
            (f"{'#' * (2 if b.kind == 'h1' else 3)} {b.text}" if b.kind in ("h1", "h2") else b.text)
            for b in self.blocks
        )

    @property
    def headings(self) -> list[str]:
        return [b.text for b in self.blocks if b.kind in ("h1", "h2")]


def clean_line(raw: str) -> str:
    text = raw
    for bad, good in BULLET_CHARS.items():
        text = text.replace(bad, good)
    # drop control characters except tab; keep printable unicode
    text = "".join(ch for ch in text if ch == "\t" or ord(ch) >= 32)
    return re.sub(r"\s+", " ", text).strip()


def _is_boilerplate(line: str) -> bool:
    return any(pattern.match(line) for pattern in BOILERPLATE_RES)


def _pdf_heading_level(line: str) -> int | None:
    if not PDF_HEADING_RE.match(line) or line.endswith((".", ",", ";", ":")):
        return None
    if len(line) > 85 or len(line.split()) > 11:
        return None
    return 2 if re.match(r"^\d+\.\d+", line) else 1


def extract_pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(page.extract_text() or "") for page in reader.pages]


def parse_pdf_blocks(pages: list[str]) -> list[Block]:
    raw_blocks: list[Block] = []
    for page_number, page_text in enumerate(pages, start=1):
        buffer: list[str] = []

        def flush() -> None:
            if buffer:
                raw_blocks.append(Block("text", " ".join(buffer), page_number))
                buffer.clear()

        for raw_line in page_text.splitlines():
            line = clean_line(raw_line)
            if not line or _is_boilerplate(line):
                continue
            level = _pdf_heading_level(line)
            if level is not None:
                flush()
                raw_blocks.append(Block("h1" if level == 1 else "h2", line, page_number))
            else:
                buffer.append(line)
        flush()
    # Drop cover/title/disclaimer material before the first section heading.
    first_heading = next((i for i, b in enumerate(raw_blocks) if b.kind in ("h1", "h2")), None)
    if first_heading is None:
        return raw_blocks
    return raw_blocks[first_heading:]


def parse_txt_blocks(text: str) -> list[Block]:
    blocks: list[Block] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            blocks.append(Block("text", " ".join(buffer), 1))
            buffer.clear()

    for raw_line in text.splitlines():
        line = clean_line(raw_line)
        if not line:
            flush()
            continue
        if line.startswith("### "):
            flush()
            blocks.append(Block("h2", line[4:].strip(), 1))
        elif line.startswith("## "):
            flush()
            blocks.append(Block("h1", line[3:].strip(), 1))
        else:
            buffer.append(line)
    flush()
    first_heading = next((i for i, b in enumerate(blocks) if b.kind in ("h1", "h2")), None)
    if first_heading is None:
        return blocks
    return blocks[first_heading:]


def _load_manifest(manifest_path: Path) -> dict[str, dict]:
    if not manifest_path.exists():
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {item["filename"]: item for item in data.get("files", [])}


def load_documents(corpus_dir: Path = CORPUS_DIR, manifest_path: Path = MANIFEST_PATH) -> list[SourceDocument]:
    """Load every .pdf/.txt file in corpus_dir, sorted by filename."""
    manifest = _load_manifest(manifest_path)
    files = sorted(p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt"})
    documents: list[SourceDocument] = []
    for number, path in enumerate(files, start=1):
        meta = manifest.get(path.name, {})
        stem = path.stem
        match = re.match(r"^(\d+)[_-](.+)$", stem)
        slug = match.group(2) if match else stem
        doc_id = meta.get("id", slug)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            pages = extract_pdf_pages(path)
            blocks = parse_pdf_blocks(pages)
            page_count = len(pages)
            doc_format = "pdf"
        else:
            text = path.read_text(encoding="utf-8")
            blocks = parse_txt_blocks(text)
            page_count = 1
            doc_format = "txt"
        documents.append(
            SourceDocument(
                id=doc_id,
                number=int(meta.get("number", number)),
                filename=path.name,
                title=meta.get("title", slug.replace("_", " ").title()),
                subtitle=meta.get("subtitle", ""),
                format=doc_format,
                page_count=int(meta.get("pages", page_count)),
                blocks=blocks,
                path=str(path),
            )
        )
    return documents
