"""Chunking strategies: fixed-size windows (baseline) and section-aware passages (improved)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from sootra.config import (
    FIXED_CHUNK_CHARS,
    FIXED_CHUNK_OVERLAP,
    STRUCTURED_MAX_WORDS,
    STRUCTURED_MIN_WORDS,
    STRUCTURED_TARGET_WORDS,
)
from sootra.documents import Block, SourceDocument

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_number: int
    doc_title: str
    doc_filename: str
    section: str
    section_path: str
    page: int
    text: str
    embed_text: str
    words: int
    kind: str  # "fixed" | "structured"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__})  # type: ignore[attr-defined]


def _word_count(text: str) -> int:
    return len(text.split())


def chunk_fixed(
    doc: SourceDocument,
    chunk_size: int = FIXED_CHUNK_CHARS,
    overlap: int = FIXED_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Sliding character windows over the raw text, ignoring document structure."""
    pieces: list[str] = []
    offsets: list[tuple[int, int]] = []  # (start offset, page)
    cursor = 0
    for block in doc.blocks:
        if block.kind in ("h1", "h2"):
            text = block.text
        else:
            text = block.text
        if pieces:
            cursor += 2  # the "\n\n" separator below
        offsets.append((cursor, block.page))
        pieces.append(text)
        cursor += len(text)
    full = "\n\n".join(pieces)

    def page_at(offset: int) -> int:
        page = offsets[0][1] if offsets else 1
        for start, block_page in offsets:
            if start <= offset:
                page = block_page
            else:
                break
        return page

    chunks: list[Chunk] = []
    start = 0
    index = 0
    total = len(full)
    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            window_start = max(start + chunk_size // 2, end - 160)
            cut = full.rfind(" ", window_start, end)
            if cut > start:
                end = cut
        text = full[start:end].strip()
        if text:
            index += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.id}-{index:03d}",
                    doc_id=doc.id,
                    doc_number=doc.number,
                    doc_title=doc.title,
                    doc_filename=doc.filename,
                    section="",
                    section_path="",
                    page=page_at(start),
                    text=text,
                    embed_text=text,
                    words=_word_count(text),
                    kind="fixed",
                )
            )
        if end >= total:
            break
        next_start = max(end - overlap, start + 1)
        space = full.find(" ", next_start)
        start = space + 1 if space != -1 and space < end else next_start
    return chunks


@dataclass
class _Section:
    h1: str
    h2: str
    parts: list[tuple[str, int]]  # (text fragment, page)

    @property
    def title(self) -> str:
        return self.h2 or self.h1 or "Overview"

    @property
    def path(self) -> str:
        if self.h1 and self.h2:
            return f"{self.h1} › {self.h2}"
        return self.h1 or self.h2 or "Overview"


def _split_long_sentence(sentence: str, max_words: int) -> list[str]:
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def _section_sentences(parts: list[tuple[str, int]], max_words: int) -> list[tuple[str, int]]:
    sentences: list[tuple[str, int]] = []
    for text, page in parts:
        for sentence in SENTENCE_SPLIT_RE.split(text):
            sentence = sentence.strip()
            if not sentence:
                continue
            for piece in _split_long_sentence(sentence, max_words):
                sentences.append((piece, page))
    return sentences


def _pack_sentences(
    sentences: list[tuple[str, int]],
    target_words: int = STRUCTURED_TARGET_WORDS,
    max_words: int = STRUCTURED_MAX_WORDS,
    min_words: int = STRUCTURED_MIN_WORDS,
) -> list[tuple[str, int]]:
    """Greedy sentence packing into passages of roughly target_words, capped at max_words."""
    packed: list[tuple[str, int]] = []
    current: list[str] = []
    current_words = 0
    first_page = 1
    soft_limit = target_words + 15

    def flush() -> None:
        nonlocal current, current_words
        if current:
            packed.append((" ".join(current), first_page))
        current = []
        current_words = 0

    for sentence, page in sentences:
        words = _word_count(sentence)
        if not current:
            first_page = page
        elif current_words + words > max_words or (current_words >= target_words and current_words + words > soft_limit):
            flush()
            first_page = page
        current.append(sentence)
        current_words += words
    flush()
    return packed


def chunk_structured(
    doc: SourceDocument,
    target_words: int = STRUCTURED_TARGET_WORDS,
    max_words: int = STRUCTURED_MAX_WORDS,
) -> list[Chunk]:
    """Section-aware passages: each chunk belongs to one heading and stays inside it."""
    sections: list[_Section] = []
    current_h1 = ""
    current_h2 = ""
    current: _Section | None = None

    def open_section() -> _Section:
        section = _Section(current_h1, current_h2, [])
        sections.append(section)
        return section

    for block in doc.blocks:
        if block.kind == "h1":
            current_h1, current_h2 = block.text, ""
            current = open_section()
        elif block.kind == "h2":
            current_h2 = block.text
            current = open_section()
        else:
            if current is None:
                current = open_section()
            current.parts.append((block.text, block.page))

    chunks: list[Chunk] = []
    index = 0
    for section in sections:
        if not section.parts:
            continue
        sentences = _section_sentences(section.parts, max_words)
        for text, page in _pack_sentences(sentences, target_words=target_words, max_words=max_words):
            if _word_count(text) < 3:
                continue
            index += 1
            embed_text = f"{doc.title} — {section.path}\n{text}"
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.id}-{index:03d}",
                    doc_id=doc.id,
                    doc_number=doc.number,
                    doc_title=doc.title,
                    doc_filename=doc.filename,
                    section=section.title,
                    section_path=section.path,
                    page=page,
                    text=text,
                    embed_text=embed_text,
                    words=_word_count(text),
                    kind="structured",
                )
            )
    return chunks


def build_chunks(documents: list[SourceDocument], mode: str) -> list[Chunk]:
    """mode: 'baseline' (fixed windows) or 'improved' (section-aware)."""
    chunks: list[Chunk] = []
    for doc in documents:
        if mode == "baseline":
            chunks.extend(chunk_fixed(doc))
        elif mode == "improved":
            chunks.extend(chunk_structured(doc))
        else:
            raise ValueError(f"Unknown chunking mode: {mode}")
    return chunks
