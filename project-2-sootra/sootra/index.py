"""FAISS-backed vector store, chunk persistence and retrieval primitives.

Two indexes are kept on disk so the evaluation can compare the baseline and the
improved pipeline on the same questions:

    baseline  -> fixed-size chunks + dense retrieval
    improved  -> section-aware chunks + FAISS dense + BM25 hybrid (RRF) + reranking

FAISS is used as an exact inner-product index (IndexFlatIP) over L2-normalised
MiniLM embeddings, so inner product equals cosine similarity and nothing is
approximated or lost.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from sootra.bm25 import BM25Index
from sootra.chunking import Chunk, build_chunks
from sootra.config import HYBRID_CANDIDATES, INDEX_DIR, INDEX_META_PATH, RRF_K
from sootra.documents import SourceDocument
from sootra.embeddings import Embedder


def _files_for(index_dir: Path, mode: str) -> tuple[Path, Path, Path]:
    return (
        index_dir / f"{mode}_chunks.json",
        index_dir / f"{mode}_emb.npy",
        index_dir / f"{mode}.faiss",
    )


def build_indexes(
    documents: list[SourceDocument],
    embedder: Embedder,
    index_dir: Path = INDEX_DIR,
    meta_path: Path = INDEX_META_PATH,
) -> dict:
    """Chunk, embed and index the corpus for both modes; return the metadata."""
    index_dir.mkdir(parents=True, exist_ok=True)
    modes = {}
    for mode in ("baseline", "improved"):
        chunks = build_chunks(documents, mode)
        texts = [c.embed_text for c in chunks]
        embeddings = embedder.encode(texts)
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        dim = embeddings.shape[1]
        faiss_index = faiss.IndexFlatIP(dim)
        faiss_index.add(embeddings)
        chunks_path, emb_path, faiss_path = _files_for(index_dir, mode)
        chunks_path.write_text(
            json.dumps([c.to_dict() for c in chunks], indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        np.save(emb_path, embeddings)
        faiss.write_index(faiss_index, str(faiss_path))
        words = [c.words for c in chunks]
        modes[mode] = {
            "index": mode,
            "chunking": "fixed-size windows" if mode == "baseline" else "section-aware passages",
            "chunks": len(chunks),
            "docs_with_chunks": len({c.doc_id for c in chunks}),
            "dim": int(dim),
            "chunk_words_avg": round(sum(words) / len(words), 1) if words else 0,
            "chunk_words_min": min(words) if words else 0,
            "chunk_words_max": max(words) if words else 0,
            "chunks_with_section": sum(1 for c in chunks if c.section),
            "chunks_with_page": sum(1 for c in chunks if c.page),
            "chunks_files": chunks_path.name,
            "embeddings_file": emb_path.name,
            "faiss_file": faiss_path.name,
            "store": "faiss.IndexFlatIP (exact cosine over L2-normalised MiniLM embeddings)",
        }
    meta = {
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "embedding_model": embedder.model_name,
        "documents": len(documents),
        "modes": modes,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return meta


@dataclass
class ScoredChunk:
    chunk: Chunk
    rank: int
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "doc_title": self.chunk.doc_title,
            "doc_filename": self.chunk.doc_filename,
            "section": self.chunk.section,
            "section_path": self.chunk.section_path,
            "page": self.chunk.page,
            "text": self.chunk.text,
            "words": self.chunk.words,
            "dense_score": None if self.dense_score is None else round(float(self.dense_score), 4),
            "bm25_score": None if self.bm25_score is None else round(float(self.bm25_score), 4),
            "rrf_score": None if self.rrf_score is None else round(float(self.rrf_score), 5),
            "rerank_score": None if self.rerank_score is None else round(float(self.rerank_score), 4),
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
        }


class SearchIndex:
    """Loaded FAISS index + chunks + lazy BM25 for one mode."""

    def __init__(self, mode: str, chunks: list[Chunk], embeddings: np.ndarray, faiss_index: faiss.Index) -> None:
        self.mode = mode
        self.chunks = chunks
        self.embeddings = embeddings
        self.faiss_index = faiss_index
        self._bm25: BM25Index | None = None

    @classmethod
    def load(cls, mode: str, index_dir: Path = INDEX_DIR) -> "SearchIndex":
        chunks_path, emb_path, faiss_path = _files_for(index_dir, mode)
        if not chunks_path.exists() or not faiss_path.exists():
            raise FileNotFoundError(
                f"Index '{mode}' is missing in {index_dir}. Run: py scripts/build_index.py"
            )
        chunks = [Chunk.from_dict(item) for item in json.loads(chunks_path.read_text(encoding="utf-8"))]
        embeddings = np.load(emb_path)
        faiss_index = faiss.read_index(str(faiss_path))
        if faiss_index.ntotal != len(chunks):
            raise ValueError(f"Index '{mode}' is inconsistent: {faiss_index.ntotal} vectors vs {len(chunks)} chunks")
        return cls(mode, chunks, embeddings, faiss_index)

    @property
    def bm25(self) -> BM25Index:
        """BM25 over the enriched passage (title + section path + text), the same text that was embedded."""
        if self._bm25 is None:
            self._bm25 = BM25Index([c.embed_text for c in self.chunks])
        return self._bm25

    def search_dense(self, query_vec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self.faiss_index.ntotal == 0:
            return []
        query = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        scores, indices = self.faiss_index.search(query, min(k, self.faiss_index.ntotal))
        return [(int(i), float(s)) for s, i in zip(scores[0], indices[0]) if i >= 0]

    def search_bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        return self.bm25.top_n(query, k)

    def search_hybrid(
        self,
        query_vec: np.ndarray,
        query: str,
        top_k: int,
        candidates: int = HYBRID_CANDIDATES,
        rrf_k: int = RRF_K,
    ) -> list[ScoredChunk]:
        """Dense top-N + BM25 top-N fused with Reciprocal Rank Fusion."""
        dense = self.search_dense(query_vec, candidates)
        lexical = self.search_bm25(query, candidates)
        pool: dict[int, ScoredChunk] = {}
        for rank, (idx, score) in enumerate(dense, start=1):
            pool[idx] = ScoredChunk(
                chunk=self.chunks[idx], rank=0, dense_score=score, dense_rank=rank, rrf_score=1.0 / (rrf_k + rank)
            )
        for rank, (idx, score) in enumerate(lexical, start=1):
            item = pool.setdefault(idx, ScoredChunk(chunk=self.chunks[idx], rank=0, rrf_score=0.0))
            item.bm25_score = score
            item.bm25_rank = rank
            item.rrf_score = (item.rrf_score or 0.0) + 1.0 / (rrf_k + rank)
        ordered = sorted(pool.values(), key=lambda item: (-(item.rrf_score or 0.0), item.dense_rank or 10**6))
        top = ordered[:top_k]
        for position, item in enumerate(top, start=1):
            item.rank = position
        return top
