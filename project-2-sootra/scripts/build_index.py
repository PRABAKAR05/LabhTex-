"""Build the baseline and improved FAISS indexes from data/corpus.

Usage:
    python scripts/build_index.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sootra.config import INDEX_DIR, INDEX_META_PATH  # noqa: E402
from sootra.documents import load_documents  # noqa: E402
from sootra.embeddings import Embedder  # noqa: E402
from sootra.index import build_indexes  # noqa: E402


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    started = time.perf_counter()
    documents = load_documents()
    print(f"loaded {len(documents)} documents ({sum(d.page_count for d in documents)} pages)")
    for doc in documents:
        print(f"  {doc.filename:<46s} {doc.format}  {len(doc.blocks):>3} blocks  {len(doc.headings):>2} headings")
    embedder = Embedder()
    print(f"embedding with {embedder.model_name}")
    meta = build_indexes(documents, embedder, index_dir=INDEX_DIR, meta_path=INDEX_META_PATH)
    for mode, info in meta["modes"].items():
        print(
            f"{mode:<9s} chunks={info['chunks']:>3}  dim={info['dim']}  words avg={info['chunk_words_avg']}"
            f"  min={info['chunk_words_min']} max={info['chunk_words_max']}"
            f"  with_section={info['chunks_with_section']}"
        )
    print(f"done in {time.perf_counter() - started:.1f}s -> {INDEX_META_PATH}")


if __name__ == "__main__":
    main()
