"""Ask Sootra a question from the command line (same pipeline as the web app).

Examples:
    python scripts/ask.py "What is the minimum insurance cover under CIF?"
    python scripts/ask.py --mode baseline "What is the minimum insurance cover under CIF?"
    python scripts/ask.py --json "What are the MOQs for woven styles?"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sootra.embeddings import Embedder  # noqa: E402
from sootra.index import SearchIndex  # noqa: E402
from sootra.llm import build_llm  # noqa: E402
from sootra.rag import RagPipeline  # noqa: E402


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description="Ask the Sootra RAG assistant")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["improved", "baseline"], default="improved")
    parser.add_argument(
        "--provider",
        default=None,
        help="groq | gemini | openai | auto (default: SOOTRA_LLM_PROVIDER or groq)",
    )
    parser.add_argument("--json", action="store_true", help="print the full JSON response")
    args = parser.parse_args()

    pipeline = RagPipeline(
        Embedder(),
        reranker=None,  # the shipped pipeline uses hybrid retrieval without a reranker
        llm=build_llm(args.provider),
        baseline_index=SearchIndex.load("baseline"),
        improved_index=SearchIndex.load("improved"),
    )
    response = pipeline.answer(args.question, mode=args.mode)
    if args.json:
        print(json.dumps(response, indent=2, ensure_ascii=False))
        return
    print(f"Provider : {response['provider']['label']}   Mode: {response['mode']}")
    print(f"Question : {response['question']}\n")
    print(response["answer"])
    print()
    if response["refused"]:
        print(f"[refused via {response['refusal_trigger']}] {response['refusal_reason']}")
    if response["citations"]:
        print("Sources:")
        for source in response["citations"]:
            location = f"{source['doc_title']} — {source['section']}" if source["section"] else source["doc_title"]
            print(f"  [{source['citation_number']}] {location} (page {source['page']})")
    timings = response["timings_ms"]
    print(f"Timing   : retrieval {timings['retrieval']} ms, llm {timings['llm']} ms, total {timings['total']} ms")


if __name__ == "__main__":
    main()
