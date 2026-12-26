"""Live API smoke tests against a running Sootra server.

Usage (with the app already running):
    py scripts/check_api.py
    py scripts/check_api.py --base-url http://127.0.0.1:8010 --out reports/api_checks.json

Checks the static app, every GET endpoint, four validation paths and three real
chat turns (improved Q03, improved unanswerable Q14, baseline Q03). The three
chat turns call the configured hosted LLM (about 1-2 s each on Groq). Exits
non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "reports" / "api_checks.json"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description="Sootra live API checks")
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    out: dict = {"base_url": args.base_url, "checks": []}

    def check(name: str, ok: bool, detail: str = "") -> None:
        out["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)

    with httpx.Client(base_url=args.base_url, timeout=180.0) as client:
        r = client.get("/")
        check(
            "GET / serves the SPA",
            r.status_code == 200 and "Sootra" in r.text and "/static/app.js" in r.text,
            f"status={r.status_code} bytes={len(r.content)}",
        )
        r = client.get("/static/app.js")
        check("GET /static/app.js", r.status_code == 200 and len(r.text) > 10000, f"status={r.status_code} bytes={len(r.content)}")
        r = client.get("/static/styles.css")
        check("GET /static/styles.css", r.status_code == 200 and len(r.text) > 10000, f"status={r.status_code} bytes={len(r.content)}")

        health = client.get("/api/health").json()
        check(
            "GET /api/health",
            health["status"] == "ok" and health["indexed"] == {"baseline": 61, "improved": 105} and health["dim"] == 384,
            json.dumps({"llm": health["llm"]["label"], "indexed": health["indexed"]}),
        )

        samples = client.get("/api/samples").json()["samples"]
        check(
            "GET /api/samples",
            len(samples) == 6 and {s["category"] for s in samples} == {"single_source", "multi_source", "unanswerable"},
            ", ".join(f"{s['id']}:{s['category']}" for s in samples),
        )

        docs = client.get("/api/documents").json()
        check(
            "GET /api/documents",
            len(docs["documents"]) == 9 and sum(d["chunks_improved"] for d in docs["documents"]) == 105 and bool(docs.get("disclaimer")),
            f"{len(docs['documents'])} docs, disclaimer={len(docs.get('disclaimer', ''))} chars",
        )

        ev = client.get("/api/evaluation")
        evj = ev.json()
        # Note: a post-run `rescoring` block may be present in the shipped report, but a
        # fresh evaluate.py run has none, so its presence is not required here.
        check(
            "GET /api/evaluation",
            ev.status_code == 200
            and evj["status"] == "complete"
            and len(evj["answer_comparison"]["improved"]["results"]) == 15,
            f"status={evj['status']} improved_pass={evj['answer_comparison']['improved']['summary']['pass_rate_overall']}",
        )

        evf = client.get("/api/evaluation/file")
        check(
            "GET /api/evaluation/file",
            evf.status_code == 200 and evf.headers.get("content-type", "").startswith("application/json") and len(evf.content) > 100000,
            f"bytes={len(evf.content)}",
        )

        # Validation paths
        r = client.post("/api/chat", json={"question": "   ", "mode": "improved"})
        check("POST /api/chat whitespace-only question -> 400", r.status_code == 400, f"status={r.status_code} detail={r.json().get('detail')}")
        r = client.post("/api/chat", json={"question": "x" * 501, "mode": "improved"})
        check("POST /api/chat >500 chars -> 422", r.status_code == 422, f"status={r.status_code}")
        r = client.post("/api/chat", json={"question": "How is wool washed?", "mode": "bogus"})
        check("POST /api/chat unknown mode -> 422", r.status_code == 422, f"status={r.status_code}")
        r = client.post("/api/chat", json={"mode": "improved"})
        check("POST /api/chat missing question -> 422", r.status_code == 422, f"status={r.status_code}")

        # Live chat: improved Q03 (should answer with [S1] and cite quality_inspection)
        t0 = time.time()
        r = client.post(
            "/api/chat",
            json={
                "question": "Under the four-point system, how are defects over 9 inches scored, and what average points per 100 square yards causes a roll to be rejected?",
                "mode": "improved",
            },
        )
        res = r.json()
        ok = (
            r.status_code == 200
            and res["mode"] == "improved"
            and not res["refused"]
            and res["guardrail"]["attribution"] in ("explicit", "auto")
            and len(res["citations"]) >= 1
            and all(c["doc_id"] == "quality_inspection" for c in res["citations"])
            and "20 points" in res["answer"]
        )
        check(
            "POST /api/chat improved Q03",
            ok,
            f"status={r.status_code} attribution={res.get('guardrail', {}).get('attribution')} cites={[c['doc_id'] for c in res.get('citations', [])]} latency={time.time() - t0:.1f}s",
        )
        out["improved_q03"] = {
            "answer": res["answer"],
            "refused": res["refused"],
            "citations": [
                {"n": c["citation_number"], "doc_id": c["doc_id"], "section": c.get("section_path"), "page": c.get("page")}
                for c in res["citations"]
            ],
            "guardrail": res["guardrail"],
            "timings_ms": res["timings_ms"],
            "provider": res["provider"],
            "variant": res["variant"],
            "top_k": res["top_k"],
            "retrieved": [
                {
                    "rank": p["rank"],
                    "chunk_id": p["chunk_id"],
                    "dense": p["dense_score"],
                    "bm25": p["bm25_score"],
                    "rrf": p["rrf_score"],
                    "cited": p["citation_number"],
                }
                for p in res["retrieved"]
            ],
        }
        print("   answer:", res["answer"].replace("\n", " ")[:260])

        # Live chat: improved unanswerable Q14 (should refuse with zero citations)
        t0 = time.time()
        r = client.post(
            "/api/chat",
            json={"question": "How many kilograms of CO2 does recycled polyester save per kilogram compared with virgin polyester?", "mode": "improved"},
        )
        res14 = r.json()
        ok = r.status_code == 200 and res14["refused"] is True and res14["citations"] == [] and res14["refusal_trigger"] == "llm_refusal"
        check(
            "POST /api/chat improved Q14 refuses",
            ok,
            f"status={r.status_code} trigger={res14.get('refusal_trigger')} cites={len(res14.get('citations', []))} latency={time.time() - t0:.1f}s",
        )
        out["improved_q14"] = {
            "answer": res14["answer"],
            "refusal_trigger": res14["refusal_trigger"],
            "guardrail": res14["guardrail"],
            "timings_ms": res14["timings_ms"],
        }

        # Live chat: baseline Q03 (raw output; labels extracted only if present)
        t0 = time.time()
        r = client.post(
            "/api/chat",
            json={
                "question": "Under the four-point system, how are defects over 9 inches scored, and what average points per 100 square yards causes a roll to be rejected?",
                "mode": "baseline",
            },
        )
        resb = r.json()
        ok = (
            r.status_code == 200
            and resb["mode"] == "baseline"
            and resb["guardrail"]["checked"] is False
            and resb["guardrail"]["attribution"] == "none"
            and resb["variant"] == "dense_fixed"
            and len(resb["retrieved"]) == 4
        )
        check(
            "POST /api/chat baseline Q03",
            ok,
            f"status={r.status_code} cites={len(resb.get('citations', []))} raw_len={len(resb.get('raw_answer', ''))} latency={time.time() - t0:.1f}s",
        )
        out["baseline_q03"] = {
            "answer": resb["answer"],
            "raw_answer": resb["raw_answer"],
            "guardrail": resb["guardrail"],
            "citations": [c["doc_id"] for c in resb["citations"]],
            "timings_ms": resb["timings_ms"],
            "variant": resb["variant"],
            "top_k": resb["top_k"],
        }
        print("   answer:", resb["answer"].replace("\n", " ")[:260])

    out["passed"] = all(c["ok"] for c in out["checks"])
    out["passed_count"] = sum(1 for c in out["checks"] if c["ok"])
    out["total"] = len(out["checks"])
    print(f"{out['passed_count']}/{out['total']} checks passed — " + ("ALL OK" if out["passed"] else "SOME CHECKS FAILED"))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
