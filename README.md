# LabhTex — AI/ML Engineer Assignment

This repository contains both projects submitted for the LabhTex AI/ML Engineer assignment.

| Project | Folder | What it does |
|---|---|---|
| **Project 1 — Tantu** | [`project-1-tantu/`](project-1-tantu/) | Textile image similarity search over 1,000 catalogue products using **Marqo-FashionSigLIP** (768-d) with query-side flip TTA, stored in FAISS, and benchmarked against OpenCLIP ViT-B/32. |
| **Project 2 — Sootra** | [`project-2-sootra/`](project-2-sootra/) | RAG textile knowledge assistant over 7 PDFs and 2 TXT documents: local MiniLM embeddings with FAISS + BM25 hybrid retrieval, answer generation through the hosted **Groq** API, cited answers, explicit refusal when information is insufficient, and a 15-question before/after evaluation. |

Each project folder is self-contained: application code, prebuilt indexes, tests, evaluation reports, documentation and screenshots. See each project's own `README.md` for full setup, configuration, architecture and results.

## Quick start

### Project 1 — Tantu

```powershell
cd project-1-tantu
py -m pip install -r requirements.txt
py -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The prebuilt index and 1,000 catalogue images are included, so no dataset download is required to run the app.

### Project 2 — Sootra

```powershell
cd project-2-sootra
py -m pip install -r requirements.txt
$env:GROQ_API_KEY = 'gsk_...'   # free key from https://console.groq.com/keys
py -m uvicorn app:app --host 127.0.0.1 --port 8010
```

Open <http://127.0.0.1:8010>. You can also put the key in a local `.env` or `.groq_key` file (see `.env.example`); both are git-ignored.

## Hosting

Ready-to-run container configuration is included for both apps:

- `project-1-tantu/Dockerfile` and `project-2-sootra/Dockerfile` — CPU-only container images (Python 3.12, port 7860)
- [`deploy/`](deploy/) — Docker Compose stack with Caddy (automatic HTTPS) and a step-by-step guide for a free Oracle Cloud Always Free VM: [`deploy/README.md`](deploy/README.md)

On any Ubuntu VM with Docker and ports 80/443 open:

```bash
git clone https://github.com/PRABAKAR05/LabhTex-.git
cd LabhTex-/deploy
cp .env.example .env    # add GROQ_API_KEY and your two hostnames
docker compose up -d --build
```

## Repository notes

- **No API keys are committed.** `.env`, `.env.local` and `.groq_key` are ignored in both projects.
- **Large raw data is not committed.** Project 1's `data/raw/` (about 826 MB of Lamoda parquet shards) is excluded; the prebuilt index, catalogue CSV and 1,000 catalogue images are included. `project-1-tantu/scripts/prepare_dataset.py` can re-download the raw shards if needed.
- **Standalone submission ZIP archives are kept outside this repository** so the repo contains only the working project files.
