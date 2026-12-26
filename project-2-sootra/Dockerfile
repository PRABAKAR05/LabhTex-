# Sootra — Project 2 (FastAPI + local MiniLM embeddings; answer generation via hosted Groq API)
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1 is needed by PyTorch and FAISS on Debian slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch wheel (much smaller than the default CUDA build)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860
# GROQ_API_KEY is supplied at runtime through the environment — never baked into the image.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
