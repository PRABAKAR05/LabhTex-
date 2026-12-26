"""Embedding and reranking models, loaded through Hugging Face transformers.

Both models are small enough to run on a 4-core CPU:
  * sentence-transformers/all-MiniLM-L6-v2  (384-d bi-encoder, mean pooling)
  * cross-encoder/ms-marco-MiniLM-L-6-v2     (cross-encoder relevance scorer)

The wrapper avoids the sentence-transformers package so the dependency list stays
short and pinned to packages already required elsewhere (torch + transformers).
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

from sootra.config import EMBED_MODEL, RERANK_MODEL

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


class Embedder:
    """Bi-encoder: mean-pooled token embeddings, L2-normalised."""

    def __init__(self, model_name: str = EMBED_MODEL, max_length: int = 256) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, dtype=torch.float32)
        self.model.eval()

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 32, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            output = self.model(**encoded)
            hidden = output.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            pooled = summed / counts
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.cpu().numpy().astype(np.float32))
        return np.vstack(vectors)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([query], is_query=True)[0]


class Reranker:
    """Cross-encoder that scores (query, passage) pairs jointly."""

    def __init__(self, model_name: str = RERANK_MODEL, max_length: int = 384) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float32)
        self.model.eval()

    @torch.inference_mode()
    def score(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        if not passages:
            return []
        scores: list[float] = []
        for start in range(0, len(passages), batch_size):
            batch = passages[start : start + batch_size]
            encoded = self.tokenizer(
                [query] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            logits = self.model(**encoded).logits.view(-1)
            scores.extend(float(value) for value in logits.cpu().tolist())
        return scores


def cosine_scores(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Cosine similarity for L2-normalised rows (equivalent to FAISS inner product)."""
    return matrix @ query
