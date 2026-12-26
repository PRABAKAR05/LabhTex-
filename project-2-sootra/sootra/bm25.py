"""A small, dependency-free Okapi BM25 index for lexical retrieval.

Kept in-house (about 70 lines) so the lexical half of hybrid retrieval is easy to
read and needs no extra package. Tokenisation is lowercase Unicode word characters
(splitting on punctuation), which handles terms such as "4-point", "ISO 105-C06"
and "ΔE00" without a special analyser.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from sootra.config import BM25_B, BM25_K1

TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = frozenset(
    """
    a an and are as at be been being by can could did do does for from had has have how i if in into is it its
    me my of on or our shall should so than that the their them then there these they this those to us was we
    were what when where which who whom whose why will with would you your
    """.split()
)


def tokenize(text: str) -> list[str]:
    return [tok for tok in TOKEN_RE.findall(text.lower()) if tok not in STOPWORDS]


class BM25Index:
    """Okapi BM25 over a fixed list of documents (chunks)."""

    def __init__(self, texts: list[str], k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(text) for text in texts]
        self.doc_count = len(self.tokens)
        self.doc_lengths = [len(toks) for toks in self.tokens]
        self.avg_length = (sum(self.doc_lengths) / self.doc_count) if self.doc_count else 0.0
        self.term_freqs = [Counter(toks) for toks in self.tokens]
        doc_freq: Counter[str] = Counter()
        for toks in self.tokens:
            doc_freq.update(set(toks))
        self.doc_freq = doc_freq
        self.idf = {
            term: math.log(1.0 + (self.doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in doc_freq.items()
        }

    def scores(self, query: str) -> list[float]:
        if not self.doc_count:
            return []
        query_terms = tokenize(query)
        out: list[float] = []
        for index in range(self.doc_count):
            freq = self.term_freqs[index]
            length_norm = 1.0 - self.b + self.b * (self.doc_lengths[index] / (self.avg_length or 1.0))
            total = 0.0
            for term in query_terms:
                tf = freq.get(term, 0)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                total += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * length_norm)
            out.append(total)
        return out

    def top_n(self, query: str, n: int) -> list[tuple[int, float]]:
        scored = [(i, s) for i, s in enumerate(self.scores(query)) if s > 0.0]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:n]
