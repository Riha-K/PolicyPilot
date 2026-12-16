"""Small BM25 (Okapi) keyword index over the stored chunks.

Dense embeddings miss exact terms such as "electronics", "30 days" or an
error code. BM25 scores chunks by term overlap so those still rank.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from",
    "how", "i", "if", "in", "is", "it", "my", "of", "on", "or", "the", "to",
    "what", "when", "which", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, ids: list[str], documents: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.ids = ids
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(tokenize(doc)) for doc in documents]
        self.doc_lens = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_len = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 0.0

        doc_freq: Counter[str] = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        n = len(documents)
        self.idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        terms = tokenize(query)
        if not terms or not self.ids:
            return []
        scored: list[tuple[str, float]] = []
        for doc_id, tf, length in zip(self.ids, self.term_freqs, self.doc_lens):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1.0))
            for term in terms:
                freq = tf.get(term)
                if freq:
                    score += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]
