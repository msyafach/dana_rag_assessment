"""BM25 keyword search over the chunks in DuckDB, and Reciprocal Rank Fusion.

Embeddings are good at meaning but bad at exact references: "Pasal 1" and
"Pasal 10" look almost the same to them, and a short query like "apa isi pasal 1"
has little meaning to match. BM25 matches the words themselves, so the graph
runs both searches and merges the two rankings with RRF.

The index is built in memory from DuckDB (chunk headings + text) and rebuilt
whenever the set of indexed documents changes.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass

from .metadata_store import MetadataStore

MAX_DF = 0.5
MIN_CHUNKS_FOR_MAX_DF = 10

_WORD = re.compile(r"\w+", re.UNICODE)
# "Pasal 1", "BAB II", "ayat (2)", "huruf a" -> also one token ("pasal_1"), so an
# exact article reference outranks chunks that merely contain "pasal" and "1".
_REFERENCE = re.compile(r"\b(pasal|bab|bagian|ayat|huruf|article|chapter)\s+\(?(\w+)\)?", re.I)
_STOPWORDS = {
    # Indonesian
    "apa", "apakah", "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk",
    "pada", "dalam", "atau", "adalah", "isi", "bagaimana", "siapa", "kapan", "mana",
    "saja", "tentang", "oleh", "sebagai", "tersebut", "akan", "bisa", "dapat",
    "dimaksud", "maksud", "sebagaimana",  # legal boilerplate ("sebagaimana dimaksud")
    # English
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "is", "are", "what", "who",
    "how", "when", "which", "about", "for", "with", "does", "do",
}


def tokenize(text: str) -> list[str]:
    tokens = [t for t in _WORD.findall(text.lower()) if t not in _STOPWORDS]
    tokens += [f"{w.lower()}_{n.lower()}" for w, n in _REFERENCE.findall(text)]
    return tokens


@dataclass
class _Entry:
    chunk_id: str
    doc_id: str
    tf: Counter
    length: int


class BM25Index:
    """Okapi BM25 (k1=1.5, b=0.75) over a fixed list of chunks."""

    def __init__(self, rows: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.entries: list[_Entry] = []
        df: Counter = Counter()
        for r in rows:
            headings = r.get("headings") or "[]"
            if isinstance(headings, str):
                headings = json.loads(headings)
            tokens = tokenize(" ".join(headings) + "\n" + r["text"])
            tf = Counter(tokens)
            df.update(tf.keys())
            self.entries.append(_Entry(r["chunk_id"], r["doc_id"], tf, len(tokens)))
        n = len(self.entries)
        self.avg_len = sum(e.length for e in self.entries) / n if n else 0.0
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # Words in more than half of the chunks ("pasal", "pengaduan" in a regulation
        # about complaints) only add noise; ignored once there are enough chunks to tell.
        self.common = (
            {t for t, f in df.items() if f > n * MAX_DF} if n >= MIN_CHUNKS_FOR_MAX_DF else set()
        )

    def search(
        self, query: str, k: int, doc_ids: list[str] | None = None, min_ratio: float = 0.3
    ) -> list[tuple[str, float]]:
        """Top `k` chunks for `query`, or nothing when every query word is common.

        RRF only sees ranks, so a weak ranking would still pull chunks up as much
        as a strong one. Hence common words are ignored and hits scoring below
        `min_ratio` of the best one are dropped."""
        terms = [
            t for t in dict.fromkeys(tokenize(query)) if t in self.idf and t not in self.common
        ]
        if not terms:
            return []
        allowed = set(doc_ids) if doc_ids else None
        scored = []
        for e in self.entries:
            if allowed is not None and e.doc_id not in allowed:
                continue
            norm = self.k1 * (1 - self.b + self.b * e.length / (self.avg_len or 1))
            score = 0.0
            for t in terms:
                f = e.tf.get(t)
                if f:
                    score += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                scored.append((e.chunk_id, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        if scored:
            scored = [x for x in scored if x[1] >= scored[0][1] * min_ratio]
        return scored[:k]


_lock = threading.Lock()
_cache: dict[str, tuple[tuple, BM25Index]] = {}


def get_index(metadata: MetadataStore) -> BM25Index:
    """The BM25 index for this store, rebuilt when documents are added/removed/re-indexed."""
    key = metadata.chunks_version()
    with _lock:
        cached = _cache.get(str(metadata.path))
        if cached and cached[0] == key:
            return cached[1]
    index = BM25Index(metadata.all_chunks())
    with _lock:
        _cache[str(metadata.path)] = (key, index)
    return index


def search(
    metadata: MetadataStore, query: str, k: int, doc_ids: list[str] | None = None
) -> list[tuple[str, float]]:
    return get_index(metadata).search(query, k, doc_ids)


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
