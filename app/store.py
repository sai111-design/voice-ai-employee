"""In-process vector index.

Deliberately not a vector database. A 200-page PDF is ~800 chunks x 384 dims x 4 bytes
= ~1.2MB; a single numpy matmul over that is ~0.4ms and *exact*, with none of the recall
loss an ANN index trades away. ChromaDB would add 5-20ms per query plus index building
at ingest, and a hosted vector DB would add a 30-80ms network hop and a failure mode —
both for negative benefit at this scale.

Search is kept behind one function so that swapping in Qdrant past ~100k chunks is a
single-function change rather than an architectural one.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass

import numpy as np

from app import embeddings
from app.ingest import Chunk, parse_pdf

log = logging.getLogger(__name__)


@dataclass(slots=True)
class Hit:
    chunk: Chunk
    score: float


class DocumentIndex:
    """Chunks plus their L2-normalised embedding matrix."""

    def __init__(self, doc_id: str, name: str, chunks: list[Chunk],
                 matrix: np.ndarray) -> None:
        self.doc_id = doc_id
        self.name = name
        self.chunks = chunks
        # (n_chunks, dim), float32, unit rows — so cosine similarity is a plain dot
        # product and search is one BLAS call with no per-query normalisation.
        self.matrix = matrix
        self.pages = len({c.page for c in chunks})

    def search(self, query_vec: np.ndarray, k: int) -> list[Hit]:
        scores = self.matrix @ query_vec  # (n_chunks,)
        k = min(k, len(self.chunks))
        # argpartition is O(n) against argsort's O(n log n); irrelevant at 800 chunks
        # but keeps the hot path honest if the corpus grows.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(chunk=self.chunks[i], score=float(scores[i])) for i in top]


# Keyed by SHA-256 of the file bytes, so re-uploading the same PDF is instant and
# identical content uploaded under a different filename still hits.
_cache: dict[str, DocumentIndex] = {}


def get(doc_id: str) -> DocumentIndex | None:
    return _cache.get(doc_id)


async def build(pdf_bytes: bytes, filename: str) -> tuple[DocumentIndex, dict]:
    """Parse, chunk, embed and index a PDF. Returns the index and stage timings."""
    doc_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]

    if cached := _cache.get(doc_id):
        log.info("cache hit for %s (%s)", filename, doc_id)
        return cached, {"cached": True, "parse_ms": 0, "embed_ms": 0, "total_ms": 0}

    t0 = time.perf_counter()
    chunks = await parse_pdf(pdf_bytes)
    t_parse = time.perf_counter()

    matrix = await embeddings.embed_passages([c.text for c in chunks])
    t_embed = time.perf_counter()

    index = DocumentIndex(doc_id, filename, chunks, matrix)
    _cache[doc_id] = index

    timings = {
        "cached": False,
        "parse_ms": round((t_parse - t0) * 1000, 1),
        "embed_ms": round((t_embed - t_parse) * 1000, 1),
        "total_ms": round((t_embed - t0) * 1000, 1),
    }
    log.info(
        "indexed %s: %d chunks over %d pages (parse %.0fms, embed %.0fms)",
        filename, len(chunks), index.pages, timings["parse_ms"], timings["embed_ms"],
    )
    return index, timings
