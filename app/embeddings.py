"""Local ONNX embeddings (fastembed / BAAI bge-small-en-v1.5).

Local rather than hosted because query embedding sits *serially* on the critical path:
every millisecond here is dead time before retrieval, before the LLM, before any audio.
~20ms local versus ~110ms for a hosted API, and one less network failure mode.

(~20ms, not the ~8ms an early benchmark reported: that figure came from a tight loop
keeping the ONNX session hot. Spaced out like real traffic it settles around 20ms, and
running inline instead of threaded is slower still — see the README.)

fastembed is synchronous and CPU-bound, so every call goes through `asyncio.to_thread`.
Blocking the event loop here would stall all concurrent WebSocket traffic.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Sequence

import numpy as np

from app import config

log = logging.getLogger(__name__)

_model = None  # fastembed.TextEmbedding, populated by warm()


def _load() -> None:
    """Construct the model. Slow (~1-2s) and downloads ~130MB on first ever run."""
    global _model
    if _model is not None:
        return
    from fastembed import TextEmbedding  # imported late; pulls in onnxruntime

    config.EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _model = TextEmbedding(
        model_name=config.EMBED_MODEL,
        cache_dir=str(config.EMBED_CACHE_DIR),
    )


def _embed_sync(texts: Sequence[str]) -> np.ndarray:
    if _model is None:
        raise RuntimeError("embedding model not warmed; call warm() during startup")
    vecs = np.asarray(list(_model.embed(list(texts))), dtype=np.float32)
    # bge already emits near-unit vectors, but normalising explicitly is ~microseconds
    # and lets `store` treat cosine similarity as a plain dot product with no caveats.
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    np.maximum(norms, 1e-12, out=norms)  # guard against a zero vector
    return vecs / norms


async def warm() -> None:
    """Load and exercise the model so the first real query doesn't pay for it.

    The dummy encode matters as much as the load: onnxruntime lazily allocates its
    arena and thread pool on first inference, which is a few hundred ms we would
    otherwise hand to the user's first question.
    """
    await asyncio.to_thread(_load)
    await asyncio.to_thread(_embed_sync, ["warmup"])
    log.info("embeddings ready (%s, %dd)", config.EMBED_MODEL, config.EMBED_DIM)


async def embed_query(text: str) -> np.ndarray:
    """Embed a single search query. Returns a unit vector of shape (EMBED_DIM,)."""
    # bge is trained asymmetrically: queries carry an instruction prefix, passages
    # do not. Skipping this costs real retrieval quality for zero latency gain.
    vecs = await asyncio.to_thread(_embed_sync, [config.EMBED_QUERY_PREFIX + text])
    return vecs[0]


async def embed_passages(texts: Sequence[str]) -> np.ndarray:
    """Embed document chunks. Returns unit vectors of shape (len(texts), EMBED_DIM)."""
    return await asyncio.to_thread(_embed_sync, texts)
