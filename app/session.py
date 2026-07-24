"""Per-question orchestration: run the graph, fan out to text and audio.

The fan-out is the structural point of the whole system. Text delivery and speech
synthesis are *siblings* consuming one token stream from token #1 — not sequential
stages. Waiting for generation to finish before starting TTS would turn a ~670ms
time-to-first-audio into a multi-second one and defeat the premise.

    graph token stream
       |-- JSON text frame   (immediately, every token)
       `-- chunker -> Orpheus (serial, see tts.py) -> ordered PCM -> binary frame

Binary audio frame layout, little-endian, self-describing so it can never race a
separate metadata frame:

    [0:4]  uint32  sequence number
    [4:8]  uint32  sample rate (Hz)
    [8:]           raw PCM, signed 16-bit, mono
"""

from __future__ import annotations

import asyncio
import logging
import struct
import time
from contextlib import aclosing
from typing import Any, AsyncIterator

from fastapi import WebSocket

from app.graph import could_become_refusal

log = logging.getLogger(__name__)

_SENTINEL = object()


def frame(seq: int, sample_rate: int, pcm: bytes) -> bytes:
    return struct.pack("<II", seq, sample_rate) + pcm


class Answer:
    """Runs one question to completion, streaming text and audio concurrently."""

    def __init__(self, sock: WebSocket, graph, tts, refusal_pcm: bytes,
                 refusal_rate: int) -> None:
        self._sock = sock
        self._graph = graph
        self._tts = tts
        self._refusal_pcm = refusal_pcm
        self._refusal_rate = refusal_rate

    async def run(self, doc_id: str, question: str, want_audio: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        m: dict[str, Any] = {"ttft_ms": None, "ttfa_ms": None, "retrieve_ms": None,
                             "refused": False, "audio_chunks": 0}

        token_q: asyncio.Queue = asyncio.Queue()
        audio_task: asyncio.Task | None = None
        use_tts = want_audio and self._tts is not None and self._tts.enabled

        # Tokens are withheld from the TTS queue for as long as the answer could still
        # turn out to be the canonical refusal, so the cached WAV can be served instead
        # of paying Orpheus ~500ms and two requests to synthesise a constant string.
        #
        # The hold is safe because real answers diverge almost immediately — "In the
        # handbook..." fails on its second character — and because the chunker would
        # not have emitted an opener before 20 characters anyway. `None` means "not
        # holding": either audio is off, or nothing was cached to serve.
        held: list[str] | None = [] if (use_tts and self._refusal_pcm) else None

        async def tokens() -> AsyncIterator[str]:
            while True:
                item = await token_q.get()
                if item is _SENTINEL:
                    return
                yield item

        async def pump_audio() -> None:
            """Forward ordered PCM chunks to the client as they complete."""
            # aclosing so that cancelling this task finalises the generator now —
            # which cancels the producer and any queued synthesis — rather than
            # leaving it to the event loop's async-generator finaliser.
            async with aclosing(self._tts.stream(tokens())) as stream:
                async for chunk in stream:
                    if chunk.error:
                        await self._sock.send_json({"type": "audio_error",
                                                    "message": chunk.error})
                        continue
                    if not chunk.pcm:
                        continue
                    if m["ttfa_ms"] is None:
                        m["ttfa_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    m["audio_chunks"] += 1
                    await self._sock.send_bytes(
                        frame(chunk.seq, chunk.sample_rate, chunk.pcm)
                    )

        if use_tts:
            audio_task = asyncio.create_task(pump_audio())

        aborted = False
        try:
            # Two stream modes at once: "custom" carries tokens as the node emits them,
            # "updates" delivers the retrieve node's result the moment it lands — which
            # is still inside the LLM's TTFT window, so sources render for free.
            async for mode, payload in self._graph.astream(
                {"question": question, "doc_id": doc_id},
                stream_mode=["custom", "updates"],
            ):
                if mode == "updates":
                    for node, update in payload.items():
                        if node == "retrieve":
                            m["retrieve_ms"] = update.get("retrieve_ms")
                            await self._sock.send_json({
                                "type": "sources",
                                "sources": update.get("sources", []),
                                "top_score": round(update.get("top_score", 0.0), 3),
                            })
                        elif node == "generate":
                            # Previously dropped, so an LLM-produced refusal — the
                            # *primary* refusal mechanism — was never labelled as one.
                            m["refused"] = bool(update.get("refused"))
                    continue

                kind = payload.get("type")

                if kind == "token":
                    if m["ttft_ms"] is None:
                        m["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    await self._sock.send_json({"type": "token", "text": payload["text"]})
                    if use_tts:
                        if held is None:
                            token_q.put_nowait(payload["text"])
                        else:
                            held.append(payload["text"])
                            if not could_become_refusal("".join(held)):
                                # Diverged: hand the whole withheld prefix to TTS and
                                # stop holding for the rest of this answer.
                                for text in held:
                                    token_q.put_nowait(text)
                                held = None

                elif kind == "refusal":
                    # Fast path: cached audio, no LLM and no synthesis request.
                    m["refused"] = True
                    m["ttft_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    await self._sock.send_json({"type": "token", "text": payload["text"]})
                    if want_audio and self._refusal_pcm:
                        await self._sock.send_bytes(
                            frame(0, self._refusal_rate, self._refusal_pcm)
                        )
                        m["ttfa_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                        m["audio_chunks"] = 1

            # Stream finished with tokens still withheld: the answer never diverged
            # from the refusal line. `refused` comes from the generate node, which has
            # reported by now; if it somehow has not, the tokens fall through to
            # Orpheus exactly as they did before, so the worst case is the old cost.
            if held:
                if m["refused"] and self._refusal_pcm:
                    await self._sock.send_bytes(
                        frame(0, self._refusal_rate, self._refusal_pcm)
                    )
                    m["ttfa_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    m["audio_chunks"] = 1
                else:
                    for text in held:
                        token_q.put_nowait(text)
                held = None
        except asyncio.CancelledError:
            aborted = True
            raise
        finally:
            if use_tts and audio_task is not None:
                # put_nowait: the queue is unbounded, and not awaiting keeps this
                # teardown safe to run while a cancellation is already propagating.
                token_q.put_nowait(_SENTINEL)
                if aborted:
                    # The client is gone. Drop synthesis in flight rather than waiting
                    # out an HTTP request whose audio nobody will hear — Orpheus
                    # requests are the scarcest resource in the system.
                    audio_task.cancel()
                else:
                    try:
                        await audio_task
                    except Exception:  # noqa: BLE001 - audio must never sink the answer
                        log.exception("audio pump failed")

        m["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        await self._sock.send_json({"type": "done", "metrics": m})
        log.info(
            "q=%r ttft=%sms ttfa=%sms retrieve=%sms total=%sms refused=%s",
            question[:48], m["ttft_ms"], m["ttfa_ms"], m["retrieve_ms"],
            m["total_ms"], m["refused"],
        )
        return m
