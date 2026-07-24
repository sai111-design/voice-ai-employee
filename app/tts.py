"""Groq Orpheus TTS: pipelined requests, strictly ordered playback.

Orpheus has no streaming API and a hard 200-character limit per request, so the usual
"open a websocket and push text at it" approach is unavailable. The technique instead:

  1. Split the LLM token stream into utterance-sized chunks as it arrives.
  2. Make the *first* chunk deliberately tiny. Synthesis cost turned out to be dominated
     by a ~500ms fixed per-request overhead rather than per-character work, but a short
     opener still roughly halves time-to-first-audio: 10 chars measured 442ms against
     90 chars at 1365ms.
  3. Fire every chunk's request the instant its text is ready, over one pooled HTTP/2
     client — never pay a TLS handshake per chunk.
  4. Yield results in sequence order even though they may complete out of order.

Requests are issued serially (TTS_MAX_CONCURRENCY = 1): firing three at once returned
two HTTP 429s and one success, so Groq's burst limiter rejects exactly the fan-out this
was designed around. It costs nothing — Orpheus generates at 4-6x realtime, so a chunk
synthesises well inside the playback time of the one before it. Tasks are still created
eagerly and drained FIFO, so the ordering logic is unchanged and raising the constant is
all that would be needed on a provider that permits concurrency.

After the opener there is roughly 8x realtime headroom, so later chunks are sized to
minimise *request count* for rate-limit headroom rather than to minimise latency.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from app import config

log = logging.getLogger(__name__)

# Ordered by how natural a break they make. Sentence enders are strongly preferred:
# cutting mid-clause makes Orpheus produce a flat, clipped-sounding fragment.
_SENTENCE_ENDS = ".!?"
_CLAUSE_ENDS = ",;:"


@dataclass(slots=True)
class AudioChunk:
    seq: int
    pcm: bytes
    sample_rate: int
    error: str | None = None


def parse_wav(data: bytes) -> tuple[bytes, int, int, int]:
    """Extract raw PCM from a RIFF/WAVE payload.

    Walks the chunk table rather than assuming the canonical 44-byte header — encoders
    are free to insert LIST/fact chunks, and a hardcoded offset would silently prepend
    metadata bytes to the audio as a burst of noise.

    Returns (pcm, sample_rate, channels, bits_per_sample).
    """
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("response was not a RIFF/WAVE payload")

    pos, rate, channels, bits = 12, 0, 1, 16
    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        chunk_size = int.from_bytes(data[pos + 4 : pos + 8], "little")
        body = pos + 8

        if chunk_id == b"fmt ":
            channels = int.from_bytes(data[body + 2 : body + 4], "little")
            rate = int.from_bytes(data[body + 4 : body + 8], "little")
            bits = int.from_bytes(data[body + 14 : body + 16], "little")
        elif chunk_id == b"data":
            # Streaming encoders sometimes emit a placeholder length (0 or 0xFFFFFFFF).
            # Trust the bytes we actually received when the declared size doesn't fit.
            end = body + chunk_size if 0 < chunk_size <= len(data) - body else len(data)
            return data[body:end], rate, channels, bits

        pos = body + chunk_size + (chunk_size & 1)  # RIFF chunks are word-aligned

    raise ValueError("RIFF payload contained no data chunk")


def _find_cut(buf: str, lo: int, hi: int, earliest: bool = False) -> int:
    """Best split point in buf[lo:hi], as an index into buf. 0 means "not yet".

    The two modes pull in opposite directions, deliberately:

    - Body chunks search *backwards* for the latest acceptable boundary, preferring the
      most natural break available. Longer utterances mean fewer requests, and after the
      opener there is ~8x realtime headroom so length costs nothing.
    - The opener searches *forwards* for the earliest boundary of any kind, because its
      length is literally time-to-first-audio. Taking a comma at column 25 instead of
      one at column 55 measured worth ~250ms — far more than the slight prosodic cost of
      a shorter opening phrase. Every chunk boundary is already a hard seam here
      (Orpheus has no continuation support), so one more early seam is not a qualitative
      change.
    """
    hi = min(hi, len(buf))
    if hi <= lo:
        return 0

    if earliest:
        for i in range(lo, hi):
            if buf[i] in _SENTENCE_ENDS or buf[i] in _CLAUSE_ENDS or buf[i] == "\n":
                return i + 1
        return 0

    for charset in (_SENTENCE_ENDS, _CLAUSE_ENDS, "\n"):
        for i in range(hi - 1, lo - 1, -1):
            if buf[i] in charset:
                return i + 1
    return 0


def _find_word_cut(buf: str, hi: int) -> int:
    """Fallback split at a word boundary when no punctuation is within reach."""
    hi = min(hi, len(buf))
    space = buf.rfind(" ", 0, hi)
    return space + 1 if space > 0 else hi


async def chunk_text_stream(tokens: AsyncIterator[str]) -> AsyncIterator[str]:
    """Split a live token stream into speakable chunks, opener first.

    Note there is deliberately no flush timer on the opening chunk. Groq emits a token
    roughly every 4ms, so TTS_FIRST_CHUNK_MAX_CHARS (36) is reached in ~35ms and *is*
    the timeout in practice; a racing timer would add real concurrency complexity to
    cover a stall that only happens if the LLM stream has already broken.
    """
    buf = ""
    opening = True

    async for token in tokens:
        buf += token

        if opening:
            if len(buf) < config.TTS_FIRST_CHUNK_MIN_CHARS:
                continue
            cut = _find_cut(buf, config.TTS_FIRST_CHUNK_MIN_CHARS,
                            config.TTS_FIRST_CHUNK_MAX_CHARS, earliest=True)
            if not cut and len(buf) >= config.TTS_FIRST_CHUNK_MAX_CHARS:
                cut = _find_word_cut(buf, config.TTS_FIRST_CHUNK_MAX_CHARS)
            if cut:
                head, buf = buf[:cut].strip(), buf[cut:]
                if head:
                    yield head
                opening = False
            continue

        while len(buf) >= config.TTS_BODY_CHUNK_TARGET_CHARS:
            cut = _find_cut(buf, config.TTS_BODY_CHUNK_TARGET_CHARS // 2,
                            config.TTS_HARD_CHAR_LIMIT)
            if not cut:
                cut = _find_word_cut(buf, config.TTS_HARD_CHAR_LIMIT)
            body, buf = buf[:cut].strip(), buf[cut:]
            if body:
                yield body

    tail = buf.strip()
    if tail:
        yield tail


class TTS:
    """Synthesises text chunks against Orpheus over a shared, pooled HTTP client."""

    def __init__(self, client: httpx.AsyncClient, api_key: str) -> None:
        self._client = client
        self._key = api_key
        # Measured limit is ~100 requests per ~6.5 hours, so request *count* is the
        # scarce resource, not throughput. Unbounded fan-out would burn through it for
        # no gain — the playback buffer is already 8x ahead.
        self._sem = asyncio.Semaphore(config.TTS_MAX_CONCURRENCY)

    @property
    def enabled(self) -> bool:
        return bool(self._key)

    async def synthesize(self, text: str) -> tuple[bytes, int, str | None]:
        """One chunk -> (pcm, sample_rate, error). Never raises."""
        text = text.strip()[: config.TTS_HARD_CHAR_LIMIT]
        if not text:
            return b"", 0, None

        try:
            async with self._sem:
                resp = await self._client.post(
                    config.TTS_ENDPOINT,
                    headers={"Authorization": f"Bearer {self._key}"},
                    json={
                        "model": config.TTS_MODEL,
                        "voice": config.TTS_VOICE,
                        "input": text,
                        "response_format": "wav",
                    },
                )
            if resp.status_code != 200:
                # The upstream body is logged but never forwarded: it is provider
                # detail the client can neither act on nor safely be shown.
                log.warning("orpheus %s: %s", resp.status_code, resp.text[:200])
                # 429 is not a corner case here: the free tier allows only ~100 TTS
                # requests per ~6.5 hours. Deliberately not retried - retry-after is
                # typically 6s, and pausing that long mid-answer leaves a silent gap
                # far more confusing than an explicit message while text keeps
                # streaming. The retry-after value is ours to surface, so it stays.
                if resp.status_code == 429:
                    retry = resp.headers.get("retry-after", "?")
                    return b"", 0, f"Speech rate limit reached (retry after {retry}s)."
                return b"", 0, "Speech synthesis is temporarily unavailable."

            pcm, rate, channels, bits = parse_wav(resp.content)
            if channels != 1 or bits != 16:
                # The browser schedules these buffers as mono signed-16 without
                # inspecting them, so anything else would play as noise. Previously
                # both values were parsed and discarded; failing loudly is cheaper
                # than debugging a burst of static.
                log.error("unexpected audio format: %d channels, %d-bit", channels, bits)
                return b"", 0, "Speech synthesis returned an unsupported audio format."
            return pcm, rate, None

        except Exception as exc:  # noqa: BLE001 - degrade to text-only, never kill the answer
            log.warning("orpheus request failed: %s", exc)
            return b"", 0, "Speech synthesis failed."

    async def stream(self, tokens: AsyncIterator[str]) -> AsyncIterator[AudioChunk]:
        """Token stream in, ordered audio chunks out.

        Tasks are created as soon as each chunk's text is ready (so they overlap) but
        awaited FIFO (so output order is guaranteed). A queue rather than polling means
        the consumer wakes exactly when the next chunk is available.
        """
        queue: asyncio.Queue[asyncio.Task | None] = asyncio.Queue()

        async def produce() -> None:
            try:
                async for chunk in chunk_text_stream(tokens):
                    queue.put_nowait(asyncio.create_task(self.synthesize(chunk)))
            finally:
                queue.put_nowait(None)

        producer = asyncio.create_task(produce())
        seq = 0
        try:
            while True:
                task = await queue.get()
                if task is None:
                    break
                pcm, rate, error = await task
                yield AudioChunk(seq=seq, pcm=pcm, sample_rate=rate, error=error)
                seq += 1
        finally:
            producer.cancel()
            # Requests already queued are now pointless — the consumer has gone away or
            # finished. Cancelling them releases the semaphore for the next answer
            # instead of paying a scarce Orpheus request for audio nobody will hear.
            while not queue.empty():
                pending = queue.get_nowait()
                if pending is not None:
                    pending.cancel()
