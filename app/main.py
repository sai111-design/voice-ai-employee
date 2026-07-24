"""FastAPI wiring and startup warm-up.

The warm-up is not boilerplate — it is a latency feature. The first query after boot
would otherwise pay, all at once, for: the ONNX model load and its lazy arena
allocation, a TLS handshake to Groq for the LLM, a second one for TTS, and the first
synthesis of the refusal line. That is 300-800ms landing on whichever question happens
to be asked first, which in a demo is the one being measured.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import config, embeddings, store
from app.graph import build_graph
from app.ingest import UnreadablePDF
from app.session import Answer
from app.tts import TTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("app")


class AppState:
    """Process-wide singletons. Held on app.state, built once during lifespan."""

    def __init__(self) -> None:
        self.http: httpx.AsyncClient | None = None
        self.groq = None  # groq.AsyncGroq
        self.tts: TTS | None = None
        self.graph = None  # compiled LangGraph, built once over the warm client
        # Pre-synthesised refusal audio. "Not in the document" is an explicit
        # requirement and a constant string, so it is synthesised once at startup and
        # replayed thereafter — on the cheap similarity gate *and* whenever the model
        # itself produces the refusal. That saves ~500ms and, more importantly, two
        # requests out of a budget of roughly 100 per 6.5 hours.
        self.refusal_pcm: bytes = b""
        self.refusal_rate: int = 0
        self.ready: bool = False


async def _warm_llm(state: AppState) -> None:
    """One-token completion: opens the TLS connection and primes the client."""
    if state.groq is None:
        return
    t0 = time.perf_counter()
    try:
        await state.groq.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
            temperature=0,
        )
        log.info("llm warm (%s) in %dms", config.LLM_MODEL,
                 (time.perf_counter() - t0) * 1000)
    except Exception as exc:  # noqa: BLE001
        log.warning("llm warm-up failed (continuing): %s", exc)


async def _warm_tts(state: AppState) -> None:
    """Synthesise the refusal line: warms the TTS connection and caches the audio."""
    if state.tts is None or not state.tts.enabled:
        return
    t0 = time.perf_counter()
    pcm, rate, error = await state.tts.synthesize(config.REFUSAL_TEXT)
    if error:
        log.warning("refusal pre-synthesis failed (continuing): %s", error)
        return
    state.refusal_pcm, state.refusal_rate = pcm, rate
    log.info("tts warm, refusal cached (%d bytes @ %dHz) in %dms",
             len(pcm), rate, (time.perf_counter() - t0) * 1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = AppState()
    app.state.svc = state
    t0 = time.perf_counter()

    # HTTP/2 + keep-alive pooling. Every TTS chunk reuses this connection; opening a
    # fresh one per chunk would add ~150ms to each of them.
    state.http = httpx.AsyncClient(
        http2=True,
        timeout=httpx.Timeout(30.0, connect=5.0),
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
    )

    if config.GROQ_API_KEY:
        from groq import AsyncGroq

        state.groq = AsyncGroq(api_key=config.GROQ_API_KEY)
        state.tts = TTS(state.http, config.GROQ_API_KEY)
        state.graph = build_graph(state.groq)
    else:
        state.tts = TTS(state.http, "")
        log.warning(
            "GROQ_API_KEY not set - LLM and Orpheus TTS are disabled. "
            "The UI still runs against the browser speechSynthesis fallback."
        )

    # Independent warm-ups, so startup costs max() rather than sum().
    await asyncio.gather(
        embeddings.warm(),
        _warm_llm(state),
        _warm_tts(state),
    )

    state.ready = True
    log.info("ready in %dms", (time.perf_counter() - t0) * 1000)

    try:
        yield
    finally:
        if state.http is not None:
            await state.http.aclose()


app = FastAPI(title="Voice AI Employee", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(config.STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> JSONResponse:
    """Readiness, not liveness.

    503 until warm-up finishes. Returning 200 while cold tells an orchestrator to send
    traffic to a process whose first question still has to pay for the ONNX model load
    and two TLS handshakes — the exact 300-800ms this app goes to lengths to avoid.
    The body is unchanged, so existing callers keep working.
    """
    state: AppState | None = getattr(app.state, "svc", None)
    ready = bool(state and state.ready)
    return JSONResponse(
        {
            "ready": ready,
            "llm": config.LLM_MODEL if (state and state.groq) else None,
            "tts": config.TTS_MODEL if (state and state.tts and state.tts.enabled) else None,
            "refusal_cached": bool(state and state.refusal_pcm),
            "embed_model": config.EMBED_MODEL,
        },
        status_code=200 if ready else 503,
    )


@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> JSONResponse:
    """Parse, chunk, embed and index a PDF.

    Kept as plain HTTP rather than sharing the WebSocket: ingest is a one-shot
    request/response with no streaming component, and multipart upload over a raw
    socket would be hand-rolled machinery for no latency gain.
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Empty file.")
    if len(raw) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(
            413, f"File exceeds {config.MAX_UPLOAD_BYTES // (1024 * 1024)}MB limit."
        )

    try:
        index, timings = await store.build(raw, file.filename or "document.pdf")
    except UnreadablePDF as exc:
        # Our own message, written for the user, so it is safe and useful to forward.
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - malformed/encrypted PDFs land here
        # The underlying error is PyMuPDF internals: not actionable for the user, and
        # not something to echo back. It stays in the log with a full traceback.
        log.exception("ingest failed for %r", file.filename)
        raise HTTPException(
            400, "Could not read this PDF. It may be encrypted, corrupt or unsupported."
        ) from exc

    return JSONResponse(
        {
            "doc_id": index.doc_id,
            "name": index.name,
            "chunks": len(index.chunks),
            "pages": index.pages,
            "timings": timings,
        }
    )


async def _watch_for_disconnect(sock: WebSocket) -> None:
    """Read the socket while an answer is in flight, purely to notice a closed tab.

    Nothing else reads during `Answer.run`, so without this a client that navigates
    away mid-answer leaves the LLM stream and every remaining Orpheus request running
    to completion — and Orpheus requests are the scarcest resource in the system.

    Frames arriving in this window are dropped rather than queued: the UI disables its
    input for the duration of a question, so anything sent here is out of protocol.
    """
    while True:
        message = await sock.receive()
        if message["type"] == "websocket.disconnect":
            return


@app.websocket("/ws")
async def ws(sock: WebSocket) -> None:
    """One socket per page, opened on load so the handshake is off the critical path.

    Text frames are JSON; audio frames are binary, prefixed with a 4-byte little-endian
    sequence number so ordering is self-describing and cannot race a metadata frame.
    """
    await sock.accept()
    state: AppState = app.state.svc
    await sock.send_json(
        {
            "type": "session",
            "tts_available": bool(state.tts and state.tts.enabled),
            "llm_available": state.groq is not None,
        }
    )

    try:
        while True:
            try:
                msg = await sock.receive_json()
            except WebSocketDisconnect:
                raise
            except (ValueError, TypeError, KeyError):
                # Non-JSON text, a binary frame, or invalid UTF-8. Previously this
                # escaped uncaught and closed the socket — and the page holds exactly
                # one socket with no reconnect, so a single bad frame killed the tab.
                await sock.send_json(
                    {"type": "error", "message": "Malformed message: expected JSON."}
                )
                continue

            if not isinstance(msg, dict):
                await sock.send_json(
                    {"type": "error",
                     "message": "Malformed message: expected a JSON object."}
                )
                continue

            kind = msg.get("type")

            if kind == "ping":
                # Round-trip probe used by the UI to show baseline socket latency.
                await sock.send_json({"type": "pong", "t": msg.get("t")})
                continue

            if kind != "ask":
                await sock.send_json(
                    {"type": "error", "message": f"unhandled message: {kind}"}
                )
                continue

            # str(): a valid JSON object with a non-string question (`{"question": 12}`)
            # would otherwise raise AttributeError on .strip() and drop the socket.
            question = str(msg.get("question") or "").strip()
            doc_id = str(msg.get("doc_id") or "")

            if not question:
                await sock.send_json({"type": "error", "message": "Empty question."})
                continue
            if len(question) > config.MAX_QUESTION_CHARS:
                # Question text goes straight into the prompt, so an unbounded one is
                # unbounded prefill time on the critical path.
                await sock.send_json({
                    "type": "error",
                    "message": f"Question is too long "
                               f"(max {config.MAX_QUESTION_CHARS} characters).",
                })
                continue
            if store.get(doc_id) is None:
                await sock.send_json(
                    {"type": "error", "message": "Upload a PDF before asking."}
                )
                continue
            if state.graph is None:
                await sock.send_json(
                    {"type": "error", "message": "GROQ_API_KEY is not configured."}
                )
                continue

            answer = Answer(
                sock, state.graph, state.tts, state.refusal_pcm, state.refusal_rate
            )
            answer_task = asyncio.create_task(
                answer.run(
                    doc_id=doc_id,
                    question=question,
                    # The client asks for server-side TTS only when it isn't using the
                    # browser speechSynthesis fallback.
                    want_audio=bool(msg.get("audio", True)),
                )
            )
            watcher = asyncio.create_task(_watch_for_disconnect(sock))
            await asyncio.wait(
                {answer_task, watcher}, return_when=asyncio.FIRST_COMPLETED
            )

            if watcher.done():
                # Client vanished mid-answer. Cancelling stops the LLM stream and any
                # queued synthesis immediately instead of finishing them unheard.
                answer_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await answer_task
                with contextlib.suppress(Exception):
                    await watcher  # retrieve any error; the socket is gone regardless
                return

            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher
            try:
                await answer_task
            except WebSocketDisconnect:
                raise
            except Exception:  # noqa: BLE001 - one bad question must not kill the socket
                # Raw exception text (provider payloads, internal state) is logged, not
                # sent: the client cannot act on it and should not see it.
                log.exception("answer failed")
                await sock.send_json({
                    "type": "error",
                    "message": "Something went wrong while answering that. "
                               "Please try again.",
                })

    except WebSocketDisconnect:
        pass
