# Voice AI Employee

Upload a PDF, type a question, hear a spoken answer grounded strictly in that document.
If the answer isn't in the document, it says so instead of inventing one.

Built for **latency** — specifically time-to-first-token and time-to-first-audio.

---

## Quick start

```bash
uv venv && uv pip install -e .
```

Put a Groq key in `.env` (free tier at https://console.groq.com/keys):

```
GROQ_API_KEY=gsk_...
```

```bash
uv run uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000. Without a key the app still runs — retrieval works and the
UI falls back to the browser's built-in `speechSynthesis` voice.

---

## The insight behind the design

Groq generates ~250 tok/s ≈ 11,000 words/min. Speech plays at ~150 words/min — **~75×
slower**. After the first audio chunk the LLM is never the bottleneck; the playback
buffer stays full on its own.

So perceived latency is **entirely time-to-first-audio**. Token throughput barely
matters; what matters is anything *serial and before the first token*. That single fact
drives every decision below — including taking a 70B model over an 8B one, since the
~120ms of extra TTFT is the whole perceptual cost and it buys much better grounded
abstention.

---

## Architecture

```
Browser ──── one WebSocket (opened on page load) ────► FastAPI
   ▲                                                     │
   │  JSON text frames  +  binary PCM frames             ▼
   │                                            LangGraph (2 nodes)
   │                                                     │
   │                    ┌── retrieve (pure Python, no LLM) ──┐
   │                    │                                    │
   │             low score? ──► refuse (cached WAV)   generate (Groq stream)
   │                                    ▲                    │
   └─────────────────────────── fan-out ├────────────────────┘
                                   │    └── model refused? same cached WAV
                                   ├──► text delta  (every token, immediately)
                                   └──► chunker ──► Orpheus (serial) ──► PCM
```

The fan-out is the structural point: text delivery and speech synthesis are **siblings**
consuming one token stream from token #1, not sequential stages.

| Module | Job |
|---|---|
| [`app/main.py`](app/main.py) | FastAPI wiring, warm-up lifespan, `/upload`, `/ws` |
| [`app/config.py`](app/config.py) | Every tunable, each with its latency rationale |
| [`app/ingest.py`](app/ingest.py) | PyMuPDF extraction, boilerplate stripping, chunking |
| [`app/embeddings.py`](app/embeddings.py) | Local ONNX bge-small-en |
| [`app/store.py`](app/store.py) | numpy index, cosine search, SHA-256 doc cache |
| [`app/graph.py`](app/graph.py) | LangGraph: `retrieve → (refuse \| generate)` |
| [`app/tts.py`](app/tts.py) | Orpheus chunker + ordered synthesis |
| [`app/session.py`](app/session.py) | Per-question fan-out and metrics |
| [`app/static/index.html`](app/static/index.html) | Vanilla JS + Web Audio, no build step |

---

## Decisions that cost or saved time

**In-process numpy, not a vector database.** A 200-page PDF is ~800 chunks × 384 dims ×
4 bytes ≈ 1.2MB. One matmul is ~0.4ms and *exact* — no ANN recall loss. ChromaDB would
add 5–20ms per query plus index building; a hosted vector DB adds a 30–80ms network hop
and a failure mode. Search sits behind one function so swapping in Qdrant past ~100k
chunks is a one-function change.

**Local embeddings.** Query embedding is serial dead time before retrieval, before the
LLM, before any audio. Local ONNX measures **5.7ms** against ~110ms for a hosted API.

**Exactly two graph nodes.** The tutorial shape
(`classify → rewrite → retrieve → grade_docs → generate → check_hallucination`) puts an
LLM round trip in front of the answer for every extra node — 300–800ms each. A
doc-grading node alone would roughly triple time-to-first-audio. A post-hoc
hallucination check isn't just slow, it's incoherent in a streaming system: by the time
it could run, the words have already been spoken.

**Streaming via `stream_mode="custom"`.** Token-granular, and it drives the
already-warmed `AsyncGroq` client from lifespan directly. (`stream_mode="updates"` would
be the trap — it only emits once a node *finishes*, silently destroying TTFT while
appearing to work.)

**One WebSocket opened on page load**, before the user types, so the TCP+TLS handshake is
already paid for. Measured round-trip: **1.9ms**.

**Raw PCM over Web Audio, not MP3 over MSE.** No decode step, and gapless because each
buffer is scheduled at the exact end of the previous one. Verified: a 6000-sample
24kHz frame advances the timeline by exactly 0.2500s.

**Warm-up as a feature.** The first query would otherwise pay for the ONNX model load,
its lazy arena allocation, a TLS handshake to Groq, another for TTS, and the first
synthesis of the refusal line — 300–800ms landing on whichever question is asked first,
which in a demo is the one being measured.

### Working within Orpheus's constraints

Groq's TTS has **no streaming API, a hard 200-character limit, WAV only, no batching**.
So the technique is pipelining plus reordering: split the token stream into utterance
chunks, fire each request the moment its text is ready over one pooled HTTP/2 client,
and emit results in sequence order even though they may complete out of order.

The opener is sized separately from the body. Body chunks take the *latest* boundary
within ~190 chars; the opener takes the *earliest* within 36, because its length is
time-to-first-audio. An early version searched backwards for both and produced a 55-char
opener where 31 was available.

**Measurement then reversed two of these decisions**, which is documented below under
[Where reality differed from the plan](#where-reality-differed-from-the-plan): synthesis
turned out to be dominated by a fixed per-request overhead rather than per-character
cost, and concurrent requests are rejected outright by Groq's burst limiter. The pipeline
is now serial with the largest chunks the 200-char cap allows.

---

## Measured

Test document: a synthetic 10-page employee handbook. 8 in-scope questions over a live
server, `llama-3.3-70b-versatile` on Groq.

| Stage | Measured | Budget |
|---|---|---|
| **Time to first token** | **303ms** median · 331ms p95 · 168ms best | 260ms |
| Retrieval (embed + numpy search) | **19.6ms** median | ~10ms |
| — of which numpy search | ~0.4ms | 0.4ms |
| Server total per answer | **399ms** median | — |
| PDF parse (10 pages) | **16ms** | 10–50ms |
| Full ingest (parse + chunk + embed) | **312ms** | — |
| Re-upload (SHA-256 cache hit) | **0.05ms** | instant |
| WebSocket round-trip | **1.9ms** | ~1ms |
| Warm boot (model cached) | **992ms** | — |
| Off-domain refusal (zero-LLM gate) | **18–33ms** | ~10ms |

**Grounding — the result that matters:**

| | |
|---|---|
| In-scope questions answered correctly | **8 / 8** |
| On-topic but absent questions refused | **4 / 4** — zero hallucination |
| Off-domain questions caught by the cheap gate | **2 / 2** |

The absent set was chosen to be genuinely hard: pension scheme, maternity leave, company
car, bonus structure — all plausible handbook topics this handbook simply doesn't cover,
and all scoring high enough that no similarity threshold could catch them. The prompt
refused every one verbatim.

### A number that moved under measurement

An early benchmark reported query embedding at 5.7ms and retrieval at 9.7ms. That was a
tight loop keeping the ONNX session hot, and it is not representative. Spaced out like
real traffic, retrieval is **~20ms**, which is what the live server shows.

There is no optimisation hiding there — it was checked:

| Strategy | Median |
|---|---|
| `to_thread`, tight loop (the misleading benchmark) | 8.8ms |
| `to_thread`, spaced like real requests | **20.6ms** |
| Dedicated single worker thread, spaced | 18.7ms |
| Synchronous inline, no executor | **25.7ms** |

Running it inline is *slower* than threading, so `asyncio.to_thread` is both the fastest
option and the one that keeps the event loop free. The cost is inherent to spaced ONNX
inference. It could be driven back toward ~9ms with a periodic keepalive encode, but that
burns CPU continuously to save ~10ms on a ~300ms TTFT — not a trade worth making.

### End-to-end with Orpheus audio

| | Measured | Target | |
|---|---|---|---|
| Time to first token | 1000ms median (range 158–1202) | 260ms | ✗ |
| **Time to first audio** | **1778ms** median (1395–1898) | 900ms | **✗ missed** |
| Chunks per answer | 2 | — | |
| Audio format | 24000 Hz, mono, s16le | — | resolved |

Output verified genuine, not silence: a captured answer is **11.92s** of speech at
24kHz, peak amplitude 18064, 69.7% non-silent, reassembled from 2 ordered chunks.

**The 900ms gate was missed, by roughly 2×.** Two causes, neither fixable in this code:

**1. Orpheus costs ~500ms fixed per request, not ~100 chars/sec.** The budget assumed
synthesis time scaled with length, so a tiny opener would be nearly free. Measured, the
curve is dominated by a constant:

| Opener | Synthesis |
|---|---|
| 10 chars | 442ms |
| 40 chars | 685ms |
| 90 chars | 1365ms |

A short opener still roughly halves time-to-first-audio, so that decision was right — but
it buys ~250ms, not the ~900ms the original model implied. The floor is the fixed cost.

**2. Groq's LLM TTFT is far more variable than assumed.** Measured with audio entirely
disabled, across three runs: **158ms, 305ms, 782ms, 1202ms.** Back-to-back requests were
*slower* (442ms, 634ms median) than requests spaced 4s apart (305ms median), consistent
with throttling under load. An early 8-question run median of 303ms was a quiet-period
sample, not a stable figure. This is service-side and independent of the audio path.

Reaching the 900ms target needs a TTS provider with a low fixed cost — Cartesia Sonic's
~40–90ms TTFB would put time-to-first-audio at roughly TTFT + 150ms. On a Groq-only
stack, **~1.1–1.9s is the floor.**

### Where reality differed from the plan

Three assumptions in the design survived scrutiny but not measurement:

| Assumed | Measured | Consequence |
|---|---|---|
| ~30 requests/min | **100 requests per ~6.5 hours** | request count is the scarce resource, not time |
| Concurrent fan-out | 3 simultaneous ⇒ **two 429s, one success** | pipeline made serial |
| ~100 chars/sec synthesis | ~500ms fixed + ~4–7ms/char | chunks enlarged to the 200-char cap |

Since Orpheus generates at 4–6× realtime, serialising cost nothing: each chunk
synthesises well inside the playback time of the one before it. The eager-task +
semaphore structure meant this was a one-constant change with the ordering logic
untouched.

### On the refusal threshold

The plan assumed a similarity gate would catch out-of-scope questions. Measured on the
test handbook:

```
in-scope  top-1 : 0.619 .. 0.851
off-domain      : 0.389 ("capital of Peru"), 0.443 ("reset my Netflix password")
on-topic-absent : 0.609 ("is there a pension scheme?")
```

That last line is the whole story. Cosine similarity measures **topical relatedness, not
answerability** — a question can be entirely on-topic and still unanswerable, and no
threshold separates those. Stripping repeated page headers (which were inflating every
chunk's baseline similarity) improved prompt efficiency but did *not* open the gap.

So the gate is a cheap optimisation for the absurd tail, **not** the primary refusal
mechanism — the prompt does the real work. The threshold sits at 0.45, well below the
worst observed real question, because the error costs are asymmetric: a false refusal
breaks the core feature, while a missed fast path merely routes an off-topic question
through the LLM, which refuses correctly anyway and only costs ~600ms.

Because the prompt is where refusals actually happen, the cached refusal audio is wired
to **both** paths. While a streaming answer could still turn out to be the refusal line,
its tokens are withheld from the chunker; if it is, the startup WAV is replayed and
Orpheus is never called. Real answers diverge within a token or two ("In the handbook…"
fails on its second character), and the chunker would not have emitted an opener before
20 characters anyway, so the hold costs nothing measurable. Matching is done on
normalised text — casefolded, punctuation stripped — because an exact comparison was
one typographic apostrophe away from silently misclassifying a correct refusal.

---

## Deliberately out of scope

- **OCR for scanned PDFs** — seconds per page. Detected and reported as a clean 422.
- **Voice input (STT)** — the brief is typed question → spoken answer. Adding mic input
  would put VAD endpointing (200–500ms, and the dominant term) in front of everything.
- **Multi-document / multi-tenant** — one PDF per session, in memory. This is the point
  at which a real vector DB would start earning its latency cost.
- **Conversation memory** — no checkpointer on the hot path; it would serialise state
  every superstep to persist something that lives fine on the connection object.

## Known limitations

- **Free-tier Orpheus allows ~100 requests per ~6.5 hours**, not per minute. At 2 chunks
  per answer that is roughly **50 spoken answers per window**, after which audio stops
  until it resets. This is the single hardest limit on the project. A 429 surfaces as an
  `audio_error` frame with the retry-after value while text keeps streaming, and it is
  deliberately not retried — retry-after is typically 6s, and a silent 6s gap mid-answer
  is more confusing than an explicit message. Refusals cost **zero** requests: the line
  is a constant, synthesised once at startup and replayed on both refusal paths.
- Answers are capped at 2–3 sentences, which keeps most responses to 2 TTS requests.
- The index is per-process and in memory; restarting drops it.
- Every Orpheus chunk boundary is a hard seam, since the API has no continuation support.
