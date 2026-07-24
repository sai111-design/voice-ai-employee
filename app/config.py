"""Every tunable in one place.

Each constant that affects latency carries the reason for its value, because the
numbers are the deliverable — a reader should be able to see *why* 700 and not 2000.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
# fastembed downloads ~130MB of ONNX here on first run; keeping it in-project makes
# the cold-start cost visible rather than hidden in a user-global cache.
EMBED_CACHE_DIR = ROOT / ".fastembed_cache"

# ----------------------------------------------------------------------------- auth
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# ------------------------------------------------------------------------------ llm
# 70B over 8B deliberately. At 75x realtime headroom the extra ~120ms of TTFT is the
# entire perceptual cost, and it buys markedly better grounded abstention — which is
# an explicit requirement, not a nice-to-have.
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_TEMPERATURE = 0.0  # grounded extraction, not creative writing
# A hard ceiling, not the target length: the prompt asks for 2-3 sentences and that is
# what shapes the answer. This exists so a runaway generation cannot produce minutes of
# speech and a dozen TTS requests.
LLM_MAX_TOKENS = 300

# ------------------------------------------------------------------------------ tts
# Groq Orpheus. Verified constraints (console.groq.com/docs/text-to-speech/orpheus):
#   - POST /openai/v1/audio/speech, OpenAI-compatible
#   - max 200 chars per request, WAV only, no streaming param, no batching
#   - ~500ms fixed cost per request plus ~4-7ms/char (measured; the documented
#     ~100 chars/sec model implies a per-character curve that does not hold)
#   - free tier is ~100 requests per ~6.5 hours, i.e. rationed by count, not rate
TTS_MODEL = os.getenv("TTS_MODEL", "canopylabs/orpheus-v1-english")
TTS_VOICE = os.getenv("TTS_VOICE", "troy")  # autumn diana hannah austin daniel troy
TTS_ENDPOINT = "https://api.groq.com/openai/v1/audio/speech"
TTS_HARD_CHAR_LIMIT = 200  # API limit. Never exceed.

# The single biggest lever on time-to-first-audio. Everything after the first chunk
# rides an ~8x realtime buffer, so later chunks are sized for *fewer requests*
# (rate-limit headroom) rather than speed.
TTS_FIRST_CHUNK_MIN_CHARS = 20  # don't flush a 3-word fragment; prosody suffers
# Tight on purpose. Measured cost is dominated by a ~500ms fixed per-request overhead
# rather than per-character synthesis, but a short opener still roughly halves
# time-to-first-audio: 10 chars measured 442ms against 90 chars at 1365ms. The 36-char
# ceiling forces a word-boundary cut when no comma arrives early.
#
# This also doubles as the opener's flush timer: Groq emits ~1 token/4ms, so 36 chars
# arrive in ~35ms. A separate racing timer would add concurrency complexity to cover a
# stall that only happens once the LLM stream is already broken.
TTS_FIRST_CHUNK_MAX_CHARS = 36

# As large as the 200-char API cap allows. This reversed during measurement: the free
# tier permits only ~100 TTS requests per ~6.5 hours, so *request count* is the binding
# resource, not synthesis time. Bigger chunks mean fewer requests per answer and fewer
# payments of the ~500ms fixed overhead.
TTS_BODY_CHUNK_TARGET_CHARS = 190

# Serial, deliberately. Firing 3 concurrent requests returned two HTTP 429s and one
# success - Groq's burst limiter rejects exactly the fan-out this pipeline was designed
# around. Serial costs nothing anyway: Orpheus generates at 4-6x realtime, so a chunk
# synthesises well within the playback time of the chunk before it. The semaphore still
# lets tasks be created eagerly and queue in order, so ordering logic is unchanged.
TTS_MAX_CONCURRENCY = 1

# ----------------------------------------------------------------------- embeddings
# 384-dim ONNX, ~20ms/query on CPU and zero network hops. A hosted embedding API would
# put ~110ms of dead time on the critical path before retrieval even starts.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
# bge models are trained with an asymmetric prefix: queries get it, passages don't.
# Omitting this measurably degrades retrieval quality at zero latency saving.
EMBED_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ------------------------------------------------------------------------ retrieval
# Chunk size is a latency decision, not just a quality one: it sets prompt size, which
# sets prefill time. 4x700 chars ~= 1.1k tokens ~= 40ms prefill. 8x2000 would be ~200ms.
CHUNK_CHARS = 700
CHUNK_OVERLAP_CHARS = 100
TOP_K = 4

# Below this top-1 cosine score we refuse without calling the LLM at all.
#
# This gate is a cheap optimisation for absurd questions, NOT the primary refusal
# mechanism. Measured on the 10-page test handbook:
#     in-scope  top-1: 0.619 .. 0.851
#     off-domain     : 0.389 ("capital of Peru"), 0.443 ("reset my Netflix password")
#     on-topic-absent: 0.609 ("is there a pension scheme?")
# The last line is the whole story: cosine similarity measures topical relatedness, not
# answerability, so a question can be entirely on-topic and still unanswerable. Those
# cases are indistinguishable by score and must be handled by the prompt.
#
# The error costs are asymmetric — a false refusal breaks the core feature, while a
# missed fast-path just routes an off-topic question through the LLM, which refuses
# correctly anyway and only costs ~600ms. So this sits well below the worst observed
# real question (0.619), catching only the clearly off-domain tail.
REFUSE_THRESHOLD = float(os.getenv("REFUSE_THRESHOLD", "0.45"))

REFUSAL_TEXT = (
    "I couldn't find that in the document. "
    "Try asking about something else it covers."
)

# --------------------------------------------------------------------------- limits
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
# The question is interpolated into the prompt verbatim, so its length is prefill time
# on the critical path. Well above any real spoken-style question.
MAX_QUESTION_CHARS = 1000
