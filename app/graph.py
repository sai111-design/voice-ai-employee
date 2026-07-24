"""LangGraph orchestration: retrieve -> (refuse | generate).

Two nodes, and that is the point. The common Self-RAG / CRAG shape
(classify -> rewrite -> retrieve -> grade_docs -> generate -> check_hallucination)
puts an LLM round trip in front of the answer for every extra node, each costing
300-800ms *before the user hears anything*. A document-grading node alone would roughly
triple time-to-first-audio. Grounding belongs in the prompt, not in extra hops.

A post-hoc hallucination-check node is not merely slow here, it is incoherent: by the
time it could run, the tokens have already been spoken aloud.

Streaming note: this uses `stream_mode="custom"` with `get_stream_writer()` rather than
`stream_mode="messages"`. Both are token-granular (the thing to avoid is `"updates"`,
which only emits once a node has *finished* and would silently destroy TTFT). `custom`
is preferred because it lets the node drive the already-warmed AsyncGroq client from
lifespan directly — `ChatGroq` would construct its own, discarding that warm connection
and adding a per-token LangChain message object for no benefit.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from app import config, embeddings, store

log = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""You are a voice assistant answering questions about one specific document. Your reply is converted to speech and spoken aloud.

Rules:
1. Answer using ONLY the CONTEXT below. Never use outside knowledge, and never guess.
2. If the CONTEXT does not contain the answer, reply with exactly this and nothing else: "{config.REFUSAL_TEXT}"
3. Keep the answer to 2-3 sentences. Lead with the direct answer.
4. Write for the ear: plain spoken sentences. No markdown, no bullet points, no headings, no code, no citations, no page references.
5. Say numbers the way a person would say them out loud."""


_PUNCT = re.compile(r"[^\w\s]")
_WHITESPACE = re.compile(r"\s+")


def _normalise(text: str) -> str:
    """Casefold, drop punctuation, collapse whitespace.

    Dropping punctuation is what makes this resilient to the failure that actually
    happens: the model emitting a typographic apostrophe in "couldn't", which no
    amount of case handling would catch.
    """
    return _WHITESPACE.sub(" ", _PUNCT.sub("", text.casefold())).strip()


_REFUSAL_NORM = _normalise(config.REFUSAL_TEXT)


def is_refusal(text: str) -> bool:
    """Whether the model emitted the canonical refusal, ignoring cosmetic differences.

    An exact `==` here was fragile in a way that mattered: it silently mislabelled a
    correct refusal as an answer, which is precisely the metric the system is judged on.
    """
    return _normalise(text) == _REFUSAL_NORM


def could_become_refusal(partial: str) -> bool:
    """Whether a partial stream could still grow into the refusal line.

    Used to decide, mid-stream, whether the cached refusal audio may still apply. Real
    answers diverge within a token or two ("In the handbook..." fails on the second
    character), so this is cheap to be wrong about.
    """
    return _REFUSAL_NORM.startswith(_normalise(partial))


class QAState(TypedDict, total=False):
    question: str
    doc_id: str
    context: str
    sources: list[dict[str, Any]]
    top_score: float
    answer: str
    refused: bool
    retrieve_ms: float


def _build_context(hits: list[store.Hit]) -> str:
    """Page-tagged passages.

    Page numbers stay in the prompt (they help the model locate the relevant passage)
    but rule 4 forbids speaking them — the UI shows sources visually instead, which
    keeps the spoken answer short without losing attribution.
    """
    return "\n\n".join(f"[page {h.chunk.page}]\n{h.chunk.text}" for h in hits)


async def retrieve(state: QAState) -> QAState:
    """Pure Python: embed, search, build context. No LLM, ~20ms."""
    t0 = time.perf_counter()
    index = store.get(state["doc_id"])
    if index is None:
        return {"context": "", "sources": [], "top_score": 0.0, "retrieve_ms": 0.0}

    qvec = await embeddings.embed_query(state["question"])
    hits = index.search(qvec, config.TOP_K)
    elapsed = (time.perf_counter() - t0) * 1000

    return {
        "context": _build_context(hits),
        "sources": [
            {"page": h.chunk.page, "score": round(h.score, 3), "text": h.chunk.text[:180]}
            for h in hits
        ],
        "top_score": hits[0].score if hits else 0.0,
        "retrieve_ms": round(elapsed, 1),
    }


def route(state: QAState) -> str:
    """Cheap non-LLM gate for clearly off-domain questions.

    Only catches the obvious tail — see the note on REFUSE_THRESHOLD in config. Anything
    ambiguous deliberately falls through to the LLM, whose prompt handles the much harder
    "on-topic but not actually in the document" case.
    """
    if not state.get("context") or state.get("top_score", 0.0) < config.REFUSE_THRESHOLD:
        return "refuse"
    return "generate"


async def refuse(state: QAState) -> QAState:
    """Zero-token refusal.

    Emits a distinct event type rather than a plain token so the orchestrator can serve
    the refusal audio straight from the startup cache instead of routing it through
    Orpheus — roughly instant against ~500ms and one request off a scarce budget.

    The LLM path reaches the same cache by a different route: `generate` reports
    `refused`, and the orchestrator withholds those tokens from TTS. This node exists
    for the cases cheap enough to catch without the LLM at all.
    """
    writer = get_stream_writer()
    writer({"type": "refusal", "text": config.REFUSAL_TEXT})
    return {"answer": config.REFUSAL_TEXT, "refused": True}


def build_graph(groq_client):
    """Compile the graph over a pre-warmed Groq client.

    A closure rather than dependency injection through config: one client, one graph,
    built once at startup. Threading it through RunnableConfig would add ceremony for a
    value that never varies.
    """

    async def generate(state: QAState) -> QAState:
        writer = get_stream_writer()
        parts: list[str] = []

        stream = await groq_client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"CONTEXT:\n{state['context']}\n\nQUESTION: {state['question']}",
                },
            ],
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
            stream=True,
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                parts.append(delta)
                writer({"type": "token", "text": delta})

        answer = "".join(parts)
        # The model was told to emit the refusal string verbatim; detect that so the UI
        # can label it, so metrics separate refusals from real answers, and so the
        # orchestrator can serve the cached refusal audio instead of paying Orpheus.
        return {"answer": answer, "refused": is_refusal(answer)}

    g = StateGraph(QAState)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.add_node("refuse", refuse)

    g.add_edge(START, "retrieve")
    g.add_conditional_edges("retrieve", route, {"generate": "generate", "refuse": "refuse"})
    g.add_edge("generate", END)
    g.add_edge("refuse", END)

    # No checkpointer: it would serialise state on every superstep to persist a
    # conversation that lives perfectly well on the WebSocket connection object.
    return g.compile()
