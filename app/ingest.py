"""PDF text extraction and chunking.

PyMuPDF because it is roughly 10-100x faster than the alternatives (pdfplumber,
unstructured) on text PDFs — tens of milliseconds for a 100-page document versus
seconds. Parsing is CPU-bound and synchronous, so it runs in a worker thread; doing it
inline would stall every other WebSocket on the event loop.

Chunk size is a latency decision as much as a quality one. It sets prompt size, which
sets prefill time: 4 x 700 chars is ~1.1k tokens (~40ms prefill), where 8 x 2000 would
be ~4k tokens (~200ms).
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter
from dataclasses import dataclass

import fitz  # PyMuPDF

from app import config

# Tried in order: prefer paragraph breaks, fall back to progressively finer splits.
_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]

_WS_RUN = re.compile(r"[ \t\x0b\f\r]+")
_BLANK_RUNS = re.compile(r"\n{3,}")
# PDFs hard-wrap text and hyphenate across the break; rejoining prevents a chunk from
# containing "ware-\nhouse", which neither the embedder nor the LLM handles well.
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


class UnreadablePDF(Exception):
    """Raised when a PDF yields no extractable text (i.e. it is scanned images)."""


@dataclass(slots=True)
class Chunk:
    text: str
    page: int  # 1-based, matches what the reader sees
    index: int


def _clean(text: str) -> str:
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _WS_RUN.sub(" ", text)
    text = _BLANK_RUNS.sub("\n\n", text)
    return text.strip()


def _strip_boilerplate(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Remove running headers and footers that repeat across most pages.

    This is not cosmetic. Boilerplate present in every chunk is embedded into every
    vector, which raises the similarity floor for anything topically close to the
    header and compresses the score range — measured on a 10-page handbook it left
    only 0.024 between the worst in-scope hit and the best out-of-scope one, which is
    far too little for a similarity gate to act on. Stripping it also removes the
    header's tokens from every retrieved chunk, shrinking the prompt and its prefill.
    """
    if len(pages) < 3:
        return pages

    counts: Counter[str] = Counter()
    for _, text in pages:
        # set() so a line repeated within one page still counts once for that page
        for line in {ln.strip() for ln in text.split("\n")}:
            if line and len(line) <= 120:
                counts[line] += 1

    # Present on most pages => structural furniture, not content.
    cutoff = max(2, int(len(pages) * 0.6))
    boilerplate = {line for line, n in counts.items() if n >= cutoff}
    if not boilerplate:
        return pages

    cleaned: list[tuple[int, str]] = []
    for page_no, text in pages:
        kept = [ln for ln in text.split("\n") if ln.strip() not in boilerplate]
        body = _BLANK_RUNS.sub("\n\n", "\n".join(kept)).strip()
        if body:
            cleaned.append((page_no, body))
    return cleaned or pages


def _extract_sync(pdf_bytes: bytes) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for n, page in enumerate(doc, start=1):
            text = _clean(page.get_text("text"))
            if text:
                pages.append((n, text))
    if not pages:
        raise UnreadablePDF(
            "No selectable text found. This looks like a scanned PDF; OCR would add "
            "seconds per page and is out of scope."
        )
    return _strip_boilerplate(pages)


def _split(text: str, size: int, overlap: int,
           seps: list[str] | None = None) -> list[str]:
    """Recursive character split, preferring the coarsest separator that *fits*.

    "Fits" is the important word. An earlier version returned after the first separator
    merely *present* in the text, so a page containing a single blank line was split on
    "\\n\\n" alone and any resulting oversized part was hard-sliced — cutting mid-word
    even though sentence boundaries were available throughout. Measured on one such
    page, four of six chunks ended mid-word. That degrades the embedding of every chunk
    it touches, which is the retrieval path grounding depends on.

    So an oversized piece now recurses onto the *finer* separators, and the hard slice
    is reached only when no separator remains. `seps` is internal to that recursion;
    callers pass text/size/overlap as before.
    """
    if len(text) <= size:
        return [text]

    seps = _SEPARATORS if seps is None else seps

    for i, sep in enumerate(seps):
        if sep not in text:
            continue
        # Only finer separators are handed down: re-splitting on `sep` cannot help a
        # part that is already an indivisible run between two of them, and passing the
        # full list would not terminate.
        finer = seps[i + 1 :]
        parts, buf, out = text.split(sep), "", []
        for part in parts:
            candidate = part if not buf else buf + sep + part
            if len(candidate) <= size:
                buf = candidate
                continue
            if buf:
                out.append(buf)
                # Carry a tail of the previous chunk so a fact spanning the boundary
                # is still retrievable from at least one side of it.
                tail = buf[-overlap:] if overlap else ""
                buf = (tail + sep + part) if tail else part
            else:
                buf = part
            # A single part can still exceed size (e.g. a table with no spaces). Recurse
            # onto the finer separators rather than slicing mid-word.
            #
            # The recursion takes `part`, not `buf`: a coarse separator contains the
            # finer one ("\n\n" contains "\n"), so re-splitting `buf` would find the
            # boundary again and emit the carried tail as its own tiny chunk. The tail
            # is dropped at this one boundary; the preceding chunk was already appended
            # intact, and the recursion applies its own overlap inside `part`.
            if len(buf) > size:
                pieces = _split(part, size, overlap, finer)
                out.extend(pieces[:-1])
                buf = pieces[-1] if pieces else ""
        if buf:
            out.append(buf)
        return [c for c in (s.strip() for s in out) if c]

    # No separator left — hard-slice is the genuine last resort.
    return [text[i : i + size] for i in range(0, len(text), size - overlap)]


def chunk_pages(pages: list[tuple[int, str]]) -> list[Chunk]:
    """Split page-by-page so every chunk carries an unambiguous page number."""
    chunks: list[Chunk] = []
    for page_no, text in pages:
        for piece in _split(text, config.CHUNK_CHARS, config.CHUNK_OVERLAP_CHARS):
            chunks.append(Chunk(text=piece, page=page_no, index=len(chunks)))
    return chunks


async def parse_pdf(pdf_bytes: bytes) -> list[Chunk]:
    """Bytes in, chunks out. Parsing runs off the event loop."""
    pages = await asyncio.to_thread(_extract_sync, pdf_bytes)
    return await asyncio.to_thread(chunk_pages, pages)
