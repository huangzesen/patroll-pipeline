"""Semantic re-ranking with sentence-transformers.

After keyword search returns ~50 candidates, we embed each candidate's
title+snippet and compare against the claim's limitation embeddings. This
surfaces prior art that uses *different vocabulary* than the patent — which
is the single biggest reason keyword-only prior-art search misses.

The model loads lazily so the rest of the pipeline (scraping, claim parsing,
chart generation) doesn't pay the 90MB / ~3s startup cost when not needed.

For fallback (no model installed / no internet), we use a simple Jaccard
overlap on token sets. It's worse, but the pipeline still produces output.
"""
from __future__ import annotations

import logging
from typing import Optional

from .models import Claim, ChartRow, Limitation, PriorArt

log = logging.getLogger(__name__)

_DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_model = None
_np = None


def _load_model():
    global _model, _np
    if _model is not None:
        return _model
    try:
        from sentence_transformers import SentenceTransformer   # type: ignore
        import numpy as np                                       # type: ignore
        _np = np
        log.info("Loading sentence-transformers model: %s", _DEFAULT_MODEL)
        _model = SentenceTransformer(_DEFAULT_MODEL)
        return _model
    except Exception as e:
        log.warning("sentence-transformers unavailable (%s); falling back to Jaccard", e)
        return None


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.lower().split()), set(b.lower().split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _embed(texts: list[str]):
    m = _load_model()
    if m is None:
        return None
    return m.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def _cosine_matrix(a, b):
    """Both inputs are L2-normalized; cosine = dot product."""
    return _np.dot(a, b.T)


def best_passages(
    limitations: list[Limitation],
    reference: PriorArt,
    *,
    window: int = 60,
) -> list[tuple[Limitation, str, float]]:
    """For each limitation, find the best ~`window`-word window of the reference text.

    If full text isn't available, we use title + snippet — coarser but still useful
    as a starting score.
    """
    body = (reference.full_text or f"{reference.title}. {reference.snippet}").strip()
    words = body.split()
    if not words:
        return [(lim, "", 0.0) for lim in limitations]

    # Build overlapping windows.
    step = max(window // 2, 10)
    windows: list[str] = []
    for i in range(0, max(1, len(words) - window + 1), step):
        windows.append(" ".join(words[i: i + window]))
    if not windows:
        windows = [body]

    m = _load_model()
    results: list[tuple[Limitation, str, float]] = []
    if m is None:
        for lim in limitations:
            scored = [(_jaccard(lim.text, w), w) for w in windows]
            score, win = max(scored, key=lambda x: x[0])
            results.append((lim, win, score))
        return results

    lim_emb = _embed([l.text for l in limitations])
    win_emb = _embed(windows)
    sim = _cosine_matrix(lim_emb, win_emb)
    for i, lim in enumerate(limitations):
        j = int(sim[i].argmax())
        results.append((lim, windows[j], float(sim[i][j])))
    return results


def rank_references(
    claim: Claim,
    references: list[PriorArt],
    *,
    top_k: int = 10,
) -> list[tuple[PriorArt, float]]:
    """Rank a candidate pool against the claim, returning (ref, score)."""
    if not references:
        return []

    query = claim.text
    docs = [f"{r.title}. {r.snippet}" for r in references]

    m = _load_model()
    if m is None:
        scored = [(r, _jaccard(query, d)) for r, d in zip(references, docs)]
    else:
        q_emb = _embed([query])
        d_emb = _embed(docs)
        sims = _cosine_matrix(q_emb, d_emb)[0]
        scored = [(r, float(s)) for r, s in zip(references, sims)]

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def build_rows(claim: Claim, reference: PriorArt) -> list[ChartRow]:
    """Produce a ChartRow per limitation for a single reference."""
    rows: list[ChartRow] = []
    for lim, passage, score in best_passages(claim.limitations, reference):
        rationale = (
            f"Best-matching window in {reference.source} ({reference.identifier or reference.url}). "
            f"Semantic similarity {score:.2f}."
        )
        rows.append(ChartRow(
            limitation=lim,
            reference=reference,
            cited_passage=passage[:600],
            similarity=score,
            rationale=rationale,
        ))
    return rows
