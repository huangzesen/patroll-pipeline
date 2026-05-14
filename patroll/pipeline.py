"""High-level orchestration: contests → patent → search → rerank → score → chart."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from . import contests as contests_mod
from . import patents as patents_mod
from . import search as search_mod
from . import rerank as rerank_mod
from . import scoring as scoring_mod
from . import chart as chart_mod
from .models import Contest, Patent, Claim, ScoredReference

log = logging.getLogger(__name__)


def analyze_patent(
    patent_number: str,
    *,
    out_dir: Path,
    claim_numbers: Optional[list[str]] = None,
    per_source: int = 8,
    top_k_refs: int = 5,
    sources: Optional[list[str]] = None,
) -> dict:
    """Run the full pipeline for one target patent.

    Returns a summary dict and writes a claim chart per analyzed claim to `out_dir`.
    """
    patent = patents_mod.fetch_patent(patent_number)
    independents = patents_mod.independent_claims(patent)
    if not independents:
        raise RuntimeError(f"No independent claims parsed for {patent_number}")

    target = (
        [c for c in independents if c.number in claim_numbers]
        if claim_numbers else independents
    )
    if not target:
        log.warning("Requested claims %s not found; falling back to all independents.", claim_numbers)
        target = independents

    written: list[dict] = []
    for claim in target:
        log.info("Analyzing claim %s (%d limitations)", claim.number, len(claim.limitations))
        candidates = search_mod.search_all(
            claim, before=patent.cutoff_date, per_source=per_source, sources=sources,
        )
        if not candidates:
            log.warning("No candidates returned for claim %s", claim.number)
            continue

        ranked = rerank_mod.rank_references(claim, candidates, top_k=top_k_refs)

        scored: list[ScoredReference] = []
        for ref, _ in ranked:
            rows = rerank_mod.build_rows(claim, ref)
            scored.append(scoring_mod.score_reference(ref, claim, rows, patent))

        scored.sort(key=lambda s: s.confidence, reverse=True)
        md_path, json_path = chart_mod.write_chart(out_dir, patent, claim, scored)
        written.append({
            "claim": claim.number,
            "md": str(md_path),
            "json": str(json_path),
            "top_confidence": scored[0].confidence if scored else 0.0,
            "n_references": len(scored),
        })

    return {
        "patent": patent.patent_number,
        "title": patent.title,
        "cutoff_date": patent.cutoff_date.isoformat() if patent.cutoff_date else None,
        "claims_analyzed": [w["claim"] for w in written],
        "charts": written,
    }


def list_open_contests(*, force: bool = False) -> list[Contest]:
    return contests_mod.fetch_contests(force=force)
