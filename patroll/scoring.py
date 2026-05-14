"""Confidence scoring for prior-art references.

A reference's overall confidence (0..1) is a weighted blend of four signals.
The weights are deliberately tunable — for real submissions, you'd calibrate
them on past PATROLL winners.

  date_validity      : 1.0 if pub date strictly before priority date, else 0.0 (hard gate)
  coverage           : fraction of limitations with similarity ≥ threshold
  mean_similarity    : average per-limitation similarity (0..1)
  source_authority   : prior of how often each source produces winning art

The breakdown is preserved on the ScoredReference so reviewers can see WHY
a reference scored where it did.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from .models import Claim, ChartRow, PriorArt, ScoredReference, Patent


SOURCE_AUTHORITY = {
    "google_patents": 0.90,   # Published patents are the strongest §102 references.
    "ietf_rfc":       0.85,   # Standards docs — dated, public, technical.
    "google_scholar": 0.70,   # Academic papers — strong but date precision varies.
    "arxiv":          0.65,   # Preprints — ok, but date sometimes pre-peer-review.
}

DEFAULT_WEIGHTS = {
    "coverage": 0.45,
    "mean_similarity": 0.30,
    "source_authority": 0.15,
    "date_validity": 0.10,
}

COVERAGE_THRESHOLD = 0.45   # Per-limitation similarity above which we count as 'covered'


def _date_ok(ref: PriorArt, cutoff: Optional[date]) -> bool:
    if cutoff is None:
        return True   # Unknown cutoff — neutral
    if ref.publication_date is None:
        return False  # Unknown pub date — fails the gate
    return ref.publication_date < cutoff


def score_reference(
    reference: PriorArt,
    claim: Claim,
    rows: list[ChartRow],
    patent: Patent,
    *,
    weights: Optional[dict] = None,
) -> ScoredReference:
    w = weights or DEFAULT_WEIGHTS

    sims = [r.similarity for r in rows]
    mean_sim = sum(sims) / len(sims) if sims else 0.0
    coverage = (
        sum(1 for s in sims if s >= COVERAGE_THRESHOLD) / len(sims) if sims else 0.0
    )
    authority = SOURCE_AUTHORITY.get(reference.source, 0.5)
    date_ok = _date_ok(reference, patent.cutoff_date)
    date_score = 1.0 if date_ok else 0.0

    aggregate = (
        w["coverage"] * coverage
        + w["mean_similarity"] * mean_sim
        + w["source_authority"] * authority
        + w["date_validity"] * date_score
    )

    # Hard gate: if the publication date is on/after the cutoff, the reference
    # CANNOT anticipate the claim under §102, no matter how perfect the overlap.
    # Cap the confidence so reviewers don't waste time on dead references.
    if not date_ok:
        aggregate = min(aggregate, 0.20)

    return ScoredReference(
        reference=reference,
        claim=claim,
        rows=rows,
        confidence=round(aggregate, 3),
        breakdown={
            "coverage": round(coverage, 3),
            "mean_similarity": round(mean_sim, 3),
            "source_authority": round(authority, 3),
            "date_validity": date_score,
            "date_ok": date_ok,
            "publication_date": reference.publication_date.isoformat() if reference.publication_date else None,
            "cutoff_date": patent.cutoff_date.isoformat() if patent.cutoff_date else None,
            "weights": w,
        },
    )
