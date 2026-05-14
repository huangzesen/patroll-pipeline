"""Claim chart generation.

Outputs both Markdown (for humans) and JSON (for downstream tools). Each chart
has one section per scored reference; inside each section, rows are ordered by
limitation index — i.e. how the claim itself reads.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .models import Claim, Patent, ScoredReference


def chart_to_markdown(patent: Patent, claim: Claim, refs: Iterable[ScoredReference]) -> str:
    refs = list(refs)
    lines: list[str] = []
    lines.append(f"# Claim Chart — {patent.patent_number}, Claim {claim.number}\n")
    if patent.title:
        lines.append(f"**Title:** {patent.title}\n")
    if patent.cutoff_date:
        lines.append(f"**Priority/filing cutoff:** {patent.cutoff_date.isoformat()}  ")
        lines.append("(Prior art must publish *before* this date.)\n")
    lines.append(f"\n## Claim {claim.number} (verbatim)\n")
    lines.append("> " + claim.text.replace("\n", "\n> ") + "\n")

    if not refs:
        lines.append("\n_No prior-art references scored._\n")
        return "\n".join(lines)

    lines.append("\n## Ranked references\n")
    lines.append("| # | Reference | Source | Pub. date | Confidence | Coverage | Mean sim |")
    lines.append("|---|-----------|--------|-----------|------------|----------|----------|")
    for i, r in enumerate(refs, 1):
        pub = (
            r.reference.publication_date.isoformat()
            if r.reference.publication_date else "—"
        )
        lines.append(
            f"| {i} | [{r.reference.title[:80]}]({r.reference.url}) "
            f"| {r.reference.source} | {pub} | **{r.confidence:.2f}** "
            f"| {r.breakdown.get('coverage', 0):.2f} "
            f"| {r.breakdown.get('mean_similarity', 0):.2f} |"
        )

    for i, r in enumerate(refs, 1):
        lines.append(f"\n## Reference {i}: {r.reference.title}\n")
        lines.append(f"- **URL:** {r.reference.url}")
        lines.append(f"- **Source:** {r.reference.source}")
        lines.append(f"- **Identifier:** {r.reference.identifier or '—'}")
        lines.append(
            f"- **Publication date:** "
            f"{r.reference.publication_date.isoformat() if r.reference.publication_date else 'unknown'}"
        )
        lines.append(f"- **Confidence:** {r.confidence:.2f}")
        lines.append(f"- **Score breakdown:** `{json.dumps(r.breakdown, default=str)}`\n")

        lines.append("### Element-by-element mapping\n")
        lines.append("| Limitation | Claim text | Cited passage | Similarity |")
        lines.append("|------------|------------|---------------|------------|")
        for row in r.rows:
            lim_text = row.limitation.text.replace("|", "\\|")[:200]
            cited = row.cited_passage.replace("|", "\\|").replace("\n", " ")[:300]
            lines.append(
                f"| **{row.limitation.index}** | {lim_text} | {cited or '_no match_'} "
                f"| {row.similarity:.2f} |"
            )

    return "\n".join(lines)


def chart_to_json(patent: Patent, claim: Claim, refs: Iterable[ScoredReference]) -> str:
    payload = {
        "patent": {
            "patent_number": patent.patent_number,
            "title": patent.title,
            "priority_date": patent.priority_date.isoformat() if patent.priority_date else None,
            "filing_date": patent.filing_date.isoformat() if patent.filing_date else None,
        },
        "claim": {
            "number": claim.number,
            "text": claim.text,
            "limitations": [asdict(l) for l in claim.limitations],
        },
        "references": [
            {
                "reference": {
                    **asdict(r.reference),
                    "publication_date": r.reference.publication_date.isoformat()
                    if r.reference.publication_date else None,
                },
                "confidence": r.confidence,
                "breakdown": r.breakdown,
                "rows": [
                    {
                        "limitation_index": row.limitation.index,
                        "limitation_text": row.limitation.text,
                        "cited_passage": row.cited_passage,
                        "similarity": row.similarity,
                        "rationale": row.rationale,
                    }
                    for row in r.rows
                ],
            }
            for r in refs
        ],
    }
    return json.dumps(payload, indent=2, default=str)


def write_chart(out_dir: Path, patent: Patent, claim: Claim, refs: list[ScoredReference]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"claim_{claim.number}_chart.md"
    json_path = out_dir / f"claim_{claim.number}_chart.json"
    md_path.write_text(chart_to_markdown(patent, claim, refs), encoding="utf-8")
    json_path.write_text(chart_to_json(patent, claim, refs), encoding="utf-8")
    return md_path, json_path
