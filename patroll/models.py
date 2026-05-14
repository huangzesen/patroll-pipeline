"""Domain model — every stage of the pipeline produces or consumes these."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Optional


@dataclass
class Contest:
    """An open PATROLL contest scraped from unifiedpatents.com/patroll."""
    contest_id: str
    title: str
    patent_number: str             # e.g. "US10123456B2"
    bounty_usd: Optional[int]      # 2000–6000 typically; None if not parsed
    deadline: Optional[date]
    target_claims: list[str] = field(default_factory=list)   # e.g. ["1", "15"]
    url: str = ""
    raw_html_path: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if self.deadline:
            d["deadline"] = self.deadline.isoformat()
        return d


@dataclass
class Limitation:
    """A single atomic clause inside a claim. Claim charts are built per-limitation."""
    index: str            # "1.a", "1.b.i", etc.
    text: str             # The verbatim limitation text
    keywords: list[str] = field(default_factory=list)


@dataclass
class Claim:
    """An independent claim from the target patent."""
    number: str           # "1", "15"
    text: str             # Full verbatim claim text
    limitations: list[Limitation] = field(default_factory=list)
    is_independent: bool = True


@dataclass
class Patent:
    patent_number: str
    title: str = ""
    abstract: str = ""
    priority_date: Optional[date] = None
    filing_date: Optional[date] = None
    claims: list[Claim] = field(default_factory=list)

    @property
    def cutoff_date(self) -> Optional[date]:
        """Prior art must publish strictly before this date."""
        return self.priority_date or self.filing_date


@dataclass
class PriorArt:
    """A single prior-art candidate."""
    source: str           # "google_patents" | "google_scholar" | "arxiv" | "ietf_rfc"
    title: str
    url: str
    publication_date: Optional[date]
    snippet: str = ""
    full_text: str = ""           # Populated lazily once promoted to a candidate
    authors: list[str] = field(default_factory=list)
    identifier: str = ""          # DOI, arXiv id, patent number, RFC number


@dataclass
class ChartRow:
    """One row of a claim chart: a limitation mapped to the best passage in a prior-art reference."""
    limitation: Limitation
    reference: PriorArt
    cited_passage: str
    similarity: float             # 0..1, cosine similarity of embeddings
    rationale: str = ""           # Short human-readable explanation


@dataclass
class ScoredReference:
    """A prior-art reference with an aggregate confidence score across all limitations of a claim."""
    reference: PriorArt
    claim: Claim
    rows: list[ChartRow]
    confidence: float             # 0..1
    breakdown: dict = field(default_factory=dict)   # Component scores for transparency
