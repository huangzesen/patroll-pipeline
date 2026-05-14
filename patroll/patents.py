"""Fetch a target patent from Google Patents and parse its independent claims.

We split each independent claim into atomic limitations using the standard
patent-drafting convention: limitations are separated by semicolons, and the
preamble ends at the transition word ("comprising"/"consisting of"/"including"/"having").

The resulting `Limitation` objects are what the claim chart maps prior art to.
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime
from typing import Optional

from bs4 import BeautifulSoup

from .http import get
from .models import Claim, Limitation, Patent

log = logging.getLogger(__name__)


_TRANSITION_RE = re.compile(
    r"\b(comprising|consisting (?:essentially )?of|including|having|wherein)\b",
    re.IGNORECASE,
)


def _normalize(patent_number: str) -> str:
    """Normalize 'US 10,123,456 B2' / 'us10123456' → 'US10123456B2'."""
    p = patent_number.upper().replace(" ", "").replace(",", "").replace("-", "")
    if not p.startswith("US"):
        p = "US" + p
    return p


def _google_patents_url(patent_number: str) -> str:
    return f"https://patents.google.com/patent/{_normalize(patent_number)}/en"


def _parse_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


def _extract_metadata(soup: BeautifulSoup) -> dict:
    """Pull title, abstract, priority/filing dates from Google Patents <meta> tags."""
    meta = {}

    def meta_content(name: str) -> Optional[str]:
        el = soup.find("meta", attrs={"name": name}) or soup.find("meta", attrs={"property": name})
        return el.get("content") if el and el.has_attr("content") else None

    meta["title"] = (meta_content("DC.title") or (soup.title.string if soup.title else "") or "").strip()
    abstract_el = soup.find("section", itemprop="abstract") or soup.find("abstract")
    meta["abstract"] = abstract_el.get_text(" ", strip=True) if abstract_el else (meta_content("DC.description") or "")

    # Priority / filing date are in <meta name="DC.date" scheme="priority"> etc.
    priority = None
    filing = None
    for m in soup.find_all("meta"):
        scheme = (m.get("scheme") or "").lower()
        if m.get("name", "").lower() == "dc.date":
            if scheme == "priority":
                priority = _parse_date(m.get("content"))
            elif scheme == "filing":
                filing = _parse_date(m.get("content"))
    meta["priority_date"] = priority
    meta["filing_date"] = filing
    return meta


def _extract_claims(soup: BeautifulSoup) -> list[Claim]:
    """Pull claims from the <section itemprop="claims"> block.

    Google Patents wraps each claim in a div with class containing 'claim'.
    Independent claims are top-level (no parent claim reference); dependent
    claims contain phrases like "The system of claim 1, wherein ...".
    """
    section = soup.find("section", itemprop="claims") or soup.find("div", class_="claims")
    if not section:
        return []

    claims: list[Claim] = []
    seen_numbers: set[str] = set()

    # Each claim is typically a <div class="claim" id="CLM-00001"> ...
    for el in section.find_all(["div", "claim"], recursive=True):
        cls = " ".join(el.get("class") or [])
        # Only treat top-level claim containers (avoid the inner <claim-text>).
        if "claim" not in cls.lower():
            continue
        cid = el.get("id") or el.get("num") or ""
        m = re.search(r"(\d+)", cid)
        number = m.group(1).lstrip("0") or "0" if m else ""
        if not number or number in seen_numbers:
            continue

        text = el.get_text(" ", strip=True)
        # Drop leading "1." numbering.
        text = re.sub(r"^\d+\s*[\.\)]\s*", "", text)

        if not text or len(text) < 20:
            continue

        is_independent = not re.search(
            r"\b(?:of|to|according to)\s+claim\s+\d+\b", text, re.IGNORECASE
        )

        claim = Claim(
            number=number,
            text=text,
            is_independent=is_independent,
            limitations=_split_limitations(number, text) if is_independent else [],
        )
        claims.append(claim)
        seen_numbers.add(number)

    return claims


def _split_limitations(claim_number: str, text: str) -> list[Limitation]:
    """Split an independent claim into atomic limitations.

    Algorithm:
      1. Find the transition word ("comprising" etc.) — preamble ends there.
      2. Split the body on semicolons (the convention for separating limitations).
      3. Sub-split on "wherein" / "and wherein" clauses inside long limitations.
    """
    m = _TRANSITION_RE.search(text)
    if not m:
        return [Limitation(index=f"{claim_number}", text=text.strip())]

    preamble = text[: m.end()].strip()
    body = text[m.end():].strip().lstrip(":")

    parts = [p.strip(" ,.") for p in re.split(r";", body) if p.strip()]

    limitations: list[Limitation] = [
        Limitation(index=f"{claim_number}.preamble", text=preamble, keywords=_keywords(preamble))
    ]
    letters = "abcdefghijklmnop"
    for i, part in enumerate(parts):
        idx = f"{claim_number}.{letters[i] if i < len(letters) else f'p{i}'}"
        # Further split very long limitations at " wherein " boundaries.
        if len(part) > 200 and " wherein " in part:
            sub = [s.strip() for s in re.split(r"\bwherein\b", part, flags=re.IGNORECASE) if s.strip()]
            for j, s in enumerate(sub):
                limitations.append(Limitation(
                    index=f"{idx}.{'i' * (j + 1)}",
                    text=s,
                    keywords=_keywords(s),
                ))
        else:
            limitations.append(Limitation(index=idx, text=part, keywords=_keywords(part)))
    return limitations


_STOPWORDS = {
    "a", "an", "the", "of", "and", "or", "to", "in", "is", "for", "by", "on", "at",
    "with", "as", "from", "that", "which", "wherein", "comprising", "including",
    "having", "said", "such", "one", "more", "least", "first", "second", "third",
    "thereof", "therein", "thereby", "configured", "based", "associated",
    "plurality", "another", "each", "any", "all", "between",
}


def _keywords(text: str) -> list[str]:
    """Extract candidate keywords: alphabetic tokens >2 chars, not in stopwords."""
    toks = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text.lower())
    seen, out = set(), []
    for t in toks:
        if t in _STOPWORDS or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out[:20]


def fetch_patent(patent_number: str, *, force: bool = False) -> Patent:
    """Download and parse a US patent from Google Patents."""
    norm = _normalize(patent_number)
    url = _google_patents_url(norm)
    html = get(url, force=force)
    soup = BeautifulSoup(html, "lxml")

    meta = _extract_metadata(soup)
    claims = _extract_claims(soup)
    log.info("Patent %s: %d claims (%d independent)",
             norm, len(claims), sum(1 for c in claims if c.is_independent))

    return Patent(
        patent_number=norm,
        title=meta["title"],
        abstract=meta["abstract"],
        priority_date=meta["priority_date"],
        filing_date=meta["filing_date"],
        claims=claims,
    )


def independent_claims(patent: Patent) -> list[Claim]:
    return [c for c in patent.claims if c.is_independent]
