"""Multi-source prior-art search.

Each backend takes a query string + a cutoff date and returns `PriorArt` records.
Only candidates published strictly *before* the cutoff date can anticipate the claim.

Backends:
  - google_patents : prior US/foreign patents (the richest source)
  - google_scholar : academic literature (HTML scrape; replace with Serper/SerpAPI for prod)
  - arxiv          : open preprints (API, no auth)
  - ietf_rfc       : standards documents (rfc-index.txt)

This module *intentionally* keeps each backend small and self-contained — pluggable
search backends are the most common thing you'll want to extend later (e.g. add
GitHub code search, Semantic Scholar, IEEE Xplore, Springer, USPTO PatFT).
"""
from __future__ import annotations

import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import date
from typing import Iterable, Optional

from bs4 import BeautifulSoup

from .http import get
from .models import Claim, PriorArt

log = logging.getLogger(__name__)


# ----------------------------- Query construction ----------------------------- #


def query_from_claim(claim: Claim, *, max_terms: int = 12) -> str:
    """Build a search query from a claim's keywords (preamble + first 2 limitations).

    Heuristic: preamble gives the field, first limitations give the distinctive
    machinery. Beyond the third limitation, terms tend to be too generic
    ('processor', 'memory') to add signal.
    """
    seen, terms = set(), []
    for lim in claim.limitations[:3]:
        for kw in lim.keywords:
            if kw in seen:
                continue
            seen.add(kw)
            terms.append(kw)
            if len(terms) >= max_terms:
                return " ".join(terms)
    return " ".join(terms)


# ------------------------------- Backends ------------------------------------- #


def search_google_patents(query: str, *, before: Optional[date], n: int = 10) -> list[PriorArt]:
    """Use Google Patents' search page (HTML scrape).

    `before:priority:YYYYMMDD` is the official date qualifier.
    """
    parts = [query]
    if before:
        parts.append(f"before:priority:{before.strftime('%Y%m%d')}")
    q = " ".join(parts)
    url = f"https://patents.google.com/?q={urllib.parse.quote(q)}&num={n}"
    try:
        html = get(url)
    except Exception as e:
        log.warning("Google Patents search failed: %s", e)
        return []

    soup = BeautifulSoup(html, "lxml")
    out: list[PriorArt] = []
    # Result anchors look like <a class="search-result-item" href="/patent/USXXXX/en">
    for a in soup.select("a[href^='/patent/']")[:n]:
        href = a.get("href", "")
        m = re.search(r"/patent/([A-Z]{2}\d+[A-Z0-9]*)/", href)
        if not m:
            continue
        title = a.get_text(" ", strip=True)[:200]
        out.append(PriorArt(
            source="google_patents",
            title=title or m.group(1),
            url=f"https://patents.google.com{href.split('?')[0]}",
            publication_date=None,   # Resolved when the candidate is fetched in full.
            identifier=m.group(1),
            snippet=title,
        ))

    # Deduplicate by identifier.
    seen, unique = set(), []
    for r in out:
        if r.identifier in seen:
            continue
        seen.add(r.identifier)
        unique.append(r)
    return unique[:n]


def search_arxiv(query: str, *, before: Optional[date], n: int = 10) -> list[PriorArt]:
    """arXiv has a proper public API — no scraping needed."""
    q = urllib.parse.quote(query)
    url = (
        f"http://export.arxiv.org/api/query?search_query=all:{q}"
        f"&start=0&max_results={n}&sortBy=relevance"
    )
    try:
        xml_text = get(url)
    except Exception as e:
        log.warning("arXiv search failed: %s", e)
        return []

    ns = {"a": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    out: list[PriorArt] = []
    for entry in root.findall("a:entry", ns):
        title = (entry.findtext("a:title", default="", namespaces=ns) or "").strip()
        link = (entry.findtext("a:id", default="", namespaces=ns) or "").strip()
        published = (entry.findtext("a:published", default="", namespaces=ns) or "")[:10]
        try:
            pub = date.fromisoformat(published) if published else None
        except ValueError:
            pub = None
        if before and pub and pub >= before:
            continue
        summary = (entry.findtext("a:summary", default="", namespaces=ns) or "").strip()
        authors = [
            (a.findtext("a:name", default="", namespaces=ns) or "").strip()
            for a in entry.findall("a:author", ns)
        ]
        arxiv_id = link.rsplit("/", 1)[-1]
        out.append(PriorArt(
            source="arxiv",
            title=title,
            url=link,
            publication_date=pub,
            snippet=summary[:500],
            authors=[a for a in authors if a],
            identifier=arxiv_id,
        ))
    return out


def search_google_scholar(query: str, *, before: Optional[date], n: int = 10) -> list[PriorArt]:
    """Best-effort Google Scholar HTML scrape.

    Scholar aggressively blocks scraping; for production, swap in SerpAPI/Serper.
    """
    q = urllib.parse.quote(query)
    year_cap = f"&as_yhi={before.year - 1}" if before else ""
    url = f"https://scholar.google.com/scholar?q={q}{year_cap}&hl=en"
    try:
        html = get(url)
    except Exception as e:
        log.warning("Google Scholar search failed: %s", e)
        return []

    soup = BeautifulSoup(html, "lxml")
    out: list[PriorArt] = []
    for div in soup.select("div.gs_ri")[:n]:
        a = div.select_one("h3 a")
        if not a:
            continue
        title = a.get_text(" ", strip=True)
        link = a.get("href", "")
        snippet_el = div.select_one("div.gs_rs")
        snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
        meta_el = div.select_one("div.gs_a")
        meta_text = meta_el.get_text(" ", strip=True) if meta_el else ""
        year_match = re.search(r"\b(19|20)\d{2}\b", meta_text)
        pub = date(int(year_match.group()), 1, 1) if year_match else None
        if before and pub and pub >= before:
            continue
        out.append(PriorArt(
            source="google_scholar",
            title=title,
            url=link,
            publication_date=pub,
            snippet=snippet,
        ))
    return out


def search_ietf_rfc(query: str, *, before: Optional[date], n: int = 10) -> list[PriorArt]:
    """Search the rfc-index for RFCs whose title matches the query terms.

    RFCs are gold for networking/crypto/protocol patents — they're public,
    dated, and have unambiguous numbering.
    """
    try:
        text = get("https://www.rfc-editor.org/rfc-index.txt")
    except Exception as e:
        log.warning("rfc-index fetch failed: %s", e)
        return []

    tokens = [t.lower() for t in re.findall(r"[A-Za-z]{3,}", query)]
    if not tokens:
        return []

    out: list[PriorArt] = []
    # Each RFC entry is 'NNNN  Title. Author. Month Year.'
    entry_re = re.compile(r"^(\d{4})\s+(.*?)\.\s+.*?(\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b)", re.MULTILINE)
    for m in entry_re.finditer(text):
        num, title, month_year = m.group(1), m.group(2), m.group(3)
        title_l = title.lower()
        if not any(tok in title_l for tok in tokens):
            continue
        try:
            from datetime import datetime
            pub = datetime.strptime(month_year, "%B %Y").date()
        except ValueError:
            pub = None
        if before and pub and pub >= before:
            continue
        out.append(PriorArt(
            source="ietf_rfc",
            title=f"RFC {num}: {title}",
            url=f"https://www.rfc-editor.org/rfc/rfc{int(num)}",
            publication_date=pub,
            identifier=f"RFC{int(num)}",
            snippet=title,
        ))
        if len(out) >= n:
            break
    return out


# ------------------------- Unified search entry point ------------------------ #


BACKENDS = {
    "google_patents": search_google_patents,
    "arxiv": search_arxiv,
    "google_scholar": search_google_scholar,
    "ietf_rfc": search_ietf_rfc,
}


def search_all(
    claim: Claim,
    *,
    before: Optional[date],
    per_source: int = 8,
    sources: Optional[Iterable[str]] = None,
) -> list[PriorArt]:
    """Run all enabled backends for the claim's distinctive terms; return merged hits."""
    query = query_from_claim(claim)
    log.info("Search query for claim %s: %r (before=%s)", claim.number, query, before)

    sources = list(sources) if sources else list(BACKENDS.keys())
    hits: list[PriorArt] = []
    for src in sources:
        fn = BACKENDS.get(src)
        if not fn:
            continue
        try:
            hits.extend(fn(query, before=before, n=per_source))
        except Exception as e:
            log.exception("Backend %s raised: %s", src, e)
    log.info("Got %d candidates across %d sources", len(hits), len(sources))
    return hits
