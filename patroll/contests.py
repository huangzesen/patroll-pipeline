"""Scrape open contests from unifiedpatents.com/patroll.

The PATROLL site is a Next.js app — the contest list is rendered as React Server
Components and also exposed as JSON via the page's `__NEXT_DATA__` script tag.
We try the JSON path first (most reliable) and fall back to HTML parsing.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict
from datetime import date, datetime
from typing import Optional

from bs4 import BeautifulSoup

from .http import get, cache_path_for
from .models import Contest

log = logging.getLogger(__name__)

PATROLL_INDEX_URL = "https://www.unifiedpatents.com/patroll"
PATROLL_CONTESTS_API = "https://www.unifiedpatents.com/api/patroll/contests"  # speculative; may 404


_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_BOUNTY_RE = re.compile(r"\$\s*([\d,]+)")
_PATENT_RE = re.compile(r"\bUS[\s-]?(\d{6,8}(?:[ABCS]\d?)?)", re.IGNORECASE)


def _parse_date(s: str) -> Optional[date]:
    if not s:
        return None
    m = _DATE_RE.search(s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%m/%d/%Y", "%d %B %Y"):
        try:
            return datetime.strptime(s.strip(), fmt).date()
        except ValueError:
            continue
    return None


def _from_next_data(html: str) -> list[Contest]:
    """Extract contests from __NEXT_DATA__ JSON if present."""
    soup = BeautifulSoup(html, "lxml")
    tag = soup.find("script", id="__NEXT_DATA__")
    if not tag or not tag.string:
        return []
    try:
        data = json.loads(tag.string)
    except json.JSONDecodeError:
        return []

    # The contest list lives somewhere under props.pageProps; the exact path
    # has shifted over time, so we walk the tree looking for list-of-dicts
    # whose entries look like contests.
    found: list[dict] = []

    def walk(node):
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            if node and isinstance(node[0], dict) and any(
                k in node[0] for k in ("patentNumber", "patent_number", "contestId", "contest_id")
            ):
                found.extend(node)
            else:
                for v in node:
                    walk(v)

    walk(data)

    contests: list[Contest] = []
    for entry in found:
        pat = entry.get("patentNumber") or entry.get("patent_number") or ""
        if not pat:
            continue
        contests.append(Contest(
            contest_id=str(entry.get("contestId") or entry.get("contest_id") or entry.get("id") or pat),
            title=entry.get("title") or f"Prior art for {pat}",
            patent_number=pat,
            bounty_usd=_coerce_int(entry.get("bounty") or entry.get("amount")),
            deadline=_parse_date(str(entry.get("deadline") or entry.get("endDate") or "")),
            target_claims=_coerce_claims(entry.get("targetClaims") or entry.get("claims")),
            url=entry.get("url") or f"{PATROLL_INDEX_URL}/{entry.get('slug') or pat}",
        ))
    return contests


def _coerce_int(v) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return int(v)
    m = _BOUNTY_RE.search(str(v))
    return int(m.group(1).replace(",", "")) if m else None


def _coerce_claims(v) -> list[str]:
    if not v:
        return []
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    return [s.strip() for s in re.split(r"[,;]\s*", str(v)) if s.strip()]


def _from_html(html: str) -> list[Contest]:
    """Fallback: parse contest cards out of the rendered HTML."""
    soup = BeautifulSoup(html, "lxml")
    contests: list[Contest] = []

    # Heuristic: each contest is wrapped in an <a> tag with a patroll/<slug> href
    # and includes a US patent number in its text.
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/patroll/" not in href or href.rstrip("/").endswith("/patroll"):
            continue
        text = a.get_text(" ", strip=True)
        m = _PATENT_RE.search(text)
        if not m:
            continue
        patent = "US" + m.group(1).upper().replace(" ", "").replace("-", "")
        bounty = _coerce_int(text)
        deadline = _parse_date(text)
        url = href if href.startswith("http") else f"https://www.unifiedpatents.com{href}"
        slug = href.rstrip("/").rsplit("/", 1)[-1]
        contests.append(Contest(
            contest_id=slug,
            title=text[:120],
            patent_number=patent,
            bounty_usd=bounty,
            deadline=deadline,
            url=url,
        ))

    # Deduplicate by patent_number, keeping the first occurrence.
    seen = set()
    unique = []
    for c in contests:
        if c.patent_number in seen:
            continue
        seen.add(c.patent_number)
        unique.append(c)
    return unique


def fetch_contests(*, force: bool = False) -> list[Contest]:
    """Return the current list of open PATROLL contests.

    Strategy:
      1. Try __NEXT_DATA__ JSON (most structured).
      2. Fall back to scraping the rendered HTML cards.
    """
    html = get(PATROLL_INDEX_URL, force=force)
    raw_path = cache_path_for(PATROLL_INDEX_URL)

    contests = _from_next_data(html)
    if not contests:
        log.info("__NEXT_DATA__ path yielded 0 contests; falling back to HTML scrape")
        contests = _from_html(html)

    for c in contests:
        c.raw_html_path = raw_path

    log.info("Found %d contests", len(contests))
    return contests


def contests_as_json(contests: list[Contest]) -> str:
    return json.dumps([c.to_dict() for c in contests], indent=2, default=str)
