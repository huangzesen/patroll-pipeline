# PATROLL Prior-Art Search Pipeline

Automated prior-art discovery for [Unified Patents PATROLL](https://www.unifiedpatents.com/patroll) contests.
Each winning submission pays **$2,000–$6,000** for a single piece of prior art that anticipates an asserted claim.

## What it does

1. **`fetch_contests`** — scrapes the PATROLL site for open contests (patent number, bounty, deadline, target claims).
2. **`extract_claims`** — pulls independent claims of the target patent from Google Patents and breaks each into atomic limitations.
3. **`search_prior_art`** — queries Google Patents, Google Scholar, arXiv, and IETF RFCs for candidates dated before the patent's priority date, then re-ranks with sentence-transformer embeddings.
4. **`build_claim_chart`** — produces an element-by-element claim chart (Markdown + JSON) mapping each limitation to the strongest cited passage from each candidate.
5. **`score_confidence`** — rates each reference 0–1 on (a) date validity, (b) per-limitation coverage, (c) semantic similarity, (d) source authority.

## Quickstart

```bash
pip install -r requirements.txt
python -m patroll.cli list-contests
python -m patroll.cli analyze --patent US10123456 --output output/US10123456/
```

## Layout

```
patroll/
  contests.py        # PATROLL site scraper
  patents.py         # Google Patents fetch + claim parser
  search.py          # Multi-source prior-art search + re-rank
  chart.py           # Claim chart generator (Markdown / JSON)
  scoring.py         # Confidence scoring
  models.py          # Dataclasses: Contest, Claim, Limitation, PriorArt, ChartRow
  cli.py             # Command-line entry point
```

## Notes on legitimacy

Scraping public Google Patents pages and PATROLL's contest list is fine for personal research at modest rates.
The pipeline rate-limits requests and caches everything to `data/cache/`. Honor the target sites' robots.txt
and ToS in production use — for serious volume, use [PatentsView](https://patentsview.org/) or the
[USPTO Open Data Portal](https://developer.uspto.gov/) instead.
