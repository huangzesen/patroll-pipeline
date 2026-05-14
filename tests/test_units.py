"""Offline unit tests — no network. Validate the parsing, scoring, and chart layers."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from patroll.models import Patent, Claim, Limitation, PriorArt, ChartRow
from patroll import patents as patents_mod
from patroll import contests as contests_mod
from patroll import rerank, scoring, chart


SAMPLE_CLAIM = (
    "A method for processing data, comprising: "
    "receiving an input data stream from a network interface; "
    "applying a hash function to a portion of said input data stream; "
    "storing the hashed value in a content-addressable memory; "
    "wherein the hash function is collision-resistant."
)


def test_split_limitations():
    lims = patents_mod._split_limitations("1", SAMPLE_CLAIM)
    # preamble + 4 body parts (the wherein is at the end of the last clause)
    assert lims[0].index == "1.preamble"
    assert "comprising" in lims[0].text.lower()
    assert any("hash function" in l.text.lower() for l in lims)
    assert all(l.keywords for l in lims)


def test_keywords_filter_stopwords():
    kws = patents_mod._keywords("A method comprising receiving an input data stream")
    assert "comprising" not in kws
    assert "data" in kws and "stream" in kws


def test_contest_date_parse():
    assert contests_mod._parse_date("December 31, 2026") == date(2026, 12, 31)
    assert contests_mod._parse_date("2026-07-15") == date(2026, 7, 15)
    assert contests_mod._parse_date("nonsense") is None


def test_scoring_date_gate_caps_confidence():
    patent = Patent(
        patent_number="US1",
        priority_date=date(2010, 1, 1),
        claims=[],
    )
    claim = Claim(number="1", text=SAMPLE_CLAIM,
                  limitations=patents_mod._split_limitations("1", SAMPLE_CLAIM))
    late_ref = PriorArt(
        source="arxiv", title="x", url="u",
        publication_date=date(2020, 1, 1),  # AFTER priority — should be capped.
        snippet="x",
    )
    rows = [
        ChartRow(limitation=l, reference=late_ref, cited_passage="x", similarity=0.9)
        for l in claim.limitations
    ]
    scored = scoring.score_reference(late_ref, claim, rows, patent)
    assert scored.confidence <= 0.20, scored.breakdown


def test_scoring_valid_date_gives_high_score():
    patent = Patent(patent_number="US1", priority_date=date(2010, 1, 1), claims=[])
    claim = Claim(number="1", text=SAMPLE_CLAIM,
                  limitations=patents_mod._split_limitations("1", SAMPLE_CLAIM))
    ref = PriorArt(
        source="google_patents", title="x", url="u",
        publication_date=date(2005, 1, 1), snippet="x",
    )
    rows = [
        ChartRow(limitation=l, reference=ref, cited_passage="x", similarity=0.9)
        for l in claim.limitations
    ]
    scored = scoring.score_reference(ref, claim, rows, patent)
    assert scored.confidence > 0.7, scored.breakdown


def test_chart_markdown_round_trip(tmp_path: Path):
    patent = Patent(patent_number="US1", title="Demo", priority_date=date(2010, 1, 1), claims=[])
    claim = Claim(number="1", text=SAMPLE_CLAIM,
                  limitations=patents_mod._split_limitations("1", SAMPLE_CLAIM))
    ref = PriorArt(source="arxiv", title="A paper", url="http://x",
                   publication_date=date(2005, 5, 1), snippet="hash function over network input")
    rows = rerank.build_rows(claim, ref)
    scored = scoring.score_reference(ref, claim, rows, patent)
    md_path, json_path = chart.write_chart(tmp_path, patent, claim, [scored])
    assert md_path.exists() and json_path.exists()
    md = md_path.read_text()
    assert "Claim Chart" in md and "Element-by-element" in md
    import json as _json
    payload = _json.loads(json_path.read_text())
    assert payload["patent"]["patent_number"] == "US1"
    assert payload["references"][0]["confidence"] > 0


def test_jaccard_fallback_handles_no_model():
    # Force the fallback path by leaving _model None — best_passages should still produce results.
    rerank._model = None
    ref = PriorArt(source="arxiv", title="hashing scheme",
                   url="x", publication_date=date(2000, 1, 1),
                   snippet="A collision-resistant hash function applied to network input streams.")
    lims = patents_mod._split_limitations("1", SAMPLE_CLAIM)
    results = rerank.best_passages(lims, ref)
    assert len(results) == len(lims)
    # At least one limitation should pick up *some* signal from the snippet.
    assert max(s for _, _, s in results) > 0
