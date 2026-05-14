"""Command-line interface.

Usage:
    python -m patroll.cli list-contests [--json] [--force]
    python -m patroll.cli analyze --patent US10123456 [--claim 1] [--out output/]
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import click

from . import pipeline
from .contests import contests_as_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


@click.group()
def cli():
    """PATROLL prior-art search pipeline."""


@cli.command("list-contests")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of a table.")
@click.option("--force", is_flag=True, help="Bypass HTTP cache.")
def list_contests(as_json: bool, force: bool):
    """List currently-open PATROLL contests."""
    cs = pipeline.list_open_contests(force=force)
    if as_json:
        click.echo(contests_as_json(cs))
        return
    click.echo(f"{'ID':16}  {'Patent':14}  {'Bounty':>7}  {'Deadline':10}  Title")
    click.echo("-" * 100)
    for c in cs:
        click.echo(
            f"{c.contest_id[:16]:16}  {c.patent_number[:14]:14}  "
            f"{('$'+str(c.bounty_usd)) if c.bounty_usd else '—':>7}  "
            f"{c.deadline.isoformat() if c.deadline else '—':10}  "
            f"{c.title[:60]}"
        )
    click.echo(f"\n{len(cs)} contest(s).")


@cli.command("analyze")
@click.option("--patent", required=True, help="Patent number, e.g. US10123456B2")
@click.option("--claim", "claim_numbers", multiple=True, help="Independent claim number(s); repeatable. Default: all.")
@click.option("--out", "out_dir", type=click.Path(path_type=Path), default=Path("output"), show_default=True)
@click.option("--per-source", type=int, default=8, show_default=True)
@click.option("--top-k", type=int, default=5, show_default=True, help="Max references in each chart.")
@click.option("--source", "sources", multiple=True,
              type=click.Choice(["google_patents", "google_scholar", "arxiv", "ietf_rfc"]),
              help="Restrict search to specific source(s); repeatable.")
def analyze(patent, claim_numbers, out_dir, per_source, top_k, sources):
    """Run the full prior-art pipeline for one target patent."""
    out = out_dir / patent
    out.mkdir(parents=True, exist_ok=True)
    summary = pipeline.analyze_patent(
        patent,
        out_dir=out,
        claim_numbers=list(claim_numbers) or None,
        per_source=per_source,
        top_k_refs=top_k,
        sources=list(sources) or None,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    click.echo(json.dumps(summary, indent=2))


@cli.command("show-claim")
@click.option("--patent", required=True)
@click.option("--claim", "claim_number", default=None)
def show_claim(patent, claim_number):
    """Print the parsed claim(s) for a patent — useful for debugging the parser."""
    from . import patents as patents_mod
    p = patents_mod.fetch_patent(patent)
    click.echo(f"# {p.patent_number} — {p.title}")
    click.echo(f"Priority: {p.priority_date}  Filing: {p.filing_date}\n")
    for c in p.claims:
        if claim_number and c.number != claim_number:
            continue
        marker = "★" if c.is_independent else " "
        click.echo(f"{marker} Claim {c.number} ({len(c.limitations)} limitations)")
        click.echo(f"  {c.text[:200]}{'...' if len(c.text) > 200 else ''}\n")
        for lim in c.limitations:
            click.echo(f"    [{lim.index}] {lim.text[:150]}")
        click.echo()


def main():
    cli()


if __name__ == "__main__":
    main()
