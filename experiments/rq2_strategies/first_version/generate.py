"""Regenerate RQ2 and RQ4 figures and tables from a complete real collection."""

import argparse
from pathlib import Path

from experiments.harness.analysis import load_runs
from experiments.rq2_strategies.first_version import analyze as rq2
from experiments.rq4_summary_breakeven.first_version import analyze as rq4

RESULTS = Path("experiments/rq2_strategies/first_version/results")


def generate(raw, destination, invocation, *, dry_run=False, quality_only=False):
    source = rq2.QUALITY_EXPERIMENT if quality_only else rq2.EXPERIMENT
    runs, invocation = load_runs(raw, source, invocation=invocation, dry_run=dry_run)
    if quality_only:
        rq2.render_quality(runs, destination / invocation / source)
    else:
        for analysis in (rq2, rq4):
            analysis.render(runs, destination / invocation / analysis.EXPERIMENT)
    return invocation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--invocation")
    parser.add_argument("--raw-dir", type=Path, help="Directory holding the raw run JSON files")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--quality-only", action="store_true", help="Render RQ2 quality without energy plots")
    args = parser.parse_args()
    source = rq2.QUALITY_EXPERIMENT if args.quality_only else rq2.EXPERIMENT
    raw = args.raw_dir or Path("data/raw/first_version") / source
    try:
        generate(raw, args.output, args.invocation, quality_only=args.quality_only)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
