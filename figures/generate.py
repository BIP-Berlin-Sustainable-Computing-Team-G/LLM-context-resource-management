"""Regenerate RQ2 and RQ4 figures and tables from a complete real collection."""

import argparse
from pathlib import Path

from experiments.harness.analysis import load_runs
from experiments.rq2_strategies import analyze as rq2
from experiments.rq4_summary_breakeven import analyze as rq4


def generate(raw, destination, invocation, *, dry_run=False):
    runs, invocation = load_runs(raw, rq2.EXPERIMENT, invocation=invocation, dry_run=dry_run)
    for analysis in (rq2, rq4):
        analysis.render(runs, destination / invocation / analysis.EXPERIMENT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--invocation")
    args = parser.parse_args()
    generate(Path("experiments/results/raw") / rq2.EXPERIMENT, Path("figures"), args.invocation)
