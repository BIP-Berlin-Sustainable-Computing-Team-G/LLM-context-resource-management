# Experiments

## What was run

Everything ran on one Mac (Apple M5 Pro).

| Question | Data | Analysis |
|---|---|---|
| RQ2, RQ4 | LoCoMo pipeline: two conversations (50 and 100 turns), 20 arms (strategies × cache settings), 3 rounds = 60 replays, energy and answers at once | `analyze.py` in their folders |
| RQ3 | the first of the 3 rounds | its own script, reading the filtered tables |
| RQ1 | own conversation with long replies, full history with and without cache (2 replays, and 2 more rounds with CodeCarbon); LoCoMo full-history replays as a control | its own collection script; line fit from the LoCoMo analysis |

```
data/raw/locomo → pipeline/process.py + judge grades → data/processed/locomo → rq2, rq3, rq4 (and the RQ1 control)
data/workloads/rq1_cache → rq1_energy_growth/collect.py → data/raw/rq1_cache
    → rq1_energy_growth/process.py + judge grades → data/processed/rq1_cache → rq1
```

The `first_version/` folders of RQ2, RQ3 and RQ4 hold the earlier results on
scripted conversations. Their harness and lessons are the basis of the pipeline; their
numbers are not mixed with the final ones.

## Folders

| Folder | Content |
|---|---|
| [`rq1_energy_growth/`](rq1_energy_growth/) | plan, collection, analysis, results |
| [`rq2_strategies/`](rq2_strategies/) | plan, analysis, results, first version |
| [`rq3_tradeoff/`](rq3_tradeoff/) | same |
| [`rq4_summary_breakeven/`](rq4_summary_breakeven/) | same |
| `pipeline/` | what was run: workload builder, measurement, judge, filtering |
| `harness/` | shared code: server control, energy meter, context strategies |
| `scripted/` | conversation generator and pilot of the first versions |
| `tests/` | unit tests |

## Reproduce

From the repository root. Processing, analysis, and unit tests need no model and no sudo (they run on macOS, Linux, and Windows; `.gitattributes` keeps JSON files in LF so SHA-256 checks match across platforms).

```sh
# 1. Raw runs + judge grades → filtered tables in data/processed/
.venv/bin/python -m experiments.pipeline.process
.venv/bin/python -m experiments.rq1_energy_growth.process tables

# 2. Regenerate all RQ tables and figures
.venv/bin/python -m experiments.rq1_energy_growth.analyze
.venv/bin/python -m experiments.rq2_strategies.analyze
.venv/bin/python -m experiments.rq3_tradeoff.analyze
.venv/bin/python -m experiments.rq4_summary_breakeven.analyze

# 3. Report: tables and figures, text to LaTeX, PDF
.venv/bin/python -m report.build_assets
.venv/bin/python report/md_to_tex.py
tectonic report/main.tex --outdir scratch/report-build

# 4. Run the unit test suite
.venv/bin/python -m unittest discover -s experiments -t .
```

New measurement (protocol: [`notes/data-collection.md`](../notes/data-collection.md)):

```sh
.venv/bin/python -u -m experiments.pipeline.run --dry-run        # mock server, no model
.venv/bin/python -u -m experiments.pipeline.run --pilot          # real model, no energy, no sudo
/usr/bin/caffeinate -im .venv/bin/python -u -m experiments.pipeline.run --measure --round 2 --battery-percent 100
/usr/bin/caffeinate -im .venv/bin/python -u -m experiments.rq1_energy_growth.collect collect --battery-percent 100
```

`--measure` needs a clean git tree, AC power at a stable charge and the sudo
password (powermetrics and CodeCarbon). It stops at the first failed check, which includes a missing CodeCarbon
reading; the failed run goes to `data/raw/locomo_incomplete/`. The same command then continues the round with the
missing arms (RQ1: add `--resume <invocation-id>`).
Only answers that differ from the graded ones need new grades: `python -m experiments.pipeline.judge sheet <sheet.json>`,
give the sheet to the judge, then `judge import <sheet.json> <verdicts.json>` (RQ1: the same two steps of
`experiments.rq1_energy_growth.process`).

## Setup

From the repository root (example on macOS; on Windows use `.venv\Scripts\python`):

```sh
/usr/local/bin/python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/requirements.txt
python -m unittest discover -s experiments -t .
```

The replay harness itself uses only the Python standard library. Analysis scripts,
figure generation, and the full unit test suite require the packages pinned in
`experiments/requirements.txt` (`matplotlib` for figures, `pandas` for RQ3
trade-off tables/tests, and `codecarbon` for optional secondary energy logging).
Live energy measurements (`--measure`) require macOS (`powermetrics` and `sudo`).

Use llama.cpp **b12359** (commit `b1b770d90`). The checked configuration points
at `/opt/homebrew/bin/llama-server`. To build from a separate checkout of the
pinned tag, run the following in that checkout, then set `server.binary` in
each TOML file to the resulting binary.

```sh
cmake -S . -B build -DGGML_METAL=ON
cmake --build build --config Release --target llama-server -j
build/bin/llama-server --version
```

The configs pin [bartowski's Qwen3.5-4B Q4_K_M GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF/tree/4168f45a16a1290d65a4ec0fa312ae917a4c15d6)
by SHA256. Place the file in `~/Models/`, or update `server.model_path` across
both configs. The harness checks the digest before loading the model. Keep the shared flags and measurement settings aligned across the
pilot and RQ2 configs. The two server commands differ by `--no-cache-prompt` alone.
