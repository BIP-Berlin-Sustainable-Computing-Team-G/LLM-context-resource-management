# Experiments

## What was run

All final numbers come from **one measurement campaign** on one Mac (Apple M5
Pro), on two LoCoMo conversations (50 and 100 turns), 20 replays. Every replay
gives energy and answers at once, so the same data serves all four questions:

| Pipeline | What it does | Covers |
|---|---|---|
| 2+4 | measures all strategies × cache settings, compares them, summary break-even | RQ2, RQ4 |
| 1+3 | no new measurement: energy growth from the full-history replays, Pareto front from all replays | RQ1, RQ3 |

```
data/raw/locomo → pipeline/process.py + judge grades → data/processed/locomo → rq1 … rq4 analyze.py → results/
```

Each `first_version/` holds the separate implementation written for that
question alone. The pipeline above adapts the questions to one shared setup on
the measurement Mac:

- **RQ2, RQ4:** measured on scripted conversations; its harness and the lessons
  from it are the basis of the pipeline.
- **RQ3:** same metrics, computed from the first RQ2/RQ4 results.
- **RQ1:** own workload with long replies; no measurements in the repository.

Their numbers are not mixed with the final ones.

## Folders

| Folder | Content |
|---|---|
| [`rq1_energy_growth/`](rq1_energy_growth/) | plan, analysis, results, first version |
| [`rq2_strategies/`](rq2_strategies/) | same |
| [`rq3_tradeoff/`](rq3_tradeoff/) | same |
| [`rq4_summary_breakeven/`](rq4_summary_breakeven/) | same |
| `pipeline/` | what was run: workload builder, measurement, judge, filtering |
| `harness/` | shared code: server control, energy meter, context strategies |
| `scripted/` | conversation generator and pilot of the first versions |
| `tests/` | unit tests |

## Reproduce

From the repository root. The analysis needs no model and no sudo.

```sh
.venv/bin/python -m experiments.pipeline.process                 # raw → data/processed/locomo/
.venv/bin/python -m experiments.rq1_energy_growth.analyze        # same for the other three RQ folders
.venv/bin/python -m unittest discover -s experiments -t .
```

New measurement (protocol: [`notes/data-collection.md`](../notes/data-collection.md)):

```sh
.venv/bin/python -u -m experiments.pipeline.run --dry-run        # mock server, no model
.venv/bin/python -u -m experiments.pipeline.run --pilot          # real model, no energy, no sudo
/usr/bin/caffeinate -im .venv/bin/python -u -m experiments.pipeline.run --measure --battery-percent 80
```

`--measure` needs a clean git tree, AC power at a stable charge and the sudo
password (powermetrics and CodeCarbon). It stops at the first failed check.
New answers need new grades: `python -m experiments.pipeline.judge sheet <sheet.json> <invocation-id>`,
give the sheet to the judge, then `judge import <sheet.json> <verdicts.json>`.

## Set up on the Mac

From the repository root:

```sh
/usr/local/bin/python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/requirements.txt
python -m unittest discover -s experiments -t .
```

The harness uses the Python standard library for replay, recording, and tests.
Matplotlib renders figures. CodeCarbon remains available for an explicitly
configured secondary measurement.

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
