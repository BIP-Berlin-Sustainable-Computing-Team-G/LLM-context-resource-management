# Phase 2 experiments

The harness replays scripted conversations against one local llama-server slot.
The protocol is in [notes/implementation.md](../notes/implementation.md).
The [completed reduced RQ2/RQ4 design](rq2_strategies/reduced.md) combines saved
measurements with three additional runs. Use its regeneration command to
produce the report figures. The 576-run protocol below is retained for reference.

## RQ2/RQ4 re-run on LoCoMo (current)

Protocol: [notes/implementation.md](../notes/implementation.md), "Re-run on
LoCoMo". One replay per arm (6 strategies; cache on and off, except sliding
window and rolling summary: cache off only), energy and quality in the same
replay, medium (50 turns) and long (100 turns) conversations. From the repository root:

```sh
.venv/bin/python -m experiments.rq2_locomo.workload          # build workload.json (medium, 50 turns)
.venv/bin/python -m experiments.rq2_locomo.workload --length long --exclude conv-43 \
    --output experiments/workload/locomo/workload-long.json  # long, 100 turns
.venv/bin/python -u -m experiments.rq2_locomo.run --dry-run  # mock server, no model
.venv/bin/python -u -m experiments.rq2_locomo.run --pilot    # real model, no energy, no sudo
/usr/bin/caffeinate -im .venv/bin/python -u -m experiments.rq2_locomo.run --measure --battery-percent 80
.venv/bin/python -m experiments.rq2_locomo.analyze <invocation-id> [...]  # writes figures/rq2-locomo/{medium,long}/
.venv/bin/python -m experiments.rq1_rq3_locomo.analyze <invocation-id> [...]  # RQ1/RQ3: figures/rq{1,3}-locomo/
```

Probes are graded 0/1 by Claude Sonnet 5.5; the stored grades are in
`experiments/results/judge/rq2_locomo.json` and both analyses read them
(`--auto-grade` uses token recall instead). New answers need a new grading:
`python -m experiments.rq2_locomo.judge sheet <sheet.json> <invocation-id> [...]`,
give the sheet to the judge, then `judge import <sheet.json> <verdicts.json>`.

`--measure` needs a clean git tree, AC power at a stable charge and the sudo
password (powermetrics and CodeCarbon). It stops at the first failed check.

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

## Original 576-run protocol on the M5 Pro

Run this from the repository root in an interactive Mac terminal. The
checked-in configuration uses a fully charged battery, AC power and a
consistent power mode. Close unrelated apps before the pilot.

```sh
/usr/bin/caffeinate -im .venv/bin/python -u -m experiments.rq2_strategies.run --pipeline
```

For the explicitly agreed 80% variant, append `--battery-percent 80` while the
Mac holds 80% on AC without charging. Record the charge level as a protocol
deviation when interpreting results. The pipeline checks the selected
condition before and after each measured conversation and records both
snapshots. Enter the local sudo password at the Terminal prompt. The model
and Python harness run as the regular user. The pipeline keeps the terminal's
sudo session available to the sampler.

The command verifies the installed model and server, probes the actual plist
schema, runs the five pilot checks and starts the measured collection when
they pass. The configured matrix has 480 fixed-length energy runs and 96
natural-answer quality runs. Cool-downs alone take 144 minutes. Keep the
terminal open until it prints the invocation's figures. If a stage fails,
the operation directory printed at startup contains its diagnostic files.
Completed JSONs stay in `experiments/results/raw/` under their invocation ID.
For an interruption that leaves a valid prefix, rerun with `--resume ID` from
the same clean code revision, config, model and power settings. The pipeline
reruns the pilot. Every new measured run starts with its own idle baseline.
The analysis requires a complete invocation.

### Collect quality independently

This path runs the same frozen workloads and natural-answer conditions on
the actual model with no privileged sampler. Quality-only data has its own
experiment ID and empty energy fields.

```sh
.venv/bin/python -u -m experiments.rq2_strategies.run --quality-only
.venv/bin/python -m figures.generate --quality-only --invocation ID
```

Append `--conversation code --turns 10` to the collection command to check
eight strategy × cache combinations on one workload and length. Both
arguments can be repeated to select a larger subset.

To reproduce the reference replies for a new workload, run
`python -m experiments.workload.freeze --config experiments/rq2_strategies/config.toml`. The shipped
`*.draft.json` files contain user turns and grading keys. Freeze produces one
`*.frozen.json` per draft using natural answers, full history, and cache off.
Review and commit those frozen files before collecting the main runs. Complete
files can be reused when freezing resumes with the same provenance. To regenerate
drafts with the original seed in a fresh directory, run
`python -m experiments.workload.generate --seed 42 --output /path/to/new-directory`.
The primary matrix uses the four scripted conversations. External validation
on LoCoMo remains pending, so report recall within these scripted workloads.

The RQ2 collection runs one seeded randomized block per repetition.
Each block contains the scheduled conditions. Every measured replay gets an
idle reading during the last ten seconds of its cool-down. The harness
discards a short warm-up on
each server launch, erases slot 0 before every replay, and records the command,
run order, timing fields, sampling interval, parsed power samples and raw energy. Batch summary
counts message content tokens using the model tokenizer before measurement.
It summarizes the older backlog when it exceeds 512 tokens, keeping the last
five completed turns and any unsummarized backlog verbatim. Rolling summary
folds in each completed pair and retains the latest pair verbatim. Both use
natural, capped summary calls in the same slot, and each call has its own
energy record. Qwen puts the summary in the initial system message. The
reference replies are identical across conditions, and request hashes let the
team check for differences in prompts that include live summary text.

## Verify in the pilot

- **llama-server.** Confirm cache-on `cache_n` is close to the previous
  `prompt_n + cache_n` from turn 2 onward and the first turn after erase has no
  reuse. Confirm zero reuse with cache off. Both arms use `--cache-ram 0`
  to prevent persisted prompt snapshots from surviving between replays. Check fixed answer lengths and the
  absence of thinking for full-history and summary prompts. Investigate
  `--ctx-checkpoints` and `--checkpoint-min-step` if Qwen3.5 rollback loses
  reuse. The client retains missing timing fields as JSON `null` and warns.
  [llama.cpp b12359 server API](https://github.com/ggml-org/llama.cpp/blob/b12359/tools/server/README.md)
  and [Metal build instructions](https://github.com/ggml-org/llama.cpp/blob/b12359/docs/build.md),
  checked 2026-11-20.
- **powermetrics.** Verify the flags `-i 100 -s cpu_power,gpu_power,ane_power -f
  plist -b 0` and NUL-delimited plist output on the measurement Mac. Check
  that `timestamp` marks the end of each interval, `elapsed_ns` measures its
  duration, and `processor.cpu_power`, `processor.gpu_power`, and
  `processor.ane_power` are in milliwatts. The parser also accepts
  `gpu.gpu_energy` in millijoules if the GPU power field is absent.
  Second-resolution timestamps are aligned using successive interval lengths
  and the inferred subsecond offset. Check the rounding convention, alignment
  with request timestamps, observed sample spacing, idle noise, and subprocess
  termination. The local `man powermetrics` and `powermetrics -h` were checked
  on macOS 26.6.2 on 2026-11-20. The parser was tested with a hand-written
  fixture.
- **Secondary power estimate.** The current pilot and RQ2 defaults keep
  CodeCarbon disabled. Its additional probes sample CPU and GPU during the
  primary window, and its final GPU observation can fall after inference.
  Using one sampler leaves the reported quantity as CPU + GPU + ANE SoC
  energy. It covers the host during each request and excludes wall-plug energy.
- **Cadence and variance.** The configuration requests 100 ms samples. On
  this M5 Pro, the first powered pilot observed medians between 131.74 and
  133.16 ms, so the calibrated pilot checks against 132 ms with 30% tolerance.
  It records instantaneous idle CV and checks how far the first and second
  half-window idle means differ relative to adjusted active power. The
  pilot gates that drift and the between-run adjusted-energy CV at 20%.
  It also checks 90% minimum prefix reuse across three repetitions per cache
  arm. Review a failed pilot before collecting the main runs.

## Regenerate and interpret the outputs

From the repository root, render a measured collection directly from its
immutable JSONs. The model and sampler can be offline.

```sh
.venv/bin/python -m figures.generate --invocation ID
```

Use `--raw-dir` to point at a copied raw collection and `--output` to choose
its figure and table destination. The generator verifies the seeded condition
order, matching provenance and completeness. It writes the following files
under `figures/<invocation>/`.

| Evidence | What it contains |
| --- | --- |
| `rq2_strategies/strategies.csv` | Median idle-adjusted conversation energy and quartiles, including summaries. Pooled exact-match accuracy, probe counts and accuracy spread across conversations. |
| `rq2_strategies/accuracy_by_position.csv`, `probes.csv` | Accuracy by early, middle or recent source fact. Each scored answer, expected value and summary count at the probe. |
| `rq2_strategies/energy_t*.png`, `accuracy_t*.png` | RQ2 comparisons at 10, 20 and 40 turns. Energy error bars are quartiles. |
| `rq4_summary_breakeven/cumulative.csv`, `breakeven_t*.png` | Median cumulative energy by turn and length cohort. Shading spans quartiles. Markers show sustained payback. |
| `rq4_summary_breakeven/breakeven.csv` | First observed crossing, first crossing after all runs have summarized, sustained payback, summary-call counts and energy, and final median energy difference from cached full history. |
| `rq2_quality/` | For a quality-only invocation, aggregate accuracy, per-position and per-probe tables, and accuracy PNGs for the selected lengths. |

The idle subtraction is `raw joules − idle watts × request duration`. Keep
negative adjusted values. The RQ4 comparison uses cached full history as the
reference for both cache settings of each summary strategy. A first crossing
can precede summarization. Sustained payback requires every included run to
have made a summary call and the candidate median to remain below the
reference through that cohort's final turn. A blank entry leaves payback
unestablished within the observed horizon.

The 10-, 20-, and 40-turn prefixes contain three, six, and nine recall probes.
Exact match applies Unicode NFKC, case folding, removal of boundary
punctuation and whitespace, and collapse of internal whitespace. The entire
normalized answer must match. Energy runs use fixed 64-token answers and
natural capped summaries. Quality runs use natural answers with a 256-token
cap. Report these as separate measurements on the same conditions.

To smoke test the whole pipeline without sudo or model weights, append
`--dry-run` to the pipeline command. It executes 48 conditions on one mock
workload with fake energy and writes all outputs under `scratch/dry-run/`.

## Material for the report

- Course requirements and scope are in the [brief](../BIP-note-topic-requirements.txt).
- The hypotheses and interpretation boundaries are in [research questions](../notes/research-questions.md) and [implementation notes](../notes/implementation.md).
- The [paper summaries](../papers/) support the introduction and discussion.
- The [frozen conversations](workload/conversations/) and raw run metadata
  identify the workload, build, model digest, settings and seed for each run.
- [Poster figures](../poster/) contain Phase 1 calculations and hypotheses.
  Use the experimental figures above for measured claims.

### Verified on the project Mac

The targeted quality check on 2026-12-02 produced
[eight immutable run JSONs](results/raw/rq2_quality/) and
[the regenerated tables and figure](../figures/85f7cb73edd64ec7963d751707b9dbda/rq2_quality/).
It used the `code` conversation, 10 turns, every strategy and both cache settings
on an Apple M5 Pro with 48 GiB of unified memory, macOS 27.2.1, llama.cpp build
12359 and the pinned Qwen3.5-4B model. Code and configuration provenance are
recorded in each JSON. All eight first requests reported zero reused tokens.
Full and batch scored 3/3 in both cache arms. Batch made zero summary calls
in this cohort. Window and rolling scored 2/3 in both arms. Window missed
the early fact. Rolling made nine summary calls and missed the recent fact.

Rebuild these outputs with:

```sh
.venv/bin/python -m figures.generate --quality-only --invocation 85f7cb73edd64ec7963d751707b9dbda
```

This check supports examples of model behaviour at one workload and length.
Energy and RQ4 require a complete authenticated collection. Record the
tested horizon, sample dispersion and protocol deviations in the report.

### First powered pilot

The [six pilot runs](results/raw/pilot/) and
[check outcomes](results/operations/rq2-rq4-v236ojs7/pilot.json) record the
first powered pilot at 80% battery and on AC on 2026-12-02. It verified a
minimum cache reuse fraction of 0.949 from turn 2, zero reuse with cache
off, and fixed 64-token answers. Adjusted-energy CV was 0.044 with cache and
0.061 without. The initial cadence and idle checks rejected that pilot.
The three block idle means were 5.094, 6.881 and 3.312 W. The procedure above
uses a paired idle measurement and the observed cadence for the next pilot.
Pilot runs use full history and serve as measurement validation.

### Calibrated powered pilot

The [calibrated check outcomes](results/operations/rq2-rq4-ga8mp61c/pilot.json)
and six raw runs with invocation ID `888afc0145aa40a6ae28951926a1936b`
record a passing pilot at stable 80% charge on AC. The observed sample
medians ranged from 132.24 to 135.23 ms. The largest within-window idle
drift was 8.3% of adjusted active power, against a 20% limit. Adjusted-energy
CV was 5.2% with cache and 10.4% without. Cache, answer length and summary
request checks passed. This pilot qualified the setup for the main RQ2
and RQ4 collection.
