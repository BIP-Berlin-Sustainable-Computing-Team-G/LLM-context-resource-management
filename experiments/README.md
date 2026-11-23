# Phase 2 experiments

The harness replays scripted conversations against one local llama-server slot.
The protocol is in [notes/implementation.md](../notes/implementation.md).

## Set up on the Mac

From the repository root:

```sh
/usr/local/bin/python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/requirements.txt
python -m unittest discover -s experiments -t .
```

The harness uses the Python standard library for replay, recording, and tests.
Matplotlib renders figures. CodeCarbon supplies the secondary run energy total.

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

Keep the Mac on AC with a full battery, use the same power mode, and close
unrelated apps. Real measurement requires non-interactive access to
`powermetrics` under sudo for the harness and CodeCarbon. If the existing sudo
policy permits it, authenticate in the terminal with `sudo -v` before running
the pilot or a collection. Make sure access remains valid for the block duration.
The commands below launch Python as the regular user.

## Run on the configured M5 Pro

The virtual environment, pinned server and model are installed on the project Mac.
The repository contains four frozen 40-turn conversations. From the repository
root, activate the environment and authenticate in the same terminal:

```sh
source .venv/bin/activate
python -m unittest discover -s experiments -t .
sudo -v
```

The harness starts and stops the server itself. Run the pilot first and review
its five statuses. Investigate any FAIL before starting the main collections.
If the pilot supports the configured five energy repetitions, RQ2 writes 480 energy and 96 quality run files.
RQ4 reads the same RQ2 dataset.

```sh
python -m experiments.pilot.run --config experiments/pilot/config.toml
python -m experiments.rq2_strategies.run --config experiments/rq2_strategies/config.toml

python -m experiments.rq2_strategies.analyze
python -m experiments.rq4_summary_breakeven.analyze
```

To reproduce the reference replies for a new workload, run
`python -m experiments.workload.freeze --config experiments/rq2_strategies/config.toml`. The shipped
`*.draft.json` files contain user turns and grading keys. Freeze produces one
`*.frozen.json` per draft using natural answers, full history, and cache off.
Review and commit those frozen files before collecting the main runs. Complete
files can be reused when freezing resumes with the same provenance. To regenerate
drafts with the original seed in a fresh directory, run
`python -m experiments.workload.generate --seed 42 --output /path/to/new-directory`.
The current workload uses the four scripted conversations. The protocol also calls for a LoCoMo subset for external quality evaluation. Its loader is a stub.

The RQ2 collection runs one seeded randomized block per repetition.
Each block contains the scheduled conditions and starts with an idle measurement
after the first warm-up and cool-down. The harness discards a short warm-up on
each server launch, erases slot 0 before every replay, and records the command,
run order, timing fields, sampling interval, and raw energy. Batch summary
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
  reuse. Confirm zero reuse with cache off. Check fixed answer lengths and the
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
- **CodeCarbon.** Version 3.2.8 can select Apple's powermetrics backend. CodeCarbon
  3.3 prioritizes a CPU-load estimate on Apple Silicon. The harness uses the documented text format for the pinned version's Apple parser.
  Confirm the parser reads this macOS version's output,
  both the CPU and GPU energy fields are positive under load, and its own
  sampler can coexist with the harness sampler without disrupting cadence or
  materially affecting idle-adjusted energy. Its machine total includes a RAM
  estimate and is stored separately from the request-level CPU + GPU + ANE
  measurements. [CodeCarbon 3.2.8 backend selector](https://github.com/mlco2/codecarbon/blob/v3.2.8/codecarbon/core/resource_tracker.py),
  [CodeCarbon 3.3 methodology](https://docs.codecarbon.io/3.3/explanation/methodology/),
  checked 2026-11-20.
- **Variance and defaults.** The pilot uses three repetitions per cache arm,
  a 90% minimum reused-prefix fraction, 30% tolerance on median sample spacing,
  and a 20% ceiling on both idle-power and adjusted-energy coefficients of
  variation. Review these provisional thresholds, batch budget, summary prompt,
  cool-down, and energy repetition count before collecting the main runs.

## Read the outputs

Each invocation writes immutable JSON files directly to
`experiments/results/raw/<experiment>/`. Derived CSVs and PNGs go to
`experiments/results/derived/<experiment>/<invocation>/`. If multiple invocations
exist, pass `--invocation ID` to select one. The analysis checks that its
invocation is complete. The idle subtraction is
`raw joules − idle watts × request duration`. Negative adjusted values are
retained. Error bars or shaded bands show the first and third quartiles.

| Analysis | Outputs |
| --- | --- |
| RQ2 | Total conversation energy (including summaries), pooled exact-match accuracy and accuracy by fact position. Energy runs use 64-token answers. Quality runs use natural stopping with a 256-token cap. |
| RQ4 | Median cumulative energy curves within each length cohort, including all summary calls. T* is the first integer turn with strictly lower median energy than cached full history. A crossing at turn 1 and no crossing get explicit statuses. The extra sustained_payback column requires that all runs have incurred a summary call and the median stays cheaper through the end of the cohort. A blank value means the data do not establish sustained payback. The longest cohort defines the observed horizon for a follow-up. |

The 10-, 20-, and 40-turn prefixes have three, six, and nine recall probes.
Normalization applies Unicode NFKC, case folding, removal of boundary
punctuation and whitespace, and collapse of internal whitespace. The grade
requires equality of the entire normalized answer.

For a simulator smoke test, append `--dry-run` to the pilot and RQ2
collection commands. The simulator uses a local HTTP mock and a fake energy
meter. RQ2 exercises its full matrix with one conversation and one
repetition per mode. Pass `--dry-run` to any analysis command to read and write
entirely within `scratch/dry-run/`.

From the repository root, run `python -m figures.generate` to publish the RQ2
and RQ4 PNGs and source CSV tables under `figures/<invocation>/` from a
complete real RQ2 collection. Use `--invocation ID` to select a collection.
