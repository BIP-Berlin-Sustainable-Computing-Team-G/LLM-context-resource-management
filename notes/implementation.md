# Implementation

How we answer [`research-questions.md`](research-questions.md). Facts about
tools were checked on 2026-11-18. Links are in the comments.

## Setup

| | Choice |
|---|---|
| Machine | MacBook, Apple M5 Pro, 48 GB unified memory (check run metadata) |
| Backup | Science Club server (2 × RTX 4080), only if the Mac is not enough |
| Engine | `llama-server` (llama.cpp), Metal backend, one pinned build |
| Model | Qwen3.5-4B, GGUF Q4_K_M, one pinned file (SHA256 recorded) |
| Options | text only (`--no-mmproj`), thinking off (`enable_thinking: false`), one slot (`-np 1`), KV cache f16 (default) |
| Energy | `powermetrics` (CPU, GPU, ANE power) per request; optional CodeCarbon run estimate |
| Harness | Python script that replays conversations against llama-server's OpenAI API |

## Design

```
conversation file → strategy (harness) → llama-server (cache on | off) → answer
                                               │
                     powermetrics + CodeCarbon + timings.cache_n → one JSON per run
```

- **Cache on/off** = two server configurations: default vs `--no-cache-prompt`.
  Both arms disable the separate prompt cache in RAM with `--cache-ram 0`.
- **Strategies live in the harness.** The server only sees the prompt. Every
  strategy runs with cache on and off.

| Strategy | Prompt at turn t | Prefix stable? | Extra calls |
|---|---|---|---|
| Full history | system + all turns | yes | none |
| Sliding window | system + last 5 turns | no | none |
| Batch summary | system + summary + last 5 turns, re-summarised when over a token budget | between summaries | one per re-summary |
| Rolling summary | system + summary (updated every turn) + last turn | no | one per turn |

- **Workload:** our own scripted conversations, up to 40 turns: text, code,
  tokenization, reasoning. Facts are planted in early, middle or recent turns
  and asked about later (exact-match grading). LoCoMo remains a planned
  external check.
- **Frozen history:** assistant replies in the history are generated once and
  stored. Every condition gets the same prompts.
- **Conditions:** 4 strategies × cache on/off × T ∈ {10, 20, 40}.
  RQ1 uses full history only.

## Measurement

- **Energy runs:** fixed answer length (`max_tokens` + `ignore_eos`), so
  decode work is equal across conditions. **Quality runs:** natural answers.
- Greedy decoding (`temperature 0`), fixed seed.
- Per turn: energy (powermetrics, integrated over the request), `prompt_n`,
  `cache_n`, `predicted_n`, timings (from llama-server's `timings`).
- Per run: build, model hash, flags, macOS version, power state, and the
  parsed sampling intervals used to integrate request energy.
- Repetitions: ≥ 5 per energy condition in the original protocol; one replay
  per arm in the re-run (see "Design revision" below). Random order, warm-up discarded, slot
  cache erased between runs (`POST /slots/0?action=erase`), idle baseline
  subtracted from a paired idle sample captured just before each run.
- Mac on AC power, battery full, other apps closed, same power mode, cool-down
  between runs. The measurement owner approved a stable 80% charge on AC as
  a deviation on the measurement Mac. The pipeline records the selected charge.

## Day-1 checks (pilot)

1. Prefix reuse works for this model: with full history, `cache_n` ≈ previous
   prompt length from turn 2 on. If not, tune context checkpoints
   (`--ctx-checkpoints`, `--checkpoint-min-step`) or use Qwen3-4B instead.
2. `--no-cache-prompt` really gives `cache_n = 0`.
3. powermetrics access, sampling interval, schema, and noise at idle.
4. Thinking is off, and answers have the expected length.
5. Variance of a few runs → final number of repetitions.

---

## Comments

**llama-server, not Ollama.** Ollama is built on llama.cpp but hides cache
control: no erase endpoint, and no per-turn `cache_n`. llama-server exposes
both. Neither engine "compacts" a chat for us. Windows and summaries are
written in the harness in any case.

**Why not vLLM any more.** It needs CUDA, and the Mac has none. Kwon et al.
and Zine et al. still explain the mechanism: llama.cpp also reuses the common
prefix of the previous request. It works per slot rather than per hashed
block, so the theory carries over. Our numbers are not directly comparable
with Zine et al.

**Qwen3.5-4B is a hybrid model.** 32 layers: 24 Gated DeltaNet (linear
attention, fixed-size state) and 8 full-attention layers with 4 KV heads ×
256 dim. KV cache in f16 = 2 × 8 × 4 × 256 × 2 B = **32 KiB per token**, so
16k tokens take ≈ 0.5 GiB (calculation, from the model card). Memory is not
our bottleneck on 48 GB.
- Risk: a recurrent state cannot be cut back to an arbitrary position.
  llama-server therefore reuses it only from saved checkpoints, and users
  report full re-processing with Qwen3.5 (llama.cpp issues
  [#24714](https://github.com/ggml-org/llama.cpp/issues/24714),
  [#21383](https://github.com/ggml-org/llama.cpp/issues/21383)). Frozen history
  makes this worse: the stored reply differs from the generated one, so the
  server must roll back to the end of the previous prompt. Hence day-1 check 1.
- If reuse fails, the fallback is Qwen3-4B, a plain transformer with a
  normal KV cache.

**Q4_K_M.** Exists for macOS / llama-server, e.g.
[bartowski/Qwen_Qwen3.5-4B-GGUF](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF)
(≈ 3 GB). There is no official Qwen GGUF, so we pin one community file.
Effect on results (our reasoning):
- All conditions use the same file, so comparisons between strategies and
  cache settings stay valid.
- Absolute energy and quality differ from a bf16 model and from the papers.
  4-bit hurts small models more.
- The KV cache stays f16, so the cache mechanism itself is not quantised.
- With 48 GB, Q8_0 (≈ 4.5 GB) or bf16 (≈ 9 GB) would also fit and remove this
  question. Worth deciding before the pilot.

**Energy on a Mac.** `powermetrics` reports CPU, GPU and ANE power and
requires sudo. We integrate estimated SoC energy over the answer and summary
request intervals. The pinned pipeline uses one sampler and leaves CodeCarbon
disabled to avoid concurrent probes. The measurements cover CPU, GPU and ANE
during the request. They exclude display, RAM and conversion losses at the
power adapter. Report relative differences under the same conditions.

**Determinism.** llama.cpp docs: with `cache_prompt` on, outputs are not
guaranteed to be bit-identical, because the batch size differs. Quality is
therefore graded per condition, not copied from one condition to another.

**Frozen history is a lower bound.** The model's own generated tokens are
never reused, so the measured cache saving is smaller than in a real chat.

**Thinking mode.** Qwen3.5 thinks by default. We switch it off with
`chat_template_kwargs: {"enable_thinking": false}`; otherwise answer length,
and with it energy, varies wildly.

---

## Design revision for the re-run (2026-12-13)

The reduced RQ2/RQ4 run (`figures/rq2-rq4-reduced/`) showed that several
results come from our design rather than from the strategies. Numbers below
are from the 40-turn `text` energy runs (raw JSONs listed in
`figures/rq2-rq4-reduced/sources.csv`). The re-run keeps the scope: the
40-turn `text` conversation, 9 recall probes, one replay per arm.

### Scope (fixed)

- **One replay per arm.** Deliberate deviation from the ≥ 5-repetition rule
  (CLAUDE.md §6): the runs use the owner's local Mac, and repeating them would
  multiply the energy and machine time. Consequence for the analysis: the
  pilot CV was 5.2% (cache on) and 10.4% (cache off), so differences of that
  size are reported as not distinguishable; results are a case study.
- **≈ 40 turns, same workload.** No longer conversations, no longer turns,
  no new workloads. RQ4 is answered within this length (see below).
- **9 recall probes** (3 early, 3 middle, 3 recent) stay as they are.

### Changes

1. **Summaries every 10 turns.** Rolling summary made 39 calls in 40 turns,
   and the calls alone used ≈ 4.0 kJ, more than 3× the whole cached
   full-history conversation (1.1 kJ). New rule: update the summary every 10
   turns. Open: does batch also switch to every 10 turns, or keep the
   512-token trigger? With the same cadence, the two strategies differ only
   in what they keep verbatim.
2. **Wider sliding window.** To confirm: the current window (`k = 5` pairs)
   already keeps 10 messages (5 user + 5 assistant). If the intent is 10
   turns, set `k = 10` (20 messages).
3. **Chunked window.** The current window moves by one turn per turn, so its
   prefix changes every turn and the cache cannot help: at turns 36–40 a
   cached window answer cost ≈ 38.5 J vs ≈ 30.1 J for cached full history.
   When the window reaches k + 5 turns, drop the oldest 5 at once; the prefix
   then stays stable between drops.
4. **Answer length vs summary length.** Energy runs force 64-token answers,
   while summaries may decode up to 256. Summaries averaged ≈ 250 tokens and
   35 of 39 rolling summaries hit the cap. One summary cost ≈ 110 J against
   ≈ 30–39 J for an answer, which over-weights the summary calls and
   truncates the summaries. Set the fixed answer length from the natural
   answer lengths in the quality runs, ask for a summary length below the
   cap, and record how many summaries hit the cap.
5. **Summaries in a second slot.** Summary calls run in the same slot and
   overwrite the conversation's KV state; with the cache on, rolling answers
   reused 0 tokens. Serve summaries from slot 1 (`--parallel 2`) and check
   that `cache_n` recovers. Their energy still counts (CLAUDE.md §6).

### RQ4 within 40 turns

- **The empirical crossing cannot happen at this length (calculation).** A
  summary costs ≈ 110–120 J. Against cached full history it saves at most
  ≈ 1 J per turn here, because at ≤ 3.6k tokens of history the cached
  per-turn energy is flat (≈ 29.0 J at turns 1–5, ≈ 30.1 J at turns 36–40).
  So "no break-even in 40 turns" follows from the design. Keep the observed
  curves, and add an estimate from the same 40 turns:
  `T* ≈ E_summary / (E_turn,full − E_turn,summary)`, using the measured
  per-turn energies. Report it as an extrapolation, not an observation.
- **Same-cache baseline.** Cache-off summary arms are compared with *cached*
  full history. Also compare each arm with full history at the same cache
  setting. With the cache off, batch summary ended *below* full history
  (2,444 J vs 2,730 J), so it did pay back; the current framing hides this.
- **Noise in a single replay.** Early statuses such as "below the reference
  at turn 1" are run-to-run differences, not payback. Count a payback only
  when `ΔE(T)` exceeds the pilot CV of the reference curve, and run the
  compared arms in the same session, alternating.

---

## Re-run on LoCoMo (2026-12-14)

Replaces the workload and strategy set of the re-run above. Scope rules
stay: one replay per arm, alternating arms in one session, payback only
beyond the pilot CV. Decided by the measurement owner on 2026-12-14.

### Workload

- **Source:** LoCoMo, Maharana et al., ACL 2024, arXiv:2402.17753,
  `locomo10.json` from `github.com/snap-research/locomo` (CC BY-NC 4.0,
  downloaded 2026-12-14, SHA256 `79fa87e9…a698ff4`). 10 human-like
  two-speaker dialogues, 369–689 utterances each, with QA pairs that cite
  their evidence utterances (`D<session>:<n>`).
- **Role play:** speaker A is the user, the model plays speaker B. The
  history keeps B's real lines, so the frozen history is human-written and
  needs no generation step. Consecutive lines of one speaker (only at
  session borders) are joined. Each session's first message carries its
  date (`[New session: <date>]`), because temporal questions need it.
  Shared photos become `[shares a photo: <caption>]`.
- **Length:** 50 turns = first 40 dialogue exchanges + 10 recall probes.
- **Probes:** `[Memory check] <LoCoMo question> Answer with only the fact.`
  at turns 6, 12, 17, 22, 27, 32, 37, 42, 46, 50; the stored reply is the
  gold answer. Distance classes, counted in turns from the evidence to the
  probe: recent 1–4 (3 probes), middle 5–11 (3), early ≥ 16 (4). Middle
  facts are always inside the window (it keeps ≥ 11 turns), early facts
  always outside it; 12–15 is excluded because there it depends on when
  the window was last cut. Questions are matched to slots by maximum
  bipartite matching (no conversation fills all slots greedily). Categories 1, 2, 4
  only (multi-hop, temporal, single-hop; open-domain and adversarial
  excluded). Category meanings inferred from the dataset examples
  [UNVERIFIED against the paper].
- **Conversation choice (fixed before any measurement):** the conversation
  that fills most probe slots; ties go to the most eligible questions,
  then dataset order. Result: `conv-43` (John = user, Tim = model), the
  only one besides `conv-30` that fills all 10 slots, with more eligible
  questions. Built by `python -m experiments.rq2_locomo.workload`.
- **Grading:** a probe is correct when the answer contains at least half of
  the gold-answer tokens (token recall ≥ 0.5, our threshold). Token F1
  after normalisation (lower case, no punctuation or articles) is also
  reported, close to the LoCoMo evaluation [UNVERIFIED: same
  normalisation]. F1 alone penalises correct but wordy answers: in the
  pilot, "John is a shooting guard for the Minnesota Wolves." scored
  F1 = 0.44 against "shooting guard". Replaced as the primary
  grade by the LLM judge (see "Quality grading by an LLM judge").

### Strategies (3 × cache on/off = 6 arms)

| Strategy | Prompt at turn t | Extra calls |
|---|---|---|
| Full | system + all turns | none |
| Window | system + last 11–15 turns: grows to 15, then drops the oldest 5 at once (k = 10, step 5) | none |
| Summary | system + memory + every turn since the last memory update | one every 10 turns (after 10, 20, 30, 40) |

- **Summary rule:** after turn 10 the memory covers turns 1–10; turns
  11–20 stay verbatim; after turn 20 the memory is rewritten from the
  previous memory + turns 11–20, and so on. The prompt marks the previous
  memory as the authoritative record and the new turns as additions, so
  old facts are not diluted. Asked for ≤ 200 words, cap 512 tokens; cap
  hits are recorded.
- Rolling-per-turn and the 512-token batch trigger are dropped.
- Summaries run in slot 1 (`--parallel 2`, `id_slot`), the conversation in
  slot 0. Both slots are erased before every replay.

### Measurement

- **One replay per arm gives energy and quality.** Dialogue turns use a
  fixed answer length N (`ignore_eos`), N = median token length of B's
  replies in the 40 exchanges. Probe turns answer naturally (cap 64) and
  are graded; their decode length is recorded. 6 replays, about 300 model
  calls plus 6 × 3 warm-up turns.
- **Energy:** `powermetrics` at 100 ms, integrated per request (primary);
  CodeCarbon per replay, 10 s interval, DEU grid (secondary, whole-replay
  cross-check and gCO₂). CodeCarbon on Apple silicon starts its own
  `powermetrics`, so two samplers run at once; the overhead is the same in
  every arm. A CodeCarbon smoke test runs before the first replay.
- **Order:** strategies in seeded random order, cache on/off alternating;
  server restart, 3-turn warm-up, 15 s cool-down with a 10 s idle sample
  before each replay. AC power, stable 80% charge.
- **Pilot (no energy, ~30 calls):** full with cache (12 turns), summary
  with cache (13 turns), full without cache (3 turns). Every run checks:
  `cache_n = 0` on the first request per slot and with cache off; with
  cache on, `cache_n` ≥ 0.9 × the previous prompt whenever the prompt
  extends the previous one; fixed lengths hold; no thinking.
  Window drops are covered by unit tests.
- **Pilot result (2026-12-14, `06008b98…`, raw in
  `experiments/results/raw/rq2_locomo_pilot/`):** all checks passed.
  Reuse ≈ previous prompt (turn 3: 163 cached of 167); right after the
  summary call in slot 1, slot 0 reused 280 of 284 tokens at turn 12.
  First summary 187 tokens, no cap hit. Fixed answer length N = 26
  tokens. The pilot used the probe wording without "Answer with only the
  fact."; the cache checks do not depend on it.

### Analysis

- RQ2: idle-adjusted energy per conversation, CodeCarbon total, probes
  correct (by distance class), mean F1.
- RQ4: cumulative `E(T)` of summary vs full at the same cache setting and
  vs cached full; payback only where `ΔE(T)` exceeds the pilot CV; plus
  `T* ≈ E_summary / (E_turn,full − E_turn,summary)` from measured per-turn
  energy, reported as an extrapolation.
- **Measured run (2026-12-15, invocation `859db265…`):** all 6 arms passed
  their checks; raw JSONs in `experiments/results/raw/rq2_locomo/`, derived
  tables and figures in `figures/rq2-locomo/`. An earlier invocation
  (`a76175c1…`, 2026-12-14) stopped after 3 of 6 arms when the session
  ended; it is incomplete and not analysed. Hand check: the automatic
  grade counts one wrong answer as correct (summary arms, turn 42, "The
  memory does not contain information about the number of points…").

### Extension: all original strategies, two lengths (decided 2026-12-15)

- **Strategies added:** sliding window (last k = 5 turns, moves every turn),
  batch summary (rewrites the memory when the unsummarised backlog older
  than the last 5 turns exceeds 512 tokens; last 5 turns verbatim), rolling
  summary (rewrites the memory after every turn; keeps the latest turn
  verbatim). All three summary strategies use the same memory prompt and
  slot 1, so they differ only in cadence and in what stays verbatim.
- **Cache off only** for sliding window and rolling summary: their prompt
  changes after the system prompt on every turn, so with the cache on the
  server can reuse at most the system prompt (≈ 100 tokens). Instead of a
  cache-on replay, the analysis reports that bound from the measured
  prompts (common message prefix with the previous request). Batch summary
  keeps a stable prefix between rewrites, so it runs with cache on and off.
- **Lengths:** medium = the 50-turn `conv-43` workload; long = 100 turns
  (80 dialogue exchanges + 20 probes) from another conversation. Long
  probes repeat the medium layout shifted by 50 turns (turns 6 … 50 and
  56 … 100), same distance classes. The long conversation is chosen by the
  same rule among the other nine.
- **Arms:** medium adds 4 replays (sliding off, batch on/off, rolling off)
  to the 6 measured in `859db265…`; long has all 10. Each arm runs once
  (no repeated element). The new medium arms run in a different session
  from the first six: cross-session comparisons carry this caveat.
- **RQ4 / H4:** payback turn and `T*` for periodic, batch and rolling
  summary against full history at the same cache setting; the rolling vs
  batch comparison is made with the cache off (the only setting rolling
  has), both lengths.
- **Extension run (2026-12-15, invocation `782ec9cf…`):** 14 arms (4 medium,
  10 long), all checks passed. Analysis: `analyze 859db265… 782ec9cf…`,
  output in `figures/rq2-locomo/{medium,long}/`.
- **Grading fix (analysis only, raw unchanged):** recall now ignores
  function words ("in", "of", …); before, "I don't have any information in
  our conversation" counted as half of "in 2010". The analysis regrades
  every probe from the raw answer text.
- **Temporal probes are graded unreliably.** LoCoMo gold answers are
  absolute dates ("January 26, 2023"); in the role play the model answers
  relative to the session ("Yesterday", "last year"), which is often right
  in context but fails token matching. 14 of 19 long probes are temporal,
  so long-conversation accuracy is reported separately for temporal and
  other probes. Resolved by the LLM judge (below). Remaining known
  false positive: "…the number of points…" vs "40 points" (medium, summary).

## Quality grading by an LLM judge (decided 2026-12-15, before grading)

Replaces the automatic token-recall grade as the accuracy used in RQ2 and
RQ3. No new model replays: the judge reads the stored answers.

- **Judge:** Claude Sonnet 5.5, run as a Claude Code subagent. One pass; the
  sampling parameters are not under our control, so the stored grades, not
  the judge call, are the reproducible artefact.
- **Blind:** the judge sees question, gold answer, the evidence exchange,
  the session date at the evidence and at the probe, and the model answer.
  It does not see strategy, cache setting, automatic grade or the purpose
  of the comparison. Identical answers to the same probe are graded once,
  so arms with equal answers always get equal grades. Items are shuffled
  (fixed seed).
- **`correct` (0/1, primary):** is the fact we ask for in the output?
  Paraphrases and extra correct detail count; a missing essential part, a
  contradiction or "I don't know" is 0. A relative date ("yesterday") is 1
  only if, counted from the session date at the probe, it gives the gold
  date: the model was never asked for absolute dates.
- **`explicit` (0/1, sensitivity):** same, but a relative date is always 0.
- **Reported:** accuracy from `correct`; `explicit` and the old automatic
  grade next to it, to show how far the ranking depends on the grader.
- **Code:** `experiments/rq2_locomo/judge.py` (rules, blind sheet, import of
  grades); grades in `experiments/results/judge/rq2_locomo.json`.

### Judge result (2026-12-15)

290 answers (20 arms), 133 distinct, 54 of the distinct ones correct. Cache
on and off give the same number correct for every strategy measured both
ways, so one row per strategy. Correct probes by grader:

| Strategy | medium: judge | explicit | automatic | long: judge | explicit | automatic |
|---|---|---|---|---|---|---|
| Full history | **8/10** | 8 | 8 | **14/19** | 8 | 7 |
| Batch summary | **8/10** | 7 | 6 | **11/19** | 7 | 7 |
| Chunked window | **4/10** | 4 | 5 | **11/19** | 6 | 6 |
| Periodic summary | **6/10** | 6 | 7 | **9/19** | 4 | 5 |
| Sliding window | **4/10** | 4 | 6 | **9/19** | 6 | 5 |
| Rolling summary | **0/10** | 0 | 1 | **3/19** | 3 | 3 |

By distance (judge): early facts, full history 3/4 and 4/8; batch 2/4 and
0/8; chunked window and periodic summary 0/4 and 0/8; sliding window 0/4
and 2/8. Recent facts are 3/3 and at least 5/6 for every strategy except
rolling summary (0/3 and 2/6).

- **Agreement with the automatic grade:** 89/100 answers (medium), 134/190
  (long). In long, 50 of the 56 disagreements are answers only the judge
  accepts; 34 of those 50 are relative dates.
- **Robust to the grader:** cached full history has the lowest energy and
  the highest (or tied) accuracy under all three grades, so the RQ3 Pareto
  front does not change. **Not robust:** absolute accuracy in long (14/19 vs
  8/19 for full history) and the order of the middle strategies.
- **Limitations:** one judge, one pass, no human second rater; differences of
  1–3 probes are not evidence of a real difference. One long gold answer is
  vague (turn 92, "a few years before 2023"): guessed years (2018, 2019)
  count as correct. Likewise an invented exact date in the right year
  (turn 82, "15 March 2022") counts. Both early facts credited to the sliding
  window in long are such guesses (the evidence is outside its window), and
  so is the only one credited to rolling summary.

## RQ1 and RQ3 from the LoCoMo runs (decided 2026-12-15)

No new measurement: both questions are answered from the 20 measured arms
(`859db265…`, `782ec9cf…`). Analysis: `python -m
experiments.rq1_rq3_locomo.analyze 859db265… 782ec9cf…`, output in
`figures/rq1-locomo/` and `figures/rq3-locomo/`. Scope change: lengths are
50 and 100 turns, not 40 (RQ1) or 10/20/40 (RQ3); shorter prefixes of a run
hold too few probes (4 by turn 20) to grade.

### RQ1: energy per turn vs conversation length

- **Data:** full history, cache on and off, medium and long; idle-adjusted
  `powermetrics` energy per request.
- **Fit:** fixed-length turns only (`ignore_eos`); probe turns answer
  naturally (2–64 tokens), so they are plotted but not fitted. Least
  squares `E_turn = a + b · n_ctx`, `n_ctx = prompt_n + cache_n` (history
  length in tokens). Reported per arm: a, b (mJ per token), R², and the
  same fit on newly prefilled tokens `prompt_n`.
- **H1 holds** if b > 0 with high R² without the cache, and b ≈ 0 with it
  (flat). The cumulative `E(T) = Σ E_turn` (all turns) then grows about
  quadratically without the cache; reported: E(T) at the last turn and the
  ratio cache off / cache on.
- **CodeCarbon check:** per replay only (no per-turn values); its total is
  compared with the `powermetrics` sum of the same replay.
- One replay per arm: the fit describes this replay; no confidence
  interval across replays.

### RQ3: best combination

- **Data:** all arms per length (10 medium, 10 long), from raw JSONs.
- **Metrics:** idle-adjusted energy per conversation including summary
  calls; accuracy = correct probes / probes (LLM judge, `correct`); energy per correct answer, also from
  CodeCarbon, and gCO₂ per correct answer. Undefined with 0 correct.
- **Pareto front per length:** an arm is dominated if another arm has no
  more energy and no lower accuracy, and is strictly better in one. The
  table lists the dominating arms.
- **Caveats in every claim:** energy differences below the pilot CV (5%
  cache on, 10% off) are not distinguishable; one probe is 10 (medium) or
  5 (long) accuracy points; sliding window and rolling summary have no
  cache-on arm (marked in the plot); long accuracy rests mostly on
  temporal probes (14 of 19).
- **Result (2026-12-15, quality from the LLM judge):**

  | | medium (50 turns) | long (100 turns) |
  |---|---|---|
  | RQ1 slope, cache off | 20.5 mJ/token, R² = 0.995 | 21.9 mJ/token, R² = 0.997 |
  | RQ1 slope, cache on | 0.37 mJ/token, R² = 0.14 | 0.31 mJ/token, R² = 0.21 |
  | RQ1 per turn, first → last, off | 13.6 → 79.6 J | 12.2 → 139.2 J |
  | RQ1 total, off / on | 2374 / 621 J = 3.8× | 7446 / 1105 J = 6.7× |
  | RQ1 CodeCarbon / powermetrics | 0.83 (on), 0.94 (off) | 0.89 (on), 0.95 (off) |
  | RQ3 Pareto front | full / cache on only | full / cache on only |
  | RQ3 energy per correct, best | full / on, 78 J (8/10) | full / on, 79 J (14/19) |
  | RQ3 runner-up | batch / on, 120 J (8/10) | chunked window / on, 122 J (11/19) |

  H1 holds in both lengths. Our interpretation: the cache-on energy is
  driven by the few newly prefilled tokens (slope on `prompt_n`
  14–23 mJ/token, close to the cache-off slope, but R² ≤ 0.3). H3 is not
  supported in this data: cached full history is the only Pareto-optimal
  arm at 100 turns too. At 50 turns, batch / on matches its accuracy
  (8/10) at 1.5× the energy; at 100 turns it is lower (11/19 vs 14/19) at 1.8×. The 100-turn context (≈ 6k tokens) is far below
  the configured context (`--ctx-size 32768`). A summary could win only at lengths where full
  history no longer fits or degrades, which we did not measure.
