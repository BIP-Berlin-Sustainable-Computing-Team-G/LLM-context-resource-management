# Data collection on LoCoMo

How the final data was measured, graded and filtered. One campaign serves all
four research questions. Setup and first design: [`design.md`](design.md).
Plan and result per question: the README in each `experiments/rq*/` folder.

## Protocol (2026-12-14)

Replaces the workload and strategy set of the first design. Scope rules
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
  questions. Built by `python -m experiments.pipeline.build_workload`.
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
  `data/raw/locomo_pilot/`):** all checks passed.
  Reuse ≈ previous prompt (turn 3: 163 cached of 167); right after the
  summary call in slot 1, slot 0 reused 280 of 284 tokens at turn 12.
  First summary 187 tokens, no cap hit. Fixed answer length N = 26
  tokens. The pilot used the probe wording without "Answer with only the
  fact."; the cache checks do not depend on it.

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
  (81 dialogue exchanges + 19 probes, 18 graded) from another conversation. Long
  probes repeat the medium layout shifted by 50 turns (turns 6 … 50 and
  56 … 100), same distance classes. The long conversation is chosen by the
  same rule among the other nine.
- **Arms:** medium adds 4 replays (sliding off, batch on/off, rolling off)
  to the 6 measured in `859db265…`; long has all 10. Each arm runs once
  (no repeated element). The new medium arms run in a different session
  from the first six: cross-session comparisons carry this caveat.

### Measured runs

| Invocation | Started (UTC) | Arms |
|---|---|---|
| `859db265…` | 2026-12-14, ≈ 23:00 | medium: full, chunked window, periodic summary, each cache on/off |
| `782ec9cf…` | 2026-12-14, ≈ 23:40 | medium: the other 4 arms; long: all 10 |
| `a76175c1…` | 2026-12-14 | stopped after 3 arms, **not analysed** (`data/raw/locomo_incomplete/`) |

All checks passed in the 20 analysed arms.

- **Automatic grade (kept for comparison only):** recall ignores
  function words ("in", "of", …); before, "I don't have any information in
  our conversation" counted as half of "in 2010". The analysis regrades
  every probe from the raw answer text.
- **Temporal probes fail token matching.** LoCoMo gold answers are absolute
  dates ("January 26, 2023"), the model answers relative to the session
  ("Yesterday"). This is why an LLM judge grades the answers (below).

## Repeated measurements (decided 2026-12-21, before measuring)

The report needs repetitions. This replaces "one replay per arm" for RQ2/RQ4 and for the long-reply
conversation of RQ1. Model, server build, flags and measurement settings stay as in the first replays.

- **Number:** 2 replays per arm. Replay 1 = the 20 replays of 2026-12-14; replay 2 = one new round of all 20 arms.
- **Third round, optional:** decided after round 2 has passed its checks and before its energy is tabulated or
  compared. The only criterion is machine time, never the results. If it is run, it is reported.
- **Order:** every round has its own order seed and shuffles the strategies per conversation. In round 1 the
  cache-on replay always came directly before its cache-off partner; round 2 reverses this, round 3 returns to it.
  The sampling seed stays 42 in all rounds.
- **Battery:** the repeats run on AC power at a stable 100% (fully charged), round 1 at a stable 80%. Decided by the
  measurement owner before the round. The meters read CPU, GPU and neural engine, not the battery.
- **CodeCarbon in every replay.** A replay without a valid CodeCarbon reading fails.
- **Failed replay** = a failed check (cache reuse, answer length, thinking output, power supply or settings, missing
  meter reading) or an aborted run. An unexpected energy value is not a failure and is never a reason to repeat.
  The round stops; a run that failed its checks is kept in `data/raw/locomo_incomplete/` and not analysed. The same
  command then measures only the missing arms. If an arm fails twice, find the cause first.
- **Only complete rounds are analysed.**
- **Idle power:** a replay is flagged, not dropped, if the two halves of its idle sample differ by more than 0.5 W
  (at most 0.37 W in round 1).
- **Answers:** an answer identical to a graded one keeps its grade; new answers go to the same blind judge.
- **Reporting:** both values, or mean and range (min–max). No standard deviation, no confidence interval, no
  significance test. Strategies are compared within a round, so there is one difference per round; a difference
  counts as repeated only if it has the same sign in all rounds. The payback rule keeps the pilot CV, per round.
  The rounds were measured on different days, so their spread includes changes of the machine between days.
- **Pilot (2026-12-21, `e5013e05…`):** all checks passed, prompts, token counts and answers are the same as in the
  first turns of round 1.
- **RQ3 and the RQ1 control on LoCoMo** keep using replay 1 until their authors decide otherwise.

### Outcome of the repeats (2026-12-21, written after the measurement)

- **Runs:** round 2 `1c8dd849…`, round 3 `050b6cbb…` (LoCoMo, 20 of 20 each), RQ1 repeats `583bed22…` (4 of 4). All
  checks passed, no arm was measured twice. The third round was started before any energy of round 2 was tabulated.
- **Answers:** all are identical to graded ones, so there are no new grades.
- **Idle flag:** 4 of 60 LoCoMo replays (medium batch and periodic summary, cache off, round 2; long full history,
  cache on, round 2; long rolling summary, round 3) and the RQ1 repeat 1 without the cache.
- **Disturbed replay:** long rolling summary, round 3. Something else used the machine from about 18:03:35 to 18:07.
  The idle sample fell into this time (8.8 W instead of 0.3–1.8 W), so the subtraction removes far too much: 5843 J
  adjusted, but 8192 J before subtraction (rounds 1 and 2: 7731 and 7776 J). CodeCarbon reads 1.30 times the adjusted
  value, in all other replays 0.83–1.01. The replay stays in the tables, marked
  `disturbed`, but is left out of means, ranges, plots and payback turns: this arm has two usable replays.
  This decision was made after seeing the value.
- **Same disturbance, not flagged:** long chunked window, cache off, round 3. Its idle sample was clean, but its
  second half used 10–49% more than in the other rounds (3202 J in total instead of 2811 and 2853 J). Kept as measured.

**RQ1, long replies:** 2 new rounds of both cache settings (4 replays) with CodeCarbon on, every 10 s as on LoCoMo,
and a server restart with warm-up before every replay; the cache order is reversed in the second round. Output in
`data/raw/rq1_cache_repeats/`. The two replays of 2026-12-15 stay in `data/raw/rq1_cache/` and are not pooled with
the new ones: CodeCarbon starts a second `powermetrics` sampler, so the conditions differ, and the idle power
before the old cache-on replay was unstable (1.06 and 2.53 W).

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
- **Code:** `experiments/pipeline/judge.py` (rules, blind sheet, import of
  grades); grades in `data/judge/locomo_grades.json`.

### RQ1 answers (decided 2026-12-15, before grading)

Same judge, same blinding (no cache setting, no purpose), each distinct answer graded once, shuffled.
The RQ1 energy replays force every answer to exactly 64 tokens (`ignore_eos`), which limits what can be graded:

- **Recall, 9 probes (`correct`):** "What is the access code for card X?" Graded on what the answer says first; the
  text after it exists only because the model was not allowed to stop. This is the accuracy of RQ1.
- **Open requests, 31 turns (`on_task`):** the answer is cut off after 64 tokens. 1 if the visible part
  addresses the request, repeats a given code correctly and contains no false statement; the missing rest is not
  held against it. A sanity check of the text, not an accuracy.
- **Code:** `experiments/rq1_energy_growth/process.py`; grades in `data/judge/rq1_grades.json`.

### Excluded questions (decided 2026-12-15, after grading)

For two probes the LoCoMo key is wrong for our excerpt. They are excluded for
every strategy instead of being corrected, because we found them while reading
the wrong answers. Accuracy is therefore out of **9** (medium) and **18** (long).
Their energy stays in the conversation totals: the turns were replayed.

| Probe | Gold | Why it is wrong |
|---|---|---|
| medium, turn 50: month of John's career-high score | June 2023 | on 16 July John says he scored 40 points "last week", i.e. in July |
| long, turn 32: where Jolene spent September 2023 | Phuket | first mentioned in the session of 12 September; our excerpt ends in February |

Effect: the medium exclusion removes a question that full history, batch and
periodic summary had answered "July" (graded 0), so it does not favour them. The long one was
wrong for every arm, so only the denominator changes.

### From raw runs to filtered data

`python -m experiments.pipeline.process` reads the raw runs, keeps complete
runs that passed their checks, joins the judge's 0/1 grade, marks the two
excluded questions and writes three tables to `data/processed/locomo/`
(columns: [`data/README.md`](../data/README.md)). All four RQ analyses start from these tables.
