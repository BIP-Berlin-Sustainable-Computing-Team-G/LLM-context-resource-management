= Method <method>

== Setup

All measurements ran on one Apple M5 Pro with 48 GiB of unified memory under macOS 27.2.1. We served Qwen3.5-4B (GGUF, Q4_K_M) with `llama-server` (llama.cpp build 12359) on the Metal backend, with a 32,768-token context limit, temperature 0, seed 42 and reasoning ("thinking") mode off. The two cache settings differ only in the flag `--no-cache-prompt` in the cache-off arm. The separate RAM prompt cache was disabled in both (`--cache-ram 0`), and every slot was erased before each replay. The conversation ran in slot 0; summaries were generated in slot 1, so a summary call does not overwrite the cached conversation prefix.

Each replay sends the same user messages with a _frozen_ history: the assistant turns in the history are fixed text, not the answers generated during the replay. A wrong answer therefore never changes later prompts, and every arm sees the same conversation.

== Workloads

*LoCoMo (RQ2--RQ4, RQ1 control).* LoCoMo is a dataset of long two-speaker dialogues with question--answer pairs that cite their evidence @maharana2024. We let one speaker act as the user and the model play the other, so the frozen history is human-written. Each session starts with its date, which temporal questions need. Recall probes (_"\[Memory check\] <question> Answer with only the fact."_) are inserted at fixed turns. Two conversations were chosen by a fixed rule before any measurement:

- *medium*: 50 turns (40 dialogue exchanges and 10 probes), last prompt about 3.3k tokens;
- *long*: 100 turns (80 exchanges and 20 probes), last prompt about 6k tokens.

Probes are classified by the distance between evidence and question: recent (1--4 turns), middle (5--11) and early (≥ 16). Dialogue turns are decoded to a fixed length of 26 tokens (`ignore_eos`, the median reply length of the played speaker), so decode work is equal in every arm. Probes answer naturally, with at most 64 tokens.

*Long replies (RQ1).* LoCoMo replies are short, so the history grows slowly. For RQ1 we also replayed a generated 40-turn conversation in which the system prompt asks for replies of at least 250 words (median 302 tokens in the history). The last prompt holds 11,799 tokens. Nine turns ask for an access code given earlier; every answer, including these, is fixed to 64 tokens.

== Context strategies

#figure(
  table(
    columns: (1.1fr, 2.6fr, 0.9fr),
    align: (left, left, center),
    inset: (x: 6pt, y: 4.5pt),
    stroke: (x: none, y: 0.45pt + luma(214)),
    fill: (_, row) => if row == 0 { luma(240) } else { none },
    table.header([*Strategy*], [*Prompt at turn $t$*], [*Cache arms*]),
    [Full history], [system prompt and all earlier turns], [on, off],
    [Sliding window], [the last 5 turns; moves every turn], [off],
    [Chunked window], [grows to 15 turns, then drops the oldest 5 at once], [on, off],
    [Batch summary], [memory + turns not yet summarised; rewritten when the backlog older than the last 5 turns exceeds 512 tokens], [on, off],
    [Periodic summary], [memory + turns since the last update; rewritten every 10 turns], [on, off],
    [Rolling summary], [memory rewritten after every turn + the latest turn], [off],
  ),
  caption: [Context strategies. All summary strategies use the same memory prompt (≤ 200 words, cap 512 tokens), so they differ only in how often the memory is rewritten and what stays verbatim.],
) <strategies>

Sliding window and rolling summary change the prompt right after the system prompt on every turn, so the cache can reuse at most the system prompt (about 100 tokens). We measured them with the cache off only. This gives 10 arms per conversation and 20 replays in total, each measured once.

== Energy

`powermetrics` sampled the combined CPU, GPU and ANE power every 100 ms. The Mac ran on AC power with the battery held at 80%. Before each replay the server was restarted, three warm-up turns were discarded, and after a 15 s cool-down the idle power $P_"idle"$ was sampled for 10 s. The idle-adjusted energy of request $j$ is
$ E_j = sum_k P_k dot Delta t_(j k) - P_"idle" dot (b_j - a_j), $
where $P_k$ is the mean power of sample $k$, $Delta t_(j k)$ the overlap of that sample with the request, and $a_j$, $b_j$ the request's start and end. A strategy's energy is the sum over its answer requests *and* its summary calls. CodeCarbon recorded each LoCoMo replay as a second, coarser reading; its totals were 83--101% of the idle-adjusted `powermetrics` totals. Arms ran in seeded random order with the cache setting alternating. A pilot of three repetitions per cache setting gave a coefficient of variation of 5.2% (cache on) and 10.4% (cache off); we treat smaller energy differences as not distinguishable.

== Answer quality

The probe answers were graded 0/1 by an LLM judge (Claude Sonnet 5.5) in one pass. The judge saw the question, the gold answer, the evidence, the session dates and the answer, but not the strategy, cache setting or purpose of the study. Identical answers to the same probe were graded once, so arms with equal answers get equal grades. A paraphrase counts; a relative date ("yesterday") counts only if it gives the gold date from the session date. As sensitivity checks we report a stricter grade in which relative dates are always wrong, and an automatic token-recall match. Two LoCoMo probes whose gold answer is wrong for our excerpt are excluded from accuracy in every arm, leaving 9 (medium) and 18 (long) probes. The RQ1 access codes were graded by the same judge.
