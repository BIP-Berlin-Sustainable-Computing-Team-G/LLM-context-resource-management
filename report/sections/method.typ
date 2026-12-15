= Method <method>

== Setup and context strategies

The experiment ran on an Apple M5 Pro with 48 GiB of unified memory under macOS 27.2.1. We served Qwen3.5-4B (GGUF, Q4_K_M) with `llama-server` (llama.cpp build 12359) on the Metal backend, with one slot and a 32,768-token context limit. Temperature was 0, the seed 42, and reasoning ("thinking") mode was off. The two cache settings differed only in whether the slot reused the prompt prefix (`--no-cache-prompt` in the cache-off arm). The separate RAM prompt cache was disabled in both arms (`--cache-ram 0`), and the slot was erased before every conversation.

- *Full history* sends all completed question--answer pairs.
- *Sliding window* keeps the five most recent completed pairs.
- *Batch summary* keeps the five most recent pairs plus older messages that are not yet summarised. When that older part exceeds 512 content tokens, the model is called to update the summary.
- *Rolling summary* folds every completed turn into the summary and also keeps the latest pair verbatim.

Every condition replayed the same user questions with the same frozen assistant replies as history. During replay the model generated an answer for measurement or grading, but the next turn received the reference reply, not the generated one. A wrong answer therefore never changed the history of later turns. Summaries were generated live during the replay, up to 256 tokens each.

== Sample, energy and quality

Of the 576 runs in the original protocol, 68 were completed before collection was stopped to limit the time the measurement machine was occupied. Among the 40-turn conversations, the `text` workload had the most complete energy and quality coverage. Three supplementary energy runs on 2 December 2026 completed it to all eight strategy × cache configurations, each with one energy run and one quality run. RQ4 uses the same energy data, plus a comparison of the summary strategies with cached full history on the 10-turn `tokenization` conversation.

In energy runs every main answer was exactly 64 tokens long. In the separate quality runs the model stopped naturally, with a limit of 256 tokens. Quality is the share of correct answers to nine questions about facts introduced earlier in the conversation, three each from early, middle and recent positions. An answer counts as correct on exact match after normalising Unicode, case, whitespace and surrounding punctuation.

`powermetrics` recorded the combined CPU, GPU and ANE power while requests were served. The requested sampling interval was 100 ms; the median interval inside the request windows of the `text` runs was 120--122 ms. The Mac ran on AC power with the battery held at 80% and not charging. Before each run we measured idle power $P_"idle"$ for 10 s. The idle-adjusted energy of request $j$ is
$ E_j = sum_k P_k dot Delta t_(j k) - P_"idle" dot (b_j - a_j), $
where $P_k$ is the mean power of sample $k$, $Delta t_(j k)$ is the overlap of that sample with the request, and $a_j$, $b_j$ are the request's start and end times. A strategy's energy is the sum over its answer requests and its summary calls. Warm-up, cool-down pauses and the energy of other components and the power supply are outside this measure.

The pilot ran three repetitions per cache setting. After the slot was erased, the first prompt reused zero tokens; with the cache off, reuse stayed at zero on every turn. The coefficient of variation of idle-adjusted energy was 5.2% with the cache and 10.4% without it.
