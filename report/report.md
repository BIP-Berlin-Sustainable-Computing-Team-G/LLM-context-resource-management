<!-- Edit this file, then run: python report/md_to_tex.py
     The allowed syntax is described at the top of that script. Comments like this one do not appear in the PDF.
     TODO boxes (lines starting with >) belong to the person named in them: delete the box and write plain text instead. -->

# Abstract

In a multi-turn conversation, the whole history is sent to the language model again on every turn. Without caching, every message therefore costs more than the one before, and the cost of the whole conversation grows quadratically. Two techniques can reduce this cost:

- KV-cache optimisation: reusing the [key-value (KV) cache](https://doi.org/10.1145/3600006.3613165) of the previous turn on the server
- Context optimisation: shortening the history with a window or a summary.

We measured how much energy they save and what they cost in answer quality. On an Apple M5 Pro, [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) replayed two [LoCoMo](https://doi.org/10.18653/v1/2024.acl-long.747) dialogues of 50 and 100 turns with six context strategies. Each configuration was measured three times. Reusing the KV cache saved the most: with full history, it reduced the energy of the 50-turn conversation by 74–75% and of the 100-turn conversation by 84–85%, without changing the grade of any answer. Windows and infrequent summaries saved 26–73%, but only when the cache was off, and they lost early facts. With the cache on, every shortened history we measured used 13–123% more energy than full history, and no summary paid back within 100 turns.

> TODO RQ1 (Lena) and RQ3 (Valeriia): one sentence each for the abstract - about key insights from your experiments.

Keywords: LLM inference, energy efficiency, KV cache, multi-turn conversation

# Introduction {#sec:introduction}

A language model does not remember earlier requests. In a chat, the client sends the whole conversation again with every message, so the model processes the same tokens many times. In real ChatGPT conversations, such repeated tokens caused up to 99% of the prompt processing cost [@gao2024].
<!-- source: Gao et al. 2024, Sect. 1 and 2.3 (ShareGPT) -->

There are two ways to avoid this work. The server can keep the key-value (KV) cache [@kwon2023] of the previous turn and reuse it for the unchanged part of the prompt. Or the client can send less history, for example the last turns or a summary. But a window or a summary changes the beginning of the prompt, which the cache could have reused, and it can lose facts that are needed later. We ask: *how much energy can context management and KV-cache reuse save in multi-turn conversations, and what does it cost in answer quality?* We split this into four questions:

- RQ1: How does energy per turn grow with conversation length when the full history is sent again, with and without cache reuse?
- RQ2: How do context strategies (full history, sliding window, summarised history) compare in energy and answer quality?
- RQ3: Which combination of context management strategy and KV-cache reuse gives the best trade-off between energy consumption and answer quality?
- RQ4: What is the net energy cost of summarisation, and after how many turns does it break even with prefix-cached full history?

We expected that energy per turn grows linearly without reuse (H1), that shorter prompts save energy only when the cache is off (H2), that no combination is best at every length (H3), and that summaries add decode work and invalidate the cached prefix, so that they pay back only after a long break-even length (H4).

Our contribution is a joint measurement of energy and answer quality for six strategies over 50 and 100 turns on a local machine, with public data and scripts. [@sec:background] covers concepts and related work, [@sec:design] and [@sec:infrastructure] the experiment, [@sec:results] the results and [@sec:discussion] their discussion. [@sec:conclusion] concludes.

# Background and Related Work {#sec:background}

*Prefill, decode and the KV cache.* A model answers a request in two phases. In the *prefill* phase it processes all prompt tokens in parallel; in the *decode* phase it writes the answer token by token. For every token, attention layers store a key and a value vector. This KV cache lets later tokens attend to earlier ones without computing them again [@kwon2023]. Decoding costs more energy per token than prefill and dominates the total unless answers are short [@fernandez2025].
<!-- source: Kwon et al. 2023, Sect. 2.2; Fernandez et al. 2025, Sect. 3.1 and Fig. 2 -->

In a chat, the prompt keeps growing. If every turn adds *n* tokens, the prompt at turn *t* has about *n·t* tokens. Without reuse, prefill work grows linearly per turn and quadratically per conversation, to about *n·T²*/2 tokens after *T* turns.

*Memory.* In our model, Qwen3.5-4B [@qwen35card], 24 of 32 layers use linear attention with a state of fixed size [@yang2025]; the other 8 are full-attention layers with 4 key-value heads of dimension 256. With 16-bit values, one token takes 2 × 8 × 4 × 256 × 2 bytes = 32 KiB. Our longest prompt has 6,001 tokens and needs about 188 MiB.
<!-- source: Qwen3.5-4B config.json, checked 2026-12-21: num_hidden_layers 32, full_attention_interval 4, num_key_value_heads 4, head_dim 256. The memory values are our calculation. -->

*Prefix reuse.* The cached values of a token depend on all tokens before it [@kwon2023]. They can be reused only as far as the new prompt starts with exactly the same tokens ([@fig:prefix]). Full history only appends, so almost everything is reusable. A sliding window drops its oldest turn every time, so reuse ends after the system prompt. A window cut in larger steps, or a summary rewritten only now and then, keeps a stable prefix between two changes.
<!-- source: Kwon et al. 2023, Sect. 2.2 -->

Figure: Schematic of the prompt at one turn. Blue parts are identical to the previous prompt and can be reused; orange parts must be prefilled. {#fig:prefix}

*Related work on cache reuse.* PagedAttention stores the KV cache in blocks that requests can share, but in their chatbot experiment the authors do not keep it between rounds, because it would take space from other requests [@kwon2023]. SGLang reuses common prefixes automatically [@zheng2024sglang]. CachedAttention is closest to our setting: it saves the cache between the turns of a conversation and cuts inference cost by up to 70% [@gao2024]. None of them reports energy.
<!-- source: Kwon et al. 2023, Sect. 4.3 and 6.5; Zheng et al. 2024, Sect. 3; Gao et al. 2024, abstract -->

*Related work on energy.* Fernandez et al. show that the effect of an optimisation depends on workload, software and hardware [@fernandez2025], but they do not study reuse between turns. Zine et al. find in a preprint that prefix caching reduces energy in most, but not all cases [@zine2026]. They do not score the quality of their multi-turn workloads.
<!-- source: Fernandez et al. 2025, abstract; Zine et al. 2026, Table II and Sect. VI -->

*Related work on quality.* Models use information in the middle of a long context less reliably than at its beginning or end [@liu2024], so full history is not automatically the most accurate choice. LoCoMo provides long dialogues with questions about earlier facts [@maharana2024].
<!-- source: Liu et al. 2024, Sect. 1; Maharana et al. 2024 -->

# Experiment Design {#sec:design}

We replayed the same conversations with the strategies in [@tab:strategies], with the cache on and off. Full history at the same cache setting is the baseline. Sliding window and rolling summary change the prompt right after the system prompt on every turn, so a cache could reuse about 100 tokens at most; we measured them only with the cache off. This gives 10 configurations per conversation, each replayed three times (60 replays).

Table: Context strategies. All summaries use the same instruction (at most 200 words, limit 512 tokens). {#tab:strategies}
| Strategy | History in the prompt | Cache |
|---|---|---|
| Full history | all earlier turns | on, off |
| Sliding window | the last 5 turns | off |
| Chunked window | grows to 15 turns, then the oldest 5 are dropped at once | on, off |
| Batch summary | memory and later turns; rewritten when the turns older than the last 5 exceed 512 tokens | on, off |
| Periodic summary | memory and later turns; rewritten every 10 turns | on, off |
| Rolling summary | memory, rewritten after every turn, and the latest turn | off |

*Controlled conditions.* The history is frozen: it contains the replies from the dataset, not the generated ones, so a wrong answer cannot change later prompts. Answers to dialogue turns have a fixed length, the median reply length of the conversation (26 tokens for medium, 22 for long). Decoding is greedy.

*Energy.* We measured the power *P* of CPU, GPU and neural engine with the macOS tool `powermetrics` and attributed it to requests by the time *Δt* that a power sample overlaps with a request:

Equation: {#eq:energy}

The energy of a conversation is the sum over all answers *and* all summary calls. The power values are estimates by the operating system, not readings of an external meter. As a cross-check, [CodeCarbon](https://github.com/mlco2/codecarbon) recorded the total energy of each replay.

*Quality.* At fixed turns, a *recall probe* asks for an earlier fact: a recent one (1–4 turns back), a middle one (5–11) or an early one (at least 16). The number of correct probes is the useful work of a conversation. An LLM judge ([Claude Sonnet 5.5](https://www.anthropic.com/claude/sonnet)) graded each answer as correct or wrong, without knowing the strategy or the cache setting. The answers were identical in all three rounds, and so are the grades.

*Repetitions.* We measured in three rounds, each with all configurations in a new random order. Strategies are compared within a round, and we only name a difference if it has the same sign in every valid round. Between the rounds, the energy of a configuration varied by 2–5% with the cache and by up to 13% without it. For RQ4 we also need a safety margin: a summary has *paid back* from the turn after which the conversation stays more than 10.4% cheaper than with full history (5.2% with the cache on). This is how much repeated runs varied in an earlier pilot.

> TODO RQ1 (Lena): the long-reply conversation used for RQ1, Write your text here.

# Experimental Infrastructure {#sec:infrastructure}

[@fig:pipeline] shows the path from a dialogue to a result, [@tab:system] the system under test.

Figure: From dialogue to result. Blue: data; grey: processing steps. {#fig:pipeline}

Table: System under test. {#tab:system}
| Component | Configuration |
|---|---|
| Machine | MacBook, Apple M5 Pro, 48 GiB unified memory, macOS 27.2.1 |
| Server | `llama-server`, llama.cpp build 12359, Metal backend [@llamacpp] |
| Model | Qwen3.5-4B, [GGUF file](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF), 4-bit quantisation Q4_K_M, file hash checked [@qwen35card] |
| Settings | 2 slots of 16,384 tokens, reasoning off, temperature 0, seed 42 |
| Meters | `powermetrics` (primary), CodeCarbon 3.2.8 (cross-check) |

*Server and harness.* Our Python harness builds the prompt for each strategy; the server only sees the result. Cache on and off differ only in the server option `--no-cache-prompt`. A second cache for old prompts was disabled in both (`--cache-ram 0`). Conversations run in slot 0 and summaries in slot 1, so a summary call does not overwrite the cached conversation.

*Origin of the data.* LoCoMo [@maharana2024] is a [public dataset](https://github.com/snap-research/locomo) of ten long dialogues between two people (licence CC BY-NC 4.0). It includes questions with reference answers and pointers to the evidence, which we use as probes. One person acts as the user, the model plays the other. We kept session dates and replaced photos by their captions. A rule fixed before any measurement selected the dialogues whose questions fill the most probe positions:

- medium: `conv-43`, 50 turns, 10 probes, up to 3,317 tokens;
- long: `conv-48`, 100 turns, 19 probes, up to 6,001 tokens.

One probe per dialogue is not graded, because its reference answer is wrong for our excerpt. This leaves 9 and 18.

*One replay.* Before every replay, we restart the server, discard three warm-up turns and check mains power and battery level (80% in round 1, 100% in rounds 2 and 3). After a pause of 15 s, in which we measure the idle power for 10 s (0.3–1.8 W), both slots are erased and all turns are replayed while the meters run. Cache reuse, answer lengths and power state are checked automatically, and everything is written to one JSON file.

The random order had a fixed seed per round, and replays with and without the cache ran directly after each other. All 60 replays passed the checks. Round 1 was recorded in the night of 14 to 15 December 2026, rounds 2 and 3 on 21 December 2026. We requested a power sample every 100 ms and obtained one every 121 ms (median). For all replays we used, the total of CodeCarbon was 83–101% of our value, although it does not subtract idle power and adds an estimate for memory (12–31% of its total).

*Artifact.* Raw data, grades and scripts: <https://github.com/BIP-Berlin-Sustainable-Computing-Team-G/LLM-context-resource-management>. The commands in `experiments/README.md` regenerate all tables and plots; they need neither the model nor a Mac.

# Results {#sec:results}

This section reports the measurements. [@sec:discussion] interprets them.

## RQ1: Energy Growth with Conversation Length {#sec:rq1}

> TODO RQ1 (Lena): your results, about 0.45 page including a figure. Write your text here.
> Data: `data/processed/rq1_cache/` (long replies), `data/processed/locomo/` (control). Tables and figures: `experiments/rq1_energy_growth/results/`.
> Only numbers and plots here. The interpretation goes into your box in the Discussion.

## RQ2: Energy and Quality of the Strategies {#sec:rq2}

Table: Idle-adjusted energy per conversation and correct probes (all and early), with the cache on and off. Mean of three rounds (rolling summary, long: two, as one idle measurement was faulty). The range is at most 5% of the mean, except for periodic summary (medium, off: 9%) and chunked window (long, off: 13%). Grades were the same for both settings. {#tab:rq2}

*Energy.* Without the cache, four of the five shortened histories used less energy than full history: 26–56% less in the medium and 48–73% less in the long conversation ([@tab:rq2]). Rolling summary used more: 26% in the medium conversation and 3–6% in the long one. The cache reduced the energy of full history by 74–75% (medium) and 84–85% (long). With the cache on, all other strategies used more than full history in every round: chunked window 13–22% (medium) and 17–21% (long), batch summary 54–69% and 72–80%, periodic summary 80–85% and 109–123%.

*Quality.* No strategy had more correct answers than full history (8 of 9 and 14 of 18). Batch summary matched it in the medium conversation. All shortened histories answered fewer early probes, and rolling summary was least accurate. We checked the grades in two ways: with a stricter rule for the same judge, which rejects relative dates such as "yesterday", and with an automatic token match. Full history stays best or tied under both, but its long score drops to 8 and 7, and the order of the strategies in the middle changes.

## RQ3: Best Combination of Strategy and Cache {#sec:rq3}

> TODO RQ3 (Valeriia): your results, about 0.35 page including a figure. Write your text here.
> Data: `data/processed/locomo/`. Tables and figures: `experiments/rq3_tradeoff/results/`.
> Only numbers and plots here. The interpretation goes into your box in the Discussion.

## RQ4: Payback of Summaries {#sec:rq4}

Without caching, batch and periodic summaries paid back at turns 27–36 in the medium conversation and at turns 41–45 in the long one ([@fig:rq4-cumulative]). Rolling summary never paid back: in the long conversation, its 99 summary calls alone used 5,888 J (77% of its total energy). One reason is the length of the output: a regular answer had 22 tokens, a summary call 135 on average.

With caching enabled, no summary strategy ever paid back, and in the long conversation the gap grew from 347–568 J at turn 50 to 803–1,315 J at turn 100. Most of this extra energy (79–95%) went into the summary calls; another 3–15% was spent because each rewrite invalidates the KV cache, so the next answer has to prefill the changed prompt again. In the long conversation, periodic summary's nine calls cost 1,156–1,194 J, more than the entire cached full-history run (1,072–1,115 J). A single summary call averaged 78–133 J, roughly the cost of 6–11 regular answers. Later answers did not become cheaper either (12.5–15.2 J vs. 11.9–13.9 J with full history), and the first answer after a rewrite cost 18–27 J, because it prefilled 359–624 tokens instead of 61–76.
<!-- source: data/raw/locomo, idle-adjusted, answers of fixed length after turn 10; the ranges are means per configuration and round. 79-95% and 3-15%: batch and periodic summary, cache on, both conversations -->

Figure: Cumulative energy in the long conversation, summary calls included, with the cache on (solid) and off (dashed). Lines: mean of the rounds; bands: range. {#fig:rq4-cumulative}

# Discussion {#sec:discussion}

This section interprets the results for each question and names their limits.

*RQ1: Energy growth.*

> TODO RQ1 (Lena): what your results mean and whether H1 holds, about 0.15 page. Write your text here.

*RQ2: Shorter prompts or cache reuse.* H2 holds for energy in our measurements: a shorter history saved energy only when the cache was off, and rolling summary not even then. The number of prefilled tokens shows why. Without the cache, full history prefilled 302,009 tokens in the long conversation, so cutting the history removes a lot of work. With the cache it prefilled only 6,397, and there is almost nothing left to cut. A shorter history can then even cost more: every time the chunked window drops old turns, the beginning of the prompt changes and the server has to prefill the rest again, 17,065 tokens in total. This explains almost all of its extra energy. Summaries change the prompt in the same way, and writing them costs even more.

As expected, windows lost early facts; the two early answers that the sliding window got right are dates that the model probably guessed. Summaries lost whole early facts too, not only details. Every rewrite can drop a fact, which fits the poor result of rolling summary. The order of the strategies in the middle is not reliable: it changes with the grading rule, and one probe is worth 6 to 11 percentage points.

In practice, windows and infrequent summaries become useful if a server drops the cache between turns, at a cost in quality.

*RQ3: Best trade-off.*

> TODO RQ3 (Valeriia): what your results mean and whether H3 holds, about 0.15 page. Write your text here.

*RQ4: When summaries pay back.* H4 holds in part. Without the cache, batch and periodic summary break even and rolling summary does not, as expected. Against cached full history there is no break-even within 100 turns. Both costs we expected are there, but the summary calls cost much more than prefilling the changed prompt again. Answers after a summary are also not cheaper than with full history, so no saving can pay for the calls. This may change when the history no longer fits into the context, which we did not measure.

*Threats to validity: statistical.* Each configuration was measured three times, as in the study by Fernandez et al. [@fernandez2025], and all differences we report had the same sign in every valid round. We give ranges and no significance test. The rounds were measured on two days, so the ranges also contain changes of the machine between the days.
<!-- source: Fernandez et al. 2025, Sect. 2 (mean of three runs) -->

*Threats to validity: internal.* We controlled order, warm-up, idle power, power supply and decode length. Background processes and temperature may still matter.

*Threats to validity: construct.* Memory, display and power supply losses are not measured, so absolute values are too low for the whole machine. Quality rests on 9 and 18 probes and one LLM judge without a human second rater; 13 of the 18 long probes ask for dates. With a frozen history, generated answers are never reused, so the cache may save more in a real chat.

*Threats to validity: external.* We tested two dialogues, one small model, one engine, one machine and one user, with our choice of window sizes. The model may have seen LoCoMo in training.

# Conclusion and Future Work {#sec:conclusion}

Reusing the KV cache was the most effective way to save energy in our measurements. It removed 74–75% of the energy of a 50-turn conversation and 84–85% of a 100-turn conversation, and not a single answer got worse. Windows and infrequent summaries saved 26–73%, but only without the cache, and they lost early facts. With the cache on, every shortened history used 13–123% more energy than full history, and no summary paid back within 100 turns. In a setup like ours, the first step to save energy is therefore to keep the cache between turns, not to shorten the history.

> TODO RQ1 (Lena) and RQ3 (Valeriia): one sentence each for the conclusion.

It remains open whether summaries win once a conversation exceeds the context, and whether the results hold for larger models and shared servers.

# Author Contributions and AI Use

*Author contributions.*

- Jan Bancerewicz: measurement harness and LoCoMo pipeline, data collection, analysis for RQ4, adaptation of the RQ2 implementation to the pipeline, [@sec:background] and [@sec:infrastructure].
- Joanna Mielczarek: context strategies and their tests, first version of the RQ2 experiment, analysis and text for RQ2, poster, portability of the artifact.
- Lena Bauer: overview of candidate datasets, separate pipeline for RQ1 (generated conversation with long replies, collection script), analysis and text for RQ1.
- Valeriia Ivasheva: implementation of RQ3 (Pareto analysis of energy and answer quality, tables and figure), analysis and text for RQ3.

> TODO (all): the lines above are a proposal from the git history. Everyone checks and corrects their own line.

*Use of AI tools.* We used Claude (Anthropic) for the following tasks:

- writing code for the experiment harness, the analysis and the figures, and integrating the software dependencies;
- converting the report from Markdown to LaTeX, including the conversion script, and preparing its layout;
- first drafts and language editing of the text, which the authors then rewrote in their own words and checked against the sources and the data;
- grading the probe answers, as described in [@sec:design]. This is part of the method.

The authors are responsible for all content, including the poster.

> TODO (all): make sure that this statement matches what you really did.
