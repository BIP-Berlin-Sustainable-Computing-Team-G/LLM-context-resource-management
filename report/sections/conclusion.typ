#import "../lib.typ": todo

= Limitations <limitations>

This is a case study. Every arm was replayed once, so the fits and differences describe single measurements and carry no confidence interval; we only treat energy differences above the pilot coefficient of variation (5.2% with the cache, 10.4% without) as real. The medium LoCoMo arms were measured in two sessions on the same machine. Quality rests on 9 and 18 probes from two conversations, graded in one pass by one LLM judge without a human second rater, and long accuracy is dominated by temporal questions. The frozen history keeps the comparison controlled but leaves out the propagation of wrong answers in a free conversation. The longest LoCoMo history (about 6k tokens) is far below the context limit, so we did not observe the regime in which full history no longer fits or loses facts. The results hold for one model, Qwen3.5-4B, whose attention mixes linear and full layers, one engine and one Apple-silicon machine, and they depend on the window sizes and summary rules we chose. Energy covers the CPU, GPU and ANE as reported by `powermetrics`; other components and the power supply are not included.

= Conclusion <conclusion>

KV-cache reuse is the largest saving we measured. With full history it removed 74% (50 turns) and 85% (100 turns) of the energy of a LoCoMo conversation, and no answer grade changed. Shortening the prompt with a window or a summary saved energy only when the cache was off; with the cache it cost more energy and, in most cases, lost early facts. Summaries never paid back their extra model calls against cached full history. For conversations that fit into the context, cached full history was both the cheapest and the most accurate option in our measurements. #todo[RQ1 (Lena) and RQ3 (Valeriia): one sentence each.] Whether a summary wins for conversations that exceed the context, or on other models and engines, remains open and would need repeated measurements on longer workloads.

The raw data, the filtered tables, the judge's grades and the scripts that produce every table and figure are in the project repository; `experiments/README.md` lists the command for each step.
