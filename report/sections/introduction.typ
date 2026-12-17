#import "../lib.typ": todo

= Introduction <intro>

In a multi-turn conversation, a language model receives the current question together with the conversation history. Sending the whole history keeps earlier information available, but on every turn the model may process the same input tokens again. The key-value (KV) cache lets the server reuse the attention state already computed for a shared prompt prefix. A sliding window or a summary changes the history the model sees, and with it the number of input tokens, how stable the prefix stays between turns, and which earlier facts the model can still access.

Kwon et al. showed how managing KV memory in pages and sharing prefixes affects memory use and server throughput @kwon2023. Fernandez et al. found that the energy effect of inference optimisations depends on workload, engine and hardware @fernandez2025. Zine et al. observed a similar dependence of prefix-caching effects on model and task in vLLM @zine2026. Liu et al. showed that the position of information in a long context changes how reliably a model retrieves it @liu2024.

This report studies local inference on an Apple M5 Pro and asks: _how much energy can context management and KV-cache reuse save in multi-turn conversations, and what does it cost in answer quality?_ We split this into four research questions:

- *RQ1* How does energy per turn grow with conversation length when the full history is re-sent, with and without cache reuse? (@rq1)
- *RQ2* How do full history, two window strategies and three summary strategies compare in energy and answer quality, with the prompt cache on and off? (@rq2)
- *RQ3* Which combination of strategy and cache setting gives the best trade-off between energy and quality? (@rq3)
- *RQ4* Once the energy of producing the summaries is counted, does a summary strategy ever become cheaper than cached full history? (@rq4)

We expected that without reuse energy per turn grows linearly with the history (H1); that shorter prompts save energy only when the cache is off (H2); that no single combination wins at every length (H3); and that summaries pay back their extra calls only after a break-even length, which rolling summary reaches later or never (H4).

#todo[Background section on prefill vs decode, KV-cache size for Qwen3.5-4B (worked example from `notes/study-guide.md`) and the cost of a broken prefix.]
