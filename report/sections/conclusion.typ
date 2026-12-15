#import "../lib.typ": todo

= Limitations <limitations>

The comparison is a case study. Every data point comes from one run per configuration, and the three supplementary energy runs were measured in a separate session on the same machine. Subtracting a per-run idle baseline limits the effect of changes in idle power, but single measurements can still be affected by thermal state and background activity. The recall test covers nine questions in one conversation. The frozen history makes the comparison controlled but leaves out error propagation in a free conversation. Results also depend on the window size, the summary threshold, and the engine and model versions.

= Conclusion <conclusion>

In the measured case, cached full history combined the lowest energy with correct recall of every fact. The sliding window mainly lost access to early information. Summaries kept the measured quality, but their extra model calls raised the cost of the conversation above cached full history, and 40 turns were not enough to pay that cost back. Finding a break-even length for longer conversations would need new measurements with repetitions on several workloads.

#todo[Revise once RQ1 and RQ3 are written; answer the overarching question in two or three sentences.]

The raw data, their SHA-256 digests and the generator of all tables and figures are in the project repository. All artefacts can be regenerated from the saved JSON files with `python -m experiments.rq2_strategies.first_version.reduced`.
