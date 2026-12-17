// Final report (Phase 2). Compile from the repository root:
//   typst compile --root . report/main.typ report/main.pdf
// Target length: 8-10 pages without references (course brief).
#import "lib.typ": todo

#let title = [Context Management and KV-Cache Reuse in Multi-Turn LLM Conversations: Energy and Answer Quality]

#set document(
  title: "Context Management and KV-Cache Reuse in Multi-Turn LLM Conversations",
  author: ("Jan Bancerewicz", "Asia", "Lena", "Valeria"),
)
#set page(paper: "a4", margin: (x: 24mm, y: 21mm), numbering: "1")
#set text(font: "Libertinus Serif", lang: "en", size: 10.8pt)
#set par(justify: true, leading: 0.63em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 14pt)
#show heading.where(level: 2): set text(size: 11pt)
#show figure.where(kind: table): set figure.caption(position: top)

#align(center)[
  #text(size: 19pt, weight: "bold", hyphenate: false, title)
  #v(6pt)
  // Full names of the other members still to be added.
  Jan Bancerewicz · Asia · Lena · Valeria #todo[full names] \
  #text(size: 10pt, fill: luma(73))[Sustainable Computing, TU Berlin · Team G · January 2027]
]
#v(8pt)

#block(inset: (x: 8mm))[
  #set text(size: 10pt)
  *Abstract.* Multi-turn LLM conversations re-send a growing history on every turn. We measured how much energy context management and KV-cache reuse save, and what they cost in answer quality, for Qwen3.5-4B served by `llama-server` on an Apple M5 Pro. Six context strategies, each with the prompt cache on and off where the cache can apply, replayed two LoCoMo dialogues of 50 and 100 turns with recall probes graded by an LLM judge; a third, generated conversation with long replies reached 11.8k tokens. Without the cache, energy per turn grew linearly with the history (20.5--26.5 mJ per history token); with it, it stayed nearly flat, and the cache saved 74--85% of the energy of a full-history conversation without changing any grade. Windows and summaries saved 26--73% only when the cache was off; with the cache, each cost 13--115% more than cached full history, and summaries never paid back their extra model calls. Cached full history was the only Pareto-optimal combination at both lengths. All results come from one replay per configuration on one machine and one model.
]

#include "sections/introduction.typ"
#include "sections/method.typ"

#include "sections/rq1.typ"

#include "sections/rq2.typ"

#include "sections/rq3.typ"

#include "sections/rq4.typ"
#include "sections/conclusion.typ"

#bibliography("references.bib", title: [References], style: "ieee")
