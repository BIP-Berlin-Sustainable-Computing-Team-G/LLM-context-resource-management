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
  *Abstract.* #todo[write last, once RQ1 and RQ3 are in: question, setup, the two or three headline numbers, main limitation.]
]

#include "sections/introduction.typ"
#include "sections/method.typ"

= RQ1: Energy growth with conversation length <rq1>
#todo[RQ1. The 40-turn `full` runs with cache on and off already contain per-turn energy and `prompt_n`/`cache_n`; plot energy per turn against turn index.]

#include "sections/rq2.typ"

= RQ3: Best combination <rq3>
#todo[RQ3. Energy per correct answer and an energy-accuracy Pareto plot. Only the 40-turn `text` workload has complete data so far.]

#include "sections/rq4.typ"
#include "sections/conclusion.typ"

#bibliography("references.bib", title: [References], style: "ieee")
