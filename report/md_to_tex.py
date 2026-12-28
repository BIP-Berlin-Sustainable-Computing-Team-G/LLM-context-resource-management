"""Convert report/report.md into the LaTeX files in report/sections/.

    python report/md_to_tex.py            # refuses to overwrite a .tex file that was edited by hand
    python report/md_to_tex.py --force

One file per `#` heading. What report.md may contain:

    # Title {#sec:x}            section (## subsection, ### run-in heading); the label is optional
    [@kwon2023; @liu2024]       citation
    [text](https://...)         link on a word
    [@sec:x] [@tab:x] [@fig:x]  reference to a section, table or figure
    `code`, *emphasis*, - list, 1. list, <!-- comment, dropped -->
    Figure: caption {#fig:x}    includes report/figures/x.tex or x.pdf
    Table: caption {#tab:x}     followed by a Markdown table; without one, includes report/tables/x.tex
    Equation: {#eq:x}           includes report/figures/eq-x.tex
    > TODO ... about 0.4 page   visible box for unfinished text, with that much space reserved
"""

import argparse
import hashlib
from pathlib import Path
import re

REPORT = Path(__file__).resolve().parent
LABEL = r"\s*\{#((?:sec|fig|tab|eq):[\w-]+)\}\s*$"
# LNCS abbreviates references inside a sentence, but not at its start.
REFERENCE = {"sec": ("Sect.", "Section"), "fig": ("Fig.", "Figure"), "tab": ("Table", "Table"),
             "eq": ("Eq.", "Equation")}
UNICODE = {"×": r"$\times$", "≈": r"$\approx$", "≤": r"$\leq$", "≥": r"$\geq$", "−": "$-$", "→": r"$\rightarrow$",
           "–": "--", "—": "---", "“": "``", "”": "''", "‘": "`", "’": "'", "²": "$^2$", "·": r"$\cdot$",
           "₂": "$_2$", "Δ": r"$\Delta$", "…": r"\ldots{}", "\u00a0": "~"}
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
UNITS = r"(J|kJ|W|ms|s|h|GiB|MiB|KiB|tokens|turns|probes|pages)"


def escape(text):
    return "".join(SPECIAL.get(c) or UNICODE.get(c, c) for c in text)


def bracket(match, sentence_start=False):
    keys = [key.strip().removeprefix("@") for key in match[1].split(";")]
    kinds = {key.split(":")[0] if ":" in key else "cite" for key in keys}
    if kinds == {"cite"}:
        return r"\cite{" + ",".join(keys) + "}"
    if "cite" in kinds:
        raise ValueError(f"Mixes citations and references: {match[0]}")
    return " and ".join(REFERENCE[key.split(":")[0]][sentence_start and i == 0] + r"~\ref{" + key + "}"
                        for i, key in enumerate(keys))


def inline(text):
    """Markdown inline markup -> LaTeX; everything else is escaped."""
    parts = re.split(r"(`[^`]+`|\[@[^\]]+\]|(?<![\w*])\*[^*\s](?:[^*]*[^*\s])?\*(?!\w)|<https?://[^>]+>|\[[^\]@][^\]]*\]\(https?://[^)\s]+\))", text)
    out = []
    for part in parts:
        if re.fullmatch(r"`[^`]+`", part):
            # Allow line breaks after separators in long names and paths.
            out.append(r"\texttt{" + re.sub(r"(/|\\_|\.)(?=\w)", r"\1\\allowbreak{}", escape(part[1:-1])).replace("--", "-{}-") + "}")
        elif part.startswith("[@"):
            before = "".join(out).rstrip()
            out.append(bracket(re.fullmatch(r"\[(@[^\]]+)\]", part), not before or before[-1] in ".?!:"))
        elif re.fullmatch(r"<https?://[^>]+>", part):
            out.append(r"\url{" + part[1:-1] + "}")
        elif match := re.fullmatch(r"\[([^\]]+)\]\((https?://[^)]+)\)", part):
            out.append(r"\href{" + re.sub(r"([%#&])", r"\\\1", match[2]) + "}{" + inline(match[1]) + "}")
        elif len(part) > 2 and part[0] == part[-1] == "*":
            out.append(r"\emph{" + inline(part[1:-1]) + "}")
        else:
            out.append(re.sub(r'"([^"]*)"', r"``\1''", re.sub(rf"(?<=\d) {UNITS}\b", r"~\1", escape(part))))
    return re.sub(r" (?=\\cite\{)", "~", "".join(out))


def split_label(text):
    match = re.search(LABEL, text)
    return (text[:match.start()].strip(), match[1]) if match else (text.strip(), None)


def label(name):
    return rf"\label{{{name}}}" if name else ""


def cells(row):
    return [cell.strip() for cell in row.strip().strip("|").split("|")]


def table(caption, name, rows):
    if not rows:
        body = rf"\input{{tables/{name.split(':')[1]}}}"
    else:
        header, rule, *data = map(cells, rows)
        if not all(re.fullmatch(r":?-+:?", c) for c in rule) or any(len(r) != len(header) for r in data):
            raise ValueError(f"Malformed table {name}")
        widest = max(range(len(header)), key=lambda i: sum(len(r[i]) for r in data))
        spec = "".join("L" if i == widest else "r" if c.endswith(":") and not c.startswith(":") else "l"
                       for i, c in enumerate(rule))
        lines = [" & ".join(map(inline, row)) + r" \\" for row in (header, *data)]
        body = "\n".join([rf"\begin{{tabularx}}{{\textwidth}}{{@{{}}{spec}@{{}}}}", r"\toprule", lines[0], r"\midrule",
                          *lines[1:], r"\bottomrule", r"\end{tabularx}"])
    return "\n".join([r"\begin{table}[tb]", r"\centering\small", rf"\caption{{{inline(caption)}}}{label(name)}", body,
                      r"\end{table}"])


def figure(caption, name, report=REPORT):
    stem = name.split(":")[1]
    content = (rf"\input{{figures/{stem}}}" if (report / "figures" / f"{stem}.tex").exists()
               else rf"\includegraphics[width=\textwidth]{{figures/{stem}.pdf}}")
    return "\n".join([r"\begin{figure}[tb]", r"\centering", content, rf"\caption{{{inline(caption)}}}{label(name)}",
                      r"\end{figure}"])


def todo(lines):
    lines = [line.lstrip("> ").strip() for line in lines]
    space = re.search(r"about (\d*\.\d+|\d+) page", " ".join(lines))
    head, colon, rest = lines[0].partition(":")
    font = r"\Large" if space else ""  # sections to write stand out more than single sentences
    first = rf"{{{font}\bfseries {inline(head)}{colon}}}{inline(rest)}"
    # Without a stated size the box is as high as its text.
    size = rf"height={space[1]}\textheight" if space else ""
    return "\n".join([rf"\begin{{todobox}}[{size}]", "\n\n".join([first, *map(inline, lines[1:])]), r"\end{todobox}"])


def block(lines, report=REPORT):
    """One blank-line-separated Markdown block -> LaTeX."""
    first = lines[0]
    if match := re.match(r"(#{2,3}) (.*)", first):
        title, name = split_label(match[2])
        command = "subsection" if len(match[1]) == 2 else "paragraph"
        dot = "." if command == "paragraph" and title[-1] not in ".?!" else ""
        heading = rf"\{command}{{{inline(title)}{dot}}}{label(name)}"
        return heading + ("\n" + block(lines[1:], report) if len(lines) > 1 else "")
    if first.startswith(">"):
        return todo(lines)
    if match := re.match(r"(Figure|Table|Equation): ?(.*)", first):
        caption, name = split_label(match[2])
        if not name:
            raise ValueError(f"Missing label: {first}")
        if match[1] == "Table":
            return table(caption, name, lines[1:])
        if len(lines) > 1:
            raise ValueError(f"Leave an empty line after: {first}")
        return figure(caption, name, report) if match[1] == "Figure" else rf"\input{{figures/eq-{name.split(':')[1]}}}"
    if match := re.match(r"(- |\d+\. )", first):
        kind = "itemize" if match[1] == "- " else "enumerate"
        items = []
        for line in lines:
            if re.match(r"(- |\d+\. )", line):
                items.append(re.sub(r"^(- |\d+\. )", "", line))
            else:
                items[-1] += " " + line.strip()
        return "\n".join([rf"\begin{{{kind}}}", *(r"\item " + inline(item) for item in items), rf"\end{{{kind}}}"])
    if first.startswith("Keywords:"):
        return r"\keywords{" + r" \and ".join(inline(k.strip()) for k in " ".join(lines)[9:].split(",")) + "}"
    if first.startswith(("|", "# ")):
        raise ValueError(f"Unexpected line: {first}")
    return inline(" ".join(line.strip() for line in lines))


def convert(markdown, report=REPORT):
    """{file name: LaTeX} for every `#` section."""
    markdown = re.sub(r"^<!--.*?-->\n|[ \t]*<!--.*?-->", "", markdown, flags=re.S | re.M)
    files = {}
    for chunk in re.split(r"^(?=# )", markdown, flags=re.M):
        if not chunk.strip():
            continue
        if not chunk.startswith("# "):
            raise ValueError(f"Text before the first heading: {chunk.strip()[:60]}")
        head, _, rest = chunk.partition("\n")
        title, name = split_label(head[2:])
        stem = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        blocks = [block(b.strip("\n").split("\n"), report) for b in re.split(r"\n\s*\n", rest) if b.strip()]
        if stem == "abstract":
            blocks = [r"\begin{abstract}", *blocks, r"\end{abstract}"]
        elif stem.startswith("author-contributions"):
            blocks.insert(0, rf"\section*{{{inline(title)}}}")
        else:
            blocks.insert(0, rf"\section{{{inline(title)}}}{label(name)}")
        if stem in files:
            raise ValueError(f"Two sections named {title}")
        files[stem] = "\n\n".join(blocks) + "\n"
    return files


def digest(body):
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def edited_by_hand(path):
    if not path.exists():
        return False
    head, _, body = path.read_text(encoding="utf-8").partition("\n\n")
    return digest(body) not in head


def write(files, output, force=False):
    changed = [stem for stem in files if edited_by_hand(output / f"{stem}.tex")]
    if changed and not force:
        raise SystemExit(f"Edited by hand, not overwritten: {', '.join(changed)}. Move the edits into report.md, "
                         "then run with --force.")
    output.mkdir(parents=True, exist_ok=True)
    for stem, body in files.items():
        (output / f"{stem}.tex").write_text(
            f"% Generated from report.md by md_to_tex.py ({digest(body)}). Edit report.md instead.\n\n{body}", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="overwrite .tex files that were edited by hand")
    files = convert((REPORT / "report.md").read_text(encoding="utf-8"))
    write(files, REPORT / "sections", parser.parse_args().force)
    print("\n".join(f"report/sections/{stem}.tex" for stem in files))


if __name__ == "__main__":
    main()
