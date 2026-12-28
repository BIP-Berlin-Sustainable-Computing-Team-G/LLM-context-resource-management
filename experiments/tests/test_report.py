"""Report build: Markdown -> LaTeX conversion and the generated RQ2/RQ4 tables."""

from pathlib import Path
import tempfile
import unittest

from experiments.pipeline.dataset import arm_row, length, load, load_replays
from report.build_assets import cumulative_band, rq2_table, usable_rows
from report.md_to_tex import REPORT, block, convert, inline, write


def line(table, name):
    return next(row for row in table.splitlines() if row.startswith(name))


class ConverterTest(unittest.TestCase):
    def test_inline_markup_and_escaping(self):
        self.assertEqual(inline("saves 74% [@kwon2023; @liu2024]."), r"saves 74\%~\cite{kwon2023,liu2024}.")
        self.assertEqual(inline("see [@sec:method] and `cache_n`. [@sec:x] is"),
                         r"see Sect.~\ref{sec:method} and \texttt{cache\_\allowbreak{}n}. Section~\ref{sec:x} is")
        self.assertEqual(inline("*frozen* 5 × 3 at 100 ms"), r"\emph{frozen} 5 $\times$ 3 at 100~ms")
        self.assertEqual(inline("two [LoCoMo](https://doi.org/10.1/a_b) dialogues"),
                         r"two \href{https://doi.org/10.1/a_b}{LoCoMo} dialogues")
        self.assertEqual(inline("`--no-cache-prompt`"), r"\texttt{-{}-no-cache-prompt}")

    def test_blocks(self):
        self.assertEqual(block(["- a", "  b", "- c"]), "\\begin{itemize}\n\\item a b\n\\item c\n\\end{itemize}")
        self.assertIn(r"\begin{todobox}[height=0.4\textheight]", block(["> TODO RQ1 (Lena): about 0.4 page", "> text"]))
        self.assertIn(r"a & b \\", block(["Table: c {#tab:x}", "| h | i |", "|---|---|", "| a | b |"]))
        with self.assertRaises(ValueError):
            block(["Table: c {#tab:x}", "| h | i |", "|---|---|", "| a |"])

    def test_sections_and_dropped_comments(self):
        files = convert("# Abstract\n\nText.\n\n# Results {#sec:results}\n\n- A. <!-- source -->\n- b.\n<!-- source -->\n")
        self.assertEqual(list(files), ["abstract", "results"])
        self.assertIn(r"\section{Results}\label{sec:results}", files["results"])
        self.assertIn("\\item A.\n\\item b.\n", files["results"])
        self.assertNotIn("source", files["results"])

    def test_committed_latex_matches_the_markdown(self):
        files = convert((REPORT / "report.md").read_text(encoding="utf-8"))
        committed = {path.stem: path.read_text(encoding="utf-8").partition("\n\n")[2]
                     for path in (REPORT / "sections").glob("*.tex")}
        self.assertEqual(committed, files, "run: python report/md_to_tex.py")

    def test_hand_edited_latex_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write({"a": "one\n"}, output)
            write({"a": "two\n"}, output)
            path = output / "a.tex"
            path.write_text(path.read_text() + "my edit\n")
            with self.assertRaises(SystemExit):
                write({"a": "three\n"}, output)
            self.assertIn("my edit", path.read_text())


class TablesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {length(runs): runs for runs in load().values()}
        cls.arms = {n: {k: [arm_row(*k, run)] for k, (_, run) in runs.items()} for n, runs in cls.runs.items()}

    def test_rq2_table(self):
        table = rq2_table(self.arms["medium"], self.arms["long"])
        self.assertEqual(line(table, "Full history"),
                         r"Full history & 621 & 2\,374 & 8/9 & 3/3 & 1\,105 & 7\,446 & 14/18 & 4/7 \\")
        self.assertIn("Sliding window & -- &", table)

    def test_missing_arm_is_an_error(self):
        broken = {k: v for k, v in self.arms["long"].items() if k != ("batch_summary", True)}
        with self.assertRaises(KeyError):
            rq2_table(self.arms["medium"], broken)

    def test_energy_is_the_mean_of_the_replays(self):
        two = {k: [row, {**row, "energy_j": row["energy_j"] + 1000}] for k, [row] in self.arms["medium"].items()}
        full = line(rq2_table(two, self.arms["long"]), "Full history")
        self.assertTrue(full.startswith(r"Full history & 1\,121 & 2\,874 & 8/9 & 3/3 & 1\,105 &"), full)

    def test_generated_table_leaves_out_the_disturbed_replay(self):
        medium, long = (usable_rows(runs) for runs in load_replays().values())
        self.assertEqual([len(medium["rolling_summary", False]), len(long["rolling_summary", False])], [3, 2])
        self.assertIn(r"& 7\,646 &", line(rq2_table(medium, long), "Rolling summary"))

    def test_figure_averages_the_replays_and_shows_the_range(self):
        run = self.runs["medium"]["full", True][1]
        zero = {**run, "metadata": {**run["metadata"], "idle": {"raw_watts": 0.0}},
                   "records": [{**r, "energy_j": 0.0} for r in run["records"]]}
        mean, low, high = cumulative_band([run, zero])
        self.assertEqual((len(mean), low[-1]), (50, 0.0))
        self.assertAlmostEqual(mean[-1], high[-1] / 2)


if __name__ == "__main__":
    unittest.main()
