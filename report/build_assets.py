"""Tables and figures of the report for RQ2 and RQ4, from the filtered data and the analysis CSVs.

    python -m report.build_assets      # from the repository root

Writes report/tables/*.tex and report/figures/*.pdf. Never type these numbers in by hand.
Energies are means of the undisturbed replays; bands show their range.
"""

from itertools import accumulate
from pathlib import Path

from experiments.pipeline.dataset import arm_row, length, load_replays, per_turn, undisturbed

REPORT = Path(__file__).resolve().parent
NAMES = {"full": "Full history", "sliding_window": "Sliding window", "chunked_window": "Chunked window",
         "batch_summary": "Batch summary", "periodic_summary": "Periodic summary",
         "rolling_summary": "Rolling summary"}
CACHE_OFF_ONLY = ("sliding_window", "rolling_summary")
COLORS = {"full": "#2a78d6", "batch_summary": "#1baf7a", "periodic_summary": "#eda100", "rolling_summary": "#4a3aa7"}
ON, OFF = "#2a78d6", "#eb6834"
INK, GRID = "#333333", "#dddddd"
WIDTH = 4.8  # inches, the LNCS text width


def thousands(value):
    digits = str(round(value))
    return digits if len(digits) < 4 else rf"{digits[:-3]}\,{digits[-3:]}"


def tabular(spec, header, rows):
    return "\n".join([rf"\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}{spec}@{{}}}}", r"\toprule", *header,
                      r"\midrule", *(" & ".join(row) + r" \\" for row in rows), r"\bottomrule",
                      r"\end{tabular*}"]) + "\n"


def usable_rows(runs):
    """{(strategy, cache): [arm_row of every undisturbed replay]}."""
    return {arm: [arm_row(*arm, run) for _, run in undisturbed(replays)] for arm, replays in runs.items()}


def energy_cell(arms, strategy, cache):
    if cache and strategy in CACHE_OFF_ONLY:
        return "--"
    values = [row["energy_j"] for row in arms[strategy, cache]]  # KeyError if a measured arm is missing
    return thousands(sum(values) / len(values))


def rq2_table(medium, long):
    """Arguments: usable_rows() of one conversation. The answers are the same in every replay and cache setting."""
    rows = []
    for key, name in NAMES.items():
        row = [name]
        for arms in (medium, long):
            off = arms[key, False][0]
            row += [energy_cell(arms, key, True), energy_cell(arms, key, False), f"{off['correct']}/{off['probes']}",
                    off["correct_early"]]
        rows.append(row)
    header = [r" & \multicolumn{4}{c}{medium (50 turns)} & \multicolumn{4}{c}{long (100 turns)} \\",
              r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
              r" & \multicolumn{2}{c}{energy [J]} & \multicolumn{2}{c}{correct} & "
              r"\multicolumn{2}{c}{energy [J]} & \multicolumn{2}{c}{correct} \\",
              r"Strategy & on & off & all & early & on & off & all & early \\"]
    return tabular("lrrccrrcc", header, rows)


def style():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 8.5,
        "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.5})
    return plt


def save(plt, fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})  # same data, same bytes
    plt.close(fig)


def dialogue_turn_energy(replays):
    """Energy of each fixed-length dialogue turn, including a summary call made just before it (mean of the replays)."""
    fixed = {r["turn"] for r in replays[0]["records"] if r["kind"] == "turn" and r["ignore_eos"]}
    return [sum(values) / len(values) for turn, values in enumerate(zip(*map(per_turn, replays)), 1) if turn in fixed]


def cumulative_band(replays):
    """(mean, lowest, highest) cumulative energy per turn over the replays."""
    points = list(zip(*(accumulate(per_turn(run)) for run in replays)))
    return [sum(p) / len(p) for p in points], [min(p) for p in points], [max(p) for p in points]


def turn_energy_figure(workloads, path):
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 1.9), sharey=True, layout="constrained")
    for ax, name in zip(axes, ("medium", "long")):
        runs = workloads[name]
        for row, strategy in enumerate(NAMES):
            for cache, color, offset in ((True, ON, -0.19), (False, OFF, 0.19)):
                if (strategy, cache) not in runs:
                    continue
                position = row if strategy in CACHE_OFF_ONLY else row + offset
                ax.boxplot([dialogue_turn_energy([run for _, run in runs[strategy, cache]])], positions=[position], widths=0.3,
                           orientation="horizontal", patch_artist=True, manage_ticks=False,
                           boxprops={"facecolor": color, "edgecolor": INK, "linewidth": 0.5},
                           medianprops={"color": INK, "linewidth": 1.2},
                           whiskerprops={"color": INK, "linewidth": 0.6}, capprops={"color": INK, "linewidth": 0.6},
                           flierprops={"marker": "o", "markersize": 2.2, "markerfacecolor": color,
                                       "markeredgecolor": "none"})
        turns = runs["full", True][0][1]["metadata"]["turns"]
        ax.set(title=f"{name} ({turns} turns)", xlabel="Energy per dialogue turn [J]", xlim=(0, None))
        ax.set_yticks(range(len(NAMES)), NAMES.values())
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
    axes[0].invert_yaxis()
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=INK, linewidth=0.5) for c in (ON, OFF)],
               labels=["cache on", "cache off"], loc="outside upper center", ncols=2, frameon=False)
    save(plt, fig, path)


def cumulative_figure(runs, path):
    plt = style()
    fig, ax = plt.subplots(figsize=(WIDTH, 1.9), layout="constrained")
    ends = []
    for (strategy, cache), replays in runs.items():
        if strategy not in COLORS:
            continue
        curve, low, high = ([e / 1000 for e in values] for values in cumulative_band([run for _, run in replays]))
        if len(replays) > 1:
            ax.fill_between(range(1, len(curve) + 1), low, high, color=COLORS[strategy], alpha=0.25, linewidth=0)
        ax.plot(range(1, len(curve) + 1), curve, color=COLORS[strategy], linewidth=1.5,
                linestyle="-" if cache else (0, (4, 1.6)))
        ends.append([curve[-1], f"{NAMES[strategy]}, {'on' if cache else 'off'}"])
    turns = next(iter(runs.values()))[0][1]["metadata"]["turns"]
    # Direct labels at the line ends, moved apart where the lines end close together.
    ends.sort()
    gap, placed = 0.66, []
    for value, _ in ends:
        placed.append(max(value, placed[-1] + gap) if placed else value)
    placed[-2:] = [ends[-1][0] - 0.45, ends[-1][0] + 0.25]
    for (value, text), y in zip(ends, placed):
        ax.annotate(text, (turns, value), (turns + 3, y), va="center", fontsize=8, annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": "#999999", "linewidth": 0.5, "shrinkA": 1, "shrinkB": 1})
    ax.set(xlabel="Turn", ylabel="Cumulative energy [kJ]", xlim=(0, turns), ylim=(0, None))
    ax.grid(axis="y")
    save(plt, fig, path)


def main():
    workloads = {length({arm: replays[0] for arm, replays in runs.items()}): runs for runs in load_replays().values()}
    (REPORT / "tables").mkdir(exist_ok=True)
    (REPORT / "tables/rq2.tex").write_text(
        "% Generated by report/build_assets.py. Do not edit.\n"
        + rq2_table(usable_rows(workloads["medium"]), usable_rows(workloads["long"])), encoding="utf-8")
    runs = {name: {arm: undisturbed(replays) for arm, replays in arms.items()} for name, arms in workloads.items()}
    turn_energy_figure(runs, REPORT / "figures/rq2-turns.pdf")
    cumulative_figure(runs["long"], REPORT / "figures/rq4-cumulative.pdf")


if __name__ == "__main__":
    main()
