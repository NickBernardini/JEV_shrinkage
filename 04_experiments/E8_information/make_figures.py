"""E8 figures (vector PDFs in figures/), from results_pythia/ and results_qwen/ written by run_information.py.

  fig_bits.pdf            usable information (bits per decision) against size: best decision model vs prompted
  fig_complement.pdf      what the most informative prompted model adds to the smallest decision model, and back
  fig_format.pdf          format bits of prompted models (probability that does not go to any answer word)
Same style and colours as 07_paper/report/make_figures.py (decision models solid, prompted models dashed).
Run from the project root:  python 04_experiments/E8_information/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
F = HERE / "figures"
F.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
})
NAMES = dict(imdb="IMDB", ag_news="AG News", boolq="BoolQ", boolq_closed="BoolQ, no passage", anli="ANLI",
             mmlu="MMLU", typed_noul="Jev yes/no", typed_all="Jev, all")
LADDER = dict(pythia="Pythia", qwen="Qwen2.5")
models = pd.concat([pd.read_csv(HERE / f"results_{l}" / "info_models.csv") for l in ("pythia", "qwen")])
comp = pd.concat([pd.read_csv(HERE / f"results_{l}" / "info_complement.csv") for l in ("pythia", "qwen")])


def size_ticks(ax, lo, hi):
    names = {7.5: "30M", 8: "100M", 8.5: "300M", 9: "1B", 9.5: "3B", 10: "10B"}
    ticks = [t for t in names if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([names[t] for t in ticks])


def style(ax, title):
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_bits(panels=(("pythia", "imdb"), ("pythia", "ag_news"), ("pythia", "typed_all"),
                     ("qwen", "boolq"), ("qwen", "typed_all"), ("qwen", "mmlu"))):
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.2))
    for ax, (ladder, task) in zip(axes.flat, panels):
        m = models[(models.ladder == ladder) & (models.task == task)]
        h = m.h_floor_bits.iloc[0]
        series = (("decision_best", "info_bits_temp", "best decision model", BLUE, "s", "-"),
                  ("prompt", "info_bits_temp", "prompted, no examples", ORANGE, "o", "--"),
                  ("prompt_k5", "info_bits_temp", "prompted, 5 examples", YELLOW, "^", "--"))
        for fam, col_, lab, c, mk, ls in series:
            s = m[m.family == fam].sort_values("log10N")
            ax.plot(s.log10N, s[col_], ls=ls, color=c, lw=1.5, marker=mk, ms=4, label=lab, markeredgecolor="white",
                    markeredgewidth=0.6, zorder=3)
        pr = m[m.family.isin(["prompt", "prompt_k5"])].groupby("model").agg(x=("log10N", "first"),
                                                                             y=("info_bits_bias_temp", "max"))
        pr = pr.sort_values("x")
        ax.plot(pr.x, pr.y, ls=":", color=ORANGE, lw=1.2, label="prompted, best with answer bias removed", zorder=2)
        x0, x1 = m.log10N.min() - 0.15, m.log10N.max() + 0.15
        ax.axhline(h, color=INK2, lw=0.8, ls="-.", zorder=1)
        ax.text(x0 + 0.03, h, "all there is to know", ha="left", va="bottom", fontsize=6.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.set_xlim(x0, x1)
        ax.set_ylim(min(-0.1, m[["info_bits_temp"]].min().iloc[0] - 0.05), h * 1.12)
        size_ticks(ax, x0, x1)
        style(ax, f"{NAMES[task]} ({LADDER[ladder]})")
    fig.supylabel("usable information (bits per decision)", fontsize=8, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("parameters")
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(F / "fig_bits.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_complement():
    rows = []
    for (ladder, task), g in comp.groupby(["ladder", "task"]):
        r = g.sort_values("decision_log10N").iloc[0]  # the smallest decision model of the ladder
        rows.append(dict(label=f"{NAMES[task]} ({LADDER[ladder]})", **r.to_dict()))
    d = pd.DataFrame(rows)
    know = d.task.isin(["mmlu", "boolq_closed"])
    d = pd.concat([d[~know].sort_values("b_adds_to_a"), d[know].sort_values("b_adds_to_a")])
    fig, ax = plt.subplots(figsize=(5.6, 0.26 * len(d) + 0.9))
    y = np.arange(len(d))[::-1]
    for yy, r in zip(y, d.itertuples()):
        ax.plot([r.b_adds_to_a_lo, r.b_adds_to_a_hi], [yy + 0.12] * 2, color=ORANGE, lw=1.2)
        ax.plot([r.a_adds_to_b_lo, r.a_adds_to_b_hi], [yy - 0.12] * 2, color=BLUE, lw=1.2)
    ax.plot(d.b_adds_to_a, y + 0.12, "o", color=ORANGE, ms=4.5, markeredgecolor="white", markeredgewidth=0.6,
            label="what the most informative prompted model adds to the smallest decision model")
    ax.plot(d.a_adds_to_b, y - 0.12, "s", color=BLUE, ms=4.5, markeredgecolor="white", markeredgewidth=0.6,
            label="what the smallest decision model adds to the most informative prompted model")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.label}: {r.decision_model.split('/')[-1]} + {r.prompted_model.split(':')[-1].split('/')[-1]}"
                        for r in d.itertuples()], fontsize=7)
    ax.axvline(0, color=INK2, lw=0.8)
    n_know = int(know.sum())
    ax.axhline(n_know - 0.5, color=GRID, lw=1.0)
    ax.text(ax.get_xlim()[1], n_know - 0.45, "above: the answer is in the input", ha="right", va="bottom",
            fontsize=6.5, color=INK2)
    ax.text(ax.get_xlim()[1], n_know - 0.55, "below: the answer must come from stored facts", ha="right", va="top",
            fontsize=6.5, color=INK2)
    ax.set_xlabel("bits per decision added by pooling the two models (90% interval)")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.13 - 0.6 / len(d)), fontsize=7, ncol=1)
    fig.tight_layout()
    fig.savefig(F / "fig_complement.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_format():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
    cols = [BLUE, ORANGE, AQUA, YELLOW, INK2, "#9b59b6", "#8c564b", "#17becf"]
    for ax, ladder in zip(axes, ("pythia", "qwen")):
        m = models[(models.ladder == ladder) & (models.family == "prompt")]
        for c, (task, g) in zip(cols, m.groupby("task")):
            g = g.sort_values("log10N")
            ax.plot(g.log10N, g.format_bits, color=c, lw=1.3, marker="o", ms=3, label=NAMES[task])
        x0, x1 = m.log10N.min() - 0.15, m.log10N.max() + 0.15
        ax.set_xlim(x0, x1)
        size_ticks(ax, x0, x1)
        style(ax, f"{LADDER[ladder]}, prompted with no examples")
        ax.set_xlabel("parameters")
    axes[0].set_ylabel("format bits\n(-log2 of the probability on the answer words)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    fig.tight_layout()
    fig.savefig(F / "fig_format.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_bits()
    fig_complement()
    fig_format()
    print("figures written to", F)
