"""Figure 7 of the guide (E10): Shannon entropy of the inputs. Reads the E10 analysis tables (data_e10/).
(a) bits per character of the first t characters of each task's main field, best model (tightest bound);
(b) bits per character of whole inputs against model size, both families, for three tasks.
Categorical colours: the reference palette's fixed order (dataviz skill, references/palette.md)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE / "data_e10"
F = HERE / "figures"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
TASKS = ["imdb", "ag_news", "boolq", "boolq_closed", "anli", "mmlu", "typed_all", "typed_noul"]
COLOR = dict(zip(TASKS, SLOTS))
NAME = dict(imdb="IMDB (review)", ag_news="AG News (article)", boolq="BoolQ (passage)",
            boolq_closed="BoolQ, no passage (question)", anli="ANLI (premise)", mmlu="MMLU (question)",
            typed_all="Jev, all (case)", typed_noul="Jev yes/no (case)")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42})


def clean(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def main():
    curves = pd.read_csv(D / "e10_length_curve.csv")
    bound = pd.read_csv(D / "e10_bound.csv")
    bym = pd.read_csv(D / "e10_bits_by_model.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for t in TASKS:
        if t == "typed_noul":   # the same cases as "Jev, all": the curves coincide
            continue
        best = bound[bound.task == t].best_model.iloc[0]
        lad = "qwen25" if "Qwen" in best else "pythia"
        c = curves[(curves.task == t) & (curves.unit == "char") & (curves.ladder == lad) & (curves.n >= 100)]
        a.plot(c.length, c.bits_per_char_first, marker="o", ms=2.6, lw=1.4, color=COLOR[t], label=NAME[t])
    a.set_xscale("log", base=2)
    a.set_xlabel("length t of the string (characters, log scale)")
    a.set_ylabel("bits per character of the\nfirst t characters (upper bound)")
    a.set_title("(a) Entropy of strings of length t, best model", fontsize=8, loc="left")
    clean(a)
    a.legend(fontsize=6.2, loc="upper right", handlelength=1.4, labelspacing=0.25)
    for t in ("imdb", "ag_news", "typed_all"):
        for lad, ls, mk in (("pythia", "--", "s"), ("qwen25", "-", "o")):
            g = bym[(bym.task == t) & (bym.ladder == lad)].sort_values("params_total")
            b.plot(g.params_total, g.bits_per_char, ls=ls, marker=mk, ms=2.6, lw=1.3, color=COLOR[t],
                   label=f"{NAME[t].split(' (')[0]}, {'Pythia' if lad == 'pythia' else 'Qwen2.5'}")
    b.set_xscale("log")
    b.set_xlabel("parameters (log scale)")
    b.set_ylabel("bits per character\n(whole input, upper bound)")
    b.set_title("(b) The bound tightens with model size", fontsize=8, loc="left")
    clean(b)
    b.legend(fontsize=6.0, loc="upper right", handlelength=2.0, labelspacing=0.25, ncol=1)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(F / "fig7_entropy.pdf")
    plt.close(fig)
    print("written", F / "fig7_entropy.pdf")


if __name__ == "__main__":
    main()
