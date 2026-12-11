"""Figures for the final paper and the explainer that are not in the 7-page report (vector PDFs in figures/).

fig4_bits_controls.pdf : (a) what the most informative prompted model and the smallest decision model add to each
                         other in bits (E8); (b) generative vs decision fine-tuning accuracy (E9)
fig5_depth.pdf         : probe accuracy after every block, relative depth (E7), four panels
fig6_labels.pdf        : probe accuracy against the number of labelled examples (E7), with prompted references
Same palette and style as make_report_figures.py. Data staged from the project's 06_results/ and 07_paper/bundle/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
F = HERE / "figures"
# Inside the project this script sits in 07_paper/final/; elsewhere it falls back to the staged copy.
_PROJECT = HERE.parent.parent
_STAGED = Path("/mnt/user-data/uploads/JEV_shrinkage")
_ROOT = _PROJECT if (_PROJECT / "06_results" / "tables").is_dir() else _STAGED
T = _ROOT / "06_results" / "tables"
B = _ROOT / "07_paper" / "bundle"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
})
NAME = dict(imdb="IMDB", ag_news="AG News", boolq="BoolQ", boolq_closed="BoolQ, no passage", anli="ANLI",
            mmlu="MMLU", typed_noul="Jev yes/no", typed_all="Jev, all")
LAD = dict(pythia="Pythia", qwen="Qwen2.5", qwen25="Qwen2.5")


def clean(ax, grid="y"):
    ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def short(m):
    return m.split("/")[-1].replace("pythia-", "").replace("Qwen2.5-", "").upper()


# ---------------------------------------------------------------------------------------------------------------
def fig4():
    comp = pd.concat([pd.read_csv(T / f"e8_{l}_info_complement.csv") for l in ("pythia", "qwen")])
    rows = []
    for (ladder, task), g in comp.groupby(["ladder", "task"]):
        r = g.sort_values("decision_log10N").iloc[0]
        rows.append(dict(label=f"{NAME[task]} ({LAD[ladder]})", know=task in ("mmlu", "boolq_closed"), **r.to_dict()))
    d = pd.DataFrame(rows)
    d = pd.concat([d[~d.know].sort_values("b_adds_to_a"), d[d.know].sort_values("b_adds_to_a")])
    gen = pd.read_csv(T / "e9_gen_vs_decision.csv")

    fig = plt.figure(figsize=(7.0, 3.05))
    ax = fig.add_axes([0.235, 0.30, 0.37, 0.61])
    y = np.arange(len(d))[::-1]
    for yy, r in zip(y, d.itertuples()):
        ax.plot([r.b_adds_to_a_lo, r.b_adds_to_a_hi], [yy + 0.14] * 2, color=ORANGE, lw=1.1)
        ax.plot([r.a_adds_to_b_lo, r.a_adds_to_b_hi], [yy - 0.14] * 2, color=BLUE, lw=1.1)
    ax.plot(d.b_adds_to_a, y + 0.14, "o", color=ORANGE, ms=4.2, mec="white", mew=0.5,
            label="most informative prompted model\nadds to the smallest decision model")
    ax.plot(d.a_adds_to_b, y - 0.14, "s", color=BLUE, ms=4.0, mec="white", mew=0.5,
            label="smallest decision model adds\nto the prompted model")
    ax.set_yticks(y)
    ax.set_yticklabels(d.label, fontsize=6.8, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color=INK2, lw=0.7)
    nk = int(d.know.sum())
    ax.axhline(nk - 0.5, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(0.98, nk - 0.42, "above: answer in the input", ha="right", va="bottom", fontsize=6.0, color=INK2,
            transform=ax.get_yaxis_transform())
    ax.text(0.98, nk - 0.58, "below: stored facts needed", ha="right", va="top", fontsize=6.0, color=INK2,
            transform=ax.get_yaxis_transform())
    ax.set_xlabel("bits per decision added by pooling")
    ax.set_title("(a) Does one model know something the other does not?", fontsize=8, loc="left", x=-0.6)
    clean(ax, "x")
    ax.legend(loc="upper center", fontsize=6.2, bbox_to_anchor=(0.32, -0.19), handlelength=1.2, ncol=2,
              columnspacing=1.0)

    ax2 = fig.add_axes([0.735, 0.30, 0.255, 0.61])
    for ladder, col, mk in (("pythia", BLUE, "o"), ("qwen", AQUA, "s")):
        g = gen[gen.ladder == ladder]
        ax2.plot(100 * g.acc_dec, 100 * g.acc_gen, mk, color=col, ms=4, mec="white", mew=0.5, ls="",
                 label=f"{LAD[ladder]} ({len(g)} model-task pairs)")
    lo, hi = 22, 97
    ax2.plot([lo, hi], [lo, hi], color=INK2, lw=0.7, ls=":")
    ax2.text(80, 72, "equal\naccuracy", fontsize=6.2, color=INK2, ha="left")
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_xlabel("decision model, K-way output (%)")
    ax2.set_ylabel("whole language model, fine-tuned\nto write the answer word (%)", fontsize=7)
    ax2.set_title("(b) Generative vs decision fine-tuning", fontsize=8, loc="left", x=-0.3)
    clean(ax2, "both")
    ax2.legend(loc="upper left", fontsize=6.2, handletextpad=0.2)
    fig.savefig(F / "fig4_bits_controls.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
def fig5():
    lp = pd.read_csv(B / "e7_layer_profiles.csv")
    dt = pd.concat([pd.read_csv(T / f"e7_{l}_depth_table.csv") for l in ("pythia", "qwen25")])
    panels = (("pythia", "imdb", "(a) IMDB, Pythia"), ("pythia", "typed_all", "(b) Jev, all decisions, Pythia"),
              ("qwen25", "boolq", "(c) BoolQ, Qwen2.5"), ("qwen25", "mmlu", "(d) MMLU, Qwen2.5"))
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.25))
    cmap = matplotlib.colormaps["Blues"]
    for ax, (ladder, task, title) in zip(axes, panels):
        g = lp[(lp.ladder == ladder) & (lp.task == task)]
        sizes = g.groupby("model").params_total.first().sort_values()
        n = len(sizes)
        for i, (m, _) in enumerate(sizes.items()):
            c = cmap(0.35 + 0.6 * i / max(1, n - 1))
            s = g[g.model == m].sort_values("layer")
            ax.plot(s.depth_frac, 100 * s.test_acc, color=c, lw=1.2, label=short(m))
            row = dt[(dt.ladder == ladder) & (dt.task == task) & (dt.model == m)]
            if len(row) and bool(row.above_noise.iloc[0]):
                ls = int(row.lstar_val.iloc[0])
                p = s[s.layer == ls]
                ax.plot(p.depth_frac, 100 * p.test_acc, "o", color=c, ms=3.6, mec=INK, mew=0.5, zorder=4)
        fl = dt[(dt.ladder == ladder) & (dt.task == task)].floor_acc.iloc[0]
        ax.axhline(100 * fl, color=INK2, lw=0.7, ls=":")
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.set_xlabel("relative depth")
        ax.set_xticks([0, 0.5, 1])
        clean(ax)
        ax.legend(fontsize=5.6, loc="lower right" if ladder == "pythia" else "upper left", handlelength=1.0,
                  labelspacing=0.15, ncol=2 if n > 5 else 1, columnspacing=0.6)
    axes[0].set_ylabel("probe test accuracy (%)")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(F / "fig5_depth.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
def fig6():
    lc = pd.read_csv(B / "e7_learning_curves.csv")
    curves = pd.read_csv(HERE / "data" / "curves.csv")
    panels = (("pythia", "ag_news", "(a) AG News, Pythia"), ("pythia", "imdb", "(b) IMDB, Pythia"),
              ("qwen25", "typed_noul", "(c) Jev yes/no, Qwen2.5"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))
    cmap = matplotlib.colormaps["Blues"]
    for ax, (ladder, task, title) in zip(axes, panels):
        g = lc[(lc.ladder == ladder) & (lc.task == task) & (lc.which == "last")]
        sizes = g.groupby("model").params_total.first().sort_values()
        pick = list(sizes.index[[0, len(sizes) // 2, -1]])
        for i, (m, lab) in enumerate(zip(pick, ("smallest", "middle", "largest"))):
            s = g[g.model == m].groupby("n_train").acc.mean()
            ax.plot(s.index, 100 * s.values, color=cmap(0.4 + 0.27 * i), lw=1.4, marker="o", ms=2.5,
                    label=f"linear probe, {lab} model")
        title = f"{title}: {', '.join(short(m) for m in pick)}"
        lad = "qwen" if ladder == "qwen25" else "pythia"
        c = curves[(curves.ladder == lad) & (curves.task == task)]
        for fam, ls, lab in (("prompt", "--", "best prompted, 0-shot"), ("prompt_k5", ":", "best prompted, 5-shot")):
            v = c[c.family == fam].acc.max()
            ax.axhline(100 * v, color=ORANGE, lw=1.1, ls=ls, label=lab)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=7.2, loc="left")
        ax.set_xlabel("labelled training examples")
        clean(ax)
    axes[0].set_ylabel("test accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=6.4, bbox_to_anchor=(0.5, 1.0), handlelength=1.8,
               columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.84), w_pad=0.8)
    fig.savefig(F / "fig6_labels.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig4()
    fig5()
    fig6()
    print("written:", sorted(p.name for p in F.glob("*.pdf")))
