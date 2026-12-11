"""Figures for the 7-page report (vector PDFs in figures/), drawn from data/*.csv.

data/curves.csv  : test accuracy of every model in four panels (prompted zero-/5-shot, probe, fine-tuned)
data/matched.csv : matched-accuracy shrink ratios of the best decision model per size (only ratios above the noise)
data/refs.csv    : floor, ceiling and Jev's published accuracy per task
Run:  python make_figures.py      (also prints the conservative ratios used in Table 2)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
D, F = HERE / "data", HERE / "figures"
F.mkdir(exist_ok=True)

# Validated categorical palette (slots 1-4, light mode); text and reference lines in neutral ink.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
})
# entity -> (label, colour, marker, line style); decision models solid, prompted models dashed
SERIES = {
    "finetune": ("fine-tuned (decision model)", BLUE, "s", "-"),
    "probe_best": ("linear probe (decision model)", AQUA, "D", "-"),
    "prompt": ("prompted, no examples (general model)", ORANGE, "o", "--"),
    "prompt_k5": ("prompted, 5 examples (general model)", YELLOW, "^", "--"),
}
curves = pd.read_csv(D / "curves.csv")
refs = pd.read_csv(D / "refs.csv").set_index(["ladder", "task"])


def size_ticks(ax, lo, hi):
    ticks = [t for t in (7.5, 8, 8.5, 9, 9.5, 10) if lo <= t <= hi]
    names = {7.5: "30M", 8: "100M", 8.5: "300M", 9: "1B", 9.5: "3B", 10: "10B"}
    ax.set_xticks(ticks)
    ax.set_xticklabels([names[t] for t in ticks])


def panel(ax, ladder, task, title, note=None, arrow=None, ylim=None, floor_below=False, note_xy=(0.98, 0.04),
          note_ha="right", floor_x=None):
    c = curves[(curves.ladder == ladder) & (curves.task == task)]
    for fam, (lab, col, mk, ls) in SERIES.items():
        s = c[c.family == fam].sort_values("log10N")
        ax.plot(s.log10N, 100 * s.acc, ls=ls, color=col, lw=1.5, marker=mk, ms=4.5, label=lab,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    r = refs.loc[(ladder, task)]
    x0, x1 = c.log10N.min() - 0.15, c.log10N.max() + 0.15
    ax.axhline(100 * r.floor, color=INK2, lw=0.8, ls=":", zorder=1)
    ax.text(x1 if floor_x is None else floor_x, 100 * r.floor + (-0.6 if floor_below else 0.6),
            "floor (ignores the input)", ha="right" if floor_x is None else "center",
            va="top" if floor_below else "bottom", fontsize=6.5, color=INK2)
    if not pd.isna(r.jev):
        ax.axhline(100 * r.jev, color=INK, lw=0.8, ls="-.", zorder=1)
        ax.text(x0 + 0.02, 100 * r.jev + 0.6, f"Jev ({100 * r.jev:.1f}%)", ha="left", va="bottom", fontsize=6.5,
                color=INK)
    if arrow:
        (xa, ya), (xb, yb), txt, (xt, yt) = arrow
        ax.annotate("", xy=(xb, 100 * yb), xytext=(xa, 100 * ya),
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1.0), zorder=4)
        ax.text(xt, 100 * yt, txt, fontsize=7, color=INK, ha="center", va="top")
    if note:
        ax.text(*note_xy, note, transform=ax.transAxes, ha=note_ha, va="bottom", fontsize=7, color=INK)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlim(x0, x1)
    size_ticks(ax, x0, x1)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.45))
panel(axes[0, 0], "pythia", "imdb", "(a) Movie-review sentiment (IMDB), Pythia", ylim=(45, 100),
      arrow=((8.092, 0.9045), (9.79, 0.9045), "same accuracy (90.4%):\nprompted model ~49x larger", (8.9, 0.885)))
panel(axes[0, 1], "pythia", "typed_noul", "(b) Jev's yes/no decisions, Pythia", ylim=(45, 85), floor_below=True,
      floor_x=8.75,
      note="prompted models never rise\nabove the floor: R > 265x", note_xy=(0.98, 0.50))
panel(axes[1, 0], "qwen", "typed_all", "(c) Jev's decisions, up to 5 options, Qwen2.5", ylim=(38, 82),
      floor_below=True,
      arrow=((8.694, 0.6875), (10.24, 0.6875), "never reached by prompting: R > 30x", (9.62, 0.672)))
panel(axes[1, 1], "qwen", "mmlu", "(d) Exam questions (MMLU), Qwen2.5", ylim=(22, 96),
      arrow=((10.029, 0.663), (9.505, 0.663), "", (9.75, 0.7)),
      note="needs stored facts: the prompted model\nreaches the decision model's 66.3%\nat 3.2B instead of 10.7B: R = 0.3",
      note_xy=(0.03, 0.66), note_ha="left")
for ax in axes[:, 0]:
    ax.set_ylabel("test accuracy (%)")
for ax in axes[1, :]:
    ax.set_xlabel("parameters of the deployed model (log scale)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.01), handlelength=2.6,
           columnspacing=2.0)
fig.tight_layout(rect=(0, 0.085, 1, 1), h_pad=1.0, w_pad=1.0)
fig.savefig(F / "fig2_curves.pdf")
plt.close(fig)

# ---------------------------------------------------------------------------------------------------------------
# Figure 3: shrink ratio per task, against the better of the two prompting styles (conservative).
m = pd.read_csv(D / "matched.csv")
rows = []
for (ladder, task, model), g in m.groupby(["ladder", "task", "model"], sort=False):
    if set(g.general) != {"prompt", "prompt_k5"}:  # must clear the noise against both prompting styles
        continue
    best = g.loc[g.log10R.idxmin()]
    rows.append(dict(ladder=ladder, task=task, model=model, acc=best.dec_acc, log10R=best.log10R, bound=best.bound))
cons = pd.DataFrame(rows)
ORDER = [("pythia", "imdb"), ("pythia", "ag_news"), ("pythia", "boolq"), ("pythia", "anli"),
         ("pythia", "typed_noul"), ("pythia", "typed_all"), ("qwen", "boolq"), ("qwen", "typed_noul"),
         ("qwen", "typed_all"), ("pythia", "boolq_closed"), ("pythia", "mmlu"), ("qwen", "boolq_closed"),
         ("qwen", "mmlu")]
NAME = {"imdb": "Movie reviews (IMDB)", "ag_news": "News topic (AG News)", "boolq": "Yes/no on a passage (BoolQ)",
        "anli": "Does it follow? (ANLI)", "typed_noul": "Jev's yes/no decisions", "typed_all": "All Jev decisions (2-5 options)",
        "boolq_closed": "BoolQ, passage removed", "mmlu": "Exam questions (MMLU)"}
KNOW = {"boolq_closed", "mmlu"}
fig, ax = plt.subplots(figsize=(7.0, 2.95))
print("conservative ratios (vs the better prompting style):")
ylabels = []
for i, (ladder, task) in enumerate(ORDER):
    y = len(ORDER) - 1 - i
    col = ORANGE if task in KNOW else BLUE
    s = cons[(cons.ladder == ladder) & (cons.task == task)]
    meas = s[s.bound.isin(["=", "<"])]
    low = s[s.bound == ">"]
    txt = []
    if len(meas):
        ax.plot(10 ** meas.log10R, [y] * len(meas), "o", color=col, ms=5.5, markeredgecolor="white",
                markeredgewidth=0.6, zorder=3)
        if len(meas) > 1:
            ax.plot([10 ** meas.log10R.min(), 10 ** meas.log10R.max()], [y, y], color=col, lw=1.2, zorder=2)
        txt.append(f"{10 ** meas.log10R.min():.2g}-{10 ** meas.log10R.max():.2g}x measured")
    if len(low) and (not len(meas) or low.log10R.max() > meas.log10R.max()):
        v = 10 ** low.log10R.max()
        ax.annotate("", xy=(v * 3.2, y), xytext=(v, y), arrowprops=dict(arrowstyle="->", color=col, lw=1.4))
        ax.plot([v], [y], "o", mfc="white", mec=col, mew=1.4, ms=5.5, zorder=3)
        txt.append(f"> {v:.0f}x (lower bound)")
    if not len(s):
        ax.text(1.15, y, "no decision model above the floor: nothing to measure", va="center", fontsize=6.8,
                color=INK2)
        txt.append("none above the noise")
    print(f"  {ladder:7s} {task:13s} " + "; ".join(txt) + "   " +
          ", ".join(f"{r.model}:{10 ** r.log10R:.2g}{r.bound}({r.acc:.3f})" for r in s.itertuples()))
    ylabels.append((y, f"{NAME[task]}, {'Pythia' if ladder == 'pythia' else 'Qwen2.5'}"))
ax.axvline(1, color=INK2, lw=0.8, ls=":")
ax.text(1.06, -0.55, "same size", ha="left", va="center", fontsize=6.5, color=INK2)
ax.axhline(3.5, color=GRID, lw=0.8)
ax.set_xscale("log")
ax.set_xlim(0.2, 3000)
ax.set_ylim(-0.7, len(ORDER) - 0.1)
ax.set_yticks([y for y, _ in ylabels])
ax.set_yticklabels([t for _, t in ylabels], fontsize=7, color=INK)
ax.tick_params(axis="y", length=0)
ax.set_xticks([0.3, 1, 3, 10, 30, 100, 300, 1000])
ax.set_xticklabels(["0.3", "1", "3", "10", "30", "100", "300", "1000"])
ax.set_xlabel("shrink ratio R at equal test accuracy (log scale)")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for s_ in ("top", "right", "left"):
    ax.spines[s_].set_visible(False)
from matplotlib.lines import Line2D  # noqa: E402
handles = [Line2D([], [], color=BLUE, marker="o", ls="", ms=5.5, label="answer is in the input"),
           Line2D([], [], color=ORANGE, marker="o", ls="", ms=5.5, label="answer needs stored facts"),
           Line2D([], [], color=INK2, marker="o", ls="", mfc="white", mec=INK2, ms=5.5,
                  label="lower bound (prompting never gets there)")]
ax.legend(handles=handles, loc="lower center", fontsize=6.8, ncol=3, bbox_to_anchor=(0.45, 1.0))
fig.tight_layout()
fig.savefig(F / "fig3_ratios.pdf")
plt.close(fig)
print("written:", sorted(p.name for p in F.glob("*.pdf")))
