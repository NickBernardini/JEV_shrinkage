"""E0: shrink ratios from published tables (no new compute, nothing invented).

General family  = GPT-3 prompted (Brown et al. 2020, Table H.1): 8 sizes, zero/one/few-shot, SuperGLUE dev sets.
Decision family = T5 fine-tuned (Raffel et al. 2020, Table 14): 5 sizes, SuperGLUE test sets.

For each of the 8 SuperGLUE tasks:
  1. nonparametric: at every T5 size, the GPT-3 size reaching the same accuracy (monotone interpolation) -> log10 R;
  2. parametric: logistic-in-log-size fit of both families -> Delta, delta, R(u), parametric bootstrap (90% CIs);
  3. H1 check: exact permutation test of 'tasks whose answer is in the input shrink more' (evidence_in_input).

Run from the project root:   python 04_experiments/E0_published_tables/run_e0.py
"""

import itertools
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shrinklab import curves  # noqa: E402
from shrinklab.paths import FIGS, PUBLISHED, TABLES  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
U_GRID = (0.25, 0.5, 0.75)
B = 500
ID_COLS = ["task", "metric", "split", "n_eval", "setting"]


def load_wide(path):
    df = pd.read_csv(path, comment="#")
    size_cols = [c for c in df.columns if c not in ID_COLS]
    long = df.melt(id_vars=ID_COLS, value_vars=size_cols, var_name="params", value_name="value")
    long["params"] = long["params"].astype(float)
    long["log10N"] = np.log10(long["params"])
    long["acc"] = long["value"] / 100.0
    return long


def general_curve(g, task, mode):
    """GPT-3 curve for one task. mode='best': best prompting setting at each size (generous to the general model,
    so R comes out conservative); mode='few': few-shot only. Settings containing a 0.00 (format failure) are dropped."""
    d = g[g.task == task]
    if mode == "few":
        d = d[d.setting == "few"]
    worst = d.groupby("setting")["value"].min()
    d = d[~d.setting.isin(worst[worst <= 0.0].index)]
    idx = d.groupby("log10N")["acc"].idxmax()
    return d.loc[idx].sort_values("log10N")[["log10N", "params", "acc", "n_eval", "setting"]].reset_index(drop=True)


def main():
    gpt3 = load_wide(PUBLISHED / "gpt3_tableH1_superglue.csv")
    t5 = load_wide(PUBLISHED / "t5_table14_superglue.csv")
    meta = pd.read_csv(PUBLISHED / "superglue_task_meta.csv", comment="#").set_index("task")

    matched, fits, curves_store = [], [], {}
    for task in meta.index:
        floor, ceil = meta.loc[task, "floor_test_mfc"] / 100, meta.loc[task, "ceiling"] / 100
        dc = t5[t5.task == task].sort_values("log10N").reset_index(drop=True)
        for mode in ("best", "few"):
            gc = general_curve(gpt3, task, mode)
            for r in curves.matched_ratios(gc.log10N, gc.acc, dc.log10N, dc.acc):
                matched.append(dict(task=task, general=mode, evidence=meta.loc[task, "evidence_in_input"],
                                    dec_params=10 ** r["dec_log10N"], u=(r["dec_acc"] - floor) / (ceil - floor), **r))
            g = curves.fit_logistic(gc.log10N, gc.acc, floor, ceil, gc.n_eval)
            d = curves.fit_logistic(dc.log10N, dc.acc, floor, ceil, dc.n_eval)
            D, dl = curves.shrink_params(g, d)
            boot = curves.bootstrap_published(gc.log10N, gc.acc, gc.n_eval, dc.log10N, dc.acc, dc.n_eval,
                                              floor, ceil, B=B, seed=0, u_grid=U_GRID)
            row = dict(task=task, general=mode, evidence=meta.loc[task, "evidence_in_input"],
                       m_gen=g["m"], s_gen=g["s"], gen_at_bound=g["at_bound"],
                       m_dec=d["m"], s_dec=d["s"], dec_at_bound=d["at_bound"],
                       Delta=D, Delta_lo=np.percentile(boot[:, 0], 5), Delta_hi=np.percentile(boot[:, 0], 95),
                       delta=dl, delta_lo=np.percentile(boot[:, 1], 5), delta_hi=np.percentile(boot[:, 1], 95),
                       boot_share_at_bound=boot[:, -1].mean())
            for j, u in enumerate(U_GRID):
                row[f"log10R_u{int(u * 100)}"] = float(curves.log10_R(u, g, d))
                row[f"log10R_u{int(u * 100)}_lo"] = np.percentile(boot[:, 2 + j], 5)
                row[f"log10R_u{int(u * 100)}_hi"] = np.percentile(boot[:, 2 + j], 95)
            fits.append(row)
            curves_store[(task, mode)] = (gc, dc, g, d, floor, ceil)

    matched = pd.DataFrame(matched)
    fits = pd.DataFrame(fits)
    matched.to_csv(OUT / "e0_matched_ratios.csv", index=False)
    fits.to_csv(OUT / "e0_law_fits.csv", index=False)

    # ---- H1 on published data: does 'answer in the input' predict more shrinkage? Exact permutation test. --------
    best = matched[matched.general == "best"]
    stat = best.groupby("task").agg(median_log10R=("log10R", "median"), evidence=("evidence", "first"))
    in_input = (stat.evidence == "yes").to_numpy()
    s = stat.median_log10R.to_numpy()
    observed = s[in_input].mean() - s[~in_input].mean()
    k = in_input.sum()
    diffs = []
    for combo in itertools.combinations(range(len(s)), k):
        mask = np.zeros(len(s), bool)
        mask[list(combo)] = True
        diffs.append(s[mask].mean() - s[~mask].mean())
    p_one_sided = float(np.mean(np.array(diffs) >= observed - 1e-12))

    # Post hoc (labelled as such): label-word format vs LM-native format (choose a continuation / filler).
    stat["lm_native"] = meta.loc[stat.index, "lm_native_format"].to_numpy()
    native = (stat.lm_native == "yes").to_numpy()
    obs_fmt = s[~native].mean() - s[native].mean()
    diffs_fmt = []
    for combo in itertools.combinations(range(len(s)), native.sum()):
        mask = np.zeros(len(s), bool)
        mask[list(combo)] = True
        diffs_fmt.append(s[~mask].mean() - s[mask].mean())
    p_fmt = float(np.mean(np.array(diffs_fmt) >= obs_fmt - 1e-12))
    stat.to_csv(OUT / "e0_task_medians.csv")

    # ---- Report -----------------------------------------------------------------------------------------------
    sym = {"=": "", ">": ">", "<": "<"}
    lines = ["# E0 results: shrink ratios from published GPT-3 (prompted) vs T5 (fine-tuned) tables", "",
             "R = (GPT-3 size reaching the T5 accuracy) / (T5 size). log10 R = 2 means 100x smaller. "
             "'>' = GPT-3 never reached it (lower bound); '<' = GPT-3's smallest model already beat it (upper bound).",
             "General curve = best prompting setting per size (conservative). Sizes: T5 60M, 220M, 770M, 3B, 11B.", "",
             "| Task | Answer in input? | log10 R at T5 60M | 220M | 770M | 3B | 11B | median | Delta [90% CI] | delta [90% CI] |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for task in meta.index:
        r = best[best.task == task].sort_values("dec_log10N")
        cells = [f"{sym[b]}{v:.2f}" for v, b in zip(r.log10R, r.bound)]
        f = fits[(fits.task == task) & (fits.general == "best")].iloc[0]
        if f.gen_at_bound or f.dec_at_bound:
            law = "not estimable: one curve never rises inside the size range | — "
        else:
            law = (f"{f.Delta:.2f} [{f.Delta_lo:.2f}, {f.Delta_hi:.2f}] | "
                   f"{f.delta:.2f} [{f.delta_lo:.2f}, {f.delta_hi:.2f}]")
        lines.append(f"| {task} | {meta.loc[task, 'evidence_in_input']} | " + " | ".join(cells) +
                     f" | {stat.loc[task, 'median_log10R']:.2f} | {law} |")
    lines += ["", f"H1 check (exact permutation over all {len(diffs)} splits of the 8 tasks into 4 + 4): mean median "
              f"log10 R, answer-in-input tasks minus the others = {observed:.2f} decades; one-sided p = {p_one_sided:.3f}.",
              "Bounds are used at their bound values, which shrinks the gap between groups (conservative).",
              f"POST HOC (grouping chosen after seeing the data, so this is a hypothesis for E1, not a test): label-word "
              f"tasks minus LM-native tasks (ReCoRD, COPA) = {obs_fmt:.2f} decades; exact permutation p = {p_fmt:.3f} "
              f"over {len(diffs_fmt)} splits."]
    (OUT / "e0_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    make_figures(curves_store, matched, fits, meta)
    for name in ("e0_summary.md", "e0_matched_ratios.csv", "e0_law_fits.csv"):
        shutil.copy(OUT / name, TABLES / name)
    for name in ("e0_curves.png", "e0_shrink_vs_target.png"):
        shutil.copy(OUT / name, FIGS / name)


def make_figures(store, matched, fits, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = list(meta.index)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
    xs = np.linspace(7.5, 11.5, 200)
    for ax, task in zip(axes.flat, tasks):
        gc, dc, g, d, floor, ceil = store[(task, "best")]
        ax.plot(gc.log10N, 100 * gc.acc, "o", color="tab:orange", label="GPT-3 prompted (best setting)")
        ax.plot(dc.log10N, 100 * dc.acc, "s", color="tab:blue", label="T5 fine-tuned")
        ax.plot(xs, 100 * curves.logistic_acc(xs, g["m"], g["s"], floor, ceil), "-", color="tab:orange", alpha=.7)
        ax.plot(xs, 100 * curves.logistic_acc(xs, d["m"], d["s"], floor, ceil), "-", color="tab:blue", alpha=.7)
        ax.axhline(100 * floor, color="grey", ls=":", lw=1)
        ax.axhline(100 * ceil, color="grey", ls="--", lw=1)
        f = fits[(fits.task == task) & (fits.general == "best")].iloc[0]
        ax.set_title(f"{task} (answer in input: {meta.loc[task, 'evidence_in_input']})\nDelta = {f.Delta:.1f} decades",
                     fontsize=10)
        ax.set_xlabel("log10 parameters")
        ax.set_ylabel(meta.loc[task, "metric"] + " (%)")
    axes.flat[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("E0: accuracy vs size, GPT-3 prompted vs T5 fine-tuned (published numbers); dotted = floor, dashed = ceiling")
    fig.tight_layout()
    fig.savefig(OUT / "e0_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    uu = np.linspace(0.1, 0.9, 100)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for c, task in zip(colors, tasks):
        f = fits[(fits.task == task) & (fits.general == "best")].iloc[0]
        if not (f.gen_at_bound or f.dec_at_bound):  # an unpinned fit would extrapolate far outside the data
            ax.plot(uu, f.Delta + f.delta * curves.logit(uu), color=c, alpha=.6)
        r = matched[(matched.task == task) & (matched.general == "best")]
        for _, p in r.iterrows():
            marker = {"=": "o", ">": "^", "<": "v"}[p.bound]
            ax.plot(np.clip(p.u, 0.02, 0.98), p.log10R, marker, color=c, mfc=c if p.bound == "=" else "none")
        ax.plot([], [], "-o", color=c, label=f"{task} ({meta.loc[task, 'evidence_in_input']})")
    ax.axhline(0, color="k", lw=.8)
    ax.set_ylim(-2, 5)
    ax.set_xlabel("target u = fraction of headroom from floor to ceiling reached")
    ax.set_ylabel("log10 R  (orders of magnitude of shrinkage)")
    ax.set_title("E0: shrinkage vs target. Lines: fitted law Delta + delta*logit(u). Points: T5 sizes\n"
                 "(filled = estimate, up-triangle = lower bound, down-triangle = upper bound)", fontsize=10)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "e0_shrink_vs_target.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
