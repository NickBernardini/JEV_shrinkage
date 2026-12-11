"""E0b: shrink ratios on typed-decisions (Jev's own benchmark) from published leaderboard numbers.

Three families of models scored on the same 2,000 test decisions (03_data/raw/published/typed_decisions_leaderboard.csv):
  prompted_general  stock LLMs asked by prompt (Qwen 0.6B-27B)
  general_decision  models trained for typed decisions on other data, zero-shot here (0.3B-35B)
  specialist        models fitted or fine-tuned on this benchmark's train split (17M-27B)
The families mix architectures and recipes, so each is summarised by its FRONTIER: the best accuracy reached by any
listed model of at most that size. The size a family needs for target accuracy a is read off its frontier
(log-linear interpolation between frontier points; the step version, which takes the first frontier point at or above
a, is also reported). Ratios:
  R_total  = N_prompted / N_specialist        (the whole shrinkage)
  R_format = N_prompted / N_general_decision  (training to answer typed decisions in general, no task data)
  R_task   = N_general_decision / N_specialist (fitting this task's labels)       R_total = R_format x R_task
Jev (size not public) is placed on each frontier as an effective size at its accuracy, 0.727.
Uncertainty: parametric bootstrap, each model's accuracy redrawn as Binomial(n_eff, p)/n_eff with n_eff = 1,000
(2,000 decisions but 5 per case, so less than 2,000 independent items); frontiers recomputed every draw.

Run:  python 04_experiments/E0_published_tables/run_e0b.py
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shrinklab.paths import FIGS, PUBLISHED, TABLES  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
FAMILIES = ["prompted_general", "general_decision", "specialist"]
TARGETS = [0.55, 0.60, 0.65, 0.70, 0.727, 0.735]
N_EFF, B = 1000, 1000


def frontier(params, acc):
    order = np.argsort(params)
    x, a = np.log10(np.asarray(params, float)[order]), np.asarray(acc, float)[order]
    best = np.maximum.accumulate(a)
    keep = np.r_[True, best[1:] > best[:-1]]
    return x[keep], best[keep], order[keep]


def size_at(xf, af, a, step=False):
    """log10 N where the frontier reaches a. nan if never reached (N above the largest model listed)."""
    if a > af[-1]:
        return np.nan
    if a <= af[0]:
        return xf[0]  # reached by the smallest model listed: an upper bound
    j = int(np.argmax(af >= a))
    if step:
        return xf[j]
    return xf[j - 1] + (a - af[j - 1]) / (af[j] - af[j - 1]) * (xf[j] - xf[j - 1])


def ratios(fr, step=False):
    out = {}
    for a in TARGETS:
        n = {f: size_at(*fr[f][:2], a, step) for f in FAMILIES}
        out[a] = dict(log10N_prompted=n["prompted_general"], log10N_general_decision=n["general_decision"],
                      log10N_specialist=n["specialist"],
                      log10R_total=n["prompted_general"] - n["specialist"],
                      log10R_format=n["prompted_general"] - n["general_decision"],
                      log10R_task=n["general_decision"] - n["specialist"])
    return out


def main():
    df = pd.read_csv(PUBLISHED / "typed_decisions_leaderboard.csv", comment="#")
    use = df[(df.frontier == 1) & df.family.isin(FAMILIES)].reset_index(drop=True)
    fr = {f: frontier(use[use.family == f].params, use[use.family == f].accuracy) for f in FAMILIES}
    point, point_step = ratios(fr), ratios(fr, step=True)

    rng = np.random.default_rng(0)
    boot = []
    for _ in range(B):
        acc = rng.binomial(N_EFF, use.accuracy.clip(0, 1)) / N_EFF
        frb = {f: frontier(use.params[use.family == f], acc[use.family == f]) for f in FAMILIES}
        boot.append(ratios(frb))
    rows = []
    for a in TARGETS:
        r = dict(target=a, **point[a])
        for k in ("log10R_total", "log10R_format", "log10R_task"):
            vals = np.array([b[a][k] for b in boot], float)
            r[f"{k}_lo"], r[f"{k}_hi"] = np.nanpercentile(vals, [5, 95]) if np.isfinite(vals).any() else (np.nan,) * 2
            r[f"{k}_share_defined"] = float(np.isfinite(vals).mean())
            r[f"{k}_step"] = point_step[a][k]
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "e0b_ratios.csv", index=False)

    front_rows = []
    for f in FAMILIES:
        sub = use[use.family == f].reset_index(drop=True)
        x, a, idx = frontier(sub.params, sub.accuracy)
        for xi, ai, i in zip(x, a, idx):
            front_rows.append(dict(family=f, model=sub.model[i], params=10 ** xi, accuracy=ai))
    pd.DataFrame(front_rows).to_csv(OUT / "e0b_frontiers.csv", index=False)

    def fmt(v, lo=None, hi=None):
        if not np.isfinite(v):
            return "not reached"
        s = f"{v:.2f} ({10 ** v:,.0f}x)"
        return s + (f" [{lo:.2f}, {hi:.2f}]" if lo is not None and np.isfinite(lo) else "")

    lines = ["# E0b results: shrinkage on typed-decisions from published leaderboard numbers", "",
             "Frontier = best accuracy of any listed model at or below a size. Sizes as stated by the sources "
             "(unchecked). log10 R in decades, with ratio and 90% bootstrap interval. Prior (ignores input) = 0.470; "
             "teacher self-agreement (ceiling) = 0.735; Jev 1.13.0 = 0.727.", "",
             "| target accuracy | prompted size | general-decision size | specialist size | R_total | R_format | R_task |",
             "|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        sz = lambda v: "not reached" if not np.isfinite(v) else f"{10 ** v / 1e9:.2f}B"  # noqa: E731
        lines.append(f"| {r.target:.3f} | {sz(r.log10N_prompted)} | {sz(r.log10N_general_decision)} | "
                     f"{sz(r.log10N_specialist)} | {fmt(r.log10R_total, r.log10R_total_lo, r.log10R_total_hi)} | "
                     f"{fmt(r.log10R_format, r.log10R_format_lo, r.log10R_format_hi)} | "
                     f"{fmt(r.log10R_task, r.log10R_task_lo, r.log10R_task_hi)} |")
    j = res[res.target == 0.727].iloc[0]
    lines += ["", "**Jev 1.13.0 (0.727) as an effective size** (never its real size, which is not public): "
              f"prompted-general frontier {10 ** j.log10N_prompted / 1e9:.1f}B; general-decision frontier "
              f"{10 ** j.log10N_general_decision / 1e9:.1f}B; specialist frontier "
              f"{10 ** j.log10N_specialist / 1e6:.0f}M.",
              "Caveats: families mix architectures, pretraining and generations; most rows are reported by their "
              "creators; specialists above 0.735 are learning the teacher's quirks (card). Step-version ratios are in "
              "e0b_ratios.csv."]
    (OUT / "e0b_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plot(df, use, fr)
    for name in ("e0b_summary.md", "e0b_ratios.csv", "e0b_frontiers.csv"):
        shutil.copy(OUT / name, TABLES / name)
    shutil.copy(OUT / "e0b_typed_decisions.png", FIGS / "e0b_typed_decisions.png")


def plot(df, use, fr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = dict(prompted_general=("o", "tab:orange", "prompted general LLM"),
                 general_decision=("D", "tab:green", "general decision model (zero-shot here)"),
                 specialist=("s", "tab:blue", "specialist (fitted on train)"))
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for f in FAMILIES:
        mk, c, lab = style[f]
        sub = df[(df.family == f) & df.params.notna()]
        on = sub[sub.frontier == 1]
        off = sub[sub.frontier == 0]
        ax.plot(np.log10(on.params), on.accuracy, mk, color=c, alpha=.45, ms=5)
        ax.plot(np.log10(off.params), off.accuracy, mk, color=c, mfc="none", alpha=.45, ms=5)
        x, a, _ = fr[f]
        ax.step(np.r_[x, x[-1] + 0.15], np.r_[a, a[-1]], where="post", color=c, lw=2, label=lab + ": frontier")
    ref = df[df.family == "reference"].set_index("model").accuracy
    ax.axhline(ref["Prior (ignores the input)"], color="grey", ls=":", lw=1)
    ax.text(6.25, ref["Prior (ignores the input)"] + 0.005, "prior (ignores input)", fontsize=8, color="grey")
    ax.axhline(ref["Teacher self-agreement"], color="k", ls="--", lw=1)
    ax.text(6.25, ref["Teacher self-agreement"] + 0.005, "teacher self-agreement (ceiling)", fontsize=8)
    ax.axhline(ref["TypeSafe Jev 1.13.0"], color="tab:red", ls="-.", lw=1)
    ax.text(9.0, ref["TypeSafe Jev 1.13.0"] - 0.022, "Jev 1.13.0 (size not public)", fontsize=8, color="tab:red")
    ax.set_xlabel("log10 parameters (as stated by each source)")
    ax.set_ylabel("accuracy vs teacher (2,000 test decisions)")
    ax.set_title("E0b, typed-decisions: three families and their frontiers (hollow = excluded from frontier)")
    ax.set_xlim(6.2, 11.2)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "e0b_typed_decisions.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
