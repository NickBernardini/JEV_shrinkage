"""E7 analysis: decision depth, MDL and label efficiency across a ladder, from the parts written by run_layer_sweep.py.

  python 04_experiments/E7_decision_depth/analyze_depth.py --results 04_experiments/E7_decision_depth/results_cluster \
      [--e1 04_experiments/E1_student_ladder/results_cluster]

Writes <results>/analysis/: depth_table.csv, labels_to_match.csv, depth_matched.csv (with --e1), summary.md and the
figures fig_depth_<ladder>.pdf (accuracy and bits against relative depth), fig_mdl_<ladder>.pdf,
fig_labels_<ladder>.pdf (accuracy against the number of labelled examples, with the prompted models as lines).

Definitions are in run_layer_sweep.py and shrinklab/layers.py. 'labels to match' is the smallest number of labelled
training items at which the probe's mean test accuracy (over seeds) reaches a reference accuracy, read off the
learning curve by straight-line interpolation in log(number of items); '>' when the curve never reaches it. The
reference is the most accurate prompted model of the ladder (zero-shot and 5-shot separately).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "04_experiments" / "E1_student_ladder"))


def load_parts(results):
    parts = sorted((Path(results) / "parts").glob("*/depth_summary.json"))
    summ, layers, lc = [], [], []
    for p in parts:
        summ.append(json.loads(p.read_text()))
        layers.append(pd.read_csv(p.parent / "layer_probe.csv"))
        lc.append(pd.read_csv(p.parent / "learning_curve.csv"))
    if not summ:
        raise SystemExit(f"no finished parts under {results}/parts")
    s = pd.DataFrame(summ)
    s["log10N_full"] = np.log10(s.size_full)
    return s, pd.concat(layers, ignore_index=True), pd.concat(lc, ignore_index=True)


def add_noise_flag(s, results):
    """E1's rule: the last-layer probe must clear the floor by 2 standard errors and 10% of the room between floor
    and ceiling; otherwise every layer is at the floor and l* means nothing (flag above_noise = False)."""
    from analyze import floor_for  # E1's floor: most frequent label, or per question type for Jev's tasks
    from shrinklab import runner
    cfg = runner.load_config(ROOT / "04_experiments" / "E1_student_ladder")
    floors, flags, fl = {}, [], []
    for r in s.itertuples():
        if r.task not in floors:
            z = np.load(Path(results) / "parts" / f"{r.task}_{r.model.replace('/', '__')}" / "layer_test_probs.npz")
            floor, _ = floor_for(r.task, z["labels"], z["uids"])
            ceil = max(cfg["ceilings"].get(r.task, 0.0), s[s.task == r.task].acc_last.max() + 0.005)
            floors[r.task] = (floor, ceil, len(z["labels"]))
        floor, ceil, n = floors[r.task]
        se = np.sqrt(r.acc_last * (1 - r.acc_last) / n)
        flags.append(bool(r.acc_last - floor >= max(2 * se, 0.10 * (ceil - floor))))
        fl.append(floor)
    return s.assign(floor_acc=fl, above_noise=flags)


def validation_lstar(s, results, delta=0.01, B=2000):
    """The l* reported in the paper: chosen on validation only (first block whose validation accuracy is within delta
    of the last block's), with its test-set difference to the last block and the 90% paired-bootstrap interval.
    No test-set selection at all; 'passes' = the interval's lower end is above -delta (or -2 delta)."""
    from shrinklab import layers as LY
    rows = []
    for r in s.itertuples():
        part = Path(results) / "parts" / f"{r.task}_{r.model.replace('/', '__')}"
        lp = pd.read_csv(part / "layer_probe.csv").sort_values("layer").reset_index(drop=True)
        z = np.load(part / "layer_test_probs.npz")
        correct = (z["probs"].argmax(2) == z["labels"][None, :]).astype(float)  # (blocks + 1, items)
        last = len(lp) - 1
        va = lp.val_acc.to_numpy()
        l = int(np.flatnonzero(va >= va[last] - delta)[0])
        t1 = LY.noninferiority(correct[l], correct[last], delta, B)
        t2 = LY.noninferiority(correct[l], correct[last], 2 * delta, B)
        gain = (lp.test_acc.to_numpy() - r.floor_acc) / max(1e-9, r.acc_last - r.floor_acc)  # descriptive, test curve
        d50, d90 = (int(np.flatnonzero(gain >= q)[0]) / last for q in (0.5, 0.9))
        rows.append(dict(d50_frac=d50, d90_frac=d90,
                         lstar_v=l, lstar_v_frac=l / last, v_acc=float(correct[l].mean()), v_test_diff=t1["diff"],
                         v_test_lo=t1["lo"], v_test_hi=t1["hi"], v_passes_1pt=t1["passes"], v_passes_2pt=t2["passes"],
                         size_lstar_v=int(lp.size_trunc[l]), R_depth_v=float(lp.size_trunc[last] / lp.size_trunc[l])))
    return pd.concat([s.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def labels_to_match(curve, ref_acc):
    """Smallest n_train whose mean accuracy reaches ref_acc (log-linear interpolation); (n, bound)."""
    m = curve.groupby("n_train").acc.mean().sort_index()
    n, a = m.index.to_numpy(float), m.to_numpy()
    if a[0] >= ref_acc:
        return float(n[0]), "<="
    hit = np.flatnonzero(a >= ref_acc)
    if not len(hit):
        return float(n[-1]), ">"
    j = hit[0]
    t = (ref_acc - a[j - 1]) / (a[j] - a[j - 1])
    return float(10 ** (np.log10(n[j - 1]) + t * (np.log10(n[j]) - np.log10(n[j - 1])))), "="


def prompted_refs(e1, task):
    """Accuracy of every prompted model on the task, from E1: DataFrame(family, model, log10N, acc)."""
    from analyze import family_points  # E1's own reader, so the numbers are E1's
    fam = family_points(e1, task)
    rows = []
    for f in ("prompt", "prompt_k5"):
        if f in fam:
            for r in fam[f].itertuples():
                rows.append(dict(family=f, model=r.model, log10N=float(np.log10(r.x_total)), acc=float(r.acc)))
    return pd.DataFrame(rows)


def size_colors(models_sizes):
    """One hue light -> dark by model size (sequential: magnitude), as the report's figures."""
    import matplotlib as mpl
    order = sorted(models_sizes, key=models_sizes.get)
    cmap = mpl.colormaps["Blues"]
    return {m: cmap(0.35 + 0.6 * i / max(1, len(order) - 1)) for i, m in enumerate(order)}


def short(name):
    return name.split("/")[-1].replace("pythia-", "").replace("Qwen2.5-", "")


def figures(s, lay, lc, refs, out, ladder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    tasks = sorted(s.task.unique())
    sizes = dict(zip(s.model, s.size_full))
    col = size_colors(sizes)
    ncol = min(4, len(tasks))
    nrow = int(np.ceil(len(tasks) / ncol))
    for kind, ycol, ylab in (("depth", "test_acc", "test accuracy of the probe"),
                             ("bits", "info_bits", "usable information (bits per decision)"),
                             ("mdl", "mdl_compression", "MDL compression (uniform code / online code)")):
        fig, axes = plt.subplots(nrow, ncol, figsize=(1.9 * ncol + 0.4, 1.75 * nrow + 0.5), squeeze=False)
        for ax, t in zip(axes.flat, tasks):
            st = s[s.task == t]
            for m in sorted(st.model, key=sizes.get):
                d = lay[(lay.task == t) & (lay.model == m)].sort_values("layer").dropna(subset=[ycol])
                ax.plot(d.depth_frac, d[ycol], color=col[m], lw=1.4, label=short(m))
                ls = st[st.model == m].lstar_v.iloc[0]
                row = d[d.layer == ls]
                ax.plot(row.depth_frac, row[ycol], "o", ms=3.5, color=col[m], mec="white", mew=0.6)
            ax.set_title(t, fontsize=8)
        for ax in list(axes.flat)[len(tasks):]:
            ax.axis("off")
        axes[0, 0].set_ylabel(ylab)
        fig.supxlabel("relative depth (block / number of blocks)", fontsize=8)
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper center", ncol=min(len(lab), 10), frameon=False, fontsize=7,
                   bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(out / f"fig_{kind}_{ladder}.pdf", bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.9 * ncol + 0.4, 1.75 * nrow + 0.5), squeeze=False)
    for ax, t in zip(axes.flat, tasks):
        st = s[s.task == t]
        for m in sorted(st.model, key=sizes.get):
            d = lc[(lc.task == t) & (lc.model == m) & (lc.which == "last")]
            g = d.groupby("n_train").acc.agg(["mean", "min", "max"]).reset_index()
            ax.plot(g.n_train, g["mean"], color=col[m], lw=1.4, label=short(m))
            ax.fill_between(g.n_train, g["min"], g["max"], color=col[m], alpha=0.15, lw=0)
        r = refs.get(t)
        if r is not None and len(r):
            for f, style in (("prompt", ":"), ("prompt_k5", "--")):
                rf = r[r.family == f]
                if len(rf):
                    best = rf.loc[rf.acc.idxmax()]
                    ax.axhline(best.acc, color="#444444", ls=style, lw=1.0,
                               label=f"best prompted model, {'0' if f == 'prompt' else '5'}-shot")
        ax.set_xscale("log")
        ax.set_title(t, fontsize=8)
    for ax in list(axes.flat)[len(tasks):]:
        ax.axis("off")
    axes[0, 0].set_ylabel("test accuracy (last-layer probe)")
    fig.supxlabel("labelled training items (log scale)", fontsize=8)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=min(len(lab), 6), frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(out / f"fig_labels_{ladder}.pdf", bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--e1", default=None, help="E1 results folder of the same ladder (prompted references)")
    ap.add_argument("--ladder", default=None, help="analyse one ladder (pythia or qwen25); output in analysis_<ladder>")
    ap.add_argument("--no_figures", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.results) / ("analysis" if not a.ladder else f"analysis_{a.ladder}")
    out.mkdir(parents=True, exist_ok=True)
    s, lay, lc = load_parts(a.results)
    if a.ladder:
        s, lay, lc = s[s.ladder == a.ladder], lay[lay.ladder == a.ladder], lc[lc.ladder == a.ladder]
    s = add_noise_flag(s.sort_values(["ladder", "task", "size_full"]), a.results)
    s = validation_lstar(s, a.results)
    cols = ["ladder", "task", "model", "log10N_full", "n_blocks", "above_noise", "floor_acc", "d50_frac", "d90_frac",
            "lstar_v",
            "lstar_v_frac", "v_acc", "v_test_diff", "v_test_lo", "v_test_hi", "v_passes_1pt", "v_passes_2pt",
            "R_depth_v", "lstar_val", "lstar_val_frac", "lstar_seq", "best_layer", "acc_last", "acc_lstar",
            "acc_best", "h_floor_bits", "size_full", "size_lstar", "size_lstar_v", "R_depth", "R_depth_seq"]
    s[[c for c in cols if c in s]].to_csv(out / "depth_table.csv", index=False)

    refs, l2m, matched = {}, [], []
    if a.e1:
        for t in s.task.unique():
            try:
                refs[t] = prompted_refs(a.e1, t)
            except Exception as e:  # E1 missing a task: the depth results stand on their own
                print(f"[E7] no prompted reference for {t}: {e}")
        for (t, m), d in lc[lc.which == "last"].groupby(["task", "model"]):
            r = refs.get(t)
            if r is None or not len(r):
                continue
            for f in ("prompt", "prompt_k5"):
                rf = r[r.family == f]
                if not len(rf):
                    continue
                big = rf.loc[rf.acc.idxmax()]  # the most accurate prompted model of the ladder
                n, bound = labels_to_match(d, big.acc)
                l2m.append(dict(task=t, model=m, reference=f"{f}:{big.model}", ref_acc=big.acc, labels=n,
                                bound=bound))
        try:
            from shrinklab import curves
            for t, st in s.groupby("task"):
                r = refs.get(t)
                if r is None or not len(r):
                    continue
                for f in ("prompt", "prompt_k5"):
                    g = r[r.family == f].sort_values("log10N")
                    if len(g) < 2:
                        continue
                    for fam, ycol, ncol_ in (("probe_last", "acc_last", "size_full"),
                                             ("probe_lstar", "acc_lstar", "size_lstar")):
                        d = st.sort_values(ncol_)
                        mr = pd.DataFrame(curves.matched_ratios(g.log10N.to_numpy(), g.acc.to_numpy(),
                                                                np.log10(d[ncol_].to_numpy(float)),
                                                                d[ycol].to_numpy()))
                        mr.insert(0, "decision_family", fam)
                        mr.insert(0, "general_family", f)
                        mr.insert(0, "model", d.model.to_numpy())
                        mr.insert(0, "task", t)
                        matched.append(mr)
        except Exception as e:
            print(f"[E7] matched ratios skipped: {e}")
    if l2m:
        pd.DataFrame(l2m).to_csv(out / "labels_to_match.csv", index=False)
    if matched:
        pd.concat(matched, ignore_index=True).to_csv(out / "depth_matched.csv", index=False)
    write_summary(out, s, pd.DataFrame(l2m))
    if not a.no_figures:
        for ladder, sl in s.groupby("ladder"):
            figures(sl, lay[lay.ladder == ladder], lc[lc.ladder == ladder], refs, out, ladder)


def write_summary(out, s, l2m):
    L = ["# E7 decision depth", "",
         "l*: first block whose probe's VALIDATION accuracy is within 1 point of the last block's (no test-set "
         "selection). Test difference: acc(l*) - acc(last block) on the test items, 90% paired-bootstrap interval. "
         "R_depth: size of the whole model with a K-way head / size of the model cut after l*. In brackets: the "
         "stricter rules (validation then test confirmation; fixed-sequence on test), kept in depth_table.csv.", "",
         "Rows marked 'at floor' have a last-layer probe within the noise of the floor (E1's rule): there l* means "
         "nothing.", "",
         "| ladder | task | model | blocks | l* | l*/blocks | acc last | acc at l* | test difference [90%] | R_depth | "
         "(other rules) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s.itertuples():
        tag = "" if r.above_noise else " (at floor)"
        L.append(f"| {r.ladder} | {r.task}{tag} | {short(r.model)} | {r.n_blocks} | {r.lstar_v} | "
                 f"{r.lstar_v_frac:.2f} | {r.acc_last:.3f} | {r.v_acc:.3f} | {r.v_test_diff:+.3f} [{r.v_test_lo:+.3f}, "
                 f"{r.v_test_hi:+.3f}] | {r.R_depth_v:.2f} | ({r.lstar_val}; {r.lstar_seq}) |")
    ok = s[s.above_noise]
    if len(ok):
        L += ["", f"Above the noise: {len(ok)} (model, task) pairs; test interval's lower end above -1 point in "
                  f"{int(ok.v_passes_1pt.sum())}, above -2 points in {int(ok.v_passes_2pt.sum())}. Median l*/blocks "
                  f"{ok.lstar_v_frac.median():.2f} (from 1B parameters up: "
                  f"{ok[ok.size_full >= 1e9].lstar_v_frac.median():.2f}); median R_depth {ok.R_depth_v.median():.2f}."]
    if len(l2m):
        L += ["", "## Labelled examples a last-layer probe needs to match the most accurate prompted model", "",
              "| task | model | reference | reference acc | labels |", "|---|---|---|---|---|"]
        for r in l2m.itertuples():
            L.append(f"| {r.task} | {short(r.model)} | {r.reference} | {r.ref_acc:.3f} | "
                     f"{'' if r.bound == '=' else r.bound}{r.labels:.0f} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
