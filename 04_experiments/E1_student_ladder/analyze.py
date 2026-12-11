"""E1/E2 analysis: size curves of each family, the shrink law and its decomposition, paired bootstrap, Jev's
effective size, and the cross-task tests of H0, H1 and H3.

Run (after run_prompt / run_probe / run_finetune):
  python 04_experiments/E1_student_ladder/analyze.py                      # every task found in the summaries
  python 04_experiments/E1_student_ladder/analyze.py --tasks imdb boolq boolq_closed --B 500
  python 04_experiments/E1_student_ladder/analyze.py --results 04_experiments/E1_student_ladder/results_mac_pilot
Writes <results>/analysis/: law_fits.csv, matched_ratios.csv, jev_effective_size.csv, cross_task.md,
summary_<task>.md, curves_<task>.png, and bykind_<task>.csv for typed_all (accuracy per question type).

Families and size axes
  prompt         general model as released, zero-shot; size = all parameters (x_total) or all but the LM head
                 (x_backbone)
  prompt_k5      the same with 5 worked examples in the prompt
  probe_full     frozen general model + linear probe on the final layer; size = backbone + K-way head
  probe_best     probe on the layer with the best validation accuracy; size = embedding + first l blocks + head
  finetune       fully fine-tuned backbone + K-way head; size = backbone + head
  finetune_lora  LoRA-adapted backbone + head (Mac pilot, where full fine-tuning above 160M does not fit in memory);
                 size = backbone + head (adapters not counted: they can be merged into the weights)
Floor f of every curve = accuracy of the best constant answer that ignores the input: the most frequent label, or,
for typed-decisions tasks, the most frequent answer of each question type as learned on train (the card's "prior").
Decomposition at the half-way point u = 1/2 (all in log10, so the terms add):
  Delta_total = prompt(x_total) vs finetune      Delta_infer = prompt(x_backbone) vs probe_full
  Delta_adapt = probe_full vs finetune           Delta_head  = Delta_total - Delta_infer - Delta_adapt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from shrinklab import curves, data, runner  # noqa: E402

U_GRID = (0.25, 0.5, 0.75)
GENERAL = ("prompt", "prompt_k5")
DEC_BASE = ("finetune", "finetune_lora", "probe_best", "probe_full")
DECISION = DEC_BASE + ("decision_best",)  # decision_best: per size, the decision model with the best validation accuracy
# name: (general family, decision family, size axis: t = x_total, b = x_backbone)
PAIRS = dict(total=("prompt", "finetune", "t"), infer=("prompt", "probe_full", "b"),
             adapt=("probe_full", "finetune", "b"), prefix=("prompt", "probe_best", "t"),
             total_lora=("prompt", "finetune_lora", "t"), total_k5=("prompt_k5", "finetune", "t"),
             prefix_k5=("prompt_k5", "probe_best", "t"), total_best=("prompt", "decision_best", "t"),
             total_best_k5=("prompt_k5", "decision_best", "t"))
R_AT_U = ("total", "total_lora", "total_k5", "prefix", "total_best", "total_best_k5")
STYLE = dict(prompt=("o", "tab:orange"), prompt_k5=("P", "tab:red"), probe_full=("D", "tab:green"),
             probe_best=("d", "tab:olive"), finetune=("s", "tab:blue"), finetune_lora=("^", "tab:purple"),
             decision_best=("*", "black"))


def _last(df):
    return df.drop_duplicates(subset=["model"] + [c for c in ("layer",) if c in df], keep="last")


def _points(s, x_total, x_backbone, preds, src):
    val = s.val_accuracy.to_numpy(float) if "val_accuracy" in s else np.full(len(s), np.nan)
    return pd.DataFrame(dict(model=s.model.to_numpy(), x_total=np.asarray(x_total, float),
                             x_backbone=np.asarray(x_backbone, float), acc=s.accuracy.to_numpy(float), pred=preds,
                             val=val, src=src))


def family_points(results, task):
    """Curve points per family: DataFrame(model, x_total, x_backbone, acc, pred) sorted by size (>= 1 point)."""
    res = Path(results)
    fam = {}
    if (res / "prompt_summary.csv").exists():
        s_all = pd.read_csv(res / "prompt_summary.csv")
        for shots, name in ((0, "prompt"), (5, "prompt_k5")):
            s = _last(s_all[(s_all.task == task) & (s_all.shots == shots)])
            tag = "" if shots == 0 else f"_k{shots}"
            fam[name] = _points(s, s.params_total, s.params_backbone,
                                [res / "preds/prompt" / task / f"{runner.safe(m)}{tag}.npz" for m in s.model], name)
    if (res / "probe_summary.csv").exists():
        s = pd.read_csv(res / "probe_summary.csv")
        s = _last(s[s.task == task])
        full = s[s.layer == s.n_layers]
        fam["probe_full"] = _points(full, full.params, full.params,
                                    [res / "preds/probe" / task / f"{runner.safe(m)}_L{l}.npz"
                                     for m, l in zip(full.model, full.layer)], "probe_full")
        if len(s):
            best = s.loc[s.groupby("model")["val_accuracy"].idxmax()]
            fam["probe_best"] = _points(best, best.params, best.params,
                                        [res / "preds/probe" / task / f"{runner.safe(m)}_L{l}.npz"
                                         for m, l in zip(best.model, best.layer)],
                                        [f"probe_L{l}" for l in best.layer])
    # Fine-tuned models. Mac pilot: LoRA runs live in <results>/lora/. Cluster: one table per results folder, and the
    # lora_r column (0 = full fine-tuning) tells the two families apart.
    ft = []
    for sub in ("", "lora"):
        f = res / sub / "finetune_summary.csv"
        if f.exists():
            s = pd.read_csv(f)
            s = s[s.task == task].assign(_sub=sub)
            if "lora_r" not in s:
                s["lora_r"] = 16 if sub else 0
            ft.append(s)
    if ft:
        s_all = pd.concat(ft, ignore_index=True)
        for name, is_lora in (("finetune", False), ("finetune_lora", True)):
            s = _last(s_all[(s_all.lora_r.fillna(0) > 0) == is_lora])
            if len(s):
                fam[name] = _points(s, s.params, s.params,
                                    [res / sb / "preds/finetune" / task / f"{runner.safe(m)}.npz"
                                     for m, sb in zip(s.model, s._sub)], name)
    # decision_best: for each base model, the decision model (probe at any layer, fine-tuned, LoRA) with the best
    # validation accuracy. The best decision model we could build from that base, chosen without the test set.
    dec = [fam[k] for k in DEC_BASE if k in fam and len(fam[k])]
    if dec:
        allp = pd.concat(dec, ignore_index=True)
        allp = allp[allp.val.notna()]
        if len(allp):
            fam["decision_best"] = allp.loc[allp.groupby("model")["val"].idxmax()]
    return {k: v.sort_values("x_total").reset_index(drop=True) for k, v in fam.items() if len(v) >= 1}


def correctness(points):
    """0/1 correctness matrix (models x items) on the shared test set, plus uids and labels."""
    rows, uids, labels = [], None, None
    for p in points.pred:
        z = np.load(p, allow_pickle=True)
        if uids is None:
            uids, labels = z["uids"], z["labels"]
        elif not np.array_equal(uids, z["uids"]):
            raise ValueError(f"{p}: test items differ from the other models (same n_test and seed are required)")
        rows.append((z["probs"].argmax(1) == z["labels"]).astype(float))
    return np.array(rows), uids, labels


def floor_for(task, labels, uids):
    """Accuracy of the best constant answer that ignores the input (see the module docstring)."""
    if not task.startswith("typed_"):
        return float(np.bincount(labels).max() / len(labels)), "most frequent label"
    train = pd.DataFrame(data.load_task(task, "train"))
    maj = train.groupby("qname").label.agg(lambda v: v.value_counts().idxmax())
    qname = {r["uid"]: r["qname"] for r in data.load_task(task, "test")}
    guess = np.array([maj.get(qname[str(u)], -1) for u in uids])
    return float((guess == labels).mean()), "most frequent answer per question type (train)"


def fit_family(x, acc, floor, ceil, n):
    return curves.fit_logistic(np.log10(np.asarray(x, float)), acc, floor, ceil, np.full(len(acc), n))


EXTRAP_MAX = 0.5  # decades: a Delta read further than this outside the measured sizes is not used in the tests


def _outside(v, r):
    """How many decades v lies outside the measured range r = (lowest, highest log10 size); 0 inside."""
    return float(max(0.0, r[0] - v, v - r[1]))


def law_terms(fits_t, fits_b, rng_t=None, rng_b=None):
    """Delta, delta and log10 R(u) for every pair. With the measured size ranges (rng_*), also how far each value is
    an extrapolation: extrap_<pair> = decades by which a family's midpoint (u = 1/2) lies outside the sizes we
    measured for it (0 = both midpoints inside, a measurement). A flat curve (prompted Pythia on typed_noul) still
    gets a fitted midpoint, far beyond 12B: its Delta is then a guess about models we never ran, not a result."""
    out = {}
    for name, (g, d, axis) in PAIRS.items():
        fits = fits_t if axis == "t" else fits_b
        rng = rng_t if axis == "t" else rng_b
        if g in fits and d in fits:
            D, dl = curves.shrink_params(fits[g], fits[d])
            out[f"Delta_{name}"], out[f"delta_{name}"] = D, dl
            out[f"bound_{name}"] = bool(fits[g]["at_bound"] or fits[d]["at_bound"])
            if rng is not None:
                out[f"extrap_{name}"] = round(max(_outside(fits[g]["m"], rng[g]), _outside(fits[d]["m"], rng[d])), 2)
            if name in R_AT_U:
                for u in U_GRID:
                    out[f"log10R_{name}_u{int(100 * u)}"] = float(curves.log10_R(u, fits[g], fits[d]))
                    if rng is not None:
                        out[f"extrap_{name}_u{int(100 * u)}"] = round(max(
                            _outside(curves.log10_size_at(u, fits[g]), rng[g]),
                            _outside(curves.log10_size_at(u, fits[d]), rng[d])), 2)
    if all(f"Delta_{k}" in out for k in ("total", "infer", "adapt")):
        out["Delta_head"] = out["Delta_total"] - out["Delta_infer"] - out["Delta_adapt"]
    return out


def analyze_task(results, task, cfg, B, seed=0):
    fam = family_points(results, task)
    if not any(g in fam for g in GENERAL) or not any(d in fam for d in DECISION):
        print(f"[analyze] {task}: need a general and a decision family; found {sorted(fam)}")
        return None
    mats = {k: correctness(v) for k, v in fam.items()}
    ref_uids = next(iter(mats.values()))[1]
    for k, (_, u, _) in mats.items():
        if not np.array_equal(u, ref_uids):
            raise ValueError(f"{task}: family {k} was scored on different test items")
    labels = next(iter(mats.values()))[2]
    n = len(labels)
    floor, floor_how = floor_for(task, labels, ref_uids)
    best_acc = max(v.acc.max() for v in fam.values())
    ceil = max(float(cfg["ceilings"].get(task, 0.0)), best_acc + 0.005)
    fitted = [k for k, v in fam.items() if len(v) >= 2]

    def fits_from(accs):
        ft = {k: fit_family(fam[k].x_total, accs[k], floor, ceil, n) for k in fitted}
        fb = {k: fit_family(fam[k].x_backbone, accs[k], floor, ceil, n) for k in fitted}
        return ft, fb

    lg = lambda s: np.log10(s.astype(float))  # noqa: E731
    rng_t = {k: (lg(fam[k].x_total).min(), lg(fam[k].x_total).max()) for k in fitted}
    rng_b = {k: (lg(fam[k].x_backbone).min(), lg(fam[k].x_backbone).max()) for k in fitted}
    point = law_terms(*fits_from({k: fam[k].acc.to_numpy() for k in fitted}), rng_t, rng_b)
    rng = np.random.default_rng(seed)  # paired bootstrap: the same resampled items for every model of every family
    idx = rng.integers(0, n, size=(B, n))
    boot = pd.DataFrame([law_terms(*fits_from({k: mats[k][0][:, i].mean(1) for k in fitted})) for i in idx])
    row = dict(task=task, knowledge=data.TASKS[task]["knowledge"], n_test=n, floor=floor, ceiling=ceil, **point)
    for c in boot.columns:
        if c.startswith(("Delta", "delta", "log10R")):
            row[f"{c}_lo"], row[f"{c}_hi"] = np.nanpercentile(boot[c].astype(float), [5, 95])

    matched = []  # nonparametric: for every decision point, the general size reaching the same accuracy
    for g in GENERAL:
        for d in DECISION:
            if g in fam and d in fam:
                m = pd.DataFrame(curves.matched_ratios(np.log10(fam[g].x_total), fam[g].acc,
                                                       np.log10(fam[d].x_total), fam[d].acc))
                m.insert(0, "decision_model", fam[d].model.to_numpy())
                m.insert(0, "decision_family", d)
                m.insert(0, "general_family", g)
                matched.append(m)
    matched = pd.concat(matched, ignore_index=True)
    matched.insert(0, "task", task)
    # Which matched ratios rise above the noise. The decision accuracy must clear the floor by 2 binomial standard
    # errors and by 10% of the headroom; a lower bound ('>': the general family never gets there) must also clear the
    # general family's best accuracy by 2 standard errors of a difference. Otherwise a decision model 0.2 points above
    # a flat prompted curve would "prove" R > 265x (boolq_closed, anli, mmlu with Pythia).
    se = np.sqrt(matched.dec_acc * (1 - matched.dec_acc) / n)
    best_gen = matched.general_family.map({g: fam[g].acc.max() for g in GENERAL if g in fam})
    clears_floor = (matched.dec_acc - floor >= 2 * se) & ((matched.dec_acc - floor) / (ceil - floor) >= 0.1)
    clears_gen = (matched.bound != ">") | (matched.dec_acc - best_gen >= 2 * np.sqrt(2) * se)
    matched["above_noise"] = clears_floor & clears_gen

    jev_acc = cfg.get("jev_reference", {}).get(task)
    jev = []
    if jev_acc is not None:  # Jev's effective size on each of our curves (never its real size)
        for k, v in fam.items():
            x, status = curves.size_at_accuracy(np.log10(v.x_total), v.acc, jev_acc)
            jev.append(dict(task=task, family=k, jev_accuracy=jev_acc, log10N=x, params=10 ** x,
                            bound={"interpolated": "=", "above_range": ">", "below_range": "<"}[status]))
    jev = pd.DataFrame(jev)
    plot_task(results, task, fam, floor, ceil, jev_acc)
    write_summary(results, task, fam, row, matched, jev, floor_how)
    if task == "typed_all":
        by_kind(results, task, fam, mats)
    return row, matched, jev, (idx, boot)


def _size(n):
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.0f}M"


def _mark(bound):
    return "" if bound == "=" else bound


def write_summary(results, task, fam, row, matched, jev, floor_how):
    out = Path(results) / "analysis"
    out.mkdir(exist_ok=True)
    L = [f"# E1 {task}: general vs decision models", "",
         f"Test items: {row['n_test']}. Floor {row['floor']:.3f} ({floor_how}); ceiling {row['ceiling']:.3f}.", "",
         "## Every model", "", "| family | model | which | size | test accuracy | validation accuracy |",
         "|---|---|---|---|---|---|"]
    for k, v in fam.items():
        for r in v.itertuples():
            val = "" if np.isnan(r.val) else f"{r.val:.3f}"
            L.append(f"| {k} | {r.model.split('/')[-1]} | {r.src} | {_size(r.x_total)} | {r.acc:.3f} | {val} |")
    L += ["", "## Matched-accuracy shrink ratios (no curve shape assumed)", "",
          "For each decision model, the general size that reaches its accuracy (monotone interpolation in log size). "
          "'>' means the general family never got there inside its range, so R is a lower bound; '<' means it was "
          "already there at its smallest size, so R is an upper bound. 'Above noise' = the decision accuracy clears the "
          "floor by 2 standard errors and 10% of the headroom, and (for '>') the general family's best accuracy by 2 "
          "standard errors of a difference; rows marked 'no' are not results.", "",
          "| general | decision | model | size | accuracy | general size needed | R | above noise? |",
          "|---|---|---|---|---|---|---|---|"]
    for r in matched.itertuples():
        L.append(f"| {r.general_family} | {r.decision_family} | {r.decision_model.split('/')[-1]} | "
                 f"{_size(10 ** r.dec_log10N)} | {r.dec_acc:.3f} | {_mark(r.bound)}{_size(10 ** r.gen_log10N)} | "
                 f"{_mark(r.bound)}{10 ** r.log10R:,.1f}x | {'yes' if r.above_noise else 'no'} |")
    L += ["", "## Fitted law: logistic in log size, log10 R(u) = Delta + delta * logit(u)", "",
          "Delta is read at half-way accuracy (u = 1/2). 'Outside measured sizes' = decades by which either curve's "
          "half-way point lies beyond the models we ran: 0 means a measurement; above "
          f"{EXTRAP_MAX} the value is an extrapolation (typically a curve that never rises) and the matched ratios above "
          "are the result to quote.", "",
          "| comparison | Delta (decades) | 90% CI | delta | fit at a bound? | outside measured sizes (decades) |",
          "|---|---|---|---|---|---|"]
    for name in PAIRS:
        if f"Delta_{name}" in row:
            lo, hi = row.get(f"Delta_{name}_lo", np.nan), row.get(f"Delta_{name}_hi", np.nan)
            ex = row.get(f"extrap_{name}", np.nan)
            L.append(f"| {name} | {row[f'Delta_{name}']:.2f} | [{lo:.2f}, {hi:.2f}] | {row[f'delta_{name}']:.2f} | "
                     f"{'yes (read as a bound)' if row[f'bound_{name}'] else 'no'} | "
                     f"{ex:.2f}{' (extrapolation)' if ex > EXTRAP_MAX else ''} |")
    if "Delta_head" in row:
        L.append(f"| head (by subtraction) | {row['Delta_head']:.2f} | | | |")
    if len(jev):
        L += ["", f"## Jev's effective size (Jev's accuracy {jev.jev_accuracy.iloc[0]:.3f}; never its real size)", "",
              "| family | size at which the family reaches Jev's accuracy |", "|---|---|"]
        for r in jev.itertuples():
            L.append(f"| {r.family} | {_mark(r.bound)}{_size(r.params)} |")
    (out / f"summary_{task}.md").write_text("\n".join(L) + "\n")


def by_kind(results, task, fam, mats):
    """typed_all: accuracy of every model on yes/no, choice and score questions (Jev: 0.775 / 0.720 / 0.696)."""
    kind = {r["uid"]: r["kind"] for r in data.load_task(task, "test")}
    rows = []
    for k, v in fam.items():
        c, uids, _ = mats[k]
        kinds = np.array([kind[str(u)] for u in uids])
        for i, r in enumerate(v.itertuples()):
            d = dict(family=k, model=r.model, params=r.x_total, all=c[i].mean())
            for kd in ("noul", "choice", "score"):
                d[kd] = c[i][kinds == kd].mean()
            rows.append(d)
    pd.DataFrame(rows).to_csv(Path(results) / "analysis" / f"bykind_{task}.csv", index=False)


def plot_task(results, task, fam, floor, ceil, jev_acc=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for k, v in fam.items():
        mk, c = STYLE[k]
        x = np.log10(v.x_total.astype(float))
        ax.plot(x, 100 * v.acc, mk, color=c, label=k, ms=6)
        if len(v) >= 2:
            f = curves.fit_logistic(x, v.acc, floor, ceil)
            xs = np.linspace(x.min() - 0.3, x.max() + 0.3, 100)
            ax.plot(xs, 100 * curves.logistic_acc(xs, f["m"], f["s"], floor, ceil), "-", color=c, alpha=.5)
    ax.axhline(100 * floor, color="grey", ls=":", lw=1, label="floor (input ignored)")
    ax.axhline(100 * ceil, color="grey", ls="--", lw=1, label="ceiling")
    if jev_acc is not None:
        ax.axhline(100 * jev_acc, color="tab:red", ls="-.", lw=1, label="Jev (size not public)")
    ax.set_xlabel("log10 parameters of the deployed model")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title(f"E1 {task}: general (prompt) vs decision (probe, fine-tune)")
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    out = Path(results) / "analysis"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"curves_{task}.png", dpi=150)
    plt.close(fig)


def md_table(df):
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def cross_task(results, rows, boots, horizon=None, matched=None):
    out = Path(results) / "analysis"
    df = pd.DataFrame(rows)
    lines = ["# E1/E2 cross-task results", ""]
    if matched is not None and len(matched):  # the measurement that needs no curve shape: read it first
        lines += ["## Matched-accuracy ratios: best decision model vs prompted model", "",
                  "For each base model, its best decision model (probe or fine-tuned, chosen on validation) against the "
                  "prompted size that reaches the same test accuracy. Measured: the prompted curve reaches that accuracy "
                  "inside the ladder. Lower bound: it never does, so R is at least the value shown (largest bound "
                  "listed). Only ratios above the noise (see summary_<task>.md) are listed; '-' = none.", "",
                  "| task | general family | measured R (at accuracy) | largest lower bound (at accuracy) |",
                  "|---|---|---|---|"]
        mm = matched[(matched.decision_family == "decision_best") & matched.above_noise.astype(bool)]
        for t in dict.fromkeys(matched.task):
            for g in GENERAL:
                s = mm[(mm.task == t) & (mm.general_family == g)]
                if not len(matched[(matched.task == t) & (matched.general_family == g)]):
                    continue
                fx = lambda lr: f"{10 ** lr:,.0f}x" if 10 ** lr >= 10 else f"{10 ** lr:.1f}x"  # noqa: E731
                eq = ", ".join(f"{fx(r.log10R)} ({r.dec_acc:.3f})" for r in s.itertuples() if r.bound == "=")
                gt = s[s.bound == ">"]
                gt = (f">{fx(gt.log10R.max())} ({gt.loc[gt.log10R.idxmax(), 'dec_acc']:.3f})" if len(gt) else "-")
                lines.append(f"| {t} | {g} | {eq or '-'} | {gt} |")
        lines += ["", "## Fitted law: R at a given share u of the headroom, where both curves were measured", "",
                  "log10 R(u) from the fitted curves at u = 0.25, 0.5, 0.75 of the way from floor to ceiling (90% "
                  f"bootstrap interval), shown only where both curves' points at that u lie within {EXTRAP_MAX} "
                  "decades of the sizes we ran and neither fit sits at a bound.", "",
                  "| task | comparison | u | log10 R | 90% CI | R |", "|---|---|---|---|---|---|"]
        any_u = False
        for r in df.itertuples():
            r = r._asdict()
            for name in ("total", "total_best", "total_k5", "total_best_k5"):
                if r.get(f"bound_{name}"):
                    continue
                for u in U_GRID:
                    k = f"log10R_{name}_u{int(100 * u)}"
                    ex = r.get(f"extrap_{name}_u{int(100 * u)}")
                    if k in r and ex is not None and not np.isnan(ex) and ex <= EXTRAP_MAX:
                        any_u = True
                        lines.append(f"| {r['task']} | {name} | {u} | {r[k]:.2f} | [{r.get(k + '_lo', np.nan):.2f}, "
                                     f"{r.get(k + '_hi', np.nan):.2f}] | {10 ** r[k]:,.0f}x |")
        if not any_u:
            lines.append("| (none) | | | | | |")
        lines += ["", "## Fitted law at half-way accuracy (all tasks, extrapolations flagged)", ""]
    cols = ["task", "knowledge", "floor", "ceiling", "Delta_total", "Delta_total_lo", "Delta_total_hi", "extrap_total",
            "delta_total", "Delta_total_lora", "Delta_total_k5", "Delta_infer", "Delta_adapt", "Delta_head"]
    lines.append(md_table(df[[c for c in cols if c in df]].round(2)))
    lines += ["", f"extrap_total: decades by which a half-way point lies outside the measured sizes; rows above "
                  f"{EXTRAP_MAX} are extrapolations and are left out of the tests below (quote their matched ratios, "
                  "usually lower bounds, instead)."]
    if "Delta_total" not in df:
        (out / "cross_task.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    bound = df.get("bound_total", pd.Series(False, index=df.index)).fillna(True).astype(bool)
    at_bound = df[df["Delta_total"].notna() & bound].task.tolist()
    ok = df[df["Delta_total"].notna() & ~bound]
    if "extrap_total" in ok:
        left_out = ok[ok.extrap_total > EXTRAP_MAX].task.tolist()
        ok = ok[ok.extrap_total <= EXTRAP_MAX]
        lines += [f"Tasks with a measured Delta_total: {', '.join(ok.task) or 'none'}. Left out of the tests: "
                  f"extrapolated {', '.join(left_out) or 'none'}; a fit at a bound {', '.join(at_bound) or 'none'}."]
    # H0: the same Delta for every task. Inverse-variance weighted chi-square using bootstrap variances.
    var = {t: np.nanvar(boots[t][1]["Delta_total"].astype(float)) for t in ok.task}
    if len(ok) >= 2:
        w = np.array([1 / max(var[t], 1e-6) for t in ok.task])
        D = ok.Delta_total.to_numpy(float)
        mean_w = (w * D).sum() / w.sum()
        Q = float((w * (D - mean_w) ** 2).sum())
        p = float(stats.chi2.sf(Q, len(D) - 1))
        lines += ["", f"H0 (same Delta for every task): Q = {Q:.1f} on {len(D) - 1} df, p = {p:.3g}."]
    # H1 within format (E2): BoolQ with vs without the passage, paired over the same questions.
    if {"boolq", "boolq_closed"} <= set(ok.task):
        diff = (boots["boolq"][1]["Delta_total"].to_numpy(float)
                - boots["boolq_closed"][1]["Delta_total"].to_numpy(float))
        point = float(df.set_index("task").loc["boolq", "Delta_total"]
                      - df.set_index("task").loc["boolq_closed", "Delta_total"])
        lo, hi = np.nanpercentile(diff, [5, 95])
        lines += [f"H1 within BoolQ (passage given minus passage removed): {point:.2f} decades "
                  f"[90% CI {lo:.2f}, {hi:.2f}]; share of resamples <= 0: {np.nanmean(diff <= 0):.3f}.",
                  "  (paired: both tasks use the same questions, and the same seed and n give the same resamples)"]
    # H1 across tasks: leave-one-task-out prediction of Delta from the knowledge label vs the constant (H0) model.
    if len(ok) >= 3:
        err_law, err_h0 = [], []
        for t in ok.task:
            rest = ok[ok.task != t]
            same = rest[rest.knowledge == ok.set_index("task").loc[t, "knowledge"]]
            pred_law = same.Delta_total.mean() if len(same) else rest.Delta_total.mean()
            truth = ok.set_index("task").loc[t, "Delta_total"]
            err_law.append(abs(truth - pred_law))
            err_h0.append(abs(truth - rest.Delta_total.mean()))
        lines += [f"Leave-one-task-out error of Delta (decades): knowledge-label law {np.mean(err_law):.2f}, "
                  f"constant (H0) {np.mean(err_h0):.2f}  (lower is better; n = {len(ok)} tasks)."]
    # H3: decision horizon (E3) vs shrinkage.
    hz = Path(horizon) if horizon else HERE.parent / "E3_decision_horizon" / "results" / "horizon_summary.csv"
    if hz.exists():
        h = pd.read_csv(hz).groupby("task")["h90_tokens"].median()
        common = [t for t in ok.task if t in h.index]
        if len(common) >= 3:
            rho, p = stats.spearmanr(h[common], ok.set_index("task").loc[common, "Delta_total"])
            lines += [f"H3: Spearman(decision horizon h90, Delta_total) = {rho:.2f} (p = {p:.3f}, n = {len(common)}); "
                      "H3 predicts a negative value."]
    (out / "cross_task.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    cfg = runner.load_config(HERE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--B", type=int, default=500)
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--horizon", default=None, help="E3 horizon_summary.csv for the H3 test (default: E3/results)")
    a = ap.parse_args(argv)
    res = Path(a.results)
    tasks = a.tasks or sorted(set(pd.read_csv(res / "prompt_summary.csv").task))
    rows, matched, jevs, boots = [], [], [], {}
    for t in tasks:
        r = analyze_task(res, t, cfg, a.B)
        if r is None:
            continue
        rows.append(r[0])
        matched.append(r[1])
        jevs.append(r[2])
        boots[t] = r[3]
        print(f"[analyze] {t}: done -> {res / 'analysis' / f'summary_{t}.md'}")
    if not rows:
        return
    out = res / "analysis"
    out.mkdir(exist_ok=True)
    # merge with tasks analysed earlier, so analysing one task at a time keeps the others
    for name, new in (("law_fits.csv", pd.DataFrame(rows)), ("matched_ratios.csv", pd.concat(matched)),
                      ("jev_effective_size.csv", pd.concat(jevs) if any(len(j) for j in jevs) else pd.DataFrame())):
        f = out / name
        if f.exists() and len(new):
            old = pd.read_csv(f)
            new = pd.concat([old[~old.task.isin(new.task.unique())], new], ignore_index=True)
        new.to_csv(f, index=False)
    cross_task(res, rows, boots, a.horizon, pd.concat(matched, ignore_index=True))


if __name__ == "__main__":
    main()
