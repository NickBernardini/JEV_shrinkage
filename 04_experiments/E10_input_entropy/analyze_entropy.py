"""E10 analysis: how much Shannon information the test inputs carry, against how much the decision needs.

Reads every part folder of run_input_entropy.py (<results>/parts/*/ or <results> itself) and E8's tables, and writes
to <out>/:
  e10_bits_by_model.csv   every model and task: bits per input (mean, SE, 90% bootstrap interval), per character,
                          per UTF-8 byte, per token
  e10_bound.csv           per task: the tightest upper bound on H(X) (the model with the fewest bits per input),
                          next to H(Y) and the lower bound on I(X;Y) from E8, and their ratio
  e10_length_curve.csv    per task and family (its best model): bits per character of the first c characters of
                          the main field, and bits of the t-th token, for the inputs at least that long
  summary.md              the tables in words
  fig_e10_scaling.pdf, fig_e10_length.pdf

  python 04_experiments/E10_input_entropy/analyze_entropy.py --results <dir> [--tables 06_results/tables] [--out ...]
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TASKS = ["imdb", "ag_news", "boolq", "boolq_closed", "anli", "mmlu", "typed_noul", "typed_all"]
NAME = dict(imdb="IMDB", ag_news="AG News", boolq="BoolQ", boolq_closed="BoolQ, no passage", anli="ANLI",
            mmlu="MMLU", typed_noul="Jev yes/no", typed_all="Jev, all")
MAIN = dict(imdb="review", ag_news="article", boolq="passage", boolq_closed="question", anli="premise",
            mmlu="question", typed_noul="case", typed_all="case")
CHARS = (8, 16, 32, 64, 128, 256, 512, 1024, 1536)
B = 2000


def ladder_of(model):
    return "qwen25" if "qwen" in model.lower() else "pythia"


def short(model):
    return model.split("/")[-1].replace("pythia-", "Pythia-").replace("Qwen2.5-", "Qwen2.5-")


def load(results_dirs):
    """Summaries and per-input files of every results folder. Each folder holds one convention for what precedes
    the prompt ('start': eos or none; summaries written before the option existed are eos)."""
    summ, preds = [], {}
    for results in results_dirs:
        parts = sorted(glob.glob(str(Path(results) / "parts" / "*"))) or [str(results)]
        for p in parts:
            f = Path(p) / "entropy_summary.csv"
            if not f.exists():
                continue
            d = pd.read_csv(f)
            if "start" not in d.columns:
                d["start"] = "eos"
            summ.append(d)
            start = d["start"].iloc[0]
            for npz in glob.glob(str(Path(p) / "preds" / "entropy" / "*" / "*.npz")):
                preds[(Path(npz).parent.name, Path(npz).stem, start)] = npz
    s = pd.concat(summ).drop_duplicates(["task", "model", "start"], keep="last").reset_index(drop=True)
    s["ladder"] = s.model.map(ladder_of)
    return s, preds


def safe(model):
    return str(model).rstrip("/").replace("/", "__")


def boot_mean(x, rng):
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return np.percentile(m, [5, 95])


def decision_bits(tables):
    """H(Y) and the lower bound on I(X;Y) per task from E8: H(Y) - CE of the most informative model (E8 decision or
    prompted model with its answer preference removed, either family)."""
    rows = {}
    for f in ("e8_pythia_info_models.csv", "e8_qwen_info_models.csv"):
        path = Path(tables) / f
        if not path.exists():
            continue
        m = pd.read_csv(path)
        for _, r in m.iterrows():
            if r.family == "decision_best":
                info = r.info_bits_temp
            elif r.family in ("prompt", "prompt_k5"):
                info = r.info_bits_bias_temp
            else:
                continue
            lb = r.h_y_bits - (r.h_floor_bits - info)
            if r.task not in rows or lb > rows[r.task]["I_lower"]:
                rows[r.task] = dict(H_Y=r.h_y_bits, I_lower=lb, I_model=f"{r.model.split('/')[-1]} ({r.family})")
    return rows


def length_curves(npz_path):
    z = np.load(npz_path)
    ptr, mb, me, mc = z["main_ptr"], z["main_bits"], z["main_ends"], z["main_chars"]
    by_char, by_tok = [], []
    for c in CHARS:
        vals = []
        for i in range(len(ptr) - 1):
            if mc[i] < c:
                continue
            b, e = mb[ptr[i]:ptr[i + 1]], me[ptr[i]:ptr[i + 1]]
            # bits of the tokens that end within the first c characters, plus the share of the token that crosses c
            full = b[e <= c].sum()
            nxt = np.flatnonzero(e > c)
            if len(nxt):
                j = nxt[0]
                start = e[j - 1] if j > 0 else 0
                full += b[j] * (c - start) / max(1, e[j] - start)
            vals.append(full / c)
        by_char.append((c, len(vals), float(np.mean(vals)) if vals else np.nan))
    lens = np.diff(ptr)
    for t in (1, 2, 4, 8, 16, 32, 64, 128, 256, 384):
        sel = np.flatnonzero(lens >= t)
        if not len(sel):
            continue
        tok_t = np.array([mb[ptr[i] + t - 1] for i in sel])
        first_t = np.array([mb[ptr[i]:ptr[i] + t].mean() for i in sel])
        by_tok.append((t, len(sel), float(tok_t.mean()), float(first_t.mean())))
    return by_char, by_tok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", required=True,
                    help="one or more results folders (e.g. results_cluster results_cluster_nostart)")
    ap.add_argument("--tables", default=str(ROOT / "06_results" / "tables"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_figures", action="store_true")
    args = ap.parse_args()
    out = Path(args.out or Path(args.results[0]) / "analysis")
    out.mkdir(parents=True, exist_ok=True)
    s_all, preds = load(args.results)
    # For each model and task keep the convention with the shorter code. Naming the choice costs one bit for the
    # whole task (not per input), so the result is still a valid code and an upper bound on H(X).
    conv = s_all.pivot_table(index=["task", "model"], columns="start", values="bits_per_input")
    s = s_all.loc[s_all.groupby(["task", "model"]).bits_per_input.idxmin()].reset_index(drop=True)
    rng = np.random.default_rng(0)

    # every model and task, with a bootstrap interval for the mean bits per input
    lo, hi = [], []
    for _, r in s.iterrows():
        z = np.load(preds[(r.task, safe(r.model), r.start)])
        a, b = boot_mean(z["bits"], rng)
        lo.append(a)
        hi.append(b)
    s["bits_per_input_lo"], s["bits_per_input_hi"] = lo, hi
    # Memorisation check. A model that has seen an input during training (Wikipedia passages, benchmark files) codes
    # it in far fewer bits than new text; if it saw the test items themselves, the average code length is no longer
    # an upper bound on H(X) for the task's distribution. Share of inputs whose main field costs < 0.1 bits per
    # character (near-verbatim recall; typical text costs 0.6-1.2), and the rate of the other fields.
    mem, other = [], []
    for _, r in s.iterrows():
        z = np.load(preds[(r.task, safe(r.model), r.start)])
        ptr, mb, mc = z["main_ptr"], z["main_bits"], z["main_chars"]
        cs = np.concatenate([[0.0], np.cumsum(mb)])
        main_sum = cs[ptr[1:]] - cs[ptr[:-1]]
        rate = np.where(mc > 0, main_sum / np.maximum(mc, 1), np.nan)
        mem.append(float(np.mean(rate[mc >= 50] < 0.1)) if (mc >= 50).any() else np.nan)
        oc = z["n_chars"] - mc
        other.append(float((z["bits"] - main_sum)[oc > 0].sum() / oc[oc > 0].sum()) if (oc > 0).any() else np.nan)
    s["share_recalled"], s["other_fields_bits_per_char"] = mem, other
    s = s.sort_values(["task", "ladder", "params_total"])
    cols = ["task", "ladder", "model", "start", "params_total", "n", "bits_per_input", "bits_per_input_se", "bits_per_input_lo",
            "bits_per_input_hi", "bits_per_char", "bits_per_byte", "bits_per_token", "tokens_per_input",
            "chars_per_input", "bytes_per_input", "share_recalled", "other_fields_bits_per_char"]
    s[cols].to_csv(out / "e10_bits_by_model.csv", index=False)
    conv.reset_index().to_csv(out / "e10_start_conventions.csv", index=False)

    dec = decision_bits(args.tables)
    bound, curves = [], []
    for t in [t for t in TASKS if t in set(s.task)]:
        g = s[s.task == t]
        best = g.loc[g.bits_per_input.idxmin()]
        row = dict(task=t, best_model=best.model, best_start=best.start, n=int(best.n), H_X_upper=best.bits_per_input,
                   H_X_lo=best.bits_per_input_lo, H_X_hi=best.bits_per_input_hi, bits_per_char=best.bits_per_char,
                   bits_per_byte=best.bits_per_byte, chars_per_input=best.chars_per_input)
        for lad in ("pythia", "qwen25"):
            gl = g[g.ladder == lad]
            if len(gl):
                bl = gl.loc[gl.bits_per_input.idxmin()]
                row[f"best_{lad}"] = bl.model
                row[f"H_X_{lad}"] = bl.bits_per_input
                row[f"bits_per_token_{lad}"] = bl.bits_per_token
                row[f"tokens_per_input_{lad}"] = bl.tokens_per_input
                by_char, by_tok = length_curves(preds[(t, safe(bl.model), bl.start)])
                for c, n, v in by_char:
                    curves.append(dict(task=t, ladder=lad, model=bl.model, unit="char", length=c, n=n,
                                       bits_per_char_first=v))
                for tt, n, v, vf in by_tok:
                    curves.append(dict(task=t, ladder=lad, model=bl.model, unit="token", length=tt, n=n,
                                       bits_token_t=v, bits_per_token_first=vf))
        if t in dec:
            row.update(dec[t])
            # indicative only: H(X) is an upper bound, H(Y) is exact and bounds I(X;Y) from above
            row["input_bits_per_answer_bit"] = row["H_X_upper"] / row["H_Y"]
        bound.append(row)
    bound = pd.DataFrame(bound)
    bound.to_csv(out / "e10_bound.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "e10_length_curve.csv", index=False)

    lines = ["# E10: Shannon information of the inputs (upper bounds on H(X), bits)", "",
             "| Task | H(X) <= bits per input [90%] | bits/char | best model | H(Y) | I(X;Y) >= | H(X) bound / H(Y) |",
             "|---|---|---|---|---|---|---|"]
    for _, r in bound.iterrows():
        lines.append(f"| {NAME[r.task]} | {r.H_X_upper:.0f} [{r.H_X_lo:.0f}, {r.H_X_hi:.0f}] | {r.bits_per_char:.3f} | "
                     f"{short(r.best_model)} | {r.get('H_Y', np.nan):.2f} | {r.get('I_lower', np.nan):.2f} | "
                     f"{r.get('input_bits_per_answer_bit', np.nan):,.0f} |")
    lines += ["", "Bits per character by model (upper bounds; smaller is tighter):", ""]
    piv = s.pivot_table(index="model", columns="task", values="bits_per_char")
    piv = piv.loc[s.drop_duplicates("model").sort_values(["ladder", "params_total"]).model]
    tcols = [t for t in TASKS if t in piv.columns]
    lines.append("| model | " + " | ".join(NAME[t] for t in tcols) + " |")
    lines.append("|---|" + "---|" * len(tcols))
    for m, r in piv.iterrows():
        lines.append(f"| {short(m)} | " + " | ".join(f"{r[t]:.3f}" for t in tcols) + " |")
    if {"eos", "none"} <= set(conv.columns):
        lines += ["", "What precedes the prompt: bits per input without anything minus with '<|endoftext|>' (negative: "
                  "starting without it codes shorter; the shorter one is used above):", ""]
        d = (conv["none"] - conv["eos"]).unstack("task")
        d = d.loc[[m for m in s.drop_duplicates("model").sort_values(["ladder", "params_total"]).model if m in d.index]]
        lines.append("| model | " + " | ".join(NAME[t] for t in tcols) + " |")
        lines.append("|---|" + "---|" * len(tcols))
        for m, r in d.iterrows():
            lines.append(f"| {short(m)} | " + " | ".join(f"{r[t]:+.1f}" for t in tcols) + " |")
    lines += ["", "Share of inputs whose main field the model codes at < 0.1 bits per character (near-verbatim recall):", ""]
    piv = s.pivot_table(index="model", columns="task", values="share_recalled")
    piv = piv.loc[s.drop_duplicates("model").sort_values(["ladder", "params_total"]).model]
    lines.append("| model | " + " | ".join(NAME[t] for t in tcols) + " |")
    lines.append("|---|" + "---|" * len(tcols))
    for m, r in piv.iterrows():
        lines.append(f"| {short(m)} | " + " | ".join(f"{r[t]:.3f}" for t in tcols) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 + len(bound)]))

    if not args.no_figures:
        figures(s, pd.DataFrame(curves), out)


def figures(s, curves, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#52514e",
                         "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "axes.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42})
    colors = dict(zip(TASKS, ["#2a78d6", "#eb6834", "#1baf7a", "#8fd3b6", "#eda100", "#9b59b6", "#d6336c",
                              "#7a2a3e"]))

    def clean(ax):
        ax.grid(axis="y", color="#e4e3df", lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, lad, title in zip(axes, ("pythia", "qwen25"), ("(a) Pythia", "(b) Qwen2.5")):
        g = s[s.ladder == lad]
        for t in TASKS:
            gt = g[g.task == t].sort_values("params_total")
            if len(gt):
                ax.plot(gt.params_total, gt.bits_per_char, marker="o", ms=2.5, lw=1.2, color=colors[t], label=NAME[t])
        ax.set_xscale("log")
        ax.set_xlabel("parameters (log scale)")
        ax.set_title(title, fontsize=8, loc="left")
        clean(ax)
    axes[0].set_ylabel("bits per character\n(upper bound on the entropy)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center right", fontsize=6.5, bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(rect=(0, 0, 0.83, 1))
    fig.savefig(out / "fig_e10_scaling.pdf")
    plt.close(fig)

    c = curves[(curves.unit == "char")]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, lad, title in zip(axes, ("pythia", "qwen25"), ("(a) best Pythia", "(b) best Qwen2.5")):
        g = c[c.ladder == lad]
        for t in TASKS:
            gt = g[(g.task == t) & (g.n >= 30)]
            if len(gt):
                ax.plot(gt.length, gt.bits_per_char_first, marker="o", ms=2.5, lw=1.2, color=colors[t],
                        label=f"{NAME[t]} ({MAIN[t]})")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("length t of the string (characters, log scale)")
        ax.set_title(title, fontsize=8, loc="left")
        clean(ax)
    axes[0].set_ylabel("bits per character\nof the first t characters")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center right", fontsize=6.5, bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout(rect=(0, 0, 0.8, 1))
    fig.savefig(out / "fig_e10_length.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
