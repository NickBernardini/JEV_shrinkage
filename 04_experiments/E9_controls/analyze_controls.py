"""E9 analysis: the two controls, read with E1's own analysis (analyze.py) and E8's information measures.

1. Instruction-tuned prompting. results_merged_instruct/ holds the Qwen2.5-Instruct prompted curves (zero- and
   5-shot) next to E1's Qwen2.5 decision models (probes, fine-tuned; same test items), so analyze.py reads it like
   any E1 folder and its matched ratios carry E1's noise rule. Compared with E1's ratios against base prompting.
2. Generative fine-tuning. results_merged_gen_<ladder>/ holds E1's prompted curves with the generatively fine-tuned
   language models as the only decision family (size = the whole language model). Plus a paired comparison with
   E1's decision models built from the same base model on the same items: accuracy and usable-information
   differences with 90% paired-bootstrap intervals, and the format bits before and after fine-tuning.
Ratios use the report's conservative convention: the smaller of the zero- and 5-shot ratios, kept only if the
decision model clears the noise against both.

Run from the project root (after merge_results.py on the E9 folders):
  python 04_experiments/E9_controls/analyze_controls.py
Writes 04_experiments/E9_controls/analysis/{summary.md, gen_vs_decision.csv, ratios_instruct.csv, ratios_gen.csv}.
"""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E1 = ROOT / "04_experiments" / "E1_student_ladder"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(E1))
sys.path.insert(0, str(ROOT / "04_experiments" / "E8_information"))
from shrinklab import data, info, runner  # noqa: E402
import analyze as A  # noqa: E402
import run_information as E8  # noqa: E402

OUT = HERE / "analysis"
E1DIR = dict(pythia=E1 / "results_cluster", qwen=E1 / "results_cluster_qwen")
GENDIR = dict(pythia=HERE / "results_cluster_gen", qwen=HERE / "results_cluster_gen_qwen")
short = lambda m: m.split("/")[-1].replace("-Instruct", "")  # noqa: E731


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.exists():
        shutil.rmtree(dst)
    os.symlink(Path(src).resolve(), dst)


def build_instruct():
    out = HERE / "results_merged_instruct"
    out.mkdir(exist_ok=True)
    q, ins = E1DIR["qwen"], HERE / "results_cluster_instruct"
    shutil.copy(ins / "prompt_summary.csv", out / "prompt_summary.csv")
    for f in ("probe_summary.csv", "finetune_summary.csv"):
        shutil.copy(q / f, out / f)
    link(ins / "preds" / "prompt", out / "preds" / "prompt")
    for fam in ("probe", "finetune"):
        link(q / "preds" / fam, out / "preds" / fam)
    return out


def build_gen(ladder):
    out = HERE / f"results_merged_gen_{ladder}"
    out.mkdir(exist_ok=True)
    shutil.copy(E1DIR[ladder] / "prompt_summary.csv", out / "prompt_summary.csv")
    g = pd.read_csv(GENDIR[ladder] / "finetune_gen_summary.csv").assign(family="finetune", lora_r=0)
    g.to_csv(out / "finetune_summary.csv", index=False)  # size column `params` = the whole language model
    link(E1DIR[ladder] / "preds" / "prompt", out / "preds" / "prompt")
    link(GENDIR[ladder] / "preds" / "finetune_gen", out / "preds" / "finetune")
    return out


def conservative(mr, decision_family):
    """Per decision model: the smaller ratio of zero- and 5-shot prompting, if above the noise against both."""
    m = mr[(mr.decision_family == decision_family)]
    rows = []
    for (t, dm), g in m.groupby(["task", "decision_model"]):
        if g.general_family.nunique() < 2 or not g.above_noise.astype(bool).all():
            continue
        r = g.loc[g.log10R.idxmin()]
        rows.append(dict(task=t, decision_model=dm, dec_log10N=r.dec_log10N, dec_acc=r.dec_acc,
                         R=10 ** r.log10R, bound=r.bound, against=r.general_family))
    return pd.DataFrame(rows)


def fmt_ratios(c):
    if not len(c):
        return "–"
    return ", ".join(f"{short(r.decision_model)} {'>' if r.bound == '>' else ''}{r.R:.3g}x ({r.dec_acc:.3f})"
                     for r in c.sort_values("dec_log10N").itertuples())


def paired_gen_vs_decision(ladder):
    g = pd.read_csv(GENDIR[ladder] / "finetune_gen_summary.csv").drop_duplicates(["task", "model"], keep="last")
    rows = []
    for r in g.itertuples():
        pg = GENDIR[ladder] / "preds" / "finetune_gen" / r.task / f"{runner.safe(r.model)}.npz"
        pdec = E1DIR[ladder] / "preds" / "finetune" / r.task / f"{runner.safe(r.model)}.npz"
        pp = E1DIR[ladder] / "preds" / "prompt" / r.task / f"{runner.safe(r.model)}.npz"
        if not (pg.exists() and pdec.exists()):
            continue
        ug, yg, zg = E8.load_pred(pg)
        ud, yd, zd = E8.load_pred(pdec)
        if not (np.array_equal(ug, ud) and np.array_equal(yg, yd)):
            raise ValueError(f"{r.task} {r.model}: different test items")
        k = data.n_classes(r.task)
        h_items, nopt, _ = E8.floor_items(r.task, ug, yg, k)
        ig = info.model_information(zg, yg, h_items, n_opts=nopt, modes=("temperature",))
        idc = info.model_information(zd, yd, h_items, n_opts=nopt, modes=("temperature",))
        cg = (info.mask_options(zg, nopt).argmax(1) == yg).astype(float)
        cd = (info.mask_options(zd, nopt).argmax(1) == yd).astype(float)
        dacc, lo, hi = info.paired_bootstrap(cg - cd)
        dbit, blo, bhi = info.paired_bootstrap(ig[1]["temp"] - idc[1]["temp"])
        fb_gen = info.answer_mass(info.mask_options(zg, nopt))[1].mean() if info.looks_like_logprobs(zg) else np.nan
        fb_prompt = np.nan
        if pp.exists():
            _, _, zp = E8.load_pred(pp)
            fb_prompt = info.answer_mass(info.mask_options(zp, nopt))[1].mean()
        rows.append(dict(ladder=ladder, task=r.task, model=r.model, params_gen=int(r.params), acc_gen=cg.mean(),
                         acc_dec=cd.mean(), acc_diff=dacc, acc_diff_lo=lo, acc_diff_hi=hi,
                         bits_gen=ig[0]["info_bits_temp"], bits_dec=idc[0]["info_bits_temp"], bits_diff=dbit,
                         bits_diff_lo=blo, bits_diff_hi=bhi, format_bits_prompted=fb_prompt,
                         format_bits_after_ft=fb_gen, lr=r.lr))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    # 1. instruction-tuned prompting vs E1's Qwen2.5 decision models
    mi = build_instruct()
    A.main(["--results", str(mi), "--B", "200"])
    ri = conservative(pd.read_csv(mi / "analysis" / "matched_ratios.csv"), "decision_best")
    rb = conservative(pd.read_csv(E1DIR["qwen"] / "analysis" / "matched_ratios.csv"), "decision_best")
    ri.assign(prompting="instruct").to_csv(OUT / "ratios_instruct.csv", index=False)
    # 2. generative fine-tuning as the decision family
    rg, rf = [], []
    for ladder in ("pythia", "qwen"):
        mg = build_gen(ladder)
        A.main(["--results", str(mg), "--B", "200"])
        rg.append(conservative(pd.read_csv(mg / "analysis" / "matched_ratios.csv"), "finetune").assign(ladder=ladder))
        rf.append(conservative(pd.read_csv(E1DIR[ladder] / "analysis" / "matched_ratios.csv"), "finetune")
                  .assign(ladder=ladder))
    rg, rf = pd.concat(rg, ignore_index=True), pd.concat(rf, ignore_index=True)
    rg.to_csv(OUT / "ratios_gen.csv", index=False)
    pv = pd.concat([paired_gen_vs_decision(l) for l in ("pythia", "qwen")], ignore_index=True)
    pv.to_csv(OUT / "gen_vs_decision.csv", index=False)
    write_summary(ri, rb, rg, rf, pv)


def write_summary(ri, rb, rg, rf, pv):
    L = ["# E9 controls", "",
         "Shrink ratios use the conservative convention (smaller of zero- and 5-shot, above the noise against both).",
         "", "## 1. Instruction-tuned vs base prompting: ratios for E1's best Qwen2.5 decision models", "",
         "| task | against base prompting | against instruction-tuned prompting |", "|---|---|---|"]
    for t in sorted(set(rb.task) | set(ri.task)):
        L.append(f"| {t} | {fmt_ratios(rb[rb.task == t])} | {fmt_ratios(ri[ri.task == t])} |")
    L += ["", "## 2. Generative fine-tuning (whole language model) vs E1's decision models (K-way head)", "",
          "Accuracy and bits differences: generative minus decision, same base model and items (90% interval).", "",
          "| ladder | task | model | acc gen | acc dec | difference | bits gen | bits dec | format bits prompted -> "
          "fine-tuned |", "|---|---|---|---|---|---|---|---|---|"]
    for r in pv.sort_values(["ladder", "task", "params_gen"]).itertuples():
        L.append(f"| {r.ladder} | {r.task} | {short(r.model)} | {r.acc_gen:.3f} | {r.acc_dec:.3f} | "
                 f"{r.acc_diff:+.3f} [{r.acc_diff_lo:+.3f}, {r.acc_diff_hi:+.3f}] | {r.bits_gen:.3f} | "
                 f"{r.bits_dec:.3f} | {r.format_bits_prompted:.2f} -> {r.format_bits_after_ft:.3f} |")
    L += ["", "Ratios (fine-tuned families only, sizes 70M-1.4B / 0.5B-1.5B):", "",
          "| ladder | task | generative fine-tuning (size = whole model) | decision fine-tuning (K-way head) |",
          "|---|---|---|---|"]
    for (lad, t), _ in pv.groupby(["ladder", "task"]):
        a = rg[(rg.ladder == lad) & (rg.task == t)]
        b = rf[(rf.ladder == lad) & (rf.task == t)]
        L.append(f"| {lad} | {t} | {fmt_ratios(a)} | {fmt_ratios(b)} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
