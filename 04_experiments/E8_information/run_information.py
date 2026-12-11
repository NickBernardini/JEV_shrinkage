"""E8: the shrinkage study in bits. Uses only the predictions E1 already saved; no model is run.

For every model of every family (prompted zero-/5-shot, probes, fine-tuned, best decision model) and every task,
on E1's test items (definitions in shrinklab/info.py):
  * H(Y): the Shannon entropy of the answers (per question type for Jev's tasks), and H_floor: the cross-entropy of
    the answer frequencies learned on the training items, i.e. what is left to know after ignoring the input;
  * CE and usable information I = H_floor - CE (bits per decision): raw, after a cross-fitted temperature, and for
    prompted models also after a cross-fitted temperature plus per-answer bias ("bias-corrected": the most any
    per-answer correction could do for prompting, fitted on labelled test halves);
  * format bits of prompted models: -log2 of the probability they put on the answer words at all;
  * information-matched shrink ratios: the prompted size that extracts as many bits as each decision model, with the
    E1 noise rule translated to bits (a decision model counts only if its I clears 0 by 2 standard errors and 10% of
    H_floor; a lower bound only if it beats the best prompted model by 2 standard errors of the paired difference),
    for each prompted family, and the conservative ratio (the smaller of the two families);
  * complementarity: what the best prompted model adds to each decision model when their probabilities are pooled,
    and the reverse (bits, paired-bootstrap 90% intervals);
  * BoolQ: the bits that come from the passage (CE without the passage - CE with it, same questions and model);
  * the output channel of every model: bits per generated token vs per decision, coefficients of each output layer.

Run from the project root (after E1's analyze.py):
  python 04_experiments/E8_information/run_information.py \
      --results 04_experiments/E1_student_ladder/results_cluster 04_experiments/E1_student_ladder/results_cluster_qwen
Writes 04_experiments/E8_information/results_<ladder>/{info_models.csv, info_matched.csv, info_complement.csv,
info_passage.csv, output_channel.csv, summary.md}.

The functions marked E1 HOOK are the only places that know E1's file formats.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "04_experiments" / "E1_student_ladder"))
from shrinklab import info  # noqa: E402

PROMPTED = ("prompt", "prompt_k5")
DECISION = ("decision_best", "finetune", "probe_best", "probe_full")
NOISE_SHARE = 0.10  # share of the room (0 .. H_floor bits) a decision model must clear, as E1's accuracy rule


# ---------------------------------------------------------------------------------------------------------------
# E1 HOOKS

def e1_points(results, task):
    """{family: DataFrame(model, log10N, acc, pred)} with E1's sizes (x_total) and prediction files."""
    from analyze import family_points
    out = {}
    for f, d in family_points(results, task).items():
        d = d.copy()
        d["log10N"] = np.log10(d.x_total.astype(float))
        out[f] = d
    return out


def e1_items(task, split):
    """DataFrame(uid, label, group, n_opts) of one split, the same fixed-seed items as E1 (config.json n_train /
    n_test, seed); group = question type (Jev's tasks) else None; n_opts = options of the question (typed_all)."""
    from shrinklab import data, runner
    cfg = runner.load_config(ROOT / "04_experiments" / "E1_student_ladder")
    rows = data.load_task(task, split, cfg[f"n_{split}"], cfg["seed"])
    return pd.DataFrame(dict(uid=[str(r["uid"]) for r in rows], label=[int(r["label"]) for r in rows],
                             group=[r.get("qname") for r in rows], n_opts=[r.get("n_options") for r in rows]))


def e1_k(task):
    from shrinklab import data
    return data.n_classes(task)


def load_pred(path):
    """(uids, labels, scores) of one saved prediction file; scores are logits/log-probabilities (n, K)."""
    z = np.load(path, allow_pickle=True)
    s = z["logits"] if "logits" in z.files else info.logits_from_probs(z["probs"])
    return np.asarray(z["uids"]).astype(str), np.asarray(z["labels"], int), np.asarray(s, float)


def e1_sizes(results):
    """DataFrame(model, params_total, params_input_embedding, d_model, tied) of every model of the ladder."""
    return pd.read_csv(Path(results) / "prompt_summary.csv").drop_duplicates("model")


# ---------------------------------------------------------------------------------------------------------------
# One task

def floor_items(task, uids, labels, k):
    """Per-item floor cross-entropy (bits) on the test items, the options each item has, its question type, and the
    empirical answer entropy H(Y) (or H(Y | type)). The floor uses answer frequencies of the TRAINING items."""
    tr = e1_items(task, "train")
    te = e1_items(task, "test").set_index("uid").loc[list(uids)]
    if not np.array_equal(te.label.to_numpy(), labels):
        raise ValueError(f"{task}: saved labels differ from the data")
    typed = te.group.notna().all() and tr.group.notna().all()
    nopt = te.n_opts.to_numpy(int) if te.n_opts.notna().all() and te.n_opts.nunique() > 1 else None
    lp = info.floor_logp(tr.label.to_numpy(), labels, k, tr.group.to_numpy() if typed else None,
                         te.group.to_numpy() if typed else None, n_opts_test=nopt)
    h_y = info.entropy_bits(labels, k, te.group.to_numpy() if typed else None)
    return info.item_ce_bits(lp, labels), nopt, h_y


def analyse_task(results, task, ladder):
    fam = e1_points(results, task)
    k = e1_k(task)
    first = next(iter(fam.values()))
    uids, labels, _ = load_pred(first.pred.iloc[0])
    h_items, nopt, h_y = floor_items(task, uids, labels, k)
    rows, store = [], {}
    for f, pts in fam.items():
        modes = ("none", "temperature", "affine") if f in PROMPTED else ("none", "temperature")
        for r in pts.itertuples():
            u, y, z = load_pred(r.pred)
            if not (np.array_equal(u, uids) and np.array_equal(y, labels)):
                raise ValueError(f"{r.pred}: different test items or order")
            out, it = info.model_information(z, y, h_items, n_opts=nopt, modes=modes)
            fmt = dict(answer_mass=np.nan, format_bits=np.nan)
            if f in PROMPTED and info.looks_like_logprobs(z):
                mass, fb = info.answer_mass(info.mask_options(z, nopt))
                fmt = dict(answer_mass=float(mass.mean()), format_bits=float(fb.mean()))
            rows.append(dict(ladder=ladder, task=task, family=f, model=r.model, log10N=float(r.log10N),
                             acc=float(r.acc), h_y_bits=h_y, **out, **fmt))
            store[(f, r.model)] = dict(info=it, z=z)
    return pd.DataFrame(rows), store, dict(uids=uids, labels=labels, h_items=h_items, nopt=nopt, k=k)


def matched(df, store, task, ladder, gen_tag="temp", dec_tag="temp"):
    """Information-matched ratios for every (prompted family, decision family) pair, with the noise rule."""
    from shrinklab import curves
    out = []
    h = float(df.h_floor_bits.iloc[0])
    n = len(next(iter(store.values()))["info"]["temp"])
    for g in PROMPTED:
        gen = df[df.family == g].sort_values("log10N")
        if len(gen) < 2:
            continue
        gi = f"info_bits_{gen_tag}"
        best_g = gen.loc[gen[gi].idxmax()]
        for d in DECISION:
            dec = df[df.family == d].sort_values("log10N")
            if not len(dec):
                continue
            m = pd.DataFrame(curves.matched_ratios(gen.log10N.to_numpy(), gen[gi].to_numpy(),
                                                   dec.log10N.to_numpy(), dec[f"info_bits_{dec_tag}"].to_numpy()))
            m = m.rename(columns={"dec_acc": "dec_bits"})
            m.insert(0, "decision_log10N", dec.log10N.to_numpy())
            m.insert(0, "decision_model", dec.model.to_numpy())
            m.insert(0, "decision_family", d)
            m.insert(0, "general_family", g)
            m.insert(0, "general_calibration", gen_tag)
            ok = []
            for r in m.itertuples():
                di = store[(d, r.decision_model)]["info"][dec_tag]
                clears = r.dec_bits >= 2 * di.std(ddof=1) / np.sqrt(n) and r.dec_bits >= NOISE_SHARE * h
                if r.bound == ">":
                    diff = di - store[(g, best_g.model)]["info"][gen_tag]
                    clears = clears and diff.mean() >= 2 * diff.std(ddof=1) / np.sqrt(n)
                ok.append(bool(clears))
            m["above_noise"] = ok
            out.append(m)
    m = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if len(m):
        m.insert(0, "task", task)
        m.insert(0, "ladder", ladder)
    return m


def conservative(mt):
    """For each decision model: the smaller ratio over the two prompted families (E1's convention). A measured
    ratio beats a lower bound only if it is smaller; a lower bound stands only if both families give lower bounds."""
    rows = []
    keys = ["ladder", "task", "general_calibration", "decision_family", "decision_model", "decision_log10N"]
    for key, g in mt[mt.above_noise].groupby(keys):
        if g.general_family.nunique() < 2:  # the noise rule must hold against both families
            continue
        r = g.loc[g.log10R.idxmin()]
        rows.append(dict(zip(keys, key), dec_bits=r.dec_bits, log10R=r.log10R, R=10 ** r.log10R,
                         bound=r.bound, family=r.general_family))
    return pd.DataFrame(rows)


def complement_table(df, store, meta, task, ladder):
    """Pool each best decision model with the most informative prompted model (bias-corrected bits)."""
    pr = df[df.family.isin(PROMPTED)]
    if not len(pr) or not (df.family == "decision_best").any():
        return pd.DataFrame()
    gp = pr.loc[pr.info_bits_bias_temp.idxmax()]
    zg = store[(gp.family, gp.model)]["z"]
    rows = []
    for r in df[df.family == "decision_best"].sort_values("log10N").itertuples():
        c = info.complementarity(store[("decision_best", r.model)]["z"], zg, meta["labels"], meta["h_items"],
                                 n_opts=meta["nopt"])
        rows.append(dict(ladder=ladder, task=task, decision_model=r.model, decision_log10N=r.log10N,
                         prompted_model=f"{gp.family}:{gp.model}", prompted_log10N=gp.log10N, **c))
    return pd.DataFrame(rows)


def passage_bits(open_, closed, ladder):
    """Bits the BoolQ passage supplies: CE(no passage) - CE(passage) = I(passage) - I(no passage) when both floors are
    the same; items are matched by uid, so only questions present in both versions count."""
    (df_o, st_o, me_o), (df_c, st_c, me_c) = open_, closed
    common, io, ic = np.intersect1d(me_o["uids"], me_c["uids"], return_indices=True)
    rows = []
    for f in ("decision_best", "prompt", "prompt_k5"):
        a = df_o[df_o.family == f].set_index("model")
        b = df_c[df_c.family == f].set_index("model")
        for mdl in a.index.intersection(b.index):
            d = st_o[(f, mdl)]["info"]["temp"][io] - st_c[(f, mdl)]["info"]["temp"][ic]
            d = d - (me_o["h_items"][io] - me_c["h_items"][ic])  # same floor: this term is ~0
            m, lo, hi = info.paired_bootstrap(d)
            rows.append(dict(ladder=ladder, family=f, model=mdl, log10N=a.loc[mdl, "log10N"], n_items=len(common),
                             bits_with_passage=a.loc[mdl, "info_bits_temp"],
                             bits_without_passage=b.loc[mdl, "info_bits_temp"],
                             passage_bits=m, passage_bits_lo=lo, passage_bits_hi=hi))
    return pd.DataFrame(rows)


def output_channel_table(results, ladder):
    rows = []
    for r in e1_sizes(results).itertuples():
        vocab = int(round(r.params_input_embedding / r.d_model))
        for k in (2, 3, 4, 5):
            c = info.output_channel(vocab, int(r.d_model), k, bool(getattr(r, "tied", False)))
            rows.append(dict(ladder=ladder, model=r.model, params_total=int(r.params_total), vocab=vocab,
                             d_model=int(r.d_model), k=k, word_layer_share=c["word_layer_coeffs"] / r.params_total,
                             **c))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--out", default=None, help="output folder (default results_<ladder>); one --results only")
    ap.add_argument("--ladder", default=None, help="ladder label (default: from the folder name)")
    a = ap.parse_args(argv)
    for res in a.results:
        res = Path(res)
        ladder = a.ladder or ("qwen" if "qwen" in res.name else "pythia")
        out = Path(a.out) if a.out else HERE / f"results_{ladder}"
        out.mkdir(parents=True, exist_ok=True)
        out.mkdir(exist_ok=True)
        tasks = a.tasks or sorted(set(pd.read_csv(res / "prompt_summary.csv").task))
        rows, mts, comps, per_task = [], [], [], {}
        for t in tasks:
            df, store, meta = analyse_task(res, t, ladder)
            per_task[t] = (df, store, meta)
            rows.append(df)
            for gt in ("temp", "bias_temp"):
                mts.append(matched(df, store, t, ladder, gen_tag=gt))
            comps.append(complement_table(df, store, meta, t, ladder))
            pr = df[df.family.isin(PROMPTED)]
            print(f"[E8] {ladder} {t}: H(Y) {df.h_y_bits.iloc[0]:.3f}, H_floor {df.h_floor_bits.iloc[0]:.3f} bits; "
                  f"best decision {df[df.family == 'decision_best'].info_bits_temp.max():.3f}; best prompted "
                  f"{pr.info_bits_temp.max():.3f} ({pr.info_bits_bias_temp.max():.3f} bias-corrected)")
        models = pd.concat(rows, ignore_index=True)
        models.to_csv(out / "info_models.csv", index=False)
        mt = pd.concat([m for m in mts if len(m)], ignore_index=True)
        mt.to_csv(out / "info_matched.csv", index=False)
        cons = conservative(mt)
        cons.to_csv(out / "info_matched_conservative.csv", index=False)
        comp = pd.concat([c for c in comps if len(c)], ignore_index=True) if any(len(c) for c in comps) else None
        if comp is not None:
            comp.to_csv(out / "info_complement.csv", index=False)
        pas = None
        if {"boolq", "boolq_closed"} <= set(per_task):
            pas = passage_bits(per_task["boolq"], per_task["boolq_closed"], ladder)
            pas.to_csv(out / "info_passage.csv", index=False)
        oc = output_channel_table(res, ladder)
        oc.to_csv(out / "output_channel.csv", index=False)
        write_summary(out, ladder, models, cons, comp, pas, oc)


def write_summary(out, ladder, models, cons, comp, pas, oc):
    L = [f"# E8 information, {ladder}", "",
         "Bits per decision on E1's test items. H(Y): entropy of the answers. H_floor: cross-entropy of the training "
         "answer frequencies (what is left after ignoring the input). I = H_floor - CE: usable information, after a "
         "cross-fitted temperature; 'bias-corr.' adds a cross-fitted per-answer bias (prompted models only).", "",
         "| task | H(Y) | H_floor | best prompted I raw / temp / bias-corr. | best decision I | decision share of "
         "H_floor | format bits of the largest prompted (0-shot) |", "|---|---|---|---|---|---|---|"]
    for t, g in models.groupby("task"):
        pr = g[g.family.isin(PROMPTED)]
        de = g[g.family == "decision_best"]
        p0 = g[g.family == "prompt"]
        fb = p0.loc[p0.log10N.idxmax(), "format_bits"] if len(p0) else np.nan
        L.append(f"| {t} | {g.h_y_bits.iloc[0]:.3f} | {g.h_floor_bits.iloc[0]:.3f} | {pr.info_bits_raw.max():.3f} / "
                 f"{pr.info_bits_temp.max():.3f} / {pr.info_bits_bias_temp.max():.3f} | {de.info_bits_temp.max():.3f} "
                 f"| {de.info_share_temp.max():.2f} | {fb:.2f} |")
    L += ["", "## Information-matched shrink ratios, best decision models (conservative: smaller of 0- and 5-shot)", "",
          "| task | prompted calibration | decision model (bits) -> R |", "|---|---|---|"]
    if len(cons):
        keep = (cons.decision_family == "decision_best") & ~((cons.bound == ">") & (cons.log10R <= 0))
        for (t, gc), s in cons[keep].sort_values("decision_log10N").groupby(["task", "general_calibration"]):
            cells = ", ".join(f"{r.decision_model.split('/')[-1]} ({r.dec_bits:.2f}) {'>' if r.bound == '>' else ''}"
                              f"{r.R:.3g}x" for r in s.itertuples())
            L.append(f"| {t} | {gc} | {cells} |")
    if comp is not None and len(comp):
        L += ["", "## What the most informative prompted model adds to each best decision model (bits, 90% interval)",
              "", "| task | decision model | prompted model | adds to decision | decision adds to prompted |",
              "|---|---|---|---|---|"]
        for r in comp.itertuples():
            L.append(f"| {r.task} | {r.decision_model.split('/')[-1]} | {r.prompted_model.split('/')[-1]} | "
                     f"{r.b_adds_to_a:.3f} [{r.b_adds_to_a_lo:.3f}, {r.b_adds_to_a_hi:.3f}] | "
                     f"{r.a_adds_to_b:.3f} [{r.a_adds_to_b_lo:.3f}, {r.a_adds_to_b_hi:.3f}] |")
    if pas is not None and len(pas):
        L += ["", "## Bits from the BoolQ passage (CE without - CE with the passage; 90% interval)", "",
              "| family | model | with passage | without | from the passage |", "|---|---|---|---|---|"]
        for r in pas.itertuples():
            L.append(f"| {r.family} | {r.model.split('/')[-1]} | {r.bits_with_passage:.3f} | "
                     f"{r.bits_without_passage:.3f} | {r.passage_bits:.3f} [{r.passage_bits_lo:.3f}, "
                     f"{r.passage_bits_hi:.3f}] |")
    o2 = oc[oc.k == 2].sort_values("params_total")
    L += ["", "## Output channel (K = 2)", "", "| model | vocabulary | bits per token | word-layer coefficients | "
          "share of the model | 2-way head coefficients |", "|---|---|---|---|---|---|"]
    for r in o2.itertuples():
        L.append(f"| {r.model.split('/')[-1]} | {r.vocab} | {r.bits_per_token:.1f} | {r.word_layer_coeffs:,} | "
                 f"{r.word_layer_share:.1%} | {r.head_coeffs:,} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
