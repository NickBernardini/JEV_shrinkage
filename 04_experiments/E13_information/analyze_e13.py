"""E11-E13 analysis (CPU only): reads every run that has finished and writes tables, figures and a summary.

  ~/Desktop/JEV/.venv/bin/python 04_experiments/E13_information/analyze_e13.py
Inputs: 04_experiments/E11_equal_training/results (single task + the prompted references in <ckpt>/_base) and
04_experiments/E12_cross_training/results (cross-trained and held-out runs), copied from the cluster.
Outputs: 04_experiments/E13_information/analysis/ (CSV tables, PNG/PDF figures, summary.md); the tables are also
copied to 06_results/tables/ under new names (e11_*, e12_*, e13_*), never over an existing file.

Definitions (same conventions as E1/E8):
  matched ratio   for every DM point, the LM size that reaches the same test accuracy on the LM's accuracy-vs-size
                  curve (isotonic, interpolated in log size; curves.matched_ratios), R = that size / DM size; '>' when
                  no LM point gets there (lower bound), '<' when the smallest LM point is already there (upper bound).
                  LM points of a family = every LM variant of every checkpoint of that family on the task (cuts,
                  trims, the 1.5B/1.4B full models when they ran). Noise rule (E1): the DM accuracy must clear the
                  floor by 2 binomial standard errors and 10% of the headroom; a '>' must also clear the best LM by
                  2*sqrt(2) standard errors. 90% intervals from a paired bootstrap over test items (B = 1000).
  I_V             usable information H_floor - CE in bits (shrinklab/info.py), cross-fitted temperature; for prompted
                  models also with a cross-fitted per-answer bias. H_floor: training answer frequencies (per question
                  type for Jev's tasks), over the options each item has.
  input bits      E10 code length of the inputs' own text per character, the shorter of the two start conventions
                  per model and task (E10's rule); 200 test inputs per task, the same for every model.
"""
import json
import os
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from shrinklab import curves, data, info  # noqa: E402

warnings.filterwarnings("ignore")
E11R = Path(os.environ.get("E11_RESULTS", ROOT / "04_experiments" / "E11_equal_training" / "results"))
E12R = Path(os.environ.get("E12_RESULTS", ROOT / "04_experiments" / "E12_cross_training" / "results"))
E13R = Path(os.environ.get("E13_RESULTS", HERE / "results"))
OUT = Path(os.environ.get("E13_OUT", HERE / "analysis"))
N_TEST = int(os.environ.get("E13_NTEST", 2000))  # tests only
TAB = ROOT / "06_results" / "tables"
CFG = json.loads((ROOT / "04_experiments" / "E1_student_ladder" / "config.json").read_text())
K = 5
TASKS8 = ["imdb", "ag_news", "boolq", "boolq_closed", "anli", "mmlu", "typed_noul", "typed_all"]
FAMILY = {"Qwen__Qwen2.5-0.5B": "Qwen2.5", "Qwen__Qwen2.5-1.5B": "Qwen2.5", "EleutherAI__pythia-410m": "Pythia",
          "EleutherAI__pythia-1.4b": "Pythia"}
SHORT = {"Qwen__Qwen2.5-0.5B": "Qwen2.5-0.5B", "Qwen__Qwen2.5-1.5B": "Qwen2.5-1.5B",
         "EleutherAI__pythia-410m": "Pythia-410M", "EleutherAI__pythia-1.4b": "Pythia-1.4B"}
COL = {"dm": "#257de0", "lm": "#f47230", "prompt": "#666666"}  # categorical slots 1-2 + recessive gray
TNAME = {"imdb": "IMDB", "ag_news": "AG News", "boolq": "BoolQ", "boolq_closed": "BoolQ w/o passage", "anli": "ANLI",
         "mmlu": "MMLU", "typed_all": "Jev all", "typed_noul": "Jev yes/no"}  # figure labels only (tables keep codes)
B = 1000


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------------------------------------------------------
# Collect every finished model

def collect():
    rows = []
    for rec in sorted(E11R.glob("*/*/*/records.jsonl")):
        ckpt, task, side = rec.parts[-4], rec.parts[-3], rec.parts[-2]
        last = {}
        for r in jl(rec):
            if r.get("step") == "variant":
                last[r["variant"]] = r
        for v, r in last.items():
            p = rec.parent / "preds" / f"{v}.npz"
            if p.exists():
                rows.append(dict(regime="single-task", run="single", ckpt=ckpt, task=task, side=side, variant=v,
                                 size=r["size"], n_blocks=r.get("n_blocks"), lr=r.get("lr"), val_acc=r.get("val_acc"),
                                 pred=str(p), bits=str(rec.parent / "bits" / f"{v}.json"), trained_on=True))
    for rec in sorted(E11R.glob("*/_base/records.jsonl")):
        ckpt = rec.parts[-3]
        for r in jl(rec):
            if r.get("step") != "prompt":
                continue
            name = f"prompt_{r['task']}" if r["shots"] == 0 else f"prompt_k{r['shots']}_{r['task']}"
            p = rec.parent / "preds" / f"{name}.npz"
            if p.exists():
                rows.append(dict(regime="prompted", run="prompt", ckpt=ckpt, task=r["task"], side="prompt",
                                 variant=f"{r['shots']}-shot" if r["shots"] else "0-shot", size=r["size"],
                                 n_blocks=None, lr=None, val_acc=None, pred=str(p), bits=None, trained_on=False,
                                 n_demos=r.get("n_demos")))
    for rec in sorted(E12R.glob("*/*/*/records.jsonl")):
        ckpt, run, side = rec.parts[-4], rec.parts[-3], rec.parts[-2]
        recs = jl(rec)
        tr = [r for r in recs if r.get("step") == "trained"]
        if not tr:
            continue
        for r in recs:
            if r.get("step") != "eval":
                continue
            p = rec.parent / "preds" / f"{r['task']}.npz"
            if not p.exists():
                continue
            regime = ("held-out" if not r["trained_on"] else
                      "cross-trained" if run == "all8" else "cross-trained (soft)" if run == "soft_all8" else
                      "cross-trained (minus held-out)")
            rows.append(dict(regime=regime, run=run, ckpt=ckpt, task=r["task"], side=side, variant=run,
                             size=tr[-1]["size"], n_blocks=None, lr=tr[-1].get("lr"), val_acc=r.get("val_acc"),
                             pred=str(p), bits=str(rec.parent / "bits" / "model.json"), trained_on=r["trained_on"],
                             acc_wf_out=r.get("test_accuracy_wf_out")))
    df = pd.DataFrame(rows)
    if len(df):
        df["family"] = df.ckpt.map(FAMILY).fillna(df.ckpt)
        df["model"] = df.ckpt.map(SHORT).fillna(df.ckpt)
        df["log10N"] = np.log10(df["size"].astype(float))
    return df


_META = {}


def task_meta(task):
    """Labels, options per item, floor (accuracy and per-item bits) and ceiling of one task's test items."""
    if task in _META:
        return _META[task]
    te = data.load_task(task, "test", N_TEST, 0)
    tr = data.load_task(task, "train", 5000, 0)
    y = np.array([int(r["label"]) for r in te])
    ytr = np.array([int(r["label"]) for r in tr])
    fixed = {"imdb": 2, "ag_news": 4, "boolq": 2, "boolq_closed": 2, "anli": 3, "mmlu": 4, "typed_noul": 2}
    nopt = np.array([fixed.get(task) or int(r.get("n_options", len(r.get("options", [])))) for r in te])
    typed = task.startswith("typed_")
    gte = np.array([r["qname"] for r in te]) if typed else None
    gtr = np.array([r["qname"] for r in tr]) if typed else None
    h_items = info.item_ce_bits(info.floor_logp(ytr, y, K, gtr, gte, n_opts_test=nopt), y)
    if typed:  # E1's floor: the most frequent training answer per question type
        maj = pd.Series(ytr).groupby(gtr).agg(lambda v: v.value_counts().idxmax())
        floor = float((np.array([maj.get(g, -1) for g in gte]) == y).mean())
    else:
        floor = float(np.bincount(y).max() / len(y))
    ceil = float(CFG["ceilings"].get(task, 1.0))
    _META[task] = dict(y=y, nopt=nopt, uids=np.array([str(r["uid"]) for r in te]), h_items=h_items, floor=floor,
                       ceil=ceil, h_floor=float(h_items.mean()))
    return _META[task]


def load_scores(path, meta):
    z = np.load(path, allow_pickle=True)
    u = np.asarray(z["uids"]).astype(str)
    if not np.array_equal(u, meta["uids"]):
        raise ValueError(f"{path}: different test items or order")
    return np.asarray(z["logits"], float)


def add_scores(df):
    """Accuracy, log loss, ECE, I_V (+ bias-corrected for prompted) for every row; keeps per-item correctness and
    per-item usable information for the bootstraps."""
    corr, info_items, extra, keep = {}, {}, [], []
    for i, r in df.iterrows():
        m = task_meta(r.task)
        try:
            z = load_scores(r.pred, m)
        except ValueError as e:
            print("[E13] skipped:", e)
            continue
        keep.append(i)
        modes = ("none", "temperature", "affine") if r.side == "prompt" else ("none", "temperature")
        out, items = info.model_information(z, m["y"], m["h_items"], n_opts=m["nopt"], modes=modes)
        p = info.crossfit(z, m["y"], "none", m["nopt"])
        corr[i] = (p.argmax(1) == m["y"]).astype(float)
        info_items[i] = items["temp"]
        from shrinklab import metrics
        probs = np.exp(p)
        extra.append(dict(acc=float(corr[i].mean()), log_loss=metrics.log_loss(probs, m["y"]),
                          ece=metrics.ece(probs, m["y"]), info_bits=out["info_bits_temp"],
                          info_bits_bias=out.get("info_bits_bias_temp", np.nan), h_floor=m["h_floor"],
                          info_share=out["info_share_temp"], floor=m["floor"], ceil=m["ceil"]))
    df = df.loc[keep].copy()
    for k, v in pd.DataFrame(extra, index=keep).items():
        df[k] = v
    return df, corr, info_items


# ---------------------------------------------------------------------------------------------------------------
# E11: matched DM/LM size ratios and what each modification contributes

def matched_table(df, corr, regime="single-task", score="acc"):
    """For every (family, task): each DM point against the LM curve of the same family and task and regime."""
    out = []
    for (fam, task), g in df[df.regime == regime].groupby(["family", "task"]):
        lm, dm = g[g.side == "lm"].sort_values("log10N"), g[g.side == "dm"].sort_values("log10N")
        if len(lm) < 1 or len(dm) < 1:
            continue
        m = task_meta(task)
        n = len(m["y"])
        base = pd.DataFrame(curves.matched_ratios(lm.log10N.to_numpy(), lm[score].to_numpy(), dm.log10N.to_numpy(),
                                                  dm[score].to_numpy()))
        if score == "acc":
            se = np.sqrt(base.dec_acc * (1 - base.dec_acc) / n)
            clears_floor = (base.dec_acc - m["floor"] >= 2 * se) & ((base.dec_acc - m["floor"]) /
                                                                     (max(m["ceil"], base.dec_acc.max() + 0.005) - m["floor"]) >= 0.1)
            clears_gen = (base.bound != ">") | (base.dec_acc - lm[score].max() >= 2 * np.sqrt(2) * se)
            base["above_noise"] = clears_floor & clears_gen
        else:  # E1's noise rule is defined on accuracy only
            base["above_noise"] = np.nan
        # paired bootstrap over test items: the same resampled items for every model
        rng = np.random.default_rng(0)
        idx = rng.integers(0, n, size=(B, n))
        cl = np.stack([corr[i] for i in lm.index])
        cd = np.stack([corr[i] for i in dm.index])
        boots, eq = [], []
        for ii in idx:
            mr = curves.matched_ratios(lm.log10N.to_numpy(), cl[:, ii].mean(1), dm.log10N.to_numpy(), cd[:, ii].mean(1))
            boots.append([r["log10R"] for r in mr])
            eq.append([r["bound"] == "=" for r in mr])
        boots, eq = np.array(boots), np.array(eq)
        base["R"] = 10 ** base.log10R
        base["R_lo"] = 10 ** np.percentile(boots, 5, axis=0)
        base["R_hi"] = 10 ** np.percentile(boots, 95, axis=0)
        base["share_interpolated"] = eq.mean(0)
        base.insert(0, "dm_variant", [f"{SHORT.get(c, c)} {v}" for c, v in zip(dm.ckpt, dm.variant)])
        base.insert(0, "dm_size", dm["size"].to_numpy())
        base.insert(0, "task", task)
        base.insert(0, "family", fam)
        base.insert(0, "regime", regime)
        base["lm_points"] = "; ".join(f"{SHORT.get(c, c)} {v} ({s / 1e6:.0f}M, {a:.3f})"
                                      for c, v, s, a in zip(lm.ckpt, lm.variant, lm["size"], lm[score]))
        out.append(base)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def paired_diff(c_a, c_b, seed=0):
    m, lo, hi = info.paired_bootstrap(np.asarray(c_a) - np.asarray(c_b), B=2000, seed=seed)
    return m, lo, hi


def contributions(df, corr):
    """What each modification does, single-task, per (checkpoint, task): accuracy change (90% paired interval) and
    the size factor it buys. Output layer = DM full vs LM full (same backbone, same training)."""
    rows = []
    s = df[df.regime == "single-task"]
    for (ckpt, task), g in s.groupby(["ckpt", "task"]):
        get = lambda side, v: g[(g.side == side) & (g.variant == v)]  # noqa: E731
        dmf, lmf = get("dm", "full"), get("lm", "full")

        def add(what, a, b, note=""):
            if len(a) and len(b):
                i, j = a.index[0], b.index[0]
                d, lo, hi = paired_diff(corr[i], corr[j])
                rows.append(dict(ckpt=SHORT.get(ckpt, ckpt), task=task, modification=what, acc_a=a.acc.iloc[0],
                                 acc_b=b.acc.iloc[0], diff=d, diff_lo=lo, diff_hi=hi, size_a=int(a["size"].iloc[0]),
                                 size_b=int(b["size"].iloc[0]), size_factor=b["size"].iloc[0] / a["size"].iloc[0],
                                 note=note))
        add("output layer: DM full vs LM full", dmf, lmf, "a = DM, b = LM")
        for v in ("cut_q1", "cut_half", "cut_lstar", "cut_q3"):
            add(f"depth ({v}) on the DM: cut vs full", get("dm", v), dmf)
            add(f"depth ({v}) on the LM: cut vs full", get("lm", v), lmf)
            add(f"DM cut vs LM cut ({v})", get("dm", v), get("lm", v), "same blocks; LM keeps its output layer")
        add("pooling: mean vs last token (DM)", get("dm", "pool_mean"), dmf)
        add("input table trimmed (DM)", get("dm", "trim"), dmf)
        add("input table trimmed (LM)", get("lm", "trim"), lmf)
        add("DM trimmed vs LM trimmed", get("dm", "trim"), get("lm", "trim"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# E12: the three regimes side by side, and the pseudo-Jev

def regimes_table(df, corr):
    """Per (checkpoint, task, side): prompted (0-shot, k-shot), held out, cross-trained, single-task (full model),
    with DM minus LM at each regime (90% paired interval)."""
    rows = []
    for (ckpt, task), g in df.groupby(["ckpt", "task"]):
        def pick(regime, side, variant=None):
            h = g[(g.regime == regime) & (g.side == side)]
            if variant is not None:
                h = h[h.variant == variant]
            return h
        cells = {"prompted 0-shot": pick("prompted", "prompt", "0-shot"),
                 "prompted k-shot": g[(g.regime == "prompted") & (g.variant != "0-shot")]}
        for side in ("lm", "dm"):
            cells[f"held-out {side}"] = pick("held-out", side)
            cells[f"cross-trained {side}"] = pick("cross-trained", side)
            cells[f"cross-trained (soft) {side}"] = pick("cross-trained (soft)", side)
            cells[f"single-task {side}"] = pick("single-task", side, "full")
        row = dict(ckpt=SHORT.get(ckpt, ckpt), task=task)
        for k, h in cells.items():
            row[k] = h.acc.iloc[0] if len(h) else np.nan
        for reg in ("held-out", "cross-trained", "single-task"):
            a, b = cells[f"{reg} dm"], cells[f"{reg} lm"]
            if len(a) and len(b):
                d, lo, hi = paired_diff(corr[a.index[0]], corr[b.index[0]])
                row[f"{reg} DM-LM"], row[f"{reg} DM-LM lo"], row[f"{reg} DM-LM hi"] = d, lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def pseudo_jev(df):
    """Accuracy and calibration on typed_all of the cross-trained models (raw ECE; temperature fitted on the
    validation items and its ECE on test). Jev's published typed-decisions numbers (0.727, ECE 0.144) are a reference
    only: different training data and an unknown size."""
    from shrinklab import metrics
    rows = []
    m = task_meta("typed_all")
    for _, r in df[(df.task == "typed_all") & df.regime.str.startswith(("cross-trained", "single-task", "held-out"))
                   & ((df.regime != "single-task") | (df.variant == "full"))].iterrows():
        z = np.load(r.pred, allow_pickle=True)
        zt = info.mask_options(z["logits"], m["nopt"])
        p = np.exp(info.log_softmax(zt))
        row = dict(model=r.model, regime=r.regime, run=r.run, side=r.side, acc=float((p.argmax(1) == m["y"]).mean()),
                   ece_raw=metrics.ece(p, m["y"]))
        if "val_logits" in z.files:
            zv = info.mask_options(z["val_logits"], z["val_n_opts"])
            T = metrics.fit_temperature(zv, z["val_labels"])
            pt = np.exp(info.log_softmax(zt / T))
            row.update(temperature=T, ece_temp=metrics.ece(pt, m["y"]), acc_temp=float((pt.argmax(1) == m["y"]).mean()))
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out = pd.concat([out, pd.DataFrame([dict(model="Jev (published, reference only)", regime="-", run="-",
                                                 side="-", acc=0.727, ece_raw=0.144)])], ignore_index=True)
    return out


# ---------------------------------------------------------------------------------------------------------------
# E13: answer bits are in add_scores; input bits; complementarity

def _bits_rows(path):
    p = Path(path)
    if not p.exists():
        return None
    rows = pd.DataFrame(json.loads(p.read_text())["rows"])
    best = rows.loc[rows.groupby("task").bits_per_input.idxmin()]  # E10's rule: the shorter start convention
    return best.set_index("task")[["bits_per_char", "bits_per_input", "start"]]


def input_bits_table(df):
    rows = []
    fams = {"imdb": ["imdb"], "ag_news": ["ag_news"], "boolq": ["boolq", "boolq_closed"], "anli": ["anli"],
            "mmlu": ["mmlu"], "typed": ["typed_all", "typed_noul"]}

    def trained_on(run, t):
        if run.startswith("ho_wf_") or run in ("all8", "soft_all8"):
            return True
        return t not in fams.get(run[3:], [])

    for _, r in df[df.bits.notna()].drop_duplicates("bits").iterrows():
        after = _bits_rows(r.bits)
        if after is None:
            continue
        nb = r.n_blocks
        base_dir = E11R / r.ckpt / "_base" / "bits"
        full = _bits_rows(base_dir / "base_full.json")
        before = full
        if nb is not None and not pd.isna(nb):
            cand = _bits_rows(base_dir / f"base_cut{int(nb)}.json")
            if cand is not None:
                before = cand
        for t in after.index:
            rows.append(dict(ckpt=SHORT.get(r.ckpt, r.ckpt), regime=r.regime, run=r.run, side=r.side, variant=r.variant,
                             trained_task=r.task if r.regime == "single-task" else r.run, eval_task=t,
                             own_task=(t == r.task) if r.regime == "single-task" else trained_on(r.run, t),
                             bpc_after=after.loc[t, "bits_per_char"],
                             bpc_before_same_depth=np.nan if before is None else before.loc[t, "bits_per_char"],
                             bpc_pretrained_full=np.nan if full is None else full.loc[t, "bits_per_char"]))
    out = pd.DataFrame(rows)
    if len(out):
        out["delta_vs_same_depth"] = out.bpc_after - out.bpc_before_same_depth
        out["delta_vs_full"] = out.bpc_after - out.bpc_pretrained_full
    return out


def complementarity_table(df):
    rows = []
    pairs = []
    s = df[df.regime == "single-task"]
    for (ckpt, task, v), g in s.groupby(["ckpt", "task", "variant"]):
        if set(g.side) >= {"dm", "lm"}:
            pairs.append(("single-task", ckpt, task, v, g[g.side == "dm"].iloc[0], g[g.side == "lm"].iloc[0]))
    e = df[df.regime.isin(["cross-trained", "held-out", "cross-trained (soft)"])]
    for (ckpt, run, task), g in e.groupby(["ckpt", "run", "task"]):
        if set(g.side) >= {"dm", "lm"}:
            pairs.append((g.regime.iloc[0], ckpt, task, run, g[g.side == "dm"].iloc[0], g[g.side == "lm"].iloc[0]))
    for regime, ckpt, task, v, a, b in pairs:
        m = task_meta(task)
        za, zb = load_scores(a.pred, m), load_scores(b.pred, m)
        c = info.complementarity(za, zb, m["y"], m["h_items"], n_opts=m["nopt"], B=1000)
        rows.append(dict(regime=regime, ckpt=SHORT.get(ckpt, ckpt), task=task, variant=v, info_dm=c["info_a"],
                         info_lm=c["info_b"], info_both=c["info_ab"], lm_adds_to_dm=c["b_adds_to_a"],
                         lm_adds_lo=c["b_adds_to_a_lo"], lm_adds_hi=c["b_adds_to_a_hi"], dm_adds_to_lm=c["a_adds_to_b"],
                         dm_adds_lo=c["a_adds_to_b_lo"], dm_adds_hi=c["a_adds_to_b_hi"]))
    return pd.DataFrame(rows)


def layers_table():
    """E13 item 2: per-layer probe bits and MDL of the frozen base, DM/LM full and DM/LM l* models."""
    rows = []
    for p in sorted((E13R / "layers").glob("*/*/*/layer_probe.csv")):
        d = pd.read_csv(p)
        d["ckpt"], d["task"], d["model_tag"] = p.parts[-4], p.parts[-3], p.parts[-2]
        rows.append(d)
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    lay = pd.concat(rows, ignore_index=True)
    # E7's sweep picks each probe's C on validation accuracy and reports its raw test cross-entropy. Where it picked
    # C = 10 the raw CE blows up (Pythia-410M IMDB, DM, block 15: 0.005 bits between neighbours at 0.60), the same
    # failure as tonight's LP-FT init. So every block's bits are recomputed from its saved test probabilities with the
    # cross-fitted temperature used for every other model (info.crossfit); the raw values stay in info_bits_raw.
    lay["info_bits_raw"] = lay["info_bits"]
    for (c, t, m), idx in lay.groupby(["ckpt", "task", "model_tag"]).groups.items():
        f = E13R / "layers" / c / t / m / "layer_test_probs.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=True)
        P, y = z["probs"], z["labels"]
        for i in idx:
            l = int(lay.at[i, "layer"])
            if l < len(P):
                lp = info.crossfit(info.logits_from_probs(P[l]), y, mode="temperature")
                lay.at[i, "info_bits"] = float(lay.at[i, "h_floor_bits"] - info.ce_bits(lp, y))
    summ = []
    for (c, t, m), g in lay.groupby(["ckpt", "task", "model_tag"]):
        g = g.sort_values("layer")
        top = g.info_bits.max()
        first = g[g.info_bits >= top - 0.05].layer.min()  # first block within 0.05 bits of the best block
        summ.append(dict(ckpt=SHORT.get(c, c), task=t, model=m, n_blocks=int(g.n_blocks.iloc[0]),
                         bits_last=g.info_bits.iloc[-1], bits_best=top, first_within_005=int(first),
                         first_frac=first / max(1, g.n_blocks.iloc[0]), acc_last=g.test_acc.iloc[-1],
                         mdl_compression_last=g.mdl_compression.iloc[-1], mdl_bits_last=g.mdl_bits.iloc[-1],
                         bits_half=g[g.layer == g.n_blocks.iloc[0] // 2].info_bits.iloc[0]
                         if (g.layer == g.n_blocks.iloc[0] // 2).any() else np.nan))
    return lay, pd.DataFrame(summ)


def retention_table():
    """E13 item 5: usable bits of probes for every task's labels on each trained model's final hidden state."""
    rows = []
    for p in sorted((E13R / "retention").glob("*/*.json")):
        j = json.loads(p.read_text())
        for r in j["rows"]:
            rows.append(dict(ckpt=SHORT.get(p.parts[-2], p.parts[-2]), model=j["model"], **r))
    d = pd.DataFrame(rows)
    if not len(d):
        return d
    base = d[d.model == "base"].set_index(["ckpt", "task"]).info_bits
    d["delta_vs_base"] = [r.info_bits - base.get((r.ckpt, r.task), np.nan) for r in d.itertuples()]

    def own(r):
        m = r.model
        if m.startswith("single_"):
            return r.task == m[len("single_"):].rsplit("_", 1)[0]
        if m.startswith("e12_"):
            run = m[4:].rsplit("_", 1)[0]
            fams = {"imdb": ["imdb"], "ag_news": ["ag_news"], "boolq": ["boolq", "boolq_closed"], "anli": ["anli"],
                    "mmlu": ["mmlu"], "typed": ["typed_all", "typed_noul"]}
            if run.startswith("ho_") and not run.startswith("ho_wf_"):
                return r.task not in fams.get(run[3:], [])
            return True
        return False
    d["trained_on_task"] = [own(r) for r in d.itertuples()]
    return d


# ---------------------------------------------------------------------------------------------------------------
# Figures

VSHORT = {"full": "full", "cut_half": "½", "cut_lstar": "l*", "cut_q1": "¼", "cut_q3": "¾", "trim": "trim",
          "pool_mean": "mean"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#999999",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#333333",
                         "legend.frameon": False})
    return plt


def fig_size_panels(df, ycol, ylabel, fname, figdir):
    """Small multiples: one panel per (family, task); LM and DM variants of the single-task regime against size,
    prompted base models as gray points."""
    plt = _style()
    s = df[df.regime.isin(["single-task", "prompted"])]
    keys = sorted({(f, t) for f, t in zip(s[s.regime == "single-task"].family, s[s.regime == "single-task"].task)})
    if not keys:
        return None
    ncol = min(3, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.5 * nrow), squeeze=False)
    for ax, (fam, task) in zip(axes.flat, keys):
        g = s[(s.family == fam) & (s.task == task)]
        for side, lab in (("lm", "LM (writes the letter)"), ("dm", "DM (letter head)")):
            h = g[g.side == side].sort_values("size")
            if not len(h):
                continue
            ax.plot(h["size"], h[ycol], "o", ms=5, color=COL[side], label=lab, mec="white", mew=0.8, zorder=3)
            for _, r in h.iterrows():
                tag = VSHORT.get(r.variant, r.variant) + ("" if r.ckpt in ("Qwen__Qwen2.5-0.5B", "EleutherAI__pythia-410m")
                                                          else f" {SHORT.get(r.ckpt, '')}")
                ax.annotate(tag, (r["size"], r[ycol]), xytext=(3, 3 if side == "dm" else -8),
                            textcoords="offset points", fontsize=6, color="#333333")
        p = g[g.side == "prompt"]
        if len(p):
            ax.plot(p["size"], p[ycol], "s", ms=4, color=COL["prompt"], label="prompted base (0/k-shot)", zorder=2)
        if ycol == "acc" and len(g):
            ax.axhline(g.floor.iloc[0], color="#999999", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_title(f"{fam} · {TNAME.get(task, task)}", fontsize=8)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.supxlabel("parameters (log scale)", fontsize=8)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"{fname}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return figdir / f"{fname}.png"


def fig_regimes(reg, figdir):
    """Dot plot: accuracy of each regime per task (one checkpoint per row group), DM vs LM."""
    plt = _style()
    if reg is None or not len(reg):
        return None
    cols = [("prompted 0-shot", None), ("prompted k-shot", None), ("held-out", "lm"), ("held-out", "dm"),
            ("cross-trained", "lm"), ("cross-trained", "dm"), ("single-task", "lm"), ("single-task", "dm")]
    reg = reg.copy()
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(reg) + 1.2))
    ylab = []
    for i, (_, r) in enumerate(reg.iterrows()):
        ylab.append(f"{r.ckpt} · {TNAME.get(r.task, r.task)}")
        for c, side in cols:
            key = c if side is None else f"{c} {side}"
            v = r.get(key, np.nan)
            if pd.isna(v):
                continue
            mk = {"prompted 0-shot": "s", "prompted k-shot": "D", "held-out": "^", "cross-trained": "o",
                  "single-task": "P"}[c]
            ax.plot(v, i, mk, ms=6, color=COL[side] if side else COL["prompt"], mec="white", mew=0.6,
                    alpha=0.95, zorder=3)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, ls="", color="#444444", label=l) for m, l in
               (("s", "prompted 0-shot"), ("D", "prompted k-shot"), ("^", "held out"), ("o", "cross-trained"),
                ("P", "single-task"))]
    handles += [Line2D([], [], marker="o", ls="", color=COL["lm"], label="LM"),
                Line2D([], [], marker="o", ls="", color=COL["dm"], label="DM")]
    ax.legend(handles=handles, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.12 + 0.6 / len(reg)))
    ax.set_yticks(range(len(reg)))
    ax.set_yticklabels(ylab, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("test accuracy")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"e12_regimes.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return figdir / "e12_regimes.png"


def fig_layers(lay, figdir):
    plt = _style()
    if lay is None or not len(lay):
        return None
    keys = sorted({(c, t) for c, t in zip(lay.ckpt, lay.task)})
    ncol = min(3, len(keys))
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.4 * nrow), squeeze=False)
    sty = {"base": (COL["prompt"], "-", "frozen base"), "dm_full": (COL["dm"], "-", "DM full"),
           "lm_full": (COL["lm"], "-", "LM full"), "dm_cut_lstar": (COL["dm"], "--", "DM cut at l*"),
           "lm_cut_lstar": (COL["lm"], "--", "LM cut at l*")}
    for ax, (c, t) in zip(axes.flat, keys):
        for tag, (col, ls, lab) in sty.items():
            g = lay[(lay.ckpt == c) & (lay.task == t) & (lay.model_tag == tag)].sort_values("layer")
            if len(g):
                ax.plot(g.layer, g.info_bits, ls, color=col, lw=1.6, label=lab)
        ax.set_title(f"{SHORT.get(c, c)} · {TNAME.get(t, t)}", fontsize=8)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("probe bits after block l")
    fig.supxlabel("block l", fontsize=8)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"e13_layer_bits.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return figdir / "e13_layer_bits.png"


def fig_input_bits(ib, figdir):
    plt = _style()
    if ib is None or not len(ib):
        return None
    g = ib[ib.regime == "single-task"].copy()
    if not len(g):
        g = ib.copy()
    g["where"] = np.where(g.own_task.astype(bool), "own task's inputs", "other tasks' inputs")
    agg = g.groupby(["ckpt", "trained_task", "side", "variant", "where"]).delta_vs_full.mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.22 * agg.groupby(["ckpt", "trained_task", "variant"]).ngroups + 1.5),
                             sharey=True, squeeze=False)
    labels = sorted({(r.ckpt, r.trained_task, r.variant) for r in agg.itertuples()})
    pos = {k: i for i, k in enumerate(labels)}
    for ax, where in zip(axes[0], ("own task's inputs", "other tasks' inputs")):
        h = agg[agg["where"] == where]
        for side in ("lm", "dm"):
            q = h[h.side == side]
            ax.plot(q.delta_vs_full, [pos[(r.ckpt, r.trained_task, r.variant)] for r in q.itertuples()], "o",
                    color=COL[side], ms=5, label=side.upper(), mec="white", mew=0.6)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_title(where, fontsize=8)
    fig.supxlabel("bits per character: trained model − pretrained whole model", fontsize=8)
    axes[0, 0].set_yticks(range(len(labels)))
    axes[0, 0].set_yticklabels([f"{c} · {TNAME.get(t, t)} · {VSHORT.get(v, v)}" for c, t, v in labels], fontsize=6)
    axes[0, 0].invert_yaxis()
    axes[0, 0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"e13_input_bits.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return figdir / "e13_input_bits.png"


# ---------------------------------------------------------------------------------------------------------------

def md(df, cols=None, fmt=None):
    if df is None or not len(df):
        return "_(nothing finished yet)_\n"
    d = df[cols] if cols else df
    fmt = fmt or {}

    def f(c, v):
        if isinstance(v, (float, np.floating)):
            if pd.isna(v):
                return "–"
            return fmt.get(c, "{:.3f}").format(v)
        return str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(f(c, v) for c, v in zip(d.columns, row)) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    df = collect()
    if not len(df):
        print("nothing finished yet")
        return
    df, corr, info_items = add_scores(df.reset_index(drop=True))
    models = df.drop(columns=["pred"])
    models.to_csv(OUT / "e13_models.csv", index=False)
    mt = matched_table(df, corr, "single-task", "acc")
    # bits: bootstrap over per-item usable bits (until 06:50 on Nov 30 this passed `corr`, so the bits table's
    # intervals were the accuracy ones); E1's noise rule is defined on accuracy, so it is not applied to bits
    mt_bits = matched_table(df, info_items, "single-task", "info_bits") if len(df) else pd.DataFrame()
    ct = contributions(df, corr)
    reg = regimes_table(df, corr)
    pj = pseudo_jev(df)
    ib = input_bits_table(df)
    try:
        cp = complementarity_table(df)
    except Exception as e:  # noqa: BLE001
        print("complementarity failed:", e)
        cp = pd.DataFrame()
    lay, lay_s = layers_table()
    ret = retention_table()
    tables = {"e11_matched_ratios.csv": mt, "e11_matched_ratios_bits.csv": mt_bits, "e11_contributions.csv": ct,
              "e12_regimes.csv": reg, "e12_pseudo_jev.csv": pj, "e13_models.csv": models,
              "e13_input_bits.csv": ib, "e13_complementarity.csv": cp, "e13_layer_bits.csv": lay,
              "e13_layer_summary.csv": lay_s, "e13_retention.csv": ret}
    for name, t in tables.items():
        if t is not None and len(t):
            t.to_csv(OUT / name, index=False)
    figs = [fig_size_panels(df, "acc", "test accuracy", "e11_accuracy_vs_size", figdir),
            fig_size_panels(df, "info_bits", "usable information I_V (bits)", "e13_answer_bits_vs_size", figdir),
            fig_regimes(reg, figdir), fig_input_bits(ib, figdir), fig_layers(lay, figdir)]
    # summary
    L = ["# E11-E13 summary (generated by analyze_e13.py)", "",
         f"Finished models: {len(df)} rows ({df.groupby(['regime']).size().to_dict()}).", "",
         "## Every model (test accuracy, usable information in bits)", "",
         md(models.sort_values(["family", "task", "regime", "side", "size"]),
            ["regime", "model", "task", "side", "variant", "size", "lr", "val_acc", "acc", "ece", "info_bits",
             "info_bits_bias", "h_floor"], {"size": "{:,.0f}", "lr": "{:.1e}"}), "",
         "## E11 matched DM/LM size ratios (single-task, accuracy)", "",
         md(mt, ["family", "task", "dm_variant", "dm_size", "dec_acc", "bound", "R", "R_lo", "R_hi",
                 "share_interpolated", "above_noise"], {"dm_size": "{:,.0f}", "R": "{:.2f}", "R_lo": "{:.2f}",
                                                        "R_hi": "{:.2f}"}), "",
         "LM points used for each curve are listed in e11_matched_ratios.csv (lm_points).", "",
         "## E11 what each modification does (accuracy difference a − b, 90% paired interval; size factor = b/a)",
         "", md(ct, ["ckpt", "task", "modification", "acc_a", "acc_b", "diff", "diff_lo", "diff_hi", "size_factor"],
                {"size_factor": "{:.2f}"}), "",
         "## E12 regimes (test accuracy) and DM − LM per regime", "", md(reg), "",
         "## Pseudo-Jev (typed_all): accuracy and calibration", "", md(pj), "",
         "## E13 input bits (bits per character; Δ = trained − pretrained whole model)", "",
         md(ib.groupby(["ckpt", "regime", "trained_task", "side", "variant", "own_task"])[
             ["bpc_after", "bpc_before_same_depth", "bpc_pretrained_full", "delta_vs_full"]].mean().reset_index()
            if len(ib) else ib), "",
         "## E13 complementarity (bits; what the LM adds to the DM and the reverse, 90% intervals)", "", md(cp), "",
         "## E13 per-layer bits (probe after each block; first block within 0.05 bits of the best)", "", md(lay_s), "",
         "## E13 cross-task retention (probe bits on the final hidden state; Δ vs the frozen base)", "",
         md(ret.pivot_table(index=["ckpt", "model"], columns="task", values="delta_vs_base").reset_index()
            if len(ret) else ret), "",
         "## Figures", ""] + [f"* `{p.relative_to(ROOT) if ROOT in p.parents else p}`" for p in figs if p is not None]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    # copies under new names in 06_results (tonight's namespace e11_/e12_/e13_ only)
    if os.environ.get("E13_OUT"):  # tests: no copies into 06_results
        return
    for name in tables:
        src = OUT / name
        if src.exists() and name.startswith(("e11_", "e12_", "e13_")):
            shutil.copy(src, TAB / name)
    for p in figdir.glob("e1[123]_*"):
        shutil.copy(p, ROOT / "06_results" / "figures" / p.name)
    print("\n".join(L[:12]))
    print(f"[E13] wrote {OUT}")


if __name__ == "__main__":
    main()
