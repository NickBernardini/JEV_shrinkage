"""E7: decision depth. How deep does a network have to be before a linear readout decides as well as the whole model?

For every model of a ladder and one task:
  1. the last-token hidden state after every block (block 0 = the token embedding) is computed once for the
     training, validation and test items, with E1's encoder, prompts and items (kept in memory, fp32);
  2. at every layer l a logistic-regression probe is fitted (features standardised on the training items; C chosen on
     validation accuracy from shrinklab.layers.CS), giving validation and test accuracy, test cross-entropy in bits,
     and the test probabilities (saved, so other references can be checked later without rerunning);
  3. at every layer the MDL online code length of the training labels (Voita & Titov 2020): how many bits it costs
     to teach the decision from that layer;
  4. the first sufficient layer l* against the last-layer probe, two ways (shrinklab/layers.py): chosen on validation
     and confirmed on test, and by fixed-sequence testing on test alone; the best layer by validation accuracy;
  5. label-efficiency curves (probe accuracy against the number of labelled training items) at the last layer, l*
     and the best layer;
  6. the size of the model cut after each layer (embedding + first l blocks + K-way head), so R_depth = size of the
     full decision model / size of the model cut after l*.

Outputs per (task, model) in <results>/parts/<task>_<model>/: layer_probe.csv, learning_curve.csv,
layer_test_probs.npz (probabilities, labels, uids), depth_summary.json. Probing runs on the GPU with
shrinklab.gpu_probe.torch_fit (same objective as scikit-learn; --cpu_probe switches to scikit-learn).

Example:  python 04_experiments/E7_decision_depth/run_layer_sweep.py --task boolq --ladder pythia --skip_done
Smoke test (Mac):  ... --task boolq --models EleutherAI/pythia-70m --n_train 300 --results /tmp/e7smoke --cpu_probe
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from shrinklab import info, layers as LY  # noqa: E402

LC_SIZES = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 10 ** 9)  # 10**9 = every training item
SPLITS = ("train", "val", "test")


def ce_bits(p, y):
    y = np.asarray(y, int)
    return float(-np.log2(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------------------------------------------------------
# The sweep (independent of how the features were made; tested in tests/test_layer_sweep.py)

def sweep(feats, labels, uids_test, k, n_opts, size_at, out_dir, fit=LY.fit_lr, delta=0.01, Cs=LY.CS,
          lc_sizes=LC_SIZES, lc_seeds=(0, 1, 2), mdl_C=None, mdl_points=12, meta=None, log=print, groups=None):
    """feats: {split: array (n_layers, n_items, d)} (memmaps are fine); labels: {split: (n,)}; n_opts: {split: None or
    (n,)} options per item (typed_all); size_at(l): coefficients of the model cut after block l, head included;
    groups: {split: None or (n,)} question types, for the typed tasks' per-type floor (shrinklab/info.py)."""
    meta = dict(meta or {})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_layers = feats["train"].shape[0]
    y = {s: np.asarray(labels[s], int) for s in SPLITS}
    nopt = {s: (None if n_opts.get(s) is None else np.asarray(n_opts[s], int)) for s in SPLITS}
    groups = groups or {}
    h_floor = float(info.item_ce_bits(info.floor_logp(y["train"], y["test"], k, groups.get("train"), groups.get("test"),
                                                      n_opts_test=nopt["test"]), y["test"]).mean())
    rows, probs, val_acc, correct = [], {}, {}, {}
    for l in range(n_layers):
        t0 = time.time()
        x = {s: np.asarray(feats[s][l], dtype=np.float32) for s in SPLITS}
        r = LY.probe_layer(x["train"], y["train"], x["val"], y["val"], x["test"], k, nopt["val"], nopt["test"], Cs,
                           fit=fit)
        p = r["test_probs"]
        probs[l] = p.astype(np.float32)
        correct[l] = (p.argmax(1) == y["test"]).astype(float)
        val_acc[l] = r["val_acc"]
        rows.append(dict(**meta, layer=l, n_blocks=n_layers - 1, depth_frac=l / (n_layers - 1), C=r["C"],
                         val_acc=r["val_acc"], val_ce_bits=ce_bits(r["val_probs"], y["val"]),
                         test_acc=float(correct[l].mean()), test_ce_bits=ce_bits(p, y["test"]), h_floor_bits=h_floor,
                         info_bits=h_floor - ce_bits(p, y["test"]),
                         size_trunc=int(size_at(l)), seconds=round(time.time() - t0, 2),
                         mdl_bits=np.nan, mdl_uniform_bits=np.nan, mdl_compression=np.nan))
        log(f"  layer {l:3d}/{n_layers - 1}: val {r['val_acc']:.3f} test {correct[l].mean():.3f} "
            f"[{time.time() - t0:.1f}s]")
    ref = n_layers - 1
    layer_ids = list(range(n_layers))
    lv = LY.first_sufficient_layer(layer_ids, val_acc, correct, ref_layer=ref, delta=delta)
    lq = LY.first_sufficient_layer_seq(layer_ids, correct, correct[ref], delta=delta)
    best = max(layer_ids, key=lambda l: (val_acc[l], -l))
    # MDL at up to mdl_points evenly spaced blocks plus l*, the best and the last block (about 90 probe fits each)
    mdl_layers = sorted({int(v) for v in np.round(np.linspace(0, ref, min(n_layers, mdl_points)))}
                        | {lv["layer"], best, ref})
    for l in mdl_layers:
        t0 = time.time()
        m = LY.mdl_online(np.asarray(feats["train"][l], dtype=np.float32), y["train"], k, C=mdl_C,
                          n_opts=nopt["train"], fit=fit)
        rows[l].update(mdl_bits=m["codelength_bits"], mdl_uniform_bits=m["uniform_bits"],
                       mdl_compression=m["compression"])
        log(f"  MDL block {l:3d}: {m['codelength_bits']:.0f} bits, {m['compression']:.2f}x shorter than uniform "
            f"[{time.time() - t0:.1f}s]")
    lc_rows, lc_cache = [], {}
    for tag, l in (("last", ref), ("lstar", lv["layer"]), ("best", best)):
        if l not in lc_cache:  # the same layer under two names is fitted once
            xp = np.asarray(feats["train"][l], dtype=np.float32)
            xt = np.asarray(feats["test"][l], dtype=np.float32)
            lc_cache[l] = LY.learning_curve(xp, y["train"], xt, y["test"], k, sizes=lc_sizes, seeds=lc_seeds,
                                            n_opts_te=nopt["test"], fit=fit)
        lc_rows += [dict(**meta, which=tag, layer=l, **r) for r in lc_cache[l]]
    pd.DataFrame(rows).to_csv(out_dir / "layer_probe.csv", index=False)
    pd.DataFrame(lc_rows).to_csv(out_dir / "learning_curve.csv", index=False)
    np.savez_compressed(out_dir / "layer_test_probs.npz", probs=np.stack([probs[l] for l in layer_ids]),
                        labels=y["test"], uids=np.asarray(uids_test).astype(str))
    size_full = int(size_at(ref))
    summary = dict(**meta, n_blocks=n_layers - 1, delta=delta, h_floor_bits=h_floor,
                   lstar_val=lv["layer"], lstar_val_frac=lv["layer"] / (n_layers - 1), lstar_val_test_diff=lv["diff"],
                   lstar_val_test_lo=lv["lo"], lstar_val_passes=lv["passes"], lstar_val_tried=lv["tried"],
                   lstar_seq=lq["layer"], lstar_seq_frac=None if lq["layer"] is None else lq["layer"] / (n_layers - 1),
                   best_layer=best, best_layer_frac=best / (n_layers - 1),
                   acc_last=float(correct[ref].mean()), acc_lstar=float(correct[lv["layer"]].mean()),
                   acc_best=float(correct[best].mean()), val_acc_last=val_acc[ref],
                   size_full=size_full, size_lstar=int(size_at(lv["layer"])), size_best=int(size_at(best)),
                   R_depth=size_full / size_at(lv["layer"]),
                   R_depth_seq=None if lq["layer"] is None else size_full / size_at(lq["layer"]))
    (out_dir / "depth_summary.json").write_text(json.dumps(_jsonable(summary), indent=1))
    log(f"  l* = {lv['layer']} of {n_layers - 1} (validation rule; fixed-sequence rule: {lq['layer']}), best layer "
        f"{best}; R_depth {summary['R_depth']:.2f}")
    return summary


# ---------------------------------------------------------------------------------------------------------------
# Features of every layer (GPU), exactly as E1 computes its probe features

def extract_all_layers(model, tok, texts, device, batch_size, max_length):
    """Last-token hidden state after every block (0 = embedding output, L = final layer after the final norm) for
    every text, with E1's encoder and forward pass (left padding, position ids from the attention mask, the same
    truncation): models.last_token_features at every depth instead of four. Returns an array (L + 1, n, d) in fp32
    (kept in memory: at most about 8 GB, for Qwen2.5-14B; the jobs have 128 GB)."""
    import torch
    from shrinklab import models
    tok.padding_side = "left"
    out = None
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            ids, att = models._encode(tok, texts[i:i + batch_size], device, max_length)
            hs = models._forward(model, ids, att, output_hidden_states=True, logits_to_keep=1).hidden_states
            if out is None:
                out = np.empty((len(hs), len(texts), hs[0].shape[-1]), dtype=np.float32)
            for l, h in enumerate(hs):
                out[l, i:i + len(ids)] = h[:, -1, :].float().cpu().numpy()
            del hs
            models._maybe_trim_cache(device, i // batch_size)
    return out


# ---------------------------------------------------------------------------------------------------------------
# PROJECT HOOKS: E1's ladders, items, models and size accounting

E1DIR = ROOT / "04_experiments" / "E1_student_ladder"


def e1_config():
    from shrinklab import runner
    return runner.load_config(E1DIR)


def load_items(task, tok, cfg):
    """{split: dict(texts, labels, uids, n_opts, groups)}: E1's fixed-seed items rendered with this tokenizer."""
    from shrinklab import runner
    d = runner.prepare(task, tok, cfg["n_train"], cfg["n_val"], cfg["n_test"], cfg["seed"], cfg["max_field_tokens"])
    vo, typed = runner.variable_options(task), task.startswith("typed_")
    return {s: dict(texts=d[f"X_{s}"], labels=d[f"y_{s}"], uids=d[f"uid_{s}"],
                    n_opts=d[f"n_opts_{s}"] if vo else None,
                    groups=np.array([r.get("qname") for r in d[s]]) if typed else None) for s in SPLITS}


def size_function(counts, n_blocks, k):
    """l -> coefficients of the model cut after block l plus a K-way head (models.prefix_params, as E1's probes)."""
    from shrinklab import models
    return lambda l: models.prefix_params(counts, l, n_blocks, k)


# ---------------------------------------------------------------------------------------------------------------

def main(argv=None):
    cfg = e1_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ladder", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--results", default=str(HERE / "results_cluster"))
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--n_train", type=int, default=None, help="smoke tests only: fewer items")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cpu_probe", action="store_true", help="scikit-learn instead of the GPU probe")
    ap.add_argument("--skip_done", action="store_true")
    a = ap.parse_args(argv)
    from shrinklab import data, models
    if a.n_train:
        cfg.update(n_train=a.n_train, n_val=max(50, a.n_train // 5), n_test=max(100, a.n_train // 2))
    if a.cpu_probe:
        fit = LY.fit_lr
    else:
        from shrinklab.gpu_probe import torch_fit as fit
    device = models.pick_device(a.device)
    k = data.n_classes(a.task)
    for name in a.models or cfg["ladders"][a.ladder]:
        out = Path(a.results) / "parts" / f"{a.task}_{name.replace('/', '__')}"
        if a.skip_done and (out / "depth_summary.json").exists():
            print(f"[E7] {a.task} {name}: done, skipped")
            continue
        t0 = time.time()
        tok = models.load_tokenizer(name)
        items = load_items(a.task, tok, cfg)
        lm = models.load_causal_lm(name, device)
        counts = models.count_params(lm)
        feats = {s: extract_all_layers(lm, tok, items[s]["texts"], device, a.batch_size, cfg["max_length"])
                 for s in SPLITS}
        n_blocks = feats["train"].shape[0] - 1
        del lm
        models.free_memory(device)
        print(f"[E7] {a.task} {name}: {n_blocks} blocks, features in {time.time() - t0:.0f}s")
        sweep(feats, {s: items[s]["labels"] for s in SPLITS}, items["test"]["uids"], k,
              {s: items[s]["n_opts"] for s in SPLITS}, size_function(counts, n_blocks, k), out, fit=fit,
              delta=a.delta, meta=dict(ladder=a.ladder or "custom", task=a.task, model=name, **counts),
              groups={s: items[s]["groups"] for s in SPLITS})
        del feats
        print(f"[E7] {a.task} {name}: finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
