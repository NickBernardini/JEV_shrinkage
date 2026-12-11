"""E1, family 2 (probe): freeze each ladder model, take the last-token hidden state at 1/4, 1/2, 3/4 and full depth,
and fit a logistic regression on the labels (C chosen on validation).

The probe measures whether the decision is already readable inside the general model. Comparing it with the prompted
curve isolates the cost of inferring the task from a prompt (R_infer); keeping only the first l blocks gives the
smallest prefix that still carries the decision.

Example:  python 04_experiments/E1_student_ladder/run_probe.py --task imdb --ladder pythia
Writes results/preds/probe/<task>/<model>_L<l>.npz and appends to results/probe_summary.csv (one row per layer).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from shrinklab import data, metrics, models, runner  # noqa: E402


def main(argv=None):
    cfg = runner.load_config(HERE)
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--ladder", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--n_train", type=int, default=cfg["n_train"])
    ap.add_argument("--n_val", type=int, default=cfg["n_val"])
    ap.add_argument("--n_test", type=int, default=cfg["n_test"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results", default=str(HERE / "results"))
    ap.add_argument("--skip_done", action="store_true", help="skip models already in the summary (resume)")
    ap.add_argument("--dtype", default="auto", help="auto = fp32; lower only after scripts/check_precision.py")
    a = ap.parse_args(argv)
    names = a.models or cfg["ladders"][a.ladder]
    device = models.pick_device(a.device)
    k = data.n_classes(a.task)

    for name in names:
        if a.skip_done and runner.already_done(a.results, "probe", a.task, name):
            print(f"[probe] {a.task} {name}: already done, skipped")
            continue
        t0 = time.time()
        tok = models.load_tokenizer(name)
        lm = models.load_causal_lm(name, device, dtype=a.dtype)
        counts = models.count_params(lm)
        d = runner.prepare(a.task, tok, a.n_train, a.n_val, a.n_test, cfg["seed"], cfg["max_field_tokens"])
        feats = {}
        for split in ("train", "val", "test"):
            feats[split], n_layers = models.last_token_features(lm, tok, d[f"X_{split}"], device,
                                                                 cfg["probe_layer_fracs"], a.batch_size,
                                                                 cfg["max_length"])
        rows = []  # written together after the last layer, so an interrupted model is redone in full on resume
        for layer in sorted(feats["test"]):
            clf, sc, C = models.fit_probe(feats["train"][layer], d["y_train"], feats["val"][layer], d["y_val"])
            val_acc = float((clf.predict(sc.transform(feats["val"][layer])) == d["y_val"]).mean())
            p = clf.predict_proba(sc.transform(feats["test"][layer]))
            probs = np.zeros((len(p), k))  # a class absent from the training sample gets probability 0
            probs[:, clf.classes_.astype(int)] = p
            if runner.variable_options(a.task):  # zero the letters this question does not have
                probs = metrics.mask_probs(probs, d["n_opts_test"])
            runner.save_preds(a.results, "probe", a.task, f"{name}_L{layer}", d["uid_test"], d["y_test"], probs)
            row = runner.score_row(a.task, "probe", name, probs, d["y_test"], layer=layer, n_layers=n_layers,
                                   C=C, val_accuracy=val_acc,
                                   params=models.prefix_params(counts, layer, n_layers, k),
                                   params_full_depth=models.prefix_params(counts, n_layers, n_layers, k),
                                   minutes=(time.time() - t0) / 60, **counts)
            rows.append(row)
            print(f"[probe] {a.task} {name} layer {layer}/{n_layers}: acc {row['accuracy']:.3f} (val {val_acc:.3f})")
        for row in rows:
            runner.append_summary(a.results, "probe", row)
        del lm, feats
        models.free_memory(device)


if __name__ == "__main__":
    main()
