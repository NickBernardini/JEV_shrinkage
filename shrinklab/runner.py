"""Shared plumbing for the experiment scripts: data preparation, saving per-item predictions and summary rows.

Per-item predictions go to <results>/preds/<family>/<task>/<model>.npz (uids, labels, probs[, logits]) so that the
analysis can resample the SAME test items for every model (paired bootstrap). One summary row per model and setting
is appended to <results>/<family>_summary.csv.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from shrinklab import data, metrics


def safe(name):
    return str(name).rstrip("/").replace("/", "__")


def load_config(exp_dir):
    with open(Path(exp_dir) / "config.json") as f:
        return json.load(f)


def prepare(task, tok, n_train, n_val, n_test, seed, max_field_tokens):
    """Load the fixed-seed subsamples and render every prompt once with the model's tokenizer."""
    out = {}
    for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        rows = data.load_task(task, split, n, seed) if n else []
        out[split] = rows
        out[f"X_{split}"] = [data.render(task, r, tok, max_field_tokens) for r in rows]
        out[f"y_{split}"] = np.array([r["label"] for r in rows], dtype=int)
        out[f"uid_{split}"] = np.array([r["uid"] for r in rows])
        # number of valid options per item: K for fixed-option tasks; per question for typed_all
        out[f"n_opts_{split}"] = np.array([r.get("n_options", data.n_classes(task)) for r in rows], dtype=int)
    return out


def variable_options(task):
    return bool(data.TASKS[task].get("variable_options"))


def save_preds(results, family, task, model, uids, labels, probs, **extra):
    path = Path(results) / "preds" / family / task / f"{safe(model)}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, uids=uids, labels=labels, probs=probs, **extra)
    return path


def append_summary(results, family, row):
    path = Path(results) / f"{family}_summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(row, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)
    return path


def already_done(results, family, task, model, **match):
    """True if <results>/<family>_summary.csv already has a row for this task and model (and the matched fields):
    lets an interrupted run resume where it stopped (--skip_done)."""
    path = Path(results) / f"{family}_summary.csv"
    if not path.exists():
        return False
    s = pd.read_csv(path)
    m = (s.task == task) & (s.model == model)
    for k, v in match.items():
        if k in s:
            m &= s[k] == v
    return bool(m.any())


def score_row(task, family, model, probs, labels, **fields):
    return dict(task=task, family=family, model=model, **fields, **metrics.summarize(probs, labels))
