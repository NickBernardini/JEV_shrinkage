"""Scores for decision models, with the round-1 conventions (log-loss floor 0.005, ECE with 15 bins).

probs: array (n, K) of option probabilities; y: array (n,) of label indices.
"""

import numpy as np
from scipy.optimize import minimize_scalar

LOG_FLOOR = 0.005


def _norm(probs):
    p = np.asarray(probs, float)
    return p / p.sum(1, keepdims=True)


def softmax(z, n_opts=None):
    """Row-wise softmax. n_opts (optional, one int per row): only the first n_opts[i] options of row i are valid
    (tasks whose questions have different numbers of options); the others get probability 0."""
    z = np.asarray(z, float).copy()
    if n_opts is not None:
        z[np.arange(z.shape[1])[None, :] >= np.asarray(n_opts)[:, None]] = -np.inf
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def mask_probs(probs, n_opts):
    """Zero the invalid options of each row and renormalise (for classifiers trained without masks, e.g. probes)."""
    p = np.asarray(probs, float).copy()
    p[np.arange(p.shape[1])[None, :] >= np.asarray(n_opts)[:, None]] = 0.0
    return p / np.clip(p.sum(1, keepdims=True), 1e-12, None)


def accuracy(probs, y):
    return float((np.argmax(probs, 1) == np.asarray(y)).mean())


def log_loss(probs, y, floor=LOG_FLOOR):
    p = _norm(probs)[np.arange(len(y)), np.asarray(y)]
    return float(-np.log(np.clip(p, floor, 1.0)).mean())


def brier(probs, y):
    p = _norm(probs)
    onehot = np.eye(p.shape[1])[np.asarray(y)]
    return float(((p - onehot) ** 2).sum(1).mean())


def ece(probs, y, n_bins=15):
    """Expected calibration error of the top answer: average |accuracy - confidence| over confidence bins."""
    p = _norm(probs)
    conf = p.max(1)
    correct = (p.argmax(1) == np.asarray(y)).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def fit_temperature(logits, y):
    """Scalar T > 0 minimising the log loss of softmax(logits / T). T > 1 means the raw model was overconfident.
    For a model that only gives probabilities, pass log(probs) as logits."""
    z = np.asarray(logits, float)
    y = np.asarray(y)

    def nll(log_t):
        t = z / np.exp(log_t)
        t = t - t.max(1, keepdims=True)
        lp = t - np.log(np.exp(t).sum(1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()

    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(r.x))


def crossfit_temperature(probs, y, seed=0):
    """Round-1 convention: fit T on one half of the test items, apply it to the other half, and vice versa.
    Returns (calibrated probs, mean T)."""
    p = np.clip(_norm(probs), 1e-12, 1.0)
    z = np.log(p)
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    halves = [perm[: len(y) // 2], perm[len(y) // 2:]]
    out = np.empty_like(p)
    ts = []
    for a, b in ((0, 1), (1, 0)):
        t = fit_temperature(z[halves[a]], y[halves[a]])
        out[halves[b]] = softmax(z[halves[b]] / t)
        ts.append(t)
    return out, float(np.mean(ts))


def auroc_correct(probs, y):
    """How well confidence ranks right answers above wrong ones (0.5 = random, 1 = perfect)."""
    from sklearn.metrics import roc_auc_score
    p = _norm(probs)
    correct = (p.argmax(1) == np.asarray(y)).astype(int)
    if correct.min() == correct.max():
        return float("nan")
    return float(roc_auc_score(correct, p.max(1)))


def summarize(probs, y):
    p = _norm(probs)
    return dict(n=int(len(y)), accuracy=accuracy(p, y), log_loss=log_loss(p, y), brier=brier(p, y),
                ece=ece(p, y), auroc=auroc_correct(p, y), mean_conf=float(p.max(1).mean()))
