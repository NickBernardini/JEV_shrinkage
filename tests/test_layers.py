"""Checks of shrinklab/layers.py on synthetic 'layers' with known information. Run: python tests/test_layers.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrinklab import layers as L  # noqa: E402

rng = np.random.default_rng(0)
n_tr, n_va, n_te, d, k = 1500, 500, 1000, 32, 2


def make_layer(y, strength):
    """Features whose first coordinate carries the label with the given strength (0 = pure noise)."""
    x = rng.normal(size=(len(y), d))
    x[:, 0] += strength * (2 * y - 1)
    return x


def test_first_sufficient_layer():
    y_tr, y_va, y_te = (rng.integers(0, k, n) for n in (n_tr, n_va, n_te))
    strengths = {1: 0.0, 2: 0.2, 3: 1.5, 4: 1.5, 5: 1.5, 6: 1.5}  # the decision appears at layer 3
    val_acc, correct = {}, {}
    for l, s in strengths.items():
        r = L.probe_layer(make_layer(y_tr, s), y_tr, make_layer(y_va, s), y_va, make_layer(y_te, s), k)
        val_acc[l] = r["val_acc"]
        correct[l] = (r["test_probs"].argmax(1) == y_te).astype(float)
    out = L.first_sufficient_layer(sorted(strengths), val_acc, correct, delta=0.02)
    assert out["layer"] == 3, (out, val_acc)
    assert out["passes"]


def test_first_sufficient_layer_seq():
    y_tr, y_te = rng.integers(0, k, n_tr), rng.integers(0, k, n_te)
    strengths = {1: 0.0, 2: 0.2, 3: 1.5, 4: 1.5, 5: 1.5}
    base_tr, base_te = rng.normal(size=(n_tr, d)), rng.normal(size=(n_te, d))  # a shared residual stream

    def layer(base, y, s):
        x = base.copy()
        x[:, 0] += s * (2 * y - 1)
        return x
    correct = {}
    for l, s in strengths.items():
        r = L.probe_layer(layer(base_tr, y_tr, s), y_tr, layer(base_te, y_te, s), y_te, layer(base_te, y_te, s), k)
        correct[l] = (r["test_probs"].argmax(1) == y_te).astype(float)
    out = L.first_sufficient_layer_seq(sorted(strengths), correct, correct[5], delta=0.02)
    assert out["layer"] == 3 and out["passes"], out
    perfect = np.ones(n_te)                                   # a reference no probe reaches
    out = L.first_sufficient_layer_seq(sorted(strengths), correct, perfect, delta=0.02)
    assert out["layer"] is None and not out["passes"], out


def test_noninferiority_detects_worse_layer():
    a = (rng.random(2000) < 0.80).astype(float)
    b = (rng.random(2000) < 0.70).astype(float)
    assert not L.noninferiority(b, a, delta=0.01)["passes"]
    assert L.noninferiority(a, a, delta=0.01)["passes"]


def test_mdl_orders_layers():
    y = rng.integers(0, k, 2000)
    good = L.mdl_online(make_layer(y, 1.5), y, k)
    bad = L.mdl_online(make_layer(y, 0.0), y, k)
    assert good["compression"] > 1.3 and 0.85 < bad["compression"] < 1.1, (good, bad)
    assert good["codelength_bits"] < bad["codelength_bits"]


def test_learning_curve_rises():
    y_pool, y_te = rng.integers(0, k, 2000), rng.integers(0, k, 1000)
    rows = L.learning_curve(make_layer(y_pool, 1.0), y_pool, make_layer(y_te, 1.0), y_te, k,
                            sizes=(8, 64, 512, 2000), seeds=(0, 1))
    acc = {}
    for r in rows:
        acc.setdefault(r["n_train"], []).append(r["acc"])
    m = {n: np.mean(v) for n, v in acc.items()}
    assert m[8] < m[2000] and m[2000] > 0.80, m


def test_variable_options_probs():
    y = rng.integers(0, 3, 600)
    nopt = np.full(600, 3)
    nopt[:300] = 2
    y[:300] = rng.integers(0, 2, 300)
    x = rng.normal(size=(600, 8))
    clf = L.fit_lr(x, y, 1.0)
    p = L.full_probs(clf, x, 5, nopt)
    assert np.allclose(p.sum(1), 1.0) and np.all(p[:300, 2:] == 0) and np.all(p[:, 3:] == 0)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
    print("ALL LAYER TESTS PASSED")
