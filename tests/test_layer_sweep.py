"""End-to-end check of the E7 sweep on synthetic 'hidden states' stored as fp16 memmaps (as the GPU job stores them).
Run: python tests/test_layer_sweep.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "04_experiments" / "E7_decision_depth"))
import run_layer_sweep as E7  # noqa: E402

rng = np.random.default_rng(0)


def make_feats(tmp, y, strengths, d, name, k):
    base = rng.normal(size=(len(y), d))
    mm = np.lib.format.open_memmap(tmp / f"{name}.npy", mode="w+", dtype=np.float16, shape=(len(strengths), len(y), d))
    for l, s in enumerate(strengths):
        x = base.copy()
        x[:, :k] += s * np.eye(k)[y] * 2  # the answer shows up in the first k coordinates from some layer on
        mm[l] = x
    mm.flush()
    return np.load(tmp / f"{name}.npy", mmap_mode="r")


def run_case(k, n_opts=False):
    strengths = [0.0, 0.0, 0.3, 1.5, 1.5, 1.5]          # decision available from block 3 of 5
    n = dict(train=1200, val=400, test=800)
    d = 16
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        y, nopt = {}, {}
        for s, m in n.items():
            if n_opts:
                nopt[s] = rng.choice([2, k], size=m)
                y[s] = np.array([rng.integers(0, o) for o in nopt[s]])
            else:
                nopt[s] = None
                y[s] = rng.integers(0, k, m)
        feats = {s: make_feats(t, y[s], strengths, d, s, k) for s in n}
        size_at = lambda l: 1000 + 100 * l + k * d + k  # noqa: E731
        out = t / "out"
        summ = E7.sweep(feats, y, [f"u{i}" for i in range(n["test"])], k, nopt, size_at, out, delta=0.02,
                        lc_sizes=(8, 64, 10 ** 9), lc_seeds=(0, 1), meta=dict(task="synthetic", model="toy"),
                        log=lambda *_: None)
        lp = pd.read_csv(out / "layer_probe.csv")
        lc = pd.read_csv(out / "learning_curve.csv")
        z = np.load(out / "layer_test_probs.npz")
        js = json.loads((out / "depth_summary.json").read_text())
    assert summ["lstar_val"] == 3 and summ["lstar_seq"] == 3, summ
    assert abs(summ["R_depth"] - (1000 + 500 + k * d + k) / (1000 + 300 + k * d + k)) < 1e-9
    assert list(lp.layer) == list(range(6)) and lp.test_acc.iloc[0] < lp.test_acc.iloc[-1]
    assert lp.mdl_bits.iloc[0] > lp.mdl_bits.iloc[-1], lp[["layer", "mdl_bits"]]
    assert set(lc.which) == {"last", "lstar", "best"} and lc.n_train.max() == n["train"]
    assert z["probs"].shape == (6, n["test"], k) and np.allclose(z["probs"].sum(2), 1, atol=1e-4)
    if n_opts:
        assert np.all(z["probs"][:, nopt["test"] == 2, 2:] == 0)
    assert js["lstar_val"] == 3
    return summ


if __name__ == "__main__":
    s = run_case(2)
    print("ok binary:", {k: s[k] for k in ("lstar_val", "lstar_seq", "best_layer", "R_depth")})
    s = run_case(3, n_opts=True)
    print("ok 3-way with 2- and 3-option items:", {k: s[k] for k in ("lstar_val", "lstar_seq", "best_layer")})
    print("ALL SWEEP TESTS PASSED")
