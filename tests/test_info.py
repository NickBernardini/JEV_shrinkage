"""Checks of shrinklab/info.py on synthetic data with known answers. Run: python tests/test_info.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shrinklab import info  # noqa: E402

rng = np.random.default_rng(0)


def test_floor_binary():
    y_tr = rng.integers(0, 2, 5000)
    y_te = rng.integers(0, 2, 2000)
    lp = info.floor_logp(y_tr, y_te, 2)
    h = info.ce_bits(lp, y_te)
    assert abs(h - 1.0) < 0.01, h


def test_floor_groups_and_options():
    # two question types: type a always answer 0 (of 2), type b uniform over 4 options
    g_tr = np.array(["a"] * 1000 + ["b"] * 1000)
    y_tr = np.r_[np.zeros(1000, int), rng.integers(0, 4, 1000)]
    g_te = np.array(["a"] * 500 + ["b"] * 500)
    y_te = np.r_[np.zeros(500, int), rng.integers(0, 4, 500)]
    nopt = np.r_[np.full(500, 2), np.full(500, 4)]
    lp = info.floor_logp(y_tr, y_te, 5, g_tr, g_te, n_opts_test=nopt)
    assert np.all(np.isinf(lp[:500, 2:])) and np.all(np.isinf(lp[500:, 4:]))
    h_a = info.ce_bits(lp[:500], y_te[:500])
    h_b = info.ce_bits(lp[500:], y_te[500:])
    assert h_a < 0.01 and abs(h_b - 2.0) < 0.05, (h_a, h_b)


def test_perfect_and_useless_models():
    y = rng.integers(0, 4, 2000)
    h_items = info.item_ce_bits(info.floor_logp(rng.integers(0, 4, 5000), y, 4), y)
    perfect = np.full((2000, 4), -5.0)
    perfect[np.arange(2000), y] = 5.0
    out, _ = info.model_information(perfect, y, h_items)
    assert out["acc_raw"] == 1.0 and out["info_share_temp"] > 0.98, out
    noise = rng.normal(size=(2000, 4))
    out, _ = info.model_information(noise, y, h_items)
    # cross-fitting: a model with no information must not look informative
    assert out["info_bits_temp"] < 0.01 and out["info_bits_bias_temp"] < 0.02, out


def test_temperature_and_bias_corrections():
    n = 4000
    y = rng.integers(0, 2, n)
    signal = (2 * y - 1) * 1.0 + rng.normal(size=n)          # an informative score
    z = np.c_[np.zeros(n), signal]
    h_items = info.item_ce_bits(info.floor_logp(rng.integers(0, 2, 5000), y, 2), y)
    over = z * 8.0                                           # same ranking, far too confident
    o1, _ = info.model_information(over, y, h_items)
    assert o1["ce_bits_raw"] > o1["ce_bits_temp"] + 0.3, o1
    skew = z.copy()
    skew[:, 0] += 3.0                                        # always prefers answer 0
    o2, _ = info.model_information(skew, y, h_items)
    assert o2["acc_raw"] < 0.6 and o2["acc_bias_temp"] > 0.80, o2
    assert o2["info_bits_bias_temp"] > o2["info_bits_temp"] + 0.05, o2


def test_masked_options_crossfit():
    n = 1000
    nopt = rng.choice([2, 3, 5], size=n)
    y = np.array([rng.integers(0, m) for m in nopt])
    z = rng.normal(size=(n, 5))
    z[np.arange(n), y] += 2.0
    lp = info.crossfit(z, y, "affine", n_opts=nopt)
    assert np.all(np.isinf(lp[np.arange(5)[None, :] >= nopt[:, None]]))
    assert np.allclose(np.exp(lp).sum(1), 1.0)


def test_paired_bootstrap_and_channel():
    d = rng.normal(0.1, 1.0, 3000)
    m, lo, hi = info.paired_bootstrap(d)
    assert lo < m < hi and lo > 0.0
    c = info.output_channel(50304, 512, 2, tied=False)
    assert abs(c["bits_per_token"] - 15.62) < 0.01 and c["bits_per_decision"] == 1.0
    assert c["word_layer_coeffs"] == 50304 * 512 and c["head_coeffs"] == 1026


def test_entropy_and_format_bits():
    assert abs(info.entropy_bits(np.arange(4000) % 4, 4) - 2.0) < 1e-9
    g = np.array(["a"] * 100 + ["b"] * 100)
    y = np.r_[np.zeros(100, int), np.arange(100) % 2]
    assert abs(info.entropy_bits(y, 2, g) - 0.5) < 1e-9          # half the items certain, half a coin flip
    z = np.log(np.tile([0.3, 0.2], (10, 1)))
    assert info.looks_like_logprobs(z) and not info.looks_like_logprobs(z + 2.0)
    mass, fb = info.answer_mass(z)
    assert np.allclose(mass, 0.5) and np.allclose(fb, 1.0)


def test_complementarity():
    n = 4000
    y = rng.integers(0, 2, n)
    s1 = (2 * y - 1) * 0.8 + rng.normal(size=n)                  # two independent noisy views of the answer
    s2 = (2 * y - 1) * 0.8 + rng.normal(size=n)
    za, zb = np.c_[np.zeros(n), s1], np.c_[np.zeros(n), s2]
    h_items = info.item_ce_bits(info.floor_logp(rng.integers(0, 2, 5000), y, 2), y)
    c = info.complementarity(za, zb, y, h_items)
    assert c["b_adds_to_a"] > 0.05 and c["b_adds_to_a_lo"] > 0, c   # b knows something a does not
    c2 = info.complementarity(za, za * 1.7 + 0.3, y, h_items)         # b is a rescaled copy of a
    assert abs(c2["b_adds_to_a"]) < 0.01 and c2["b_adds_to_a_lo"] <= 0.0 + 1e-3, c2
    nopt = rng.choice([2, 3], size=n)
    y3 = np.array([rng.integers(0, m) for m in nopt])
    z3 = rng.normal(size=(n, 3))
    z3[np.arange(n), y3] += 1.5
    c3 = info.complementarity(z3, rng.normal(size=(n, 3)), y3, np.ones(n), n_opts=nopt)
    assert np.isfinite(list(c3.values())).all() and abs(c3["b_adds_to_a"]) < 0.02, c3


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
    print("ALL INFO TESTS PASSED")
