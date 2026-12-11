"""Accuracy-vs-size curves and shrink ratios.

Conventions: accuracies are fractions in [0, 1]; sizes are parameter counts N; we work in x = log10 N.

The curve model ("logistic in log-size"):
    A(N) = f + (c - f) * sigmoid(s * (log10 N - m))
      f = floor (accuracy of always answering the most frequent label), c = ceiling,
      m = log10 of the size that gets half-way from floor to ceiling, s = steepness (per factor of 10 in size).
Headroom fraction u = (A - f) / (c - f). Inverting the curve:
    log10 N(u) = m + logit(u) / s
Shrink ratio at the same u for a general family (gen) and a decision family (dec):
    log10 R(u) = (m_gen - m_dec) + logit(u) * (1/s_gen - 1/s_dec)  =  Delta + delta * logit(u)
Delta = shift (orders of magnitude of shrinkage at the half-way point); delta = tilt (how shrinkage changes toward
the ceiling; delta > 0 means the decision curve is steeper and shrinkage grows near the ceiling).
"""

import numpy as np
from scipy.optimize import least_squares


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def logit(u):
    u = np.clip(np.asarray(u, float), 1e-9, 1 - 1e-9)
    return np.log(u / (1.0 - u))


def logistic_acc(x, m, s, floor, ceil):
    return floor + (ceil - floor) * sigmoid(s * (np.asarray(x, float) - m))


def fit_logistic(x, acc, floor, ceil, n=None, m_bounds=(5.0, 15.0), s_bounds=(0.05, 20.0)):
    """Weighted least-squares fit of (m, s) with floor and ceiling held fixed.

    n: number of test items behind each accuracy (binomial weights n / p(1-p)); None = equal weights.
    Returns dict(m, s, rss, at_bound). at_bound=True means the data do not pin the curve down inside the
    allowed range (e.g. a curve that never rises above the floor): treat its m as a bound, not an estimate.
    """
    x = np.asarray(x, float)
    acc = np.asarray(acc, float)
    if n is None:
        w = np.ones_like(acc)
    else:
        p = np.clip(acc, 0.02, 0.98)
        w = np.asarray(n, float) / (p * (1.0 - p))
    w = w / w.mean()

    def resid(theta):
        m, log_s = theta
        return np.sqrt(w) * (logistic_acc(x, m, np.exp(log_s), floor, ceil) - acc)

    u = (acc - floor) / (ceil - floor)
    order = np.argsort(x)
    u_run = np.maximum.accumulate(u[order])
    if u_run.min() < 0.5 < u_run.max():
        m0 = float(np.interp(0.5, u_run, x[order]))
    else:
        m0 = float(x.max() + 1.0) if u_run.max() <= 0.5 else float(x.min() - 1.0)
    m0 = float(np.clip(m0, m_bounds[0] + 1e-3, m_bounds[1] - 1e-3))
    lo = [m_bounds[0], np.log(s_bounds[0])]
    hi = [m_bounds[1], np.log(s_bounds[1])]
    best = None
    for s0 in (0.5, 1.0, 2.0, 4.0):
        r = least_squares(resid, x0=[m0, np.log(s0)], bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    m, s = float(best.x[0]), float(np.exp(best.x[1]))
    at_bound = bool(min(m - m_bounds[0], m_bounds[1] - m) < 1e-2
                    or min(np.log(s) - lo[1], hi[1] - np.log(s)) < 1e-2)
    return dict(m=m, s=s, rss=float(2 * best.cost), at_bound=at_bound)


def log10_size_at(u, fit):
    return fit["m"] + logit(u) / fit["s"]


def shrink_params(gen, dec):
    """(Delta, delta) of the law log10 R(u) = Delta + delta * logit(u)."""
    return gen["m"] - dec["m"], 1.0 / gen["s"] - 1.0 / dec["s"]


def log10_R(u, gen, dec):
    return log10_size_at(u, gen) - log10_size_at(u, dec)


# ---------------------------------------------------------------------------------------------------------------
# Nonparametric matched-accuracy ratios (no curve shape assumed)

def isotonic_increasing(y, w=None):
    """Pool-adjacent-violators: the closest non-decreasing sequence to y (weighted least squares)."""
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    vals, wts, cnts = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi)
        wts.append(wi)
        cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            ws = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / ws
            c = cnts[-2] + cnts[-1]
            vals[-2:] = [v]
            wts[-2:] = [ws]
            cnts[-2:] = [c]
    return np.repeat(vals, cnts)


def size_at_accuracy(x, acc, target):
    """log10 N at which the monotone (isotonic) version of the curve first reaches `target`.

    Linear interpolation in log10 N between the two bracketing sizes.
    Returns (log10N, status): 'interpolated'; 'above_range' (never reached: the true N is LARGER than the largest
    size, so the value returned is a lower bound); 'below_range' (already reached by the smallest size: the true N
    is at most the smallest size, so the value returned is an upper bound).
    """
    x = np.asarray(x, float)
    order = np.argsort(x)
    xs = x[order]
    a = isotonic_increasing(np.asarray(acc, float)[order])
    if target > a[-1]:
        return float(xs[-1]), "above_range"
    if target <= a[0]:
        return float(xs[0]), "below_range"
    j = int(np.argmax(a >= target))
    x0, x1, a0, a1 = xs[j - 1], xs[j], a[j - 1], a[j]
    return float(x0 + (target - a0) / (a1 - a0) * (x1 - x0)), "interpolated"


def matched_ratios(gen_x, gen_acc, dec_x, dec_acc):
    """For every decision-model point: the general size reaching the same accuracy, and log10 R.

    bound: '=' estimate, '>' lower bound (general family never got there), '<' upper bound (general family was
    already there at its smallest size).
    """
    rows = []
    for xd, ad in zip(dec_x, dec_acc):
        xg, status = size_at_accuracy(gen_x, gen_acc, ad)
        rows.append(dict(dec_log10N=float(xd), dec_acc=float(ad), gen_log10N=xg, log10R=xg - float(xd),
                         bound={"interpolated": "=", "above_range": ">", "below_range": "<"}[status]))
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Uncertainty

def bootstrap_published(x_gen, acc_gen, n_gen, x_dec, acc_dec, n_dec, floor, ceil, B=500, seed=0,
                        u_grid=(0.25, 0.5, 0.75)):
    """Parametric bootstrap for published accuracies (no per-item data): redraw each point as Binomial(n, p)/n,
    refit both curves, recompute Delta, delta and log10 R(u). Returns an array (B, 3 + len(u_grid))."""
    rng = np.random.default_rng(seed)
    acc_gen = np.clip(np.asarray(acc_gen, float), 0, 1)
    acc_dec = np.clip(np.asarray(acc_dec, float), 0, 1)
    n_gen = np.asarray(n_gen, int)
    n_dec = np.asarray(n_dec, int)
    out = []
    for _ in range(B):
        ag = rng.binomial(n_gen, acc_gen) / n_gen
        ad = rng.binomial(n_dec, acc_dec) / n_dec
        g = fit_logistic(x_gen, ag, floor, ceil, n_gen)
        d = fit_logistic(x_dec, ad, floor, ceil, n_dec)
        D, dl = shrink_params(g, d)
        out.append([D, dl] + [float(log10_R(u, g, d)) for u in u_grid] + [float(g["at_bound"] or d["at_bound"])])
    return np.array(out)


def paired_item_bootstrap(correct_by_model, B=1000, seed=0):
    """Resample test items (the same items for every model) -> array (B, n_models) of accuracies.

    correct_by_model: array (n_models, n_items) of 0/1 correctness on a shared test set. Used for E1, where we
    have per-item predictions, so the uncertainty of every curve and ratio comes from the same resamples.
    """
    c = np.asarray(correct_by_model, float)
    rng = np.random.default_rng(seed)
    n = c.shape[1]
    idx = rng.integers(0, n, size=(B, n))
    return np.stack([c[:, i].mean(1) for i in idx])
