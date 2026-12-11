"""Information measures in bits, for the shrinkage study (E8). Pure numpy/scipy: no model is run here.

Every quantity is in bits per decision (logarithms in base 2) on the same test items as E1.

  H_floor  cross-entropy of the best answer that ignores the input: answer frequencies learned on the training
           items (per question type for the typed-decisions tasks, whose options differ by question), scored on the
           test items. It is how much a decision is still uncertain for someone who knows the task but has not read
           the input. At most log2 K for K options.
  CE       cross-entropy of a model on the test answers: the average of -log2 p(correct answer).
  I        usable information = H_floor - CE (Xu et al. 2020, "V-information"): how many bits about the answer the
           model actually gets out of the input. 0 = no better than ignoring the input; H_floor = certain.
           CE is taken after a cross-fitted temperature (one number, fitted on one half of the test items and
           applied to the other half, then the halves swapped), so a model that ranks well but is over- or
           under-confident is not penalised for the scale of its scores. This is the round-1 / E6 convention.
  I_bias   the same after a cross-fitted temperature plus one bias per answer (K - 1 numbers). It removes a fixed
           preference for one answer word: prompted base models often answer "yes" to every item. Its parameters
           are fitted on labelled test halves, so it is the most any per-answer correction could do for prompting
           (an upper bound in prompting's favour), not a label-free method.
  H(Y)     the empirical Shannon entropy of the test answers (per question type for the typed tasks): what a perfect
           model would have to supply. H_floor is slightly above it when training and test answers differ in mix.
  format   for a prompted model whose saved scores are whole-vocabulary log-probabilities: the probability it puts
  bits     on the K answer words at all, and -log2 of it. A decision model spends 0 bits on the format by design.
  pooling  complementarity(a, b): a, b and both together (a weighted product of the two models' probabilities, one
           weight per model and one bias per answer, cross-fitted). What b adds to a = CE(a) - CE(a and b) in bits:
           ~0 means a already knows everything b knows about the answers.

Why bits as well as accuracy: accuracy only looks at the top answer, so two models with the same accuracy can know
very different amounts (one sure and right, one barely above a coin flip). Bits use the whole probability, are
additive, and are comparable across tasks with different numbers of options.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

LOG2E = 1.0 / np.log(2.0)


# ---------------------------------------------------------------------------------------------------------------
# Basic quantities

def log_softmax(z):
    return z - logsumexp(z, axis=1, keepdims=True)


def mask_options(z, n_opts=None):
    """Set the logits of options a question does not have (index >= n_opts) to -inf."""
    z = np.array(z, dtype=float)
    if n_opts is not None:
        k = z.shape[1]
        z[np.arange(k)[None, :] >= np.asarray(n_opts)[:, None]] = -np.inf
    return z


def logits_from_probs(probs, eps=1e-6):
    """Natural-log probabilities as logits; options with probability 0 stay impossible (-inf)."""
    p = np.asarray(probs, float)
    z = np.log(np.clip(p, eps, 1.0))
    z[p <= 0] = -np.inf
    return z


def ce_bits(logp, labels):
    """Mean -log2 p(label), from natural-log probabilities (n, K)."""
    labels = np.asarray(labels, int)
    return float(-np.mean(logp[np.arange(len(labels)), labels]) * LOG2E)


def item_ce_bits(logp, labels):
    labels = np.asarray(labels, int)
    return -logp[np.arange(len(labels)), labels] * LOG2E


def accuracy(logp, labels):
    return float(np.mean(np.argmax(logp, axis=1) == np.asarray(labels, int)))


def floor_logp(train_labels, test_labels, k, train_groups=None, test_groups=None, n_opts_test=None,
               n_opts_train=None, alpha=1.0):
    """Natural-log probabilities of the input-ignoring predictor for every test item.

    Answer frequencies are counted on the training items, with add-alpha smoothing over the options the question
    actually has; with groups (question types), per group, falling back to the overall frequencies for a group never
    seen in training. Returns (n_test, K) log-probabilities."""
    train_labels = np.asarray(train_labels, int)
    n_test = len(test_labels)
    no_test = np.full(n_test, k) if n_opts_test is None else np.asarray(n_opts_test, int)
    overall = np.bincount(train_labels, minlength=k).astype(float)
    if train_groups is None:
        counts = {None: overall}
        tg = [None] * n_test
    else:
        train_groups = np.asarray(train_groups)
        counts = {g: np.bincount(train_labels[train_groups == g], minlength=k).astype(float)
                  for g in np.unique(train_groups)}
        tg = list(test_groups)
    out = np.full((n_test, k), -np.inf)
    for i in range(n_test):
        c = counts.get(tg[i], overall)[: no_test[i]] + alpha
        out[i, : no_test[i]] = np.log(c / c.sum())
    return out


# ---------------------------------------------------------------------------------------------------------------
# Cross-fitted calibration: temperature, per-answer bias, or both

def _apply(z, theta, mode, k):
    t = np.exp(theta[0]) if mode in ("temperature", "affine") else 1.0
    b = np.zeros(k)
    if mode == "bias":
        b[1:] = theta
    elif mode == "affine":
        b[1:] = theta[1:]
    with np.errstate(invalid="ignore"):
        return log_softmax(z / t + b[None, :])


def _fit(z, y, mode, k):
    n_par = {"temperature": 1, "bias": k - 1, "affine": k}[mode]

    def nll(theta):
        lp = _apply(z, theta, mode, k)
        return -np.mean(lp[np.arange(len(y)), y])

    best = None
    for t0 in ((0.0,) if mode == "bias" else (0.0, 1.0, -1.0)):
        x0 = np.zeros(n_par)
        if mode != "bias":
            x0[0] = t0
        r = minimize(nll, x0, method="L-BFGS-B",
                     bounds=[(-6.0, 6.0)] * n_par if mode != "bias" else [(-30.0, 30.0)] * n_par)
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def crossfit(z, y, mode="temperature", n_opts=None, seed=0):
    """Calibrated natural-log probabilities for every item, each from parameters fitted on the other half.

    z: logits (n, K) (log-probabilities are fine); mode: 'none', 'temperature', 'bias' or 'affine'."""
    z = mask_options(z, n_opts)
    y = np.asarray(y, int)
    if mode == "none":
        return log_softmax(z)
    k = z.shape[1]
    idx = np.random.default_rng(seed).permutation(len(y))
    halves = (idx[: len(y) // 2], idx[len(y) // 2:])
    out = np.empty_like(z)
    for a, b in ((0, 1), (1, 0)):
        theta = _fit(z[halves[a]], y[halves[a]], mode, k)
        out[halves[b]] = _apply(z[halves[b]], theta, mode, k)
    return out


# ---------------------------------------------------------------------------------------------------------------
# One model, all measures

def model_information(z, y, h_floor_items, n_opts=None, seed=0, modes=("none", "temperature", "affine")):
    """Accuracy, CE and usable information (bits) of one model under each calibration mode.

    h_floor_items: per-item floor cross-entropy in bits (item_ce_bits of floor_logp), so that every quantity is an
    average over the same items. Returns a dict and the per-item usable information (for paired bootstraps)."""
    y = np.asarray(y, int)
    h_floor = float(np.mean(h_floor_items))
    out, items = dict(h_floor_bits=h_floor), {}
    for m in modes:
        lp = crossfit(z, y, m, n_opts, seed)
        ce_i = item_ce_bits(lp, y)
        tag = {"none": "raw", "temperature": "temp", "bias": "bias", "affine": "bias_temp"}[m]
        out[f"acc_{tag}"] = accuracy(lp, y)
        out[f"ce_bits_{tag}"] = float(ce_i.mean())
        out[f"info_bits_{tag}"] = h_floor - float(ce_i.mean())
        out[f"info_share_{tag}"] = (h_floor - float(ce_i.mean())) / h_floor if h_floor > 0 else np.nan
        items[tag] = h_floor_items - ce_i
    return out, items


def entropy_bits(labels, k, groups=None):
    """Empirical Shannon entropy of the answers (bits), conditional on the question type when groups are given:
    H(Y) or H(Y | type). This is the information a perfect model would have to supply per decision."""
    labels = np.asarray(labels, int)
    if groups is None:
        p = np.bincount(labels, minlength=k) / len(labels)
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())
    groups = np.asarray(groups)
    h = 0.0
    for g in np.unique(groups):
        m = groups == g
        h += m.mean() * entropy_bits(labels[m], k)
    return h


# ---------------------------------------------------------------------------------------------------------------
# The format: how much of a prompted model's output goes to the answer words at all

def looks_like_logprobs(z, tol=1e-4):
    """True when the saved scores are log-probabilities under the model's whole vocabulary (every finite value <= 0
    and the options' total probability <= 1), so that the probability mass on the answers can be read off them."""
    z = np.asarray(z, float)
    fin = z[np.isfinite(z)]
    return bool(len(fin) and fin.max() <= tol and np.all(logsumexp(z, axis=1) <= tol))


def answer_mass(z):
    """Per item: total probability the model puts on the K answer strings, and the 'format bits' -log2 of it.
    format bits = 0 when all of the output goes to the answers; 1 bit = half of it goes elsewhere."""
    lm = logsumexp(np.asarray(z, float), axis=1)
    return np.exp(lm), -lm * LOG2E


# ---------------------------------------------------------------------------------------------------------------
# Complementarity: does one model know something the other does not?

def _pool_apply(lps, theta, k, mask):
    """Weighted product of experts: log p = sum_j w_j log p_j + b (renormalised), b[0] = 0."""
    m = len(lps)
    z = sum(theta[j] * np.where(mask, lps[j], 0.0) for j in range(m))
    b = np.zeros(k)
    b[1:] = theta[m:]
    z = z + b[None, :]
    z[~mask] = -np.inf
    return log_softmax(z)


def pooled_crossfit(lps, y, n_opts=None, seed=0):
    """Cross-fitted pooling of one or more models' log-probabilities (same halves as crossfit): one weight per model
    plus one bias per answer, fitted on one half of the items and applied to the other half."""
    y = np.asarray(y, int)
    k = lps[0].shape[1]
    lps = [np.maximum(log_softmax(mask_options(lp, n_opts)), -50.0) for lp in lps]
    mask = np.ones_like(lps[0], dtype=bool) if n_opts is None else np.arange(k)[None, :] < np.asarray(n_opts)[:, None]
    m = len(lps)
    idx = np.random.default_rng(seed).permutation(len(y))
    halves = (idx[: len(y) // 2], idx[len(y) // 2:])
    out = np.empty_like(lps[0])
    for a, b in ((0, 1), (1, 0)):
        ha, hb = halves[a], halves[b]

        def nll(theta):
            lp = _pool_apply([x[ha] for x in lps], theta, k, mask[ha])
            return -np.mean(lp[np.arange(len(ha)), y[ha]])

        x0 = np.r_[np.ones(m) / m, np.zeros(k - 1)]
        r = minimize(nll, x0, method="L-BFGS-B", bounds=[(-10.0, 10.0)] * m + [(-30.0, 30.0)] * (k - 1))
        out[hb] = _pool_apply([x[hb] for x in lps], r.x, k, mask[hb])
    return out


def complementarity(z_a, z_b, y, h_floor_items, n_opts=None, seed=0, B=2000):
    """Usable information of model a alone, b alone and both pooled (bits), and what each adds to the other with
    paired-bootstrap 90% intervals. 'b adds ~0 bits to a' means a already knows everything b knows about the answers."""
    y = np.asarray(y, int)
    h = np.asarray(h_floor_items, float)
    ce = {}
    for name, lps in (("a", [z_a]), ("b", [z_b]), ("ab", [z_a, z_b])):
        ce[name] = item_ce_bits(pooled_crossfit(lps, y, n_opts, seed), y)
    out = {f"info_{n}": float(np.mean(h - c)) for n, c in ce.items()}
    for gain, (full, part) in (("b_adds_to_a", ("ab", "a")), ("a_adds_to_b", ("ab", "b"))):
        m, lo, hi = paired_bootstrap(ce[part] - ce[full], B=B, seed=seed)
        out[gain], out[gain + "_lo"], out[gain + "_hi"] = m, lo, hi
    return out


def paired_bootstrap(diff_items, B=2000, seed=0, alpha=0.10):
    """Mean of a per-item difference and its (1 - alpha) percentile interval over resampled items."""
    d = np.asarray(diff_items, float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(B, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d.mean()), float(lo), float(hi)


# ---------------------------------------------------------------------------------------------------------------
# The output channel: what changes when the output shrinks from a vocabulary to K answers

def output_channel(vocab, d_model, k, tied):
    """Bits and coefficients of the two output layers of one model.

    A word-output layer scores `vocab` words: at most log2(vocab) bits per generated token, vocab x d_model
    coefficients (0 extra when tied to the input embedding). A decision head scores K answers: at most log2 K
    bits per decision, K x d_model + K coefficients."""
    return dict(bits_per_token=float(np.log2(vocab)), bits_per_decision=float(np.log2(k)),
                word_layer_coeffs=0 if tied else int(vocab * d_model), head_coeffs=int(k * d_model + k),
                coeff_ratio=(vocab * d_model) / (k * d_model + k) if not tied else np.nan)
