"""Decision depth (E7): at which layer does a linear readout already decide as well as the whole model, how many bits
does it cost to teach the decision at that layer, and how many labelled examples does it need?

Pure numpy / scikit-learn by default; every fitting function takes fit=... so the cluster job runs the same
definitions on a GPU with shrinklab.gpu_probe.torch_fit (same objective as scikit-learn).

Definitions
  probe at layer l   logistic regression on the last-token hidden state after block l (features standardised with
                     the training pool's mean and spread), regularisation C chosen on validation accuracy.
  reference          the probe on the final layer: a linear readout of the whole model.
  first sufficient   l* = the first layer whose VALIDATION accuracy is within `delta` (default 1 point) of the
  layer              reference's validation accuracy. Choosing on validation keeps the test set for the check:
                     on test, a paired bootstrap must put the 90% interval of acc(l*) - acc(reference) above -delta
                     (a one-sided non-inferiority test at the 5% level). If it fails, the next layer that passes on
                     validation is tried, so l* is never reported on a test-set failure.
  truncated size     embedding + the first l* blocks + K-way head (models.prefix_params): the coefficients a model cut
                     after block l* keeps. R_depth = full decision-model size / truncated size.
  MDL code length    Voita & Titov (2020) online code: the training items are sent in blocks; each block is coded with
                     a probe trained on all earlier blocks, its C chosen by cross-validation on those blocks, mixed
                     with a uniform code (weight 0.001); the first blocks use add-one answer frequencies (see
                     mdl_online). Fewer bits = the decision is easier to learn from that layer.
                     Compression = uniform code / online code.
  label efficiency   probe accuracy against the number of labelled training items (stratified subsamples, several
                     seeds); C chosen by 3-fold cross-validation inside the subsample when every class has 3 items.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

CS = (0.01, 0.1, 1.0, 10.0)
MDL_FRACS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.0625, 0.125, 0.25, 0.5, 1.0)


# ---------------------------------------------------------------------------------------------------------------
# Probes

def standardiser(x_pool):
    mu = x_pool.mean(axis=0)
    sd = x_pool.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return lambda x: (x - mu) / sd


def fit_lr(x, y, C, max_iter=3000):
    return LogisticRegression(C=C, max_iter=max_iter).fit(x, y)


def full_probs(clf, x, k, n_opts=None):
    """(n, K) probabilities with a column for every class (0 for classes absent from training and for options the
    question does not have), renormalised over the remaining options."""
    p = np.zeros((len(x), k))
    p[:, clf.classes_.astype(int)] = clf.predict_proba(x)
    if n_opts is not None:
        p[np.arange(k)[None, :] >= np.asarray(n_opts)[:, None]] = 0.0
        s = p.sum(1, keepdims=True)
        p = np.where(s > 0, p / np.where(s > 0, s, 1), 1.0 / np.asarray(n_opts)[:, None] *
                     (np.arange(k)[None, :] < np.asarray(n_opts)[:, None]))
    return p


def probe_layer(x_tr, y_tr, x_va, y_va, x_te, k, n_opts_va=None, n_opts_te=None, Cs=CS, fit=fit_lr):
    """Fit the probe on one layer; returns dict(C, val_acc, val_probs, test_probs)."""
    z = standardiser(x_tr)
    xtr, xva, xte = z(x_tr), z(x_va), z(x_te)
    best = None
    for C in Cs:
        clf = fit(xtr, y_tr, C)
        pva = full_probs(clf, xva, k, n_opts_va)
        acc = float((pva.argmax(1) == y_va).mean())
        if best is None or acc > best["val_acc"]:
            best = dict(C=C, val_acc=acc, val_probs=pva, clf=clf)
    best["test_probs"] = full_probs(best.pop("clf"), xte, k, n_opts_te)
    return best


# ---------------------------------------------------------------------------------------------------------------
# First sufficient layer

def noninferiority(correct_l, correct_ref, delta=0.01, B=2000, seed=0):
    """Paired bootstrap of acc(l) - acc(ref) over test items. Passes when the 5th percentile is >= -delta."""
    d = np.asarray(correct_l, float) - np.asarray(correct_ref, float)
    idx = np.random.default_rng(seed).integers(0, len(d), size=(B, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [5, 95])
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), passes=bool(lo >= -delta))


def first_sufficient_layer(layers, val_acc, test_correct, ref_layer=None, delta=0.01, B=2000, seed=0):
    """l* chosen on validation, confirmed on test (see module docstring).

    layers: increasing layer numbers; val_acc: {layer: validation accuracy}; test_correct: {layer: 0/1 per test item};
    ref_layer: the reference (default: the last layer). Returns dict(layer, val_acc, test check, candidates tried)."""
    ref = layers[-1] if ref_layer is None else ref_layer
    tried = []
    for l in layers:
        if val_acc[l] < val_acc[ref] - delta:
            continue
        test = noninferiority(test_correct[l], test_correct[ref], delta, B, seed)
        tried.append((l, test["passes"]))
        if test["passes"]:
            return dict(layer=l, ref_layer=ref, val_acc=val_acc[l], ref_val_acc=val_acc[ref], tried=tried, **test)
    return dict(layer=ref, ref_layer=ref, val_acc=val_acc[ref], ref_val_acc=val_acc[ref], tried=tried,
                **noninferiority(test_correct[ref], test_correct[ref], delta, B, seed))


def first_sufficient_layer_seq(layers, test_correct, ref_correct, delta=0.01, B=2000, seed=0):
    """l* by fixed-sequence testing on the test items alone, for references without validation predictions (the
    fine-tuned whole model, the prompted whole model).

    Layers are tested from the top down against the reference with the non-inferiority test above; the first failure
    stops the sequence and l* is the shallowest layer before it, so l* and every deeper layer passed. Testing in a fixed
    order and stopping at the first failure keeps the chance of any false 'pass' at 5% without a multiplicity
    correction. Returns dict(layer, passes, diff, lo, hi at l*, tested) with layer None when even the top layer
    fails (the probes never reach the reference)."""
    tested, last_ok = [], None
    for l in sorted(layers, reverse=True):
        t = noninferiority(test_correct[l], ref_correct, delta, B, seed)
        tested.append((l, t["passes"], round(t["diff"], 4)))
        if not t["passes"]:
            break
        last_ok = (l, t)
    if last_ok is None:
        return dict(layer=None, passes=False, tested=tested, **{k: v for k, v in t.items() if k != "passes"})
    l, t = last_ok
    return dict(layer=l, tested=tested, **t)


# ---------------------------------------------------------------------------------------------------------------
# MDL online code length

MDL_CS = (0.001, 0.01, 0.1, 1.0)
MDL_MIX = 1e-3


def _smoothed_freq(ya, k, nopt_rows):
    """Add-one answer frequencies of the items sent so far, restricted to each item's options."""
    cnt = np.bincount(np.asarray(ya, int), minlength=k) + 1.0
    p = np.tile(cnt / cnt.sum(), (len(nopt_rows), 1))
    p[np.arange(k)[None, :] >= np.asarray(nopt_rows)[:, None]] = 0.0
    return p / p.sum(1, keepdims=True)


def _code_bits(p, y, nopt_rows, mix):
    """Bits to send each answer with p mixed with a uniform code over the item's options (weight mix)."""
    k = p.shape[1]
    nopt_rows = np.asarray(nopt_rows)
    u = (np.arange(k)[None, :] < nopt_rows[:, None]) / nopt_rows[:, None]
    q = (1.0 - mix) * p + mix * u
    return -np.log2(np.clip(q[np.arange(len(y)), np.asarray(y, int)], 1e-300, 1.0))


def _cv_C(x, y, k, nopt, Cs, fit, mix, seed):
    """C with the shortest 2-fold cross-validated code length on the items already sent (the receiver can repeat
    this computation, so the choice costs no bits)."""
    idx = np.random.default_rng(seed).permutation(len(y))
    halves = (idx[: len(y) // 2], idx[len(y) // 2:])
    best = None
    for C in Cs:
        bits = 0.0
        for tr, te in ((halves[0], halves[1]), (halves[1], halves[0])):
            if len(np.unique(y[tr])) < 2:
                p = _smoothed_freq(y[tr], k, nopt[te])
            else:
                p = full_probs(fit(x[tr], y[tr], C), x[te], k, nopt[te])
            bits += _code_bits(p, y[te], nopt[te], mix).sum()
        if best is None or bits < best[0]:
            best = (bits, C)
    return best[1]


def mdl_online(x, y, k, C=None, n_opts=None, fracs=MDL_FRACS, seed=0, fit=fit_lr, Cs=MDL_CS, mix=MDL_MIX,
               min_items=8):
    """Online code length (bits) of the training labels given the features (Voita & Titov 2020).

    The items are sent in blocks (fracs of the training items). The first block, and every block sent while fewer
    than min_items answers (or only one answer value) are known, is coded with add-one answer frequencies; every
    later block with a probe trained on all earlier items, its C chosen by 2-fold cross-validation of the code length
    on those items (or fixed when C is given). The probe's probabilities are mixed with a uniform code over the
    item's options (weight mix = 0.001), so one confident mistake costs at most about 10 + log2 K bits."""
    n = len(y)
    order = np.random.default_rng(seed).permutation(n)
    x, y = x[order], np.asarray(y, int)[order]
    nopt = np.full(n, k) if n_opts is None else np.asarray(n_opts, int)[order]
    z = standardiser(x)  # unlabelled statistics: allowed before any label is sent
    xs = z(x)
    t = sorted({max(1, int(round(f * n))) for f in fracs})
    bits = float(np.log2(nopt[: t[0]]).sum())
    Cs_used = []
    for a, b in zip(t[:-1], t[1:]):
        ya = y[:a]
        if a < min_items or len(np.unique(ya)) < 2:
            p = _smoothed_freq(ya, k, nopt[a:b])
            Cs_used.append(None)
        else:
            c = C if C is not None else _cv_C(xs[:a], ya, k, nopt[:a], Cs, fit, mix, seed)
            p = full_probs(fit(xs[:a], ya, c), xs[a:b], k, nopt[a:b])
            Cs_used.append(c)
        bits += float(_code_bits(p, y[a:b], nopt[a:b], mix).sum())
    uniform = float(np.log2(nopt).sum())
    return dict(codelength_bits=bits, uniform_bits=uniform, compression=uniform / bits, n=n, Cs=Cs_used)


# ---------------------------------------------------------------------------------------------------------------
# Label efficiency

LC_CS = (0.01, 0.1, 1.0)


def _choose_C(x, y, Cs=LC_CS, seed=0, fit=fit_lr, folds=3):
    """C by 3-fold cross-validated accuracy inside the labelled subsample (0.1 when a class has fewer than 3 items)."""
    counts = np.bincount(y)
    if counts[counts > 0].min() < folds:
        return 0.1
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = []
    for C in Cs:
        acc = []
        for tr, va in skf.split(x, y):
            if len(np.unique(y[tr])) < 2:
                continue
            clf = fit(x[tr], y[tr], C)
            acc.append((clf.predict(x[va]) == y[va]).mean())
        scores.append(np.mean(acc) if acc else -1)
    return Cs[int(np.argmax(scores))]


def stratified_subsample(y, n, rng):
    """n indices with every class represented at least once (when n >= number of classes)."""
    y = np.asarray(y, int)
    classes = np.unique(y)
    first = [rng.choice(np.flatnonzero(y == c)) for c in classes][: n]
    rest = rng.permutation(np.setdiff1d(np.arange(len(y)), first))[: max(0, n - len(first))]
    return np.r_[first, rest].astype(int)


def learning_curve(x_pool, y_pool, x_te, y_te, k, sizes=(8, 16, 32, 64, 128, 256, 512, 1024, 2048, 5000),
                   seeds=(0, 1, 2), n_opts_te=None, fit=fit_lr):
    """Probe accuracy and cross-entropy (bits) on the test items against the number of labelled training items."""
    z = standardiser(x_pool)
    xp, xt = z(x_pool), z(x_te)
    y_pool, y_te = np.asarray(y_pool, int), np.asarray(y_te, int)
    rows = []
    for n in sizes:
        n = min(n, len(y_pool))
        for s in seeds:
            idx = stratified_subsample(y_pool, n, np.random.default_rng(1000 * s + n))
            if len(np.unique(y_pool[idx])) < 2:
                continue
            C = _choose_C(xp[idx], y_pool[idx], seed=s, fit=fit)
            p = full_probs(fit(xp[idx], y_pool[idx], C), xt, k, n_opts_te)
            rows.append(dict(n_train=n, seed=s, C=C, acc=float((p.argmax(1) == y_te).mean()),
                             ce_bits=float(-np.log2(np.clip(p[np.arange(len(y_te)), y_te], 1e-12, 1)).mean())))
            if n == len(y_pool):
                break
    return rows
