"""Logistic-regression probes on a GPU (torch), a drop-in replacement for scikit-learn's LogisticRegression(C=C).

Same objective as scikit-learn (lbfgs solver): mean cross-entropy + ||W||^2 / (2 C n), intercept not penalised;
binary tasks use one weight vector (as scikit-learn does), K > 2 a softmax over the classes seen in training.
Fitted with full-batch L-BFGS (strong Wolfe line search). Probabilities are computed in float64 on the CPU from the
float32 scores, so confident predictions keep their precision.

shrinklab/layers.py takes the fitting function as an argument (fit=...), so every definition there (C chosen on
validation, first sufficient layer, MDL online code, label-efficiency curves) runs unchanged with torch_fit.

Self-check against scikit-learn (CPU is fine, e.g. on the login node):  python -m shrinklab.gpu_probe
"""
import numpy as np
import torch
from scipy.special import expit, softmax


class TorchLR:
    """scikit-learn-like logistic regression: fit / decision_function / predict_proba / predict / classes_."""

    def __init__(self, C=1.0, max_iter=3000, tol=1e-5, device=None, dtype=torch.float32):
        self.C, self.max_iter, self.tol, self.dtype = float(C), int(max_iter), float(tol), dtype
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _t(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(self.device, self.dtype)
        return torch.as_tensor(np.ascontiguousarray(x), dtype=self.dtype, device=self.device)

    def fit(self, x, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        m = len(self.classes_)
        X = self._t(x)
        n, d = X.shape
        self.n_features_in_ = d
        if m < 2:  # one class only: predict it with certainty (scikit-learn refuses; layers.py never asks)
            self.W = None
            return self
        out = 1 if m == 2 else m
        Y = torch.as_tensor(np.searchsorted(self.classes_, y), device=self.device)
        W = torch.zeros(d, out, dtype=self.dtype, device=self.device, requires_grad=True)
        b = torch.zeros(out, dtype=self.dtype, device=self.device, requires_grad=True)
        lam = 1.0 / (self.C * n)
        if m == 2:
            Yf = Y.to(self.dtype)

            def loss_fn():
                z = (X @ W).squeeze(1) + b
                return torch.nn.functional.binary_cross_entropy_with_logits(z, Yf) + 0.5 * lam * (W * W).sum()
        else:
            def loss_fn():
                return torch.nn.functional.cross_entropy(X @ W + b, Y) + 0.5 * lam * (W * W).sum()

        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=self.max_iter, max_eval=int(self.max_iter * 1.25),
                                tolerance_grad=self.tol, tolerance_change=1e-12, history_size=30,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = loss_fn()
            loss.backward()
            return loss

        opt.step(closure)
        self.W, self.b = W.detach(), b.detach()
        self.loss_ = float(loss_fn().detach())
        return self

    def decision_function(self, x):
        with torch.no_grad():
            z = self._t(x) @ self.W + self.b
        return z.double().cpu().numpy()

    def predict_proba(self, x):
        n = len(x)
        if self.W is None:
            return np.ones((n, 1))
        z = self.decision_function(x)
        if z.shape[1] == 1:
            return np.c_[expit(-z[:, 0]), expit(z[:, 0])]
        return softmax(z, axis=1)

    def predict(self, x):
        return self.classes_[self.predict_proba(x).argmax(1)]


def torch_fit(x, y, C, max_iter=3000):
    """Same signature as layers.fit_lr."""
    return TorchLR(C=C, max_iter=max_iter).fit(x, y)


def _selfcheck(seed=0):
    """Accuracy and log-loss of TorchLR vs scikit-learn on standardised synthetic 'hidden states' (binary and 4-way)."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    ok = True
    for k in (2, 4):
        n, d = 3000, 256
        y = rng.integers(0, k, n)
        x = rng.normal(size=(n, d)) + 0.25 * np.eye(k, d)[y] * 6
        x = (x - x.mean(0)) / x.std(0)
        tr, te = slice(0, 2000), slice(2000, None)
        for C in (0.01, 0.1, 1.0):
            a = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit(x[tr], y[tr])
            b = torch_fit(x[tr], y[tr], C)
            pa, pb = a.predict_proba(x[te]), b.predict_proba(x[te])
            la = -np.log(pa[np.arange(len(pa)), y[te]]).mean()
            lb = -np.log(pb[np.arange(len(pb)), y[te]]).mean()
            agree = (pa.argmax(1) == pb.argmax(1)).mean()
            good = agree > 0.995 and abs(la - lb) < 2e-3
            ok &= good
            print(f"K={k} C={C}: sklearn log-loss {la:.4f}, torch {lb:.4f}, same top answer on {agree:.1%} "
                  f"{'ok' if good else 'MISMATCH'}")
    print("GPU PROBE SELF-CHECK", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if _selfcheck() else 1)
