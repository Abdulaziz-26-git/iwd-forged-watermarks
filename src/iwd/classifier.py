"""The learned version of IWD: logistic regression on per-text features.

Features (all from the teacher-forced columns and token ids):
- per entropy bin b: the signed standardized residual sum, sum r / sqrt(sum g(1-g));
- the IWD residual score S;
- mean teacher log-probability, mean g, mean teacher entropy;
- KGW z, repeat-aware KGW z, repeated-bigram share.
Written from scratch (NumPy, L2-regularized, full-batch gradient descent on
standardized features).
"""
import numpy as np
from .evaluate import kgw_unique_z, kgw_z, residual_score

NAMES = [f"bin{b}_z" for b in range(4)] + ["iwd_S", "mean_logp", "mean_g", "mean_entropy",
                                            "kgw_z", "kgw_unique_z", "repeat_share"]


def text_features(f, boundaries, gamma=0.5):
    residual, g = np.asarray(f["residual"]), np.asarray(f["g"])
    bins = np.searchsorted(boundaries, np.asarray(f["entropy"]), side="right")
    per_bin = []
    for b in range(len(boundaries) + 1):
        chosen = bins == b
        var = (g[chosen] * (1 - g[chosen])).sum()
        per_bin.append(residual[chosen].sum() / np.sqrt(var + 1e-6) if chosen.any() else 0.0)
    pairs = list(zip(f["previous"], f["token"]))
    return np.array(per_bin + [residual_score(f, boundaries) or 0.0, np.mean(f["teacher_logp"]), g.mean(),
                               np.mean(f["entropy"]), kgw_z(f, gamma), kgw_unique_z(f, gamma),
                               1 - len(set(pairs)) / len(pairs)])


class Logistic:
    def __init__(self, l2=1e-2, lr=0.5, steps=3000):
        self.l2, self.lr, self.steps = l2, lr, steps

    def fit(self, X, y):
        self.mean, self.scale = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mean) / self.scale
        w, b = np.zeros(Z.shape[1]), 0.0
        for _ in range(self.steps):
            p = 1 / (1 + np.exp(-(Z @ w + b)))
            w -= self.lr * (Z.T @ (p - y) / len(y) + self.l2 * w)
            b -= self.lr * (p - y).mean()
        self.w, self.b = w, b
        return self

    def decision(self, X):
        return ((X - self.mean) / self.scale) @ self.w + self.b


class MLP:
    """One hidden tanh layer, L2, full-batch Adam on standardized features."""

    def __init__(self, hidden=32, l2=1e-3, lr=1e-2, steps=3000, seed=0):
        self.hidden, self.l2, self.lr, self.steps, self.seed = hidden, l2, lr, steps, seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.mean, self.scale = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mean) / self.scale
        params = [rng.normal(0, 1 / np.sqrt(Z.shape[1]), (Z.shape[1], self.hidden)), np.zeros(self.hidden),
                  rng.normal(0, 1 / np.sqrt(self.hidden), self.hidden), np.zeros(1)]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        for step in range(1, self.steps + 1):
            W1, b1, w2, b2 = params
            H = np.tanh(Z @ W1 + b1)
            p = 1 / (1 + np.exp(-(H @ w2 + b2[0])))
            d = (p - y) / len(y)
            dH = np.outer(d, w2) * (1 - H ** 2)
            grads = [Z.T @ dH + self.l2 * W1, dH.sum(0), H.T @ d + self.l2 * w2, np.array([d.sum()])]
            for i, g in enumerate(grads):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g ** 2
                params[i] -= self.lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
        self.params = params
        return self

    def decision(self, X):
        W1, b1, w2, b2 = self.params
        return np.tanh(((X - self.mean) / self.scale) @ W1 + b1) @ w2 + b2[0]
