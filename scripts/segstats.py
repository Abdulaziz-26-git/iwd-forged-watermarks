"""Vectorised IWD residual score S over arbitrary token segments.

Built on the caches of window_cache.py. For a set of texts it keeps per-bin
prefix sums of residual, variance and token count, so S over any segment
[a, b) is O(bins) per text. Matches iwd.evaluate.residual_score (min_count 5,
epsilon 1e-6; a segment with no valid bin scores -inf, i.e. abstains).
"""
from pathlib import Path
import numpy as np

CACHE = Path("artifacts") / "position_window" / "cache"
BINS, MIN_COUNT, EPS, L = 4, 5, 1e-6, 1000


def load(name):
    z = np.load(CACHE / f"{name}.npz")
    return {k: z[k] for k in z.files}


class Segments:
    def __init__(self, data):
        self.passed = data["passed"]
        self.prompt_id = data["prompt_id"]
        self.n = len(self.passed)
        res, var, bins = data["residual"].astype(np.float64), data["var"].astype(np.float64), data["bins"]
        self.cr = np.zeros((BINS, self.n, L + 1))
        self.cv = np.zeros((BINS, self.n, L + 1))
        self.cc = np.zeros((BINS, self.n, L + 1), np.int32)
        for b in range(BINS):
            m = bins == b
            self.cr[b, :, 1:] = np.cumsum(np.where(m, res, 0.0), axis=1)
            self.cv[b, :, 1:] = np.cumsum(np.where(m, var, 0.0), axis=1)
            self.cc[b, :, 1:] = np.cumsum(m, axis=1)
        self.high = self.cc[BINS - 1]  # prefix count of top-entropy-bin tokens

    def score(self, a, b, rows=slice(None)):
        """S over [a, b) for every text (or the given rows); a, b may be arrays per row."""
        total = 0.0
        valid = 0
        for k in range(BINS):
            r = _take(self.cr[k][rows], b) - _take(self.cr[k][rows], a)
            v = _take(self.cv[k][rows], b) - _take(self.cv[k][rows], a)
            c = _take(self.cc[k][rows], b) - _take(self.cc[k][rows], a)
            ok = c >= MIN_COUNT
            total = total + np.where(ok, r * r / (v + EPS), 0.0)
            valid = valid + ok
        return np.where(valid > 0, total, -np.inf)

    def high_count(self, a, b):
        return _take(self.high, b) - _take(self.high, a)

    def residual_terms(self, a, b, rows=slice(None)):
        """Per-bin (R, V, count) over [a, b): arrays of shape (BINS, n)."""
        R = np.stack([_take(self.cr[k][rows], b) - _take(self.cr[k][rows], a) for k in range(BINS)])
        V = np.stack([_take(self.cv[k][rows], b) - _take(self.cv[k][rows], a) for k in range(BINS)])
        C = np.stack([_take(self.cc[k][rows], b) - _take(self.cc[k][rows], a) for k in range(BINS)])
        return R, V, C


def _take(prefix, idx):
    if np.isscalar(idx):
        return prefix[:, idx]
    idx = np.asarray(idx)
    return np.take_along_axis(prefix, idx.reshape(-1, 1), axis=1)[:, 0]


def bootstrap_ci(values, prompt_ids, samples=1000, seed=0):
    """Prompt-level bootstrap 95% interval of the mean of `values`."""
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(prompt_ids, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse)
    g = len(sums)
    draws = []
    for _ in range(samples):
        pick = rng.integers(g, size=g)
        draws.append(sums[pick].sum() / counts[pick].sum())
    return [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]
