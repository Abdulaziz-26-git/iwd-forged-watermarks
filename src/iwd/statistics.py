"""Empirical document scores; no chi-square or independent-token assumption."""
import math
import numpy as np


def residual_score(features, boundaries, min_count=5, epsilon=1e-6):
    if min_count < 1 or epsilon <= 0:
        raise ValueError("min_count and epsilon must be positive")
    groups = [[] for _ in range(len(boundaries) + 1)]
    for token in features:
        groups[np.searchsorted(boundaries, token["entropy"], side="right")].append(token)
    valid = [group for group in groups if len(group) >= min_count]
    if not valid:
        return {"score": None, "abstain": True, "valid_bins": 0}
    score = sum(sum(t["residual"] for t in group) ** 2 /
                (sum(t["g"] * (1 - t["g"]) for t in group) + epsilon)
                for group in valid)
    return {"score": score, "abstain": False, "valid_bins": len(valid)}


def calibrate(scores, alpha=0.01):
    """Conservative split-calibration order statistic, reject strictly above it.

Use independent, first-stage-positive genuine documents of the same length.
Encode abstentions as -inf, retaining them in the calibration population.
Any coverage interpretation requires exchangeability, not merely this formula.
"""
    if not 0 < alpha < 1 or not scores:
        raise ValueError("Need calibration observations and alpha in (0,1)")
    values = np.array([-np.inf if s is None else s for s in scores], dtype=float)
    if np.isnan(values).any():
        raise ValueError("NaN is not an abstention")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return float(np.sort(values)[rank - 1]) if rank <= len(values) else math.inf


def kgw_z(features, gamma):
    n = len(features)
    return ((sum(t["green"] for t in features) - n * gamma) /
            math.sqrt(n * gamma * (1 - gamma))) if n else None

