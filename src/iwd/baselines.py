"""Baseline 3: the standard (non-reprompting) spoofing test of Gloaguen et al.,
"Discovering Spoofing Attempts on Language Model Watermarks" (ICML 2025),
ported from third_party/spoofing_detection (generate_pvalues.compute_pvalue_normal).

A spoofer learns the green lists of frequent contexts better than those of rare
ones, so in spoofed text a token's colour correlates with how common its
context is. For one-token seeding the statistic is Spearman's rho between the
colour of token t and the reference-corpus count of token t-1, with repeated
(context, token) pairs removed, Fisher-transformed and scaled:
z = arctanh(rho) / sqrt(1.06 / (n - 3)). Larger z = more likely spoofed.

Differences: per text rather than texts merged to a fixed length, and the
reference counts come from one C4 shard instead of 1B C4 tokens.
"""
import math
import numpy as np
from scipy import stats


def gloaguen_z(features, counts):
    """features needs `previous`, `token`, `green`; counts[token] is the reference
    count (missing tokens count 1, like upstream). None if too short or constant."""
    seen, context, colour = set(), [], []
    for previous, token, green in zip(features["previous"], features["token"], features["green"]):
        if (previous, token) in seen:
            continue
        seen.add((previous, token))
        context.append(counts[previous])
        colour.append(green)
    n = len(colour)
    if n < 5 or len(set(colour)) < 2 or len(set(context)) < 2:
        return None
    rho = stats.spearmanr(context, colour).correlation
    rho = min(max(rho, -0.999999), 0.999999)
    return float(np.arctanh(rho) / math.sqrt(1.06 / (n - 3)))
