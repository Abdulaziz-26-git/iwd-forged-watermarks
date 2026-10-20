"""Length-sweep evaluation: authentic versus inherited watermarks.

Every text is a dict with `prompt_id` and `features`, the teacher-forced
columns from iwd.batched.score_batch. Inherited (spoofed) text is the positive
class, and every score is oriented so that larger means "more likely
inherited". A score of None (too short to score) counts as accepted.
"""
import math
import numpy as np
from .statistics import calibrate

LENGTHS = (50, 100, 200, 500, 1000)


def truncate(features, length):
    return {name: values[:length] for name, values in features.items()}


def entropy_boundaries(feature_sets, bins):
    """Quantile bin edges of teacher entropy, fixed once on held-out genuine text."""
    values = np.concatenate([np.asarray(f["entropy"]) for f in feature_sets])
    return np.quantile(values, np.arange(1, bins) / bins).tolist()


def residual_score(features, boundaries, min_count=5, epsilon=1e-6):
    """Columnar equivalent of iwd.statistics.residual_score; None means abstain.

A `var` column (SynthID: the exact per-token variance of the score under the
provider's sampler) replaces g(1-g), the Bernoulli variance of a KGW indicator."""
    residual = np.asarray(features["residual"])
    g = np.asarray(features["g"])
    var = np.asarray(features["var"]) if "var" in features else g * (1 - g)
    bins = np.searchsorted(boundaries, np.asarray(features["entropy"]), side="right")
    score, valid = 0.0, 0
    for b in np.unique(bins):
        chosen = bins == b
        if chosen.sum() >= min_count:
            score += residual[chosen].sum() ** 2 / (var[chosen].sum() + epsilon)
            valid += 1
    return score if valid else None


def kgw_z(features, gamma=0.5):
    n = len(features["green"])
    return (sum(features["green"]) - n * gamma) / math.sqrt(n * gamma * (1 - gamma)) if n else None


def kgw_unique_z(features, gamma=0.5):
    """KGW z with each (previous token, token) pair counted once, so looping text
    cannot repeat its way past the detector. Needs `token` and `previous` columns."""
    pairs = {}
    for previous, token, green in zip(features["previous"], features["token"], features["green"]):
        pairs.setdefault((previous, token), green)
    return kgw_z({"green": list(pairs.values())}, gamma)


def make_scores(boundaries, gamma=0.5, unique=False):
    """The IWD residual test and the simple baselines, all oriented the same way."""
    scores = {"iwd_residual": lambda f: residual_score(f, boundaries),
              "teacher_likelihood": lambda f: -float(np.mean(f["teacher_logp"])),
              "green_count": lambda f: -kgw_z(f, gamma)}
    if unique:
        scores["green_count_unique"] = lambda f: -kgw_unique_z(f, gamma)
    return scores


def _values(scores):
    return np.array([-np.inf if s is None else s for s in scores], dtype=float)


def auroc(positive, negative):
    """Probability that a random positive outscores a random negative (ties count half)."""
    pos, neg = _values(positive), _values(negative)
    if not len(pos) or not len(neg):
        return None
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def two_stage(calibration, genuine, spoofed, score, length, alpha=0.01, z_threshold=4.0, gamma=0.5):
    """Both views from the proposal for one score at one length.

Conditional: only texts the KGW detector flags, with the threshold calibrated
on flagged genuine calibration texts. End-to-end: the fraction of all texts
that the two-stage system accepts as genuinely watermarked.
"""
    def prepare(texts):
        rows = []
        for t in texts:
            f = truncate(t["features"], length)
            rows.append({"prompt_id": t["prompt_id"], "passed": (kgw_z(f, gamma) or -np.inf) > z_threshold,
                         "score": score(f)})
        return rows
    cal, gen, spo = prepare(calibration), prepare(genuine), prepare(spoofed)
    threshold = calibrate([r["score"] for r in cal if r["passed"]], alpha) if any(r["passed"] for r in cal) else math.inf
    for row in gen + spo:
        row["rejected"] = row["score"] is not None and row["score"] > threshold
        row["accepted"] = row["passed"] and not row["rejected"]
    return {"threshold": threshold, "genuine": gen, "spoofed": spo}


def summarize(result):
    gen = [r for r in result["genuine"] if r["passed"]]
    spo = [r for r in result["spoofed"] if r["passed"]]
    mean = lambda rows, key: float(np.mean([r[key] for r in rows])) if rows else None
    return {"first_stage_pass_genuine": mean(result["genuine"], "passed"),
            "first_stage_pass_spoofed": mean(result["spoofed"], "passed"),
            "conditional_auroc": auroc([r["score"] for r in spo], [r["score"] for r in gen]),
            "conditional_tpr": mean(spo, "rejected"), "conditional_fpr": mean(gen, "rejected"),
            "end_to_end_spoof_acceptance": mean(result["spoofed"], "accepted"),
            "end_to_end_genuine_acceptance": mean(result["genuine"], "accepted")}


def bootstrap(result, samples=1000, seed=0):
    """95% percentile intervals, resampling prompts so all texts of a prompt move together."""
    rng = np.random.default_rng(seed)
    by_prompt = {}
    for side in ("genuine", "spoofed"):
        for row in result[side]:
            by_prompt.setdefault(row["prompt_id"], {"genuine": [], "spoofed": []})[side].append(row)
    prompts = list(by_prompt)
    draws = []
    for _ in range(samples):
        picked = [by_prompt[prompts[i]] for i in rng.integers(len(prompts), size=len(prompts))]
        draws.append(summarize({side: [r for p in picked for r in p[side]] for side in ("genuine", "spoofed")}))
    intervals = {}
    for key in draws[0]:
        values = [d[key] for d in draws if d[key] is not None]
        intervals[key] = [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if values else None
    return intervals


def load_texts(directory, features_name="features.jsonl"):
    """Teacher features (features.jsonl) plus `previous` and `token` columns from
    the generation records of one evaluation directory."""
    import json
    from pathlib import Path
    texts = [json.loads(line) for line in (Path(directory) / features_name).read_text(encoding="utf-8").splitlines()]
    records = {}
    for line in (Path(directory) / "records.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        records[r["source_index"]] = r["prompt_ids"][-1:] + r["generated_ids"]
    for t in texts:
        ids = records[t["source_index"]]
        if len(ids) - 1 != len(t["features"]["green"]):
            raise ValueError("features and records disagree in length")
        t["features"]["previous"], t["features"]["token"] = ids[:-1], ids[1:]
    return texts


def merge(texts, target, seed=0):
    """Concatenate shuffled texts into groups of at least `target` tokens (Gloaguen et
    al. evaluate on merged texts); repeated (previous, token) pairs stay in, scores dedupe."""
    rng = np.random.default_rng(seed)
    groups, current = [], None
    for index in rng.permutation(len(texts)):
        f = texts[index]["features"]
        if current is None:
            current = {name: list(values) for name, values in f.items()}
        else:
            for name, values in f.items():
                current[name] += values
        if len(current["green"]) >= target:
            groups.append(current)
            current = None
    return groups
