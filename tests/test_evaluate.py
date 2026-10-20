import random
import pytest
from iwd import evaluate, statistics


def columns(rows):
    return {k: [r[k] for r in rows] for k in rows[0]}


def test_columnar_residual_score_matches_reference():
    rng = random.Random(0)
    rows = []
    for _ in range(300):
        g = rng.random()
        green = int(rng.random() < g)
        rows.append({"entropy": rng.random() * 4, "g": g, "residual": green - g, "green": green, "teacher_logp": -1.})
    boundaries = [1, 2, 3]
    assert evaluate.residual_score(columns(rows), boundaries) == pytest.approx(
        statistics.residual_score(rows, boundaries)["score"])
    assert evaluate.residual_score(columns(rows[:3]), boundaries) is None


def test_auroc_orientation_ties_and_abstentions():
    assert evaluate.auroc([3, 4], [1, 2]) == 1
    assert evaluate.auroc([1], [1]) == 0.5
    assert evaluate.auroc([None], [0]) == 0


def test_two_stage_counts_first_stage_failures_and_abstentions_as_accepted_or_blocked():
    strong = {"green": [1] * 40, "g": [.9] * 40, "residual": [.1] * 40, "entropy": [1.] * 40, "teacher_logp": [-1.] * 40}
    weak = {**strong, "green": [0] * 40, "residual": [-.9] * 40}
    calibration = [{"prompt_id": str(i), "features": strong} for i in range(10)]
    result = evaluate.two_stage(calibration, [{"prompt_id": "a", "features": strong}],
                                [{"prompt_id": "b", "features": weak}], lambda f: 0.0, 40, alpha=.5)
    summary = evaluate.summarize(result)
    assert summary["first_stage_pass_spoofed"] == 0
    assert summary["end_to_end_spoof_acceptance"] == 0
    assert summary["end_to_end_genuine_acceptance"] == 1
    assert evaluate.bootstrap(result, samples=20)["end_to_end_genuine_acceptance"] == [1, 1]


def test_unique_z_counts_each_pair_once():
    from iwd.evaluate import kgw_unique_z, kgw_z
    looping = {"previous": [1, 2, 1, 2], "token": [2, 1, 2, 1], "green": [1, 1, 1, 1]}
    assert kgw_unique_z(looping) == kgw_z({"green": [1, 1]})


def test_gloaguen_z_is_positive_when_frequent_contexts_are_green():
    import numpy as np
    from iwd.baselines import gloaguen_z
    counts = np.arange(1, 101)
    previous = list(range(40))
    features = {"previous": previous, "token": [p + 50 for p in previous],
                "green": [int(p >= 20) for p in previous]}
    assert gloaguen_z(features, counts) > 3
    features["green"] = [1 - g for g in features["green"]]
    assert gloaguen_z(features, counts) < -3


def test_logistic_separates_shifted_gaussians():
    import numpy as np
    from iwd.classifier import Logistic
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (200, 3)), rng.normal(2, 1, (200, 3))])
    y = np.concatenate([np.zeros(200), np.ones(200)])
    scores = Logistic().fit(X, y).decision(X)
    assert ((scores > 0) == y).mean() > 0.9
