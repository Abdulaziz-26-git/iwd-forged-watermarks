import math
import pytest
from iwd.statistics import residual_score, calibrate, kgw_z


def test_short_text_abstains_instead_of_returning_false_evidence():
    tokens = [{"entropy": 1, "g": .5, "residual": .5, "green": 1}]
    assert residual_score(tokens, [2], min_count=5) == {"score": None, "abstain": True, "valid_bins": 0}


def test_binwise_residuals_do_not_cancel_between_bins():
    tokens = [{"entropy": .5, "g": .5, "residual": .5, "green": 1}] * 5
    tokens += [{"entropy": 2, "g": .5, "residual": -.5, "green": 0}] * 5
    assert residual_score(tokens, [1])["score"] == pytest.approx(10, abs=1e-4)
    assert kgw_z(tokens, .5) == 0


def test_calibration_handles_finite_sample_tail_and_abstentions():
    assert math.isinf(calibrate([1, 2, 3], alpha=.01))
    assert calibrate([None, 1, 2, 3], alpha=.4) == 2
    with pytest.raises(ValueError):
        calibrate([float("nan")])

