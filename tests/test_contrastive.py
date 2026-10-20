import math
import torch
from iwd.contrastive import contrastive_logits


def test_contrastive_rule_and_plausibility_mask():
    student = torch.log(torch.tensor([[0.6, 0.3, 0.05, 0.05]]))
    reference = torch.log(torch.tensor([[0.3, 0.3, 0.2, 0.2]]))
    scores = contrastive_logits(student, reference, beta=1.0, plausibility=0.1)
    # Tokens with P_s < 0.1 * max P_s = 0.06 are removed.
    assert torch.isinf(scores[0, 2]) and torch.isinf(scores[0, 3])
    # Remaining: (1 + beta) log P_s - beta log P_a.
    assert math.isclose(scores[0, 0].item(), 2 * math.log(0.6) - math.log(0.3), rel_tol=1e-5)
    assert math.isclose(scores[0, 1].item(), 2 * math.log(0.3) - math.log(0.3), rel_tol=1e-5)


def test_beta_zero_is_the_student():
    student = torch.randn(2, 50)
    reference = torch.randn(2, 50)
    scores = contrastive_logits(student, reference, beta=0.0, plausibility=1e-9)
    assert torch.allclose(scores.softmax(-1), student.softmax(-1), atol=1e-6)
