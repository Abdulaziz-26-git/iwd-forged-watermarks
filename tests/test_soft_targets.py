import numpy as np
import torch
from types import SimpleNamespace
from iwd.train_student import SoftTargetTrainer, collate


def test_collate_places_soft_targets_on_answer_positions():
    ids = np.arange(12, dtype=np.int32).reshape(6, 2)
    logp = np.zeros((6, 2), dtype=np.float16)
    batch = [{"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4], "record": 1, "prompt_len": 2, "soft_len": 2}]
    out = collate(batch, 0, (ids, logp, [0, 3, 6]))
    assert out["soft_mask"][0].tolist() == [False, False, True, True]
    assert out["soft_ids"][0, 2].tolist() == [6, 7] and out["soft_ids"][0, 3].tolist() == [8, 9]


def test_soft_loss_is_cross_entropy_against_renormalized_top_k():
    vocab = 5
    logits = torch.randn(1, 3, vocab)
    model = lambda **kw: SimpleNamespace(logits=logits)  # noqa: E731
    inputs = {"input_ids": torch.tensor([[0, 1, 2]]), "attention_mask": torch.ones(1, 3, dtype=torch.long),
              "labels": torch.tensor([[-100, 1, 2]]),
              "soft_ids": torch.tensor([[[0, 0], [1, 3], [0, 0]]]),
              "soft_logp": torch.tensor([[[0., 0.], [np.log(.3), np.log(.1)], [0., 0.]]], dtype=torch.float32),
              "soft_mask": torch.tensor([[False, True, False]])}
    loss = SoftTargetTrainer.compute_loss(None, model, inputs)
    logp = logits[0, :-1].log_softmax(-1)
    soft = -(0.75 * logp[0, 1] + 0.25 * logp[0, 3])
    hard = -logp[1, 2]
    assert torch.isclose(loss, (soft + hard) / 2, atol=1e-5)
