import math
import torch
from iwd.ditto import EWSBias, answer_sequences, prefix_frequencies, prefix_weights, sample_occurrences


def test_frequencies_drop_last_token_and_eos():
    seqs = answer_sequences([{"generated_ids": [1, 2, 1, 9]}, {"generated_ids": [2, 3]}], eos_ids=[9])
    assert seqs == [[1, 2, 1], [2, 3]]
    freq = prefix_frequencies(seqs)
    assert freq == {1: 1 / 3, 2: 2 / 3}


def test_weights_match_upstream_formula():
    weights = prefix_weights({1: 0.01, 2: 0.001, 3: 1e-6}, threshold=5e-5)
    assert set(weights) == {1, 2}
    assert weights[1] == 1.0
    assert math.isclose(weights[2], 1 / (math.log(0.001) / math.log(0.01)) ** 0.3)


def test_occurrences_stay_in_first_200_tokens_and_are_capped():
    seqs = [[5] * 300, [5, 6]]
    found = sample_occurrences(seqs, [5, 6], cap=1000)
    assert len(found[5]) == 201 and all(p < 200 for s, p in found[5] if s == 0)
    assert found[6] == [(1, 1)]
    assert len(sample_occurrences(seqs, [5], cap=10)[5]) == 10


def test_bias_adds_global_and_weighted_local_terms():
    ews = {"d0": [0.0, 0.5, 1.0, 0.0], "d1": {"2": {"3": 0.75}}, "w1": {"2": 0.8}}
    bias = EWSBias(ews, alpha=2.0, device="cpu")(previous_tokens=[2, 1])
    assert torch.allclose(bias[0], torch.tensor([0.0, 1.0, 2.0, 2.0 * 0.75 * 0.8]))
    assert torch.allclose(bias[1], torch.tensor([0.0, 1.0, 2.0, 0.0]))


def test_entropy_gate_only_biases_uncertain_rows():
    ews = {"d0": [1.0, 0.0, 0.0, 0.0], "d1": {}, "w1": {}}
    logits = torch.tensor([[0.0, 0.0, 0.0, 0.0], [20.0, 0.0, 0.0, 0.0]])
    bias = EWSBias(ews, alpha=1.0, device="cpu", entropy_threshold=1.0)([5, 5], logits)
    assert bias[0, 0] == 1.0 and bias[1, 0] == 0.0
