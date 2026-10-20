import pytest
import torch
from iwd.synthid import KEYS, SynthID

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def ditto_g_values(synthid, previous, candidates):
    """Line-by-line transcription of DITTO's SynthIDLogitsProcessor._compute_keys
    and sample_g_values (third_party/ditto/watermark/synthid/synthid.py)."""
    def accumulate_hash(current_hash, data, multiplier=6364136223846793005, increment=1):
        for i in range(data.shape[-1]):
            current_hash = torch.add(current_hash, data[..., i])
            current_hash = torch.mul(current_hash, multiplier)
            current_hash = torch.add(current_hash, increment)
        return current_hash

    hash_context = accumulate_hash(torch.ones(len(previous), dtype=torch.long, device=previous.device),
                                   previous[:, None])
    hashes = torch.stack([accumulate_hash(hash_context, candidates[:, k:k + 1])
                          for k in range(candidates.shape[1])], 1)
    hashes = torch.stack([accumulate_hash(hashes, synthid.keys[d].expand_as(hashes)[..., None])
                          for d in range(len(synthid.keys))], 2)
    return synthid.table[hashes % synthid.table_size]


@pytest.mark.parametrize("device", DEVICES)
def test_g_values_match_ditto_hash(device):
    synthid = SynthID(device)
    gen = torch.Generator().manual_seed(0)
    previous = torch.randint(0, 128000, (5,), generator=gen).to(device)
    candidates = torch.randint(0, 128000, (5, 7), generator=gen).to(device)
    ours = synthid.g_values(previous, candidates)
    assert ours.shape == (5, 7, len(KEYS))
    assert torch.equal(ours, ditto_g_values(synthid, previous, candidates))


def test_tournament_closed_form_matches_simulated_tournaments():
    """400k real knockouts over 2**3 i.i.d. leaves; higher g wins, ties are coin flips."""
    synthid = SynthID("cpu", keys=[1, 2, 3])
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    g = torch.tensor([[[1, 0, 1], [0, 1, 1], [1, 1, 0], [0, 0, 0]]])
    closed = synthid.tournament(probs.clone(), g)[0]

    gen = torch.Generator().manual_seed(0)
    n = 400_000
    players = torch.multinomial(probs[0], n * 8, replacement=True, generator=gen).view(n, 8)
    for layer in range(3):
        a, b = players[:, 0::2], players[:, 1::2]
        ga, gb = g[0, a, layer], g[0, b, layer]
        coin = torch.rand(a.shape, generator=gen) < 0.5
        a_wins = (ga > gb) | ((ga == gb) & coin)
        players = torch.where(a_wins, a, b)
    simulated = torch.bincount(players[:, 0], minlength=4).float() / n
    assert torch.allclose(closed, simulated, atol=4e-3), (closed, simulated)


def test_tournament_never_negative_when_mass_rounds_above_one():
    synthid = SynthID("cpu", keys=[1, 2])
    # All mass on green tokens, summing to slightly more than 1 in float32.
    probs = torch.tensor([[0.7, 0.3000001, 0.0]], dtype=torch.float32)
    g = torch.tensor([[[1, 1], [1, 1], [0, 0]]])
    q = synthid.tournament(probs.clone(), g)
    assert (q >= 0).all() and torch.isclose(q.sum(), torch.tensor(1.0))


def test_unwatermarked_is_identity():
    synthid = SynthID("cpu")
    probs = torch.tensor([[0.6, 0.4]])
    g = torch.zeros(1, 2, len(KEYS), dtype=torch.long)
    assert torch.allclose(synthid.tournament(probs.clone(), g), probs)
