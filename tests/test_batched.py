import pytest
import torch
from iwd.batched import final_distribution_batch, token_features_batch
from iwd.watermark import KGW, DecodeConfig, final_distribution, token_features

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("top_p,top_k,watermark", [(1., 0, True), (.9, 50, True), (.85, 0, False)])
def test_batched_distribution_and_features_match_single_rows(device, top_p, top_k, watermark):
    cfg = DecodeConfig(temperature=.6, top_p=top_p, top_k=top_k, min_new_tokens=3)
    wm = KGW(500, cfg, device)
    generator = torch.Generator().manual_seed(0)
    logits = (torch.randn(6, 500, generator=generator) * 3).to(device)
    previous = [0, 7, 7, 123, 499, 42]
    green = torch.stack([wm.green_mask(p) for p in previous])
    steps = [0, 1, 2, 3, 4, 5]
    suppress = torch.tensor([s < cfg.min_new_tokens for s in steps], device=device)
    observed = torch.tensor([5, 17, 3, 250, 499, 3], device=device)
    probs = final_distribution_batch(logits, green, cfg, suppress, [3], watermark)
    features = token_features_batch(logits, probs, green, observed)
    for row in range(6):
        single = final_distribution(logits[row], green[row], cfg, steps[row], [3], watermark)
        assert torch.allclose(probs[row], single, atol=1e-6)
        expected = token_features(logits[row], single, green[row], observed[row])
        for name, value in expected.items():
            assert features[name][row].item() == pytest.approx(value, abs=1e-5)
