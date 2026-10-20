"""CPU checks of the contrastive-watermark port (models are cached locally)."""
import os
import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("IWD_SLOW_TESTS") != "1", reason="loads RoBERTa and GPT-2-large; set IWD_SLOW_TESTS=1")


@pytest.fixture(scope="module")
def wm():
    from iwd.semantic_wm import SemanticWatermark
    return SemanticWatermark(128256, "cpu")


def test_green_list_is_balanced_and_semantic(wm):
    a = "The city council approved a new budget for public schools on Tuesday."
    b = "On Tuesday, the city council passed a new budget for the public schools."
    c = "A rare species of frog was discovered in the rainforest by biologists."
    g = wm.green_lists([a, b, c])
    assert g.shape == (3, 128256)
    assert 0.35 < g.float().mean().item() < 0.65
    agree_para = (g[0] == g[1]).float().mean().item()
    agree_other = (g[0] == g[2]).float().mean().item()
    # The embedding was trained so that paraphrases share a green list and unrelated texts do not.
    assert agree_para > agree_other


def test_batched_entropy_matches_unbatched(wm):
    texts = ["The weather today is", "In 1998, the company announced that its new product line would"]
    batched = wm.measure_entropy(texts)
    single = torch.stack([wm.measure_entropy([t])[0] for t in texts])
    assert torch.allclose(batched, single, atol=1e-3)
    assert torch.isinf(wm.measure_entropy([""])[0])
