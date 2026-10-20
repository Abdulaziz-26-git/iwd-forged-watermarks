import ast
from math import sqrt
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
from iwd.watermark import KGW, DecodeConfig, final_distribution
from iwd.runtime import ROOT

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_softmax_green_mass_matches_closed_form(device):
    cfg = DecodeConfig(gamma=0.25, delta=2, temperature=1)
    wm = KGW(100, cfg, device)
    logits = torch.linspace(-3, 3, 100, device=device)
    green = wm.green_mask(17)
    pg = logits.softmax(-1)[green].sum()
    expected = (torch.exp(torch.tensor(2., device=device)) * pg /
                (torch.exp(torch.tensor(2., device=device)) * pg + 1 - pg))
    assert torch.allclose(final_distribution(logits, green, cfg, 0)[green].sum(), expected, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("top_p,top_k", [(1., 0), (.85, 0), (.9, 25)])
def test_sampling_matches_huggingface_warpers(device, top_p, top_k):
    cfg = DecodeConfig(temperature=.7, top_p=top_p, top_k=top_k)
    wm = KGW(100, cfg, device)
    logits = torch.linspace(-3, 3, 100, device=device)
    green = wm.green_mask(19)
    ours = final_distribution(logits, green, cfg, 0)
    scores = (logits + cfg.delta * green).unsqueeze(0)
    ids = torch.tensor([[19]], device=device)
    scores = TemperatureLogitsWarper(cfg.temperature)(ids, scores)
    if top_k:
        scores = TopKLogitsWarper(top_k)(ids, scores)
    scores = TopPLogitsWarper(top_p)(ids, scores)
    assert torch.allclose(ours, scores.softmax(-1)[0], atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_eos_policy_and_cache_are_explicit(device):
    cfg = DecodeConfig(min_new_tokens=2)
    wm = KGW(100, cfg, device, cache_size=1)
    expected = wm.green_mask(7).clone()
    wm.green_mask(8)
    assert torch.equal(expected, wm.green_mask(7))
    scores = torch.zeros(100, device=device)
    assert final_distribution(scores, expected, cfg, 0, [3])[3] == 0
    assert final_distribution(scores, expected, cfg, 2, [3])[3] > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("project,relative", [("ditto", "watermark/kgw/kgw.py"), ("markllm", "watermark/kgw/kgw.py")])
def test_green_lists_match_pinned_upstream(device, project, relative):
    path = ROOT / "third_party" / project / relative
    if not path.exists():
        pytest.skip("Run scripts/fetch_upstream.py to enable upstream equivalence")
    # Execute the unmodified KGWUtils class from the pinned snapshot. Avoid
    # importing unrelated visualization/training dependencies in the full repo.
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KGWUtils")
    namespace = {"torch": torch, "sqrt": sqrt, "KGWConfig": SimpleNamespace}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), namespace)
    for gamma in (.25, .5):
        cfg = DecodeConfig(gamma=gamma)
        ours = KGW(1000, cfg, device)
        reference = namespace["KGWUtils"](SimpleNamespace(
            gamma=gamma, delta=cfg.delta, hash_key=cfg.hash_key, vocab_size=1000,
            device=device, prefix_length=1, f_scheme="time", window_scheme="left", inverse=False))
        for previous in (0, 1, 17, 127, 999, 17):
            ref_ids = reference.get_greenlist_ids(torch.tensor([previous], device=device))
            ref_mask = torch.zeros(1000, device=device, dtype=torch.bool)
            ref_mask[ref_ids] = True
            assert torch.equal(ours.green_mask(previous), ref_mask)

