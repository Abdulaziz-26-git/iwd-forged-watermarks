"""The attacker-side repetition options of iwd.batched.generate_batch, on a tiny
random Llama on CPU: off by default, and no_repeat_ngram really bans repeats."""
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from iwd.batched import generate_batch
from iwd.watermark import KGW, DecodeConfig

VOCAB = 64


class _Tokenizer:
    eos_token_id = None

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    model = LlamaForCausalLM(config).eval()
    model.generation_config.eos_token_id = None
    # 200 tokens over 64^2 bigrams: the plain run is all but certain to repeat one.
    cfg = DecodeConfig(gamma=0.5, delta=3.0, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=200)
    return model, KGW(VOCAB, cfg, "cpu")


def run(setup, static_cache=False, **options):
    model, wm = setup
    contexts = [[1, 5, 9], [2, 7]]
    return generate_batch(model, _Tokenizer(), wm, ["a", "b"], [11, 12], enabled=False,
                          token_ids=contexts, static_cache=static_cache, **options)


@pytest.mark.parametrize("static_cache", [False, True])
def test_default_is_unchanged(setup, static_cache):
    plain = run(setup, static_cache)
    explicit = run(setup, static_cache, repetition_penalty=None, no_repeat_ngram=None)
    assert [r["generated_ids"] for r in plain] == [r["generated_ids"] for r in explicit]


@pytest.mark.parametrize("static_cache", [False, True])
def test_no_repeat_ngram_bans_repeated_bigrams(setup, static_cache):
    def repeats(ids):
        grams = [tuple(ids[i:i + 2]) for i in range(len(ids) - 1)]
        return len(grams) - len(set(grams))
    # The tiny random model repeats bigrams on its own, so the option must change something.
    assert any(repeats(r["generated_ids"]) for r in run(setup, static_cache))
    assert all(repeats(r["generated_ids"]) == 0 for r in run(setup, static_cache, no_repeat_ngram=2))


def test_repetition_penalty_reduces_repeats(setup):
    def distinct(records):
        return sum(len(set(r["generated_ids"])) for r in records)
    assert distinct(run(setup, repetition_penalty=3.0)) > distinct(run(setup))
