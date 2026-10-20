import iwd  # noqa: F401
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from iwd.pilot import load_student, student_weights


def tiny(seed):
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=True)
    return LlamaForCausalLM(config).eval()


def test_full_finetune_weights_replace_the_base(tmp_path):
    student = tiny(0)
    student.save_pretrained(tmp_path, safe_serialization=True)
    assert student_weights(tmp_path).name == "model.safetensors"
    loaded = load_student(tiny(1), tmp_path)
    for (name, a), b in zip(student.state_dict().items(), loaded.state_dict().values()):
        assert torch.equal(a, b), name
    assert loaded.lm_head.weight.data_ptr() == loaded.model.embed_tokens.weight.data_ptr()
    ids = torch.tensor([[1, 2, 3]])
    assert torch.equal(student(ids).logits, loaded(ids).logits)
