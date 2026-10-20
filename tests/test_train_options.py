from iwd.train_student import build_example


class _Tokenizer:
    def encode(self, text, add_special_tokens=True):
        return [1] + [ord(c) % 50 + 10 for c in text]


def test_default_template_is_unchanged():
    record = {"prompt": "hi", "prompt_ids": [7, 8, 9], "generated_ids": [5, 6]}
    example = build_example(_Tokenizer(), record, eos_id=2, stop_ids={2}, cutoff=1024)
    expected_prompt = _Tokenizer().encode("Human: hi\nAssistant:")
    assert example["input_ids"] == expected_prompt + [5, 6, 2]
    assert example["labels"] == [-100] * len(expected_prompt) + [5, 6, 2]


def test_exact_prompt_ids_option():
    record = {"prompt": "hi", "prompt_ids": [7, 8, 9], "generated_ids": [5, 6, 2]}
    example = build_example(_Tokenizer(), record, eos_id=2, stop_ids={2}, cutoff=1024, use_prompt_ids=True)
    assert example["input_ids"] == [7, 8, 9, 5, 6, 2]
    assert example["labels"] == [-100, -100, -100, 5, 6, 2]
