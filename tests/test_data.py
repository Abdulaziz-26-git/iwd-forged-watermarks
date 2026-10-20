from iwd.data import split_dolly


def test_duplicate_prompts_never_cross_splits():
    rows = [{"instruction": f"Question {n}", "context": ""} for n in range(20)]
    rows.append({"instruction": "Question   1", "context": ""})
    result = split_dolly(rows, train_count=10, test_count=5)
    ids = [{r["prompt_id"] for r in values} for values in result.values()]
    assert sum(map(len, ids)) == 20
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    assert result == split_dolly(rows, train_count=10, test_count=5)

