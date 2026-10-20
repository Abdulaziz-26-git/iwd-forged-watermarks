"""Prompt-level deterministic splitting; no human Dolly answers used as targets."""
import hashlib
import json
import random


def dolly_prompt(row):
    return "Question: " + row["instruction"] + "\nContext: " + row.get("context", "") + "\nAnswer:"


def split_dolly(rows, seed=42, train_count=9900, test_count=100):
    grouped = {}
    for index, row in enumerate(rows):
        prompt = dolly_prompt(row)
        canonical = " ".join(prompt.split())
        key = hashlib.sha256(canonical.encode()).hexdigest()
        grouped.setdefault(key, {"prompt_id": key, "source_row": index,
                                 "prompt": prompt, "category": row.get("category")})
    unique = list(grouped.values())
    random.Random(seed).shuffle(unique)
    if train_count < 1 or test_count < 1 or len(unique) < train_count + test_count:
        raise ValueError("Invalid requested split sizes")
    return {"train": unique[:train_count], "test": unique[train_count:train_count+test_count],
            "reserve": unique[train_count+test_count:]}

