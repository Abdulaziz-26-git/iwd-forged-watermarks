"""Unigram reference counts for the Gloaguen baseline from one C4 (en) shard."""
import argparse
import gzip
import json
from pathlib import Path
import iwd  # noqa: F401
import numpy as np
from transformers import AutoTokenizer
from iwd.runtime import write_json

parser = argparse.ArgumentParser()
parser.add_argument("--shard", required=True)
parser.add_argument("--tokenizer", default="meta-llama/Llama-3.2-3B-Instruct")
parser.add_argument("--output", default="artifacts/c4_unigram")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
counts = np.zeros(len(tokenizer), dtype=np.int64)
documents = 0
batch = []


def flush():
    for ids in tokenizer(batch, add_special_tokens=False)["input_ids"]:
        np.add.at(counts, ids, 1)
    batch.clear()


with gzip.open(args.shard, "rt", encoding="utf-8") as handle:
    for line in handle:
        batch.append(json.loads(line)["text"])
        documents += 1
        if len(batch) == 2000:
            flush()
flush()
counts = np.maximum(counts, 1)  # upstream returns 1 for unseen n-grams
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "counts.npy", counts)
write_json(out / "report.json", {"shard": args.shard, "tokenizer": args.tokenizer, "documents": documents,
                                 "tokens": int(counts.sum()), "seen_types": int((counts > 1).sum())})
print(documents, int(counts.sum()))
