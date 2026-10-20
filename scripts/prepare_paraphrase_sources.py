"""Source texts for the contrastive-watermark tier (Baseline 4, paraphrasing setting).

Follows the repository's pre_process: C4 RealNewsLike articles with at least 200
words, truncated at a sentence boundary to at most 250 words (their max_length is
int(max_new_tokens / 1.2) with max_new_tokens = 300). Sentences are split with a
regular expression instead of NLTK. Only shard rows after every row used by the
C4 prompt splits are taken, so no article overlaps the main evaluation.
"""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--shard", required=True)
parser.add_argument("--splits", default="artifacts/c4_splits")
parser.add_argument("--sizes", default="train=2000,calibration=500,test=500")
parser.add_argument("--output", default="artifacts/paraphrase_sources")
args = parser.parse_args()

used = max(json.loads(l)["source_row"] for f in Path(args.splits).glob("*.jsonl")
           for l in f.read_text(encoding="utf-8").splitlines())
sizes = {k: int(v) for k, v in (s.split("=") for s in args.sizes.split(","))}
needed = sum(sizes.values())
sentence_end = re.compile(r"(?<=[.!?])\s+")
rows = []
with gzip.open(args.shard, "rt", encoding="utf-8") as handle:
    for row, line in enumerate(handle):
        if row <= used:
            continue
        text = json.loads(line)["text"].strip()
        if len(text.split()) < 200:
            continue
        kept, count = [], 0
        for sentence in sentence_end.split(text):
            words = len(sentence.split())
            if count + words > 250:
                break
            kept.append(sentence)
            count += words
        text = " ".join(kept)
        if len(text.split()) < 150:
            continue
        rows.append({"prompt_id": hashlib.sha256(text.encode()).hexdigest(), "source_row": row, "prompt": text})
        if len(rows) == needed:
            break
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
start = 0
for name, size in sizes.items():
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[start:start + size]), encoding="utf-8")
    start += size
print(json.dumps({"after_row": used, "last_row": rows[-1]["source_row"], **sizes}))
