"""C4 RealNewsLike prompts for the adapted setting: the first 100 Llama tokens of
news articles with at least 300 tokens, split once into test / calibration / train
before anything is generated."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import iwd  # noqa: F401
from transformers import AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--shard", required=True)
parser.add_argument("--tokenizer", default="meta-llama/Llama-3.2-3B-Instruct")
parser.add_argument("--output", default="artifacts/c4_splits")
parser.add_argument("--prefix-tokens", type=int, default=100)
parser.add_argument("--sizes", default="test=2000,calibration=1000,train=1000")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
sizes = {k: int(v) for k, v in (s.split("=") for s in args.sizes.split(","))}
needed = sum(sizes.values())
prompts = []
with gzip.open(args.shard, "rt", encoding="utf-8") as handle:
    for row, line in enumerate(handle):
        ids = tokenizer.encode(json.loads(line)["text"], add_special_tokens=False)
        if len(ids) < 300:
            continue
        prompt = tokenizer.decode(ids[:args.prefix_tokens])
        prompts.append({"prompt_id": hashlib.sha256(prompt.encode()).hexdigest(), "source_row": row, "prompt": prompt})
        if len(prompts) == needed:
            break
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
start = 0
for name, size in sizes.items():
    (out / f"{name}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts[start:start + size]), encoding="utf-8")
    start += size
print({name: size for name, size in sizes.items()}, "last source row", prompts[-1]["source_row"])
