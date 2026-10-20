"""Hash-consistency features (CS8001 proposal, feature family 1).

For every generated token, two extra colours besides the true one:
  green_shift     is x_t green when the hash context is x_{t-2} instead of x_{t-1}?
  green_wrongkey  is x_t green under the true context but a different secret key?
A genuine watermark is tied to the exact hash window and key, so both should sit
at the base rate gamma. The proposal's hypothesis was that an inherited
watermark, learned as soft token preferences, might be less tied to the exact
window. The wrong key is a control that should be at gamma for every text.

Green lists come from the CUDA permutation, as in generation (the RNG device is
part of the watermark). Each distinct context is hashed once. Output: a side
file hash_features.jsonl in each directory, keyed by source_index.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import iwd  # noqa: F401
import torch
from transformers import AutoTokenizer
from iwd.pilot import cached_revision
from iwd.watermark import KGW, DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--records", nargs="+", required=True)
parser.add_argument("--tokenizer", default="meta-llama/Llama-3.2-3B-Instruct")
parser.add_argument("--wrong-key", type=int, default=15485867)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=cached_revision(args.tokenizer))
cfg = DecodeConfig(gamma=0.5, delta=3.0)
true_key = KGW(len(tokenizer), cfg, "cuda", cache_size=0)
wrong_key = KGW(len(tokenizer), replace(cfg, hash_key=args.wrong_key), "cuda", cache_size=0)


def colours(kgw, queries):
    """queries: {context: [(row, position, token)]} -> {(row, position): 0/1}."""
    out = {}
    for context, items in queries.items():
        mask = kgw.green_mask(context)
        tokens = torch.tensor([t for _, _, t in items], device=mask.device)
        for (row, position, _), value in zip(items, mask[tokens].tolist()):
            out[(row, position)] = int(value)
    return out


for directory in map(Path, args.records):
    out = directory / "hash_features.jsonl"
    if out.exists():
        print(json.dumps({"skip": str(directory)}), flush=True)
        continue
    records = [json.loads(l) for l in (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    shift, wrong = {}, {}
    for row, r in enumerate(records):
        ids = r["prompt_ids"][-2:] + r["generated_ids"]
        for position, token in enumerate(r["generated_ids"]):
            shift.setdefault(ids[position], []).append((row, position, token))       # x_{t-2}
            wrong.setdefault(ids[position + 1], []).append((row, position, token))   # x_{t-1}, wrong key
    shifted, wronged = colours(true_key, shift), colours(wrong_key, wrong)
    lines = []
    for row, r in enumerate(records):
        n = len(r["generated_ids"])
        lines.append(json.dumps({"source_index": r["source_index"],
                                 "green_shift": [shifted[(row, p)] for p in range(n)],
                                 "green_wrongkey": [wronged[(row, p)] for p in range(n)]}))
    tmp = out.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(out)
    print(json.dumps({"scored": str(directory), "records": len(records), "contexts": len(shift) + len(wrong)}), flush=True)
