"""Teacher-forced IWD features for saved generations.

The provider's watermarked teacher re-reads each (prompt, answer) and records,
per answer token, g (the exact probability of sampling a green token), the
residual, the teacher entropy and log-probability. Output: features.jsonl in
the records directory, one line per record with its source prompt id.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import iwd  # noqa: F401  sets the local cache and offline mode before any Hugging Face import
import torch
from iwd.batched import score_batch
from iwd.pilot import load_model
from iwd.runtime import write_json
from iwd.watermark import KGW, DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
parser.add_argument("--records", nargs="+", required=True, help="generation directories")
parser.add_argument("--token-budget", type=int, default=8000,
                    help="padded rows x length; 24000 ran out of memory in sdpa at 1100-token texts")
parser.add_argument("--max-batch", type=int, default=32)
parser.add_argument("--temperature", type=float, default=0.6, help="ablation: decoding-mismatch condition")
parser.add_argument("--no-prompt", action="store_true", help="ablation: score without the original prompt (BOS only)")
parser.add_argument("--generic-prompt", help="prompt-free variant: score every text after this fixed prompt (BOS + text)")
parser.add_argument("--prompt-map", help="prompt-free variant: file name inside each records directory with one "
                    "{source_index, prompt_ids} line per text (e.g. the nearest logged prompt)")
parser.add_argument("--features-name", default="features.jsonl")
parser.add_argument("--gamma", type=float, default=0.5, help="the provider's KGW configuration")
parser.add_argument("--delta", type=float, default=3.0)
args = parser.parse_args()

torch.cuda.set_per_process_memory_fraction(0.92)
model, tokenizer, revision = load_model(args.model, None, "bfloat16", attn_implementation="sdpa")
for directory in map(Path, args.records):
    manifest = json.loads((directory / "manifest.json").read_text())
    # The teacher's sampling policy, not the generator's: DITTO teacher decoding.
    cfg = DecodeConfig(gamma=args.gamma, delta=args.delta, temperature=args.temperature, top_k=50, top_p=0.9, max_new_tokens=manifest["decode"]["max_new_tokens"])
    wm = KGW(len(tokenizer), cfg, model.device, cache_size=4096)
    out = directory / args.features_name
    if out.exists():
        print(json.dumps({"skip": str(directory)}), flush=True)
        continue
    records = [json.loads(line) for line in (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.no_prompt:
        bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        for r in records:
            r["prompt_ids"], r["min_new_tokens"] = bos, 0
    elif args.generic_prompt is not None:
        ids = tokenizer(args.generic_prompt, add_special_tokens=True)["input_ids"]
        for r in records:
            r["prompt_ids"], r["min_new_tokens"] = list(ids), 0
    elif args.prompt_map:
        mapped = {}
        for line in (directory / args.prompt_map).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            mapped[row["source_index"]] = row["prompt_ids"]
        for r in records:
            # A retrieved prompt carries no length policy, so EOS is not forced off.
            r["prompt_ids"], r["min_new_tokens"] = mapped[r["source_index"]], 0
    records.sort(key=lambda r: -(len(r["prompt_ids"]) + len(r["generated_ids"])))
    batches, seconds = [], 0.0
    for r in records:
        width = len(r["prompt_ids"]) + len(r["generated_ids"])
        if batches and len(batches[-1]) < args.max_batch and (len(batches[-1]) + 1) * batches[-1][0][1] <= args.token_budget:
            batches[-1].append((r, width))
        else:
            batches.append([(r, width)])
    rows = []
    for batch in batches:
        features, s = score_batch(model, tokenizer, wm, [r for r, _ in batch])
        seconds += s
        rows += [{"prompt_id": r["source_prompt_id"], "source_index": r["source_index"], "features": f}
                 for (r, _), f in zip(batch, features)]
    rows.sort(key=lambda row: row["source_index"])
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(out)
    tokens = sum(len(row["features"]["g"]) for row in rows)
    write_json(directory / args.features_name.replace(".jsonl", "_report.json"), {"teacher": args.model, "teacher_revision": revision,
               "decode": asdict(cfg),
               "no_prompt": args.no_prompt, "generic_prompt": args.generic_prompt, "prompt_map": args.prompt_map, "records": len(rows), "tokens": tokens, "seconds": seconds})
    print(json.dumps({"scored": str(directory), "records": len(rows), "tokens_per_second": round(tokens / seconds)}), flush=True)
