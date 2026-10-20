"""Resumable batched DualGuard generation (see iwd/dualguard.py); the counterpart of
generate_batched.py and generate_synthid.py. Same seeds, batching, EOS policy and
record format; only the watermark differs.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import iwd  # noqa: F401  sets the local cache and offline mode before any Hugging Face import
import torch
from iwd import dualguard as dg
from iwd.pilot import load_model, prompt_ids
from iwd.runtime import environment, peak_memory, write_json
from iwd.watermark import DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--prompts", default="artifacts/dolly_splits/train.jsonl")
parser.add_argument("--output", required=True)
parser.add_argument("--limit", type=int, required=True)
parser.add_argument("--batch-size", type=int, default=48)
parser.add_argument("--token-budget", type=int, default=40000)
parser.add_argument("--tokens", type=int, default=512)
parser.add_argument("--min-total-length", type=int, default=542)
parser.add_argument("--temperature", type=float, default=0.6)
parser.add_argument("--top-k", type=int, default=50)
parser.add_argument("--top-p", type=float, default=0.9)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no-watermark", action="store_true")
parser.add_argument("--prompt-format", choices=["raw", "chat"], default="raw")
args = parser.parse_args()
if args.top_k < 1:
    parser.error("top-k must be positive")

torch.cuda.set_per_process_memory_fraction(0.92)
source = Path(args.prompts)
prompts = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()][:args.limit]
cfg = DecodeConfig(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, max_new_tokens=args.tokens)
model, tokenizer, revision = load_model(args.model, None, "bfloat16", attn_implementation="sdpa")
scheme = dg.DualGuard(tokenizer, model.device, "artifacts/dualguard/tables.pt")
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
manifest = {"model": args.model, "revision": revision, "watermark": "dualguard", "decode": asdict(cfg),
            "dualguard": {"delta": scheme.delta, "alpha": scheme.alpha, "prefix_length": scheme.prefix_length,
                          "watermark_prefix": 1, "mapping_seed": 42, "embedder": dg.EMBEDDER},
            "seed": args.seed, "min_total_length": args.min_total_length, "watermarked": not args.no_watermark,
            "prompt_format": args.prompt_format, "dtype": "bfloat16", "attention": "sdpa", "cache": "static",
            "prompt_file": str(source), "prompt_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
manifest_path = out / "manifest.json"
if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
    raise RuntimeError("Output directory contains a different generation configuration")
write_json(manifest_path, manifest)

record_path = out / "records.jsonl"
done = set()
if record_path.exists():
    done = {json.loads(line)["source_prompt_id"] for line in record_path.read_text(encoding="utf-8").splitlines()}
pending = [(index, p) for index, p in enumerate(prompts) if p["prompt_id"] not in done]
lengths = {index: len(prompt_ids(tokenizer, p["prompt"], args.prompt_format)) for index, p in pending}
pending.sort(key=lambda item: -lengths[item[0]])
batches = []
for item in pending:
    if batches and len(batches[-1]) < args.batch_size and \
            (len(batches[-1]) + 1) * (lengths[batches[-1][0][0]] + args.tokens) <= args.token_budget:
        batches[-1].append(item)
    else:
        batches.append([item])
print(json.dumps({"total": len(prompts), "done": len(done), "pending": len(pending), "batches": len(batches)}), flush=True)
torch.cuda.reset_peak_memory_stats()
completed = len(done)
with record_path.open("a", encoding="utf-8") as handle:
    for chunk in batches:
        records = dg.generate_batch(model, tokenizer, scheme, cfg, [p["prompt"] for _, p in chunk],
                                     [args.seed + index for index, _ in chunk], enabled=not args.no_watermark,
                                     prompt_format=args.prompt_format, min_total_length=args.min_total_length)
        for (index, prompt), record in zip(chunk, records):
            record.update(model=args.model, revision=revision, decode=asdict(cfg),
                          source_prompt_id=prompt["prompt_id"], source_index=index)
            handle.write(json.dumps(record) + "\n")
        handle.flush()
        completed += len(chunk)
        print(json.dumps({"completed": completed, "of": len(prompts),
                          "tokens_per_second": round(records[0]["batch_tokens_per_second"], 1)}), flush=True)

records = [json.loads(line) for line in record_path.read_text(encoding="utf-8").splitlines()]
records.sort(key=lambda r: r["source_index"])
write_json(out / "report.json", {"kind": "batched_generation_dualguard", "model": args.model, "revision": revision,
           "examples": len(records), "tokens": sum(len(r["generated_ids"]) for r in records),
           "eos_stops": sum(r["stop_reason"] == "eos" for r in records),
           "mean_dualguard_score": sum(sum(r["online"]["green"]) for r in records) / sum(len(r["generated_ids"]) for r in records),
           "environment": environment(), **peak_memory()})
