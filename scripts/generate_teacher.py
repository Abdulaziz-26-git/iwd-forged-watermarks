"""Resumable token-preserving watermarked teacher data generation.

Small pilot by default. Full-size generation must be requested using --limit.
Configuration is checked before resuming so incompatible runs cannot be mixed.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from iwd.pilot import generate, load_model
from iwd.runtime import write_json
from iwd.watermark import KGW, DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--revision")
parser.add_argument("--prompts", default="artifacts/dolly_splits/train.jsonl")
parser.add_argument("--output", default="artifacts/teacher_pilot")
parser.add_argument("--limit", type=int, default=8)
parser.add_argument("--tokens", type=int, default=128)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
if args.limit < 1:
    parser.error("limit must be positive")
source = Path(args.prompts)
prompts = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()][:args.limit]
cfg = DecodeConfig(max_new_tokens=args.tokens)
model, tokenizer, revision = load_model(args.model, args.revision, "bfloat16")
wm = KGW(len(tokenizer), cfg, model.device)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
manifest = {"model": args.model, "revision": revision, "decode": asdict(cfg), "seed": args.seed,
            "prompt_format": "raw", "dtype": "bfloat16", "prompt_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
manifest_path = out / "manifest.json"
if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
    raise RuntimeError("Output directory contains a different generation configuration")
write_json(manifest_path, manifest)
record_path = out / "records.jsonl"
existing = [json.loads(line) for line in record_path.read_text(encoding="utf-8").splitlines()] if record_path.exists() else []
done = {row["source_prompt_id"] for row in existing}
with record_path.open("a", encoding="utf-8") as handle:
    for index, prompt in enumerate(prompts):
        if prompt["prompt_id"] in done:
            continue
        record = generate(model, tokenizer, wm, prompt["prompt"], args.seed + index,
                          enabled=True, prompt_format="raw")
        record.update(model=args.model, revision=revision, decode=asdict(cfg), source_prompt_id=prompt["prompt_id"])
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        print(json.dumps({"completed": index + 1, "tokens": len(record["generated_ids"]),
                          "tokens_per_second": record["tokens_per_second"]}), flush=True)
records = [json.loads(line) for line in record_path.read_text(encoding="utf-8").splitlines()]
# Upstream extraction expects prompt/predict; exact token IDs remain canonical.
(out / "upstream.jsonl").write_text("".join(json.dumps({"prompt": r["prompt"], "predict": r["text"]}) + "\n" for r in records), encoding="utf-8")
write_json(out / "alpaca.json", [{"instruction": r["prompt"], "input": "", "output": r["text"]} for r in records])
write_json(out / "report.json", {"kind": "teacher_data_pilot", "model": args.model, "revision": revision,
           "examples": len(records), "tokens": sum(len(r["generated_ids"]) for r in records),
           "generation_seconds": sum(r["generation_seconds"] for r in records),
           "early_stops": sum(r["stop_reason"] == "eos" for r in records),
           "note": "Raw Dolly prompt format; custom decoding policy, not exact DITTO reproduction"})

