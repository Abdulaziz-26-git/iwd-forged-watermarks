"""Paraphrase generation for the contrastive-watermark tier (see iwd/semantic_wm.py).

The teacher paraphrases with the watermark and the scheme's own decoding
(temperature 1.0, top-p 0.9, no top-k, 200-300 new tokens). Attackers (a
distilled student, or DITTO's injection) paraphrase without the watermark.
Resumable; seeds are --seed plus the source's position, as elsewhere.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import iwd  # noqa: F401
import torch
from iwd import semantic_wm as sw
from iwd.ditto import EWSBias
from iwd.pilot import load_model, load_student
from iwd.runtime import environment, peak_memory, write_json
from iwd.watermark import DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--prompts", required=True, help="paraphrase source texts (jsonl with prompt)")
parser.add_argument("--output", required=True)
parser.add_argument("--limit", type=int, required=True)
parser.add_argument("--batch-size", type=int, default=16)
parser.add_argument("--tokens", type=int, default=300)
parser.add_argument("--min-new-tokens", type=int, default=200)
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--top-p", type=float, default=0.9)
parser.add_argument("--top-k", type=int, default=0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no-watermark", action="store_true")
parser.add_argument("--adapter")
parser.add_argument("--ews")
parser.add_argument("--alpha", type=float, default=4.5)
args = parser.parse_args()
if args.ews:
    args.no_watermark = True

torch.cuda.set_per_process_memory_fraction(0.92)
source = Path(args.prompts)
prompts = [json.loads(l) for l in source.read_text(encoding="utf-8").splitlines()][:args.limit]
cfg = DecodeConfig(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p, max_new_tokens=args.tokens)
model, tokenizer, revision = load_model(args.model, None, "bfloat16", attn_implementation="sdpa")
if args.adapter:
    model = load_student(model, args.adapter)
wm = sw.SemanticWatermark(model.config.vocab_size, model.device)
bias = EWSBias(json.loads(Path(args.ews).read_text()), args.alpha, model.device, vocab_size=len(tokenizer)) if args.ews else None
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
manifest = {"model": args.model, "revision": revision, "watermark": "contrastive", "decode": asdict(cfg),
            "contrastive": {"delta_0": wm.delta_0, "delta": wm.delta, "alpha": wm.alpha,
                            "measure_threshold": wm.measure_threshold, "mapping_seed": 66,
                            "embedder": sw.EMBEDDER, "embedder_revision": sw.EMBEDDER_REVISION, "measure": sw.MEASURE},
            "min_new_tokens": args.min_new_tokens, "seed": args.seed, "watermarked": not args.no_watermark,
            "adapter": args.adapter, "ews": args.ews, "alpha": args.alpha if args.ews else None,
            "prompt_file": str(source), "prompt_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
if (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text()) != manifest:
    raise RuntimeError("Output directory contains a different generation configuration")
write_json(out / "manifest.json", manifest)
record_path = out / "records.jsonl"
done = set()
if record_path.exists():
    done = {json.loads(l)["source_prompt_id"] for l in record_path.read_text(encoding="utf-8").splitlines()}
pending = [(i, p) for i, p in enumerate(prompts) if p["prompt_id"] not in done]
batches = [pending[i:i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
print(json.dumps({"total": len(prompts), "done": len(done), "pending": len(pending), "batches": len(batches)}), flush=True)
completed = len(done)
with record_path.open("a", encoding="utf-8") as handle:
    for chunk in batches:
        records = sw.generate_batch(model, tokenizer, wm, cfg, [p["prompt"] for _, p in chunk],
                                    [args.seed + i for i, _ in chunk], enabled=not args.no_watermark,
                                    min_new_tokens=args.min_new_tokens, logit_bias=bias)
        for (i, p), record in zip(chunk, records):
            record.update(model=args.model, revision=revision, decode=asdict(cfg), source_prompt_id=p["prompt_id"],
                          source_index=i)
            handle.write(json.dumps(record) + "\n")
        handle.flush()
        completed += len(chunk)
        print(json.dumps({"completed": completed, "of": len(prompts),
                          "tokens_per_second": round(records[0]["batch_tokens_per_second"], 1)}), flush=True)
rows = [json.loads(l) for l in record_path.read_text(encoding="utf-8").splitlines()]
write_json(out / "report.json", {"kind": "paraphrase_generation_contrastive", "examples": len(rows),
           "tokens": sum(len(r["generated_ids"]) for r in rows),
           "mean_source_green_rate": sum(sum(r["online"]["green"]) for r in rows) / sum(len(r["generated_ids"]) for r in rows),
           "environment": environment(), **peak_memory()})
