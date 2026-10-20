"""Continue saved generations from an exact token prefix (adaptive dilution attack).

Each input record keeps its prompt and the first `--keep` generated tokens; the
chosen generator then writes `--tokens` more tokens *in that context*. The output
record holds the original prompt IDs and generated_ids = kept prefix + new tokens,
so it scores exactly like any other generation. Chaining two runs builds a
forged segment inside genuine text:

  genuine text --(keep 450, DITTO writes 100)--> --(keep 550, teacher writes 450)-->

`segments` records which positions came from which generator, so evaluations can
report the forged share of any truncation. Token IDs are never decoded and
retokenized. Seeds are `--seed` plus the record's source index, as elsewhere.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import iwd  # noqa: F401  sets the local cache and offline mode before any Hugging Face import
import torch
from iwd.batched import generate_batch
from iwd.ditto import EWSBias
from iwd.pilot import load_model, load_student
from iwd.runtime import environment, peak_memory, write_json
from iwd.watermark import KGW, DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--records", required=True, help="directory with the records.jsonl to continue")
parser.add_argument("--keep", type=int, required=True, help="generated tokens kept from each input record")
parser.add_argument("--tokens", type=int, required=True, help="new tokens to generate after the kept prefix")
parser.add_argument("--source-name", required=True, help="label for the new segment, e.g. ditto or teacher")
parser.add_argument("--input-label", default="genuine",
                    help="label for input records that carry no segments of their own")
parser.add_argument("--model", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--limit", type=int, default=1000)
parser.add_argument("--batch-size", type=int, default=36)
parser.add_argument("--token-budget", type=int, default=40000)
parser.add_argument("--temperature", type=float, default=0.6)
parser.add_argument("--top-k", type=int, default=50)
parser.add_argument("--top-p", type=float, default=0.9)
parser.add_argument("--gamma", type=float, default=0.5)
parser.add_argument("--delta", type=float, default=3.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no-watermark", action="store_true")
parser.add_argument("--adapter")
parser.add_argument("--ews", help="DITTO extracted signal to inject; implies --no-watermark")
parser.add_argument("--alpha", type=float, default=4.5)
args = parser.parse_args()
if args.ews:
    args.no_watermark = True
if args.keep < 0 or args.tokens < 1:
    parser.error("keep must be >= 0 and tokens >= 1")

torch.cuda.set_per_process_memory_fraction(0.92)
source = Path(args.records) / "records.jsonl"
records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
records.sort(key=lambda r: r["source_index"])
records = records[:args.limit]
for r in records:
    if len(r["generated_ids"]) < args.keep:
        raise SystemExit(f"record {r['source_index']} has only {len(r['generated_ids'])} tokens")

cfg = DecodeConfig(gamma=args.gamma, delta=args.delta, temperature=args.temperature, top_k=args.top_k,
                   top_p=args.top_p, max_new_tokens=args.tokens)
model, tokenizer, revision = load_model(args.model, None, "bfloat16", attn_implementation="sdpa")
if args.adapter:
    model = load_student(model, args.adapter)
wm = KGW(len(tokenizer), cfg, model.device, cache_size=1024)
bias = None
if args.ews:
    bias = EWSBias(json.loads(Path(args.ews).read_text()), args.alpha, model.device, vocab_size=wm.vocab_size)

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
manifest = {"kind": "prefixed_continuation", "input": str(source),
            "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "keep": args.keep, "tokens": args.tokens, "source_name": args.source_name,
            "input_label": args.input_label,
            "model": args.model, "revision": revision, "decode": asdict(cfg), "seed": args.seed,
            "watermarked": not args.no_watermark, "dtype": "bfloat16", "attention": "sdpa",
            "ews": args.ews, "alpha": args.alpha if args.ews else None, "adapter": args.adapter}
manifest_path = out / "manifest.json"
if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
    raise RuntimeError("Output directory contains a different configuration")
write_json(manifest_path, manifest)

record_path = out / "records.jsonl"
done = set()
if record_path.exists():
    done = {json.loads(line)["source_index"] for line in record_path.read_text(encoding="utf-8").splitlines()}
pending = [r for r in records if r["source_index"] not in done]
width = max(len(r["prompt_ids"]) for r in records) + args.keep
per_batch = max(1, min(args.batch_size, args.token_budget // (width + args.tokens)))
batches = [pending[i:i + per_batch] for i in range(0, len(pending), per_batch)]
print(json.dumps({"total": len(records), "done": len(done), "pending": len(pending),
                  "rows_per_batch": per_batch, "batches": len(batches)}), flush=True)

torch.cuda.reset_peak_memory_stats()
completed = len(done)
with record_path.open("a", encoding="utf-8") as handle:
    for chunk in batches:
        contexts = [r["prompt_ids"] + r["generated_ids"][:args.keep] for r in chunk]
        # EOS stays blocked until the full target length, as for every 1000-token set.
        total = args.keep + args.tokens
        outputs = generate_batch(model, tokenizer, wm, [r["prompt"] for r in chunk],
                                 [args.seed + r["source_index"] for r in chunk],
                                 enabled=not args.no_watermark, logit_bias=bias, static_cache=True,
                                 min_total_length=len(chunk[0]["prompt_ids"]) + total,
                                 token_ids=contexts)
        for r, o in zip(chunk, outputs):
            kept = r["generated_ids"][:args.keep]
            segments = [s for s in r.get("segments", [[0, len(r["generated_ids"]), args.input_label]])
                        if s[0] < args.keep]
            segments = [[s[0], min(s[1], args.keep), s[2]] for s in segments]
            segments.append([args.keep, args.keep + len(o["generated_ids"]), args.source_name])
            row = {"prompt": r["prompt"], "prompt_format": r.get("prompt_format", "raw"),
                   "prompt_ids": r["prompt_ids"], "generated_ids": kept + o["generated_ids"],
                   "prompt_id": r["prompt_id"], "source_prompt_id": r["source_prompt_id"],
                   "source_index": r["source_index"], "min_new_tokens": r["min_new_tokens"],
                   "stop_reason": o["stop_reason"], "segments": segments,
                   "seed": args.seed + r["source_index"], "model": args.model, "revision": revision}
            handle.write(json.dumps(row) + "\n")
        handle.flush()
        completed += len(chunk)
        print(json.dumps({"completed": completed, "of": len(records),
                          "tokens_per_second": round(outputs[0]["batch_tokens_per_second"], 1)}), flush=True)

rows = [json.loads(line) for line in record_path.read_text(encoding="utf-8").splitlines()]
lengths = [len(r["generated_ids"]) for r in rows]
write_json(out / "report.json", {"kind": "prefixed_continuation", "records": len(rows),
           "min_length": min(lengths), "max_length": max(lengths),
           "eos_stops": sum(r["stop_reason"] == "eos" for r in rows),
           "environment": environment(), **peak_memory()})
