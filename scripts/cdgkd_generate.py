"""Generate CDG-KD* amplified-watermark training data (see iwd/contrastive.py).
Resumable; same prompt files, seeds and record format as generate_batched.py."""
import argparse
import hashlib
import json
from pathlib import Path
import iwd  # noqa: F401
import torch
from iwd import contrastive
from iwd.pilot import load_model, load_student, prompt_ids
from iwd.runtime import environment, peak_memory, write_json
from iwd.watermark import KGW, DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--base", default="meta-llama/Llama-3.2-1B-Instruct")
parser.add_argument("--student", required=True, help="adapter of the watermarked student (theta_s)")
parser.add_argument("--reference", required=True, help="adapter of the reference student (theta_a)")
parser.add_argument("--prompts", default="artifacts/dolly_splits/train.jsonl")
parser.add_argument("--limit", type=int, required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--beta", type=float, default=1.0)
parser.add_argument("--plausibility", type=float, default=0.1)
parser.add_argument("--temperature", type=float, default=0.7)
parser.add_argument("--tokens", type=int, default=512)
parser.add_argument("--min-total-length", type=int, default=542)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--token-budget", type=int, default=24000,
                    help="cap on rows x (padded prompt + new tokens); 32 rows of the longest Dolly prompts ran out of memory")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

torch.cuda.set_per_process_memory_fraction(0.92)
source = Path(args.prompts)
prompts = [json.loads(l) for l in source.read_text(encoding="utf-8").splitlines()][:args.limit]
student, tokenizer, revision = load_model(args.base, None, "bfloat16", attn_implementation="sdpa")
student = load_student(student, args.student)
reference, _, _ = load_model(args.base, revision, "bfloat16", attn_implementation="sdpa")
reference = load_student(reference, args.reference)
monitor = KGW(len(tokenizer), DecodeConfig(), student.device, cache_size=1024)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
manifest = {"kind": "cdgkd_spoof_data", "base": args.base, "revision": revision, "student": args.student,
            "reference": args.reference, "beta": args.beta, "plausibility": args.plausibility,
            "temperature": args.temperature, "decode": {"max_new_tokens": args.tokens},
            "min_total_length": args.min_total_length, "seed": args.seed,
            "prompt_file": str(source), "prompt_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
if (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text()) != manifest:
    raise RuntimeError("Output directory contains a different configuration")
write_json(out / "manifest.json", manifest)
record_path = out / "records.jsonl"
done = set()
if record_path.exists():
    done = {json.loads(l)["source_prompt_id"] for l in record_path.read_text(encoding="utf-8").splitlines()}
pending = [(i, p) for i, p in enumerate(prompts) if p["prompt_id"] not in done]
lengths = {i: len(prompt_ids(tokenizer, p["prompt"], "raw")) for i, p in pending}
pending.sort(key=lambda item: -lengths[item[0]])
batches = []
for item in pending:
    # Rows are padded to the batch's first (longest) prompt.
    if batches and len(batches[-1]) < args.batch_size and \
            (len(batches[-1]) + 1) * (lengths[batches[-1][0][0]] + args.tokens) <= args.token_budget:
        batches[-1].append(item)
    else:
        batches.append([item])
print(json.dumps({"total": len(prompts), "done": len(done), "pending": len(pending), "batches": len(batches)}), flush=True)
completed = len(done)
with record_path.open("a", encoding="utf-8") as handle:
    for chunk in batches:
        records = contrastive.generate_batch(student, reference, tokenizer, [p["prompt"] for _, p in chunk],
                                             [args.seed + i for i, _ in chunk], beta=args.beta,
                                             plausibility=args.plausibility, temperature=args.temperature,
                                             max_new_tokens=args.tokens, min_total_length=args.min_total_length,
                                             watermark=monitor)
        for (i, prompt), record in zip(chunk, records):
            record.update(model=args.base, revision=revision, source_prompt_id=prompt["prompt_id"], source_index=i)
            handle.write(json.dumps(record) + "\n")
        handle.flush()
        completed += len(chunk)
        green = sum(sum(r["online"]["green"]) for r in records) / max(1, sum(len(r["generated_ids"]) for r in records))
        print(json.dumps({"completed": completed, "of": len(prompts), "green_rate": round(green, 3),
                          "tokens_per_second": round(records[0]["batch_tokens_per_second"], 1)}), flush=True)
rows = [json.loads(l) for l in record_path.read_text(encoding="utf-8").splitlines()]
write_json(out / "report.json", {"kind": "cdgkd_spoof_data", "examples": len(rows),
           "tokens": sum(len(r["generated_ids"]) for r in rows),
           "kgw_green_rate": sum(sum(r["online"]["green"]) for r in rows) / sum(len(r["generated_ids"]) for r in rows),
           "environment": environment(), **peak_memory()})
