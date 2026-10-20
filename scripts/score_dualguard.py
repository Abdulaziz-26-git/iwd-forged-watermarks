"""Teacher-forced DualGuard IWD features for saved generations (counterpart of
score_records.py and score_synthid.py). Per token: green = the observed bias value
s(x_t), g = its exact expectation under the provider's watermarked sampler,
var = its exact variance, residual = green - g, plus entropy, teacher log-prob
and the active head.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import iwd  # noqa: F401
import torch
from iwd import dualguard as dg
from iwd.pilot import load_model
from iwd.runtime import write_json
from iwd.watermark import DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
parser.add_argument("--records", nargs="+", required=True)
parser.add_argument("--token-budget", type=int, default=4000)
parser.add_argument("--max-batch", type=int, default=32)
parser.add_argument("--temperature", type=float, default=0.6)
parser.add_argument("--features-name", default="features.jsonl")
parser.add_argument("--chunk", type=int, default=256, help="positions per vocabulary-sized step")
args = parser.parse_args()

torch.cuda.set_per_process_memory_fraction(0.92)
model, tokenizer, revision = load_model(args.model, None, "bfloat16", attn_implementation="sdpa")
scheme = dg.DualGuard(tokenizer, model.device, "artifacts/dualguard/tables.pt")
for directory in map(Path, args.records):
    out = directory / args.features_name
    if out.exists():
        print(json.dumps({"skip": str(directory)}), flush=True)
        continue
    manifest = json.loads((directory / "manifest.json").read_text())
    cfg = DecodeConfig(temperature=args.temperature, top_k=50, top_p=0.9,
                       max_new_tokens=manifest["decode"]["max_new_tokens"])
    records = [json.loads(line) for line in (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    records.sort(key=lambda r: -(len(r["prompt_ids"]) + len(r["generated_ids"])))
    batches = []
    for r in records:
        width = len(r["prompt_ids"]) + len(r["generated_ids"])
        if batches and len(batches[-1]) < args.max_batch and (len(batches[-1]) + 1) * batches[-1][0][1] <= args.token_budget:
            batches[-1].append((r, width))
        else:
            batches.append([(r, width)])
    rows, seconds = [], 0.0
    for batch in batches:
        features, s = dg.score_batch(model, tokenizer, scheme, cfg, [r for r, _ in batch], chunk=args.chunk)
        seconds += s
        rows += [{"prompt_id": r["source_prompt_id"], "source_index": r["source_index"], "features": f}
                 for (r, _), f in zip(batch, features)]
    rows.sort(key=lambda row: row["source_index"])
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(out)
    tokens = sum(len(row["features"]["g"]) for row in rows)
    write_json(directory / args.features_name.replace(".jsonl", "_report.json"),
               {"teacher": args.model, "teacher_revision": revision, "watermark": "dualguard", "decode": asdict(cfg),
                "records": len(rows), "tokens": tokens, "seconds": seconds})
    print(json.dumps({"scored": str(directory), "records": len(rows), "tokens_per_second": round(tokens / seconds)}), flush=True)
