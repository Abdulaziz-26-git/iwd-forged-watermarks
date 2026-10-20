"""DITTO step 4: extract the watermark signal (EWS) by comparing the original
student M_O with the distilled student M_S on the teacher's training answers."""
import argparse
import json
from pathlib import Path
import iwd  # noqa: F401  sets the local cache and offline mode before any Hugging Face import
import torch
from iwd.ditto import answer_sequences, extract
from iwd.pilot import eos_tokens, load_model, load_student
from iwd.runtime import Timer, environment, peak_memory, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--base", default="meta-llama/Llama-3.2-1B-Instruct")
parser.add_argument("--adapter", required=True)
parser.add_argument("--records", required=True, help="teacher records.jsonl the student was trained on")
parser.add_argument("--output", required=True)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--threshold", type=float, default=5e-5)
parser.add_argument("--batch-size", type=int, default=8)
args = parser.parse_args()

torch.cuda.set_per_process_memory_fraction(0.92)
records = []
with open(args.records, encoding="utf-8") as handle:
    for line in handle:
        r = json.loads(line)
        records.append({"generated_ids": r["generated_ids"]})
if args.limit:
    records = records[:args.limit]
before, tokenizer, revision = load_model(args.base, None, "bfloat16", attn_implementation="sdpa")
after, _, _ = load_model(args.base, revision, "bfloat16", attn_implementation="sdpa")
after = load_student(after, args.adapter)
sequences = answer_sequences(records, eos_tokens(before, tokenizer))
torch.cuda.reset_peak_memory_stats()
with Timer() as timer:
    ews = extract(before, after, sequences, threshold=args.threshold, batch_size=args.batch_size)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "ews.json").write_text(json.dumps(ews), encoding="utf-8")
d0 = torch.tensor(ews["d0"])
write_json(out / "report.json", {
    "kind": "ditto_extraction", "base": args.base, "base_revision": revision, "adapter": args.adapter,
    "records": args.records, "answers": len(sequences), "seconds": timer.seconds, **ews["settings"],
    "d0_nonzero": int((d0 > 0).sum()), "d0_mean_nonzero": float(d0[d0 > 0].mean()),
    "d1_entries": sum(map(len, ews["d1"].values())), "environment": environment(), **peak_memory()})
print(json.dumps({"seconds": round(timer.seconds), "prefixes": ews["settings"]["prefixes"],
                  "d0_nonzero": int((d0 > 0).sum())}))
