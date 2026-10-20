"""Descriptive model-mismatch control, not a calibrated detection evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from iwd.pilot import load_model, replay_cached
from iwd.runtime import Timer, peak_memory, write_json
from iwd.watermark import KGW, DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--records", default="artifacts/teacher_pilot/records.jsonl")
parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
parser.add_argument("--output", default="artifacts/mismatch_pilot/report.json")
args = parser.parse_args()
records = [json.loads(x) for x in Path(args.records).read_text(encoding="utf-8").splitlines()]
if not records or len({(r["model"], r["revision"]) for r in records}) != 1:
    raise ValueError("Expected records from one pinned teacher")
model, tokenizer, revision = load_model(args.model)
teacher_tokenizer = AutoTokenizer.from_pretrained(records[0]["model"], revision=records[0]["revision"])
if teacher_tokenizer.get_vocab() != tokenizer.get_vocab():
    raise ValueError("Cross-model comparison requires identical token-ID mappings")
torch.cuda.reset_peak_memory_stats()
rows = []
with Timer() as timer:
    for record in records:
        wm = KGW(len(tokenizer), DecodeConfig(**record["decode"]), model.device)
        features = replay_cached(model, tokenizer, wm, record)
        reference = record["online_features"]
        rows.append({"prompt_id": record["prompt_id"], "tokens": len(features),
                     "green_match": all(a["green"] == b["green"] for a, b in zip(features, reference)),
                     "mean_absolute_g_difference": float(np.mean([abs(a["g"] - b["g"]) for a, b in zip(features, reference)])),
                     "teacher_mean_residual": float(np.mean([a["residual"] for a in reference])),
                     "mismatched_mean_residual": float(np.mean([a["residual"] for a in features]))})
        print(json.dumps({"completed": len(rows), "mean_absolute_g_difference": rows[-1]["mean_absolute_g_difference"]}), flush=True)
report = {"kind": "preliminary_model_mismatch_control", "teacher": records[0]["model"],
          "teacher_revision": records[0]["revision"], "scorer": args.model, "scorer_revision": revision,
          "scoring_method": "cached_replay", "records": rows, "seconds": timer.seconds,
          "tokens_per_second": sum(r["tokens"] for r in rows) / timer.seconds, **peak_memory(),
          "interpretation": "Descriptive control only: models differ in more than size; no calibrated threshold or detection claim."}
write_json(Path(args.output), report)
print(json.dumps(report, indent=2))
