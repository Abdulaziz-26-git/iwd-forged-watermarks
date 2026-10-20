"""Correctness and throughput check for batched generation and scoring.

1. fp32, batch of one: batched code must reproduce iwd.pilot.generate exactly.
2. fp32, padded batch: online g compared with single-row cached replay.
3. bf16 benchmark under the DITTO decoding policy at several batch sizes, with
   batched full-pass scoring in bf16 and fp32 compared with online features.
"""
import argparse
import json
import statistics
import torch
from iwd.batched import generate_batch, score_batch
from iwd.pilot import PROMPTS, generate, load_model, replay_cached
from iwd.runtime import ROOT, environment, peak_memory, write_json
from iwd.watermark import KGW, DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--small", default="Qwen/Qwen2.5-0.5B-Instruct")
parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
parser.add_argument("--batch-sizes", default="1,16,32,64")
parser.add_argument("--tokens", type=int, default=512)
parser.add_argument("--min-total-length", type=int, default=542)
parser.add_argument("--output", default=str(ROOT / "artifacts" / "batched_check"))
args = parser.parse_args()
report = {"environment": environment()}


def diff(online, offline):
    g = [abs(a - b) for r, s in zip(online, offline) for a, b in zip(r["g"], s["g"])]
    signed = [b - a for r, s in zip(online, offline) for a, b in zip(r["residual"], s["residual"])]
    return {"max_abs_g": max(g), "mean_abs_g": statistics.fmean(g), "mean_residual_shift": statistics.fmean(signed),
            "green_match": all(r["green"] == s["green"] for r, s in zip(online, offline))}


# 1 and 2: exactness in fp32 with the small model.
model, tokenizer, revision = load_model(args.small, dtype="float32")
cfg = DecodeConfig(max_new_tokens=48)
wm = KGW(len(tokenizer), cfg, model.device)
single = generate(model, tokenizer, wm, PROMPTS[0], 7, prompt_format="chat")
batched = generate_batch(model, tokenizer, wm, [PROMPTS[0]], [7], prompt_format="chat")[0]
report["batch_one_identical_tokens"] = single["generated_ids"] == batched["generated_ids"]
report["batch_one_max_g_error"] = max(abs(a["g"] - b) for a, b in zip(single["online_features"], batched["online"]["g"]))
records = generate_batch(model, tokenizer, wm, PROMPTS, list(range(len(PROMPTS))), prompt_format="chat")
replays = [replay_cached(model, tokenizer, wm, r) for r in records]
report["padded_batch_vs_replay_fp32"] = diff([r["online"] for r in records],
                                             [{k: [t[k] for t in rep] for k in ("g", "residual", "green")} for rep in replays])
print(json.dumps(report, indent=2), flush=True)
del model
torch.cuda.empty_cache()

# 3: throughput and scoring drift on the larger model under the DITTO policy.
prompts = [json.loads(line)["prompt"] for line in (ROOT / "artifacts" / "dolly_splits" / "reserve.jsonl").read_text(encoding="utf-8").splitlines()]
cfg = DecodeConfig(temperature=0.6, top_k=50, top_p=0.9, max_new_tokens=args.tokens)
model, tokenizer, revision = load_model(args.model, dtype="bfloat16", attn_implementation="sdpa")
wm = KGW(len(tokenizer), cfg, model.device, cache_size=1024)
generate_batch(model, tokenizer, wm, prompts[:2], [0, 1], min_total_length=0)  # warmup
report.update(model=args.model, revision=revision, decode=cfg.__dict__, min_total_length=args.min_total_length, runs=[])
records = []
for size in map(int, args.batch_sizes.split(",")):
    torch.cuda.reset_peak_memory_stats()
    batch = generate_batch(model, tokenizer, wm, prompts[:size], list(range(size)), min_total_length=args.min_total_length)
    tokens = sum(len(r["generated_ids"]) for r in batch)
    run = {"batch_size": size, "tokens": tokens, "seconds": batch[0]["batch_seconds"],
           "tokens_per_second": tokens / batch[0]["batch_seconds"],
           "eos_stops": sum(r["stop_reason"] == "eos" for r in batch), **peak_memory()}
    report["runs"].append(run)
    print(json.dumps(run), flush=True)
    records = batch
sample = records[:16]
scores, seconds = [], 0.0
for start in range(0, len(sample), 8):
    part, took = score_batch(model, tokenizer, wm, sample[start:start + 8])
    scores += part
    seconds += took
report["score_bf16"] = {**diff([r["online"] for r in sample], scores),
                        "tokens_per_second": sum(len(r["generated_ids"]) for r in sample) / seconds}
model = model.float()
scores, seconds = [], 0.0
for start in range(0, len(sample), 4):
    part, took = score_batch(model, tokenizer, wm, sample[start:start + 4])
    scores += part
    seconds += took
report["score_fp32_weights_upcast"] = {**diff([r["online"] for r in sample], scores),
                                       "tokens_per_second": sum(len(r["generated_ids"]) for r in sample) / seconds}
write_json(f"{args.output}/report.json", report)
(ROOT / args.output / "sample_texts.json").write_text(json.dumps([r["text"] for r in sample[:4]], indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
