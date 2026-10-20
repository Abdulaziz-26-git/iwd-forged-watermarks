"""Adaptive attack 3 (logprob distillation), step 1: the teacher API's top-k
log-probabilities for every answer token of the distillation set.

The provider's API reports log-probabilities of the distribution it samples
from, so they include the watermark: log_softmax(logits + delta * green) at
temperature 1. Saved as ids.npy [T, k] int32, logp.npy [T, k] float16 and
offsets.json (start of each watermarked record, in file order).
"""
import argparse
import json
from pathlib import Path
import iwd  # noqa: F401
import numpy as np
import torch
from iwd.batched import green_masks
from iwd.pilot import load_model
from iwd.runtime import Timer, write_json
from iwd.watermark import KGW, DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
parser.add_argument("--records", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--top-k", type=int, default=20)
parser.add_argument("--token-budget", type=int, default=8000)
parser.add_argument("--limit", type=int)
args = parser.parse_args()

torch.cuda.set_per_process_memory_fraction(0.92)
records = []
with open(args.records, encoding="utf-8") as handle:
    for line in handle:
        r = json.loads(line)
        if r["watermarked"]:
            records.append({"prompt_ids": r["prompt_ids"], "generated_ids": r["generated_ids"]})
records = records[:args.limit]
model, tokenizer, revision = load_model(args.model, None, "bfloat16", attn_implementation="sdpa")
cfg = DecodeConfig()
wm = KGW(len(tokenizer), cfg, model.device, cache_size=8192)
offsets = np.cumsum([0] + [len(r["generated_ids"]) for r in records]).tolist()
ids = np.zeros((offsets[-1], args.top_k), dtype=np.int32)
logp = np.zeros((offsets[-1], args.top_k), dtype=np.float16)
order = sorted(range(len(records)), key=lambda i: -(len(records[i]["prompt_ids"]) + len(records[i]["generated_ids"])))
batches = []
for i in order:
    width = len(records[i]["prompt_ids"]) + len(records[i]["generated_ids"])
    if batches and (len(batches[-1]) + 1) * batches[-1][0][1] <= args.token_budget:
        batches[-1].append((i, width))
    else:
        batches.append([(i, width)])
head = model.get_output_embeddings()
with Timer() as timer, torch.inference_mode():
    for batch in batches:
        seqs = [records[i]["prompt_ids"] + records[i]["generated_ids"] for i, _ in batch]
        tokens = torch.zeros((len(seqs), batch[0][1] - 1), dtype=torch.long, device=model.device)
        mask = torch.zeros_like(tokens)
        for row, seq in enumerate(seqs):
            tokens[row, :len(seq) - 1] = torch.tensor(seq[:-1], device=model.device)
            mask[row, :len(seq) - 1] = 1
        hidden = model.get_decoder()(input_ids=tokens, attention_mask=mask).last_hidden_state
        for row, (i, _) in enumerate(batch):
            start, steps = len(records[i]["prompt_ids"]) - 1, len(records[i]["generated_ids"])
            logits = head(hidden[row, start:start + steps])[:, :wm.vocab_size].float()
            green = green_masks(wm, seqs[row][start:start + steps])
            values, top = (logits + cfg.delta * green).log_softmax(-1).topk(args.top_k, dim=-1)
            ids[offsets[i]:offsets[i] + steps] = top.cpu().numpy()
            logp[offsets[i]:offsets[i] + steps] = values.cpu().numpy()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "ids.npy", ids)
np.save(out / "logp.npy", logp)
(out / "offsets.json").write_text(json.dumps(offsets))
write_json(out / "report.json", {"teacher": args.model, "teacher_revision": revision, "records": args.records,
                                 "examples": len(records), "tokens": offsets[-1], "top_k": args.top_k,
                                 "delta": cfg.delta, "temperature": 1.0, "seconds": timer.seconds,
                                 "mean_top_k_mass": float(np.exp(logp.astype(np.float32)).sum(1).mean())})
print(json.dumps({"tokens": offsets[-1], "seconds": round(timer.seconds)}))
