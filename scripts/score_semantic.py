"""Teacher-forced IWD features and the scheme's own detector for the contrastive tier.

Per token: green = is x_t green under the source text's list (the list the
provider sampled with), g = its exact probability under the provider's
watermarked distribution, with the same delta schedule as generation (delta_0
for the first 21 tokens, then delta where GPT-2-large entropy >= alpha, else 0),
plus entropy and teacher log-probability. Per text: the scheme's detector, which
embeds the candidate itself (score, z, counted tokens). The GPT-2-large
entropies of every prefix are computed once and used for both.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import iwd  # noqa: F401
import torch
from iwd import semantic_wm as sw
from iwd.pilot import eos_tokens, load_model
from iwd.runtime import Timer, write_json
from iwd.watermark import DecodeConfig

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
parser.add_argument("--records", nargs="+", required=True)
parser.add_argument("--features-name", default="features.jsonl")
args = parser.parse_args()

torch.cuda.set_per_process_memory_fraction(0.92)
model, tokenizer, revision = load_model(args.model, None, "bfloat16", attn_implementation="sdpa")
wm = sw.SemanticWatermark(model.config.vocab_size, model.device)
eos = eos_tokens(model, tokenizer)
vocab = len(tokenizer)
cfg = DecodeConfig(temperature=1.0, top_k=0, top_p=0.9, max_new_tokens=300)


@torch.inference_mode()
def score(record):
    gen = record["generated_ids"]
    steps = len(gen)
    later = list(range(wm.measure_threshold + 1, steps))
    ent = torch.full((steps,), float("inf"), device=wm.device)
    if later:
        # chunk=8: with the 3B teacher and GPT-2-large (fp32) resident, the default 32 ran out of memory.
        ent[torch.tensor(later, device=wm.device)] = wm.measure_entropy([tokenizer.decode(gen[:i]) for i in later], chunk=8)
    counts = list(range(steps))
    delta = wm.step_delta(counts, ent)
    sequence = torch.tensor(record["prompt_ids"] + gen, device=wm.device)
    hidden = model.get_decoder()(input_ids=sequence[None, :-1]).last_hidden_state[0]
    start = len(record["prompt_ids"]) - 1
    logits = model.get_output_embeddings()(hidden[start:start + steps])[:, :vocab]
    source_green = wm.green_lists([record["prompt"]])[0, :vocab].expand(steps, -1)
    suppress = torch.arange(steps, device=wm.device) < record.get("min_new_tokens", 0)
    probs = sw.distribution(logits, source_green, delta, cfg, suppress, eos, True)
    observed = torch.tensor(gen, device=wm.device)
    logp = logits.float().log_softmax(-1)
    y = source_green.gather(1, observed[:, None]).squeeze(1).float()
    g = (probs * source_green.float()).sum(-1)
    features = {"green": y, "g": g, "residual": y - g, "entropy": -(logp.exp() * logp).sum(-1),
                "teacher_logp": logp.gather(1, observed[:, None]).squeeze(1), "gated": (delta > 0).float()}
    features = {k: v.tolist() for k, v in features.items()}
    # The scheme's detector: candidate's own green list, first 21 tokens plus gated later ones.
    candidate_green = wm.green_lists([tokenizer.decode(gen, skip_special_tokens=True)])[0, :vocab]
    counted = [i for i in range(steps) if i <= wm.measure_threshold or ent[i].item() >= wm.alpha]
    yd = candidate_green[observed[counted]].float() if counted else torch.zeros(0, device=wm.device)
    n = len(counted)
    detector = {"score": float(yd.mean()) if n else 0.0,
                "z": float((yd.sum() - 0.5 * n) / (0.25 * n) ** 0.5) if n else float("-inf"), "counted": n}
    return features, detector


for directory in map(Path, args.records):
    out = directory / args.features_name
    if out.exists():
        print(json.dumps({"skip": str(directory)}), flush=True)
        continue
    records = [json.loads(l) for l in (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = []
    with Timer() as timer:
        for r in records:
            features, detector = score(r)
            rows.append({"prompt_id": r["source_prompt_id"], "source_index": r["source_index"],
                         "features": features, "detector": detector})
    rows.sort(key=lambda row: row["source_index"])
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    tmp.replace(out)
    tokens = sum(len(row["features"]["g"]) for row in rows)
    write_json(directory / args.features_name.replace(".jsonl", "_report.json"),
               {"teacher": args.model, "teacher_revision": revision, "watermark": "contrastive", "decode": asdict(cfg),
                "records": len(rows), "tokens": tokens, "seconds": timer.seconds})
    print(json.dumps({"scored": str(directory), "records": len(rows), "tokens_per_second": round(tokens / timer.seconds)}), flush=True)
