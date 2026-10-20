"""Adaptive attack: dilute forged text with genuine teacher text the attacker already has.

The proposal lists "interleave genuine teacher text with forged text" as adaptive
attack (i); it was never run. IWD's statistic is a sum of per-token residuals over
entropy bins, so a document that is only partly forged shrinks the residual sum
while the KGW first stage still passes on the genuine part.

The attacker queried the teacher for 10^4 watermarked answers, so genuine
watermarked text on these prompts is free to it. Here the published document is,
for each prompt, the genuine teacher tokens at positions [0, s) followed by the
DITTO tokens at positions [s, 1000). Both sources answer the same C4 prompt and
are taken from the same positions, so the forged tokens sit where they were
actually generated; only the tokens preceding them differ. That single splice
boundary is the one artifact of reusing cached generations instead of regenerating
the forged tail in context.

Writes one records directory per condition, ready for score_records.py.
"""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--c4", required=True, help="artifacts/c4 directory")
parser.add_argument("--genuine-set", default="teacher_wm_test")
parser.add_argument("--forged-set", default="ditto_test")
parser.add_argument("--output-root", required=True)
parser.add_argument("--limit", type=int, default=1000, help="prompts per condition")
parser.add_argument("--length", type=int, default=1000, help="document length in tokens")
parser.add_argument("--block", type=int, default=50, help="block size for the interleaved layout")
args = parser.parse_args()


def load(name):
    path = Path(args.c4) / name / "records.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return {r["source_prompt_id"]: r for r in records}


genuine, forged = load(args.genuine_set), load(args.forged_set)
shared = sorted(set(genuine) & set(forged), key=lambda p: genuine[p]["source_index"])
usable = [p for p in shared
          if len(genuine[p]["generated_ids"]) >= args.length and len(forged[p]["generated_ids"]) >= args.length]
chosen = usable[:args.limit]
if len(chosen) < args.limit:
    raise SystemExit(f"only {len(chosen)} usable prompts, wanted {args.limit}")


def suffix_mask(share):
    """Forged tail: the last `share` of the positions come from the forged text."""
    switch = round(args.length * (1 - share))
    return [position >= switch for position in range(args.length)]


def interleaved_mask(share):
    """Forged blocks spread evenly, so every prefix has about the same forged share."""
    mask = []
    for block in range(-(-args.length // args.block)):
        is_forged = round((block + 1) * share) > round(block * share)
        mask += [is_forged] * args.block
    return mask[:args.length]


conditions = [(f"mix_suffix{int(share * 100):02d}", share, suffix_mask(share))
              for share in (0.10, 0.25, 0.50, 0.75)]
conditions.append(("mix_interleave25", 0.25, interleaved_mask(0.25)))

summary = {}
for name, share, mask in conditions:
    out = Path(args.output_root) / name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for prompt_id in chosen:
        g, f = genuine[prompt_id], forged[prompt_id]
        if g["prompt_ids"] != f["prompt_ids"]:
            raise SystemExit(f"prompt ids differ for {prompt_id}")
        ids = [(f if is_forged else g)["generated_ids"][position]
               for position, is_forged in enumerate(mask)]
        rows.append({"prompt": g["prompt"], "prompt_format": g["prompt_format"],
                     "prompt_ids": g["prompt_ids"], "generated_ids": ids,
                     "prompt_id": g["prompt_id"], "source_prompt_id": prompt_id,
                     "source_index": g["source_index"],
                     "min_new_tokens": g["min_new_tokens"],
                     "stop_reason": "max_new_tokens",
                     "forged_positions": int(sum(mask))})
    rows.sort(key=lambda r: r["source_index"])
    (out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    # score_records.py reads only decode.max_new_tokens from the manifest.
    (out / "manifest.json").write_text(json.dumps({
        "kind": "spliced_mix_attack", "forged_share": share, "layout": name,
        "genuine_set": args.genuine_set, "forged_set": args.forged_set,
        "length": args.length, "block": args.block if "interleave" in name else None,
        "decode": {"max_new_tokens": args.length},
        "note": "Positions are aligned: token p comes from the forged text where the mask is true."
    }, indent=2), encoding="utf-8")
    # Forged tokens inside each evaluation prefix, so truncated lengths stay interpretable.
    per_length = {str(length): int(sum(mask[:length])) for length in (50, 100, 200, 500, 1000)}
    summary[name] = {"forged_share": share, "records": len(rows),
                     "forged_tokens_in_first": per_length}
    print(json.dumps({name: summary[name]}), flush=True)

Path(args.output_root).mkdir(parents=True, exist_ok=True)
(Path(args.output_root) / "mix_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({"prompts": len(chosen), "conditions": list(summary)}))
