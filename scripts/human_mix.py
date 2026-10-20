"""Stretch item of the CS8001 proposal: mixing model text with human text.

Each C4 test prompt is the first 100 tokens of a real news article, so the
article's own continuation is genuine human text for that prompt. A document is
built as: prompt -> the first h human tokens of the continuation -> model tokens
at positions [h, 1000) of a saved generation for the same prompt. Two uses:
  * attack:  human text in front of a DITTO forgery (does it hide the forgery?);
  * benign:  human text in front of genuine provider text (a person adding to a
             model's answer; does IWD wrongly reject the provider's own text?).
The model tokens continue a context they were not generated in (a splice), as in
mix_build.py; the report states this. Writes records directories for scoring.
"""
import argparse
import gzip
import json
from pathlib import Path
import iwd  # noqa: F401
from transformers import AutoTokenizer
from iwd.pilot import cached_revision

parser = argparse.ArgumentParser()
parser.add_argument("--shard", required=True)
parser.add_argument("--splits", default="artifacts/c4_splits/test.jsonl")
parser.add_argument("--sources", nargs="+", required=True, help="label=records_dir, e.g. ditto=artifacts/c4/ditto_test")
parser.add_argument("--human", type=int, nargs="+", default=[100, 200])
parser.add_argument("--limit", type=int, default=1000)
parser.add_argument("--output-root", default="artifacts/attacks_human")
parser.add_argument("--tokenizer", default="meta-llama/Llama-3.2-3B-Instruct")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=cached_revision(args.tokenizer))
split = {json.loads(l)["prompt_id"]: json.loads(l) for l in Path(args.splits).read_text(encoding="utf-8").splitlines()}
rows_needed = {p["source_row"] for p in split.values()}
articles = {}
with gzip.open(args.shard, "rt", encoding="utf-8") as handle:
    for row, line in enumerate(handle):
        if row in rows_needed:
            articles[row] = tokenizer.encode(json.loads(line)["text"], add_special_tokens=False)
        if len(articles) == len(rows_needed):
            break

for item in args.sources:
    label, directory = item.split("=", 1)
    records = sorted((json.loads(l) for l in Path(directory, "records.jsonl").read_text(encoding="utf-8").splitlines()),
                     key=lambda r: r["source_index"])[:args.limit]
    for h in args.human:
        out = Path(args.output_root) / f"human{h}_{label}"
        out.mkdir(parents=True, exist_ok=True)
        lines, skipped = [], 0
        for r in records:
            article = articles[split[r["source_prompt_id"]]["source_row"]]
            human = article[100:100 + h]
            if len(human) < h:
                skipped += 1
                continue
            row = {k: r[k] for k in ("prompt", "prompt_format", "prompt_ids", "prompt_id", "source_prompt_id",
                                     "source_index", "min_new_tokens")}
            row.update(generated_ids=human + r["generated_ids"][h:], stop_reason="max_new_tokens",
                       segments=[[0, h, "human"], [h, len(r["generated_ids"]), label]])
            lines.append(json.dumps(row))
        (out / "records.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / "manifest.json").write_text(json.dumps({"kind": "human_mix", "human_tokens": h, "model_source": directory,
                                                       "decode": {"max_new_tokens": 1000},
                                                       "note": "spliced: model tokens follow human text they were not generated after"},
                                                      indent=2), encoding="utf-8")
        print(json.dumps({"set": out.name, "records": len(lines), "skipped_short_articles": skipped}), flush=True)
