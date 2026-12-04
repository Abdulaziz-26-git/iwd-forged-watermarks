"""Prompt-free variant of IWD: score each text with its nearest logged prompt.

The provider keeps a log of the prompts it served (here: every C4 train,
calibration and test prompt) but cannot link a submitted text to its request.
It retrieves the logged prompt whose words best match the text (TF-IDF cosine
between the text's first --text-tokens words and each prompt) and scores the
text after that prompt.

Genuine texts were produced from a logged request, so their own prompt is in
the log. An attacker's forgery was not, so for forged sets the forgery's own
prompt is removed from the log before retrieval (our forgeries reuse the test
prompts only so that sets are paired). The script writes prompt_map.jsonl into
each records directory for score_records.py --prompt-map, and reports how
often retrieval finds the true prompt (for forged sets: if the prompt had been
in the log).
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import sparse

parser = argparse.ArgumentParser()
parser.add_argument("--genuine", nargs="+", required=True, help="records directories whose prompt is in the log")
parser.add_argument("--forged", nargs="*", default=[], help="records directories whose prompt is not in the log")
parser.add_argument("--log-records", nargs="+", required=True,
                    help="genuine records directories that together contain every logged prompt")
parser.add_argument("--text-words", type=int, default=150, help="words of the text used as the query")
parser.add_argument("--map-name", default="prompt_map.jsonl")
parser.add_argument("--output", required=True)
args = parser.parse_args()

WORD = re.compile(r"[a-z0-9]+")


def words(text):
    return WORD.findall(text.lower())


log = {}
for directory in map(Path, args.log_records):
    for line in (directory / "records.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        log.setdefault(r["source_prompt_id"], (r["prompt"], r["prompt_ids"]))
ids = sorted(log)
row_of = {pid: i for i, pid in enumerate(ids)}
docs = [Counter(words(log[pid][0])) for pid in ids]
vocab = {w: j for j, w in enumerate(sorted({w for d in docs for w in d}))}
df = np.zeros(len(vocab))
for d in docs:
    for w in d:
        df[vocab[w]] += 1
idf = np.log((1 + len(docs)) / (1 + df)) + 1.0


def vector(counter):
    cols = [vocab[w] for w in counter if w in vocab]
    vals = np.array([(1 + np.log(counter[w])) * idf[vocab[w]] for w in counter if w in vocab])
    v = sparse.csr_matrix((vals, ([0] * len(cols), cols)), shape=(1, len(vocab)))
    n = np.sqrt(vals @ vals) if len(vals) else 0.0
    return v / n if n > 0 else v


P = sparse.vstack([vector(d) for d in docs]).tocsr()  # logged prompts x vocab
report = {"log_prompts": len(ids), "text_words": args.text_words, "sets": {}}
for kind, dirs in (("genuine", args.genuine), ("forged", args.forged)):
    for directory in map(Path, dirs):
        records = [json.loads(line) for line in (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()]
        hits, rows = 0, []
        for r in records:
            sims = (P @ vector(Counter(words(r["text"])[: args.text_words])).T).toarray().ravel()
            true = row_of.get(r["source_prompt_id"])
            if true is not None and int(np.argmax(sims)) == true:
                hits += 1
            if kind == "forged" and true is not None:
                sims[true] = -np.inf  # the attacker never sent this prompt to the provider
            best = ids[int(np.argmax(sims))]
            rows.append({"source_index": r["source_index"], "retrieved_prompt_id": best,
                         "true_prompt_id": r["source_prompt_id"], "prompt_ids": log[best][1]})
        (directory / args.map_name).write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        report["sets"][str(directory)] = {"kind": kind, "n": len(records), "top1_true_prompt": hits / len(records)}
        print(json.dumps({str(directory): report["sets"][str(directory)]}), flush=True)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "retrieval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
