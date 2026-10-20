"""Text quality of each generation set, for the attack-success vs quality trade-off.

- teacher_ppl: perplexity under the unwatermarked 3B teacher (exp of the mean
  raw teacher log-probability saved by score_records), median over texts.
- repeat_share: fraction of repeated (previous, token) bigrams within a text.
- distinct_2: distinct bigrams / bigrams over the whole set.
- kgw_z: median KGW z on the full text.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import kgw_z, load_texts, truncate
from iwd.runtime import write_json

parser = argparse.ArgumentParser()
parser.add_argument("--sets", nargs="+", required=True, help="name=records_dir pairs")
parser.add_argument("--length", type=int, default=1000)
parser.add_argument("--output", required=True)
args = parser.parse_args()

report = {}
for name, directory in (s.split("=", 1) for s in args.sets):
    texts = [truncate(t["features"], args.length) for t in load_texts(directory)]
    pairs = [list(zip(f["previous"], f["token"])) for f in texts]
    everything = [p for ps in pairs for p in ps]
    report[name] = {"n": len(texts),
                    "teacher_ppl_median": float(np.median([np.exp(-np.mean(f["teacher_logp"])) for f in texts])),
                    "repeat_share_mean": float(np.mean([1 - len(set(ps)) / len(ps) for ps in pairs if ps])),
                    "distinct_2": len(set(everything)) / len(everything),
                    "kgw_z_median": float(np.median([kgw_z(f) for f in texts]))}
    print(json.dumps({name: {k: round(v, 3) for k, v in report[name].items()}}), flush=True)
write_json(Path(args.output) / "report.json", report)
