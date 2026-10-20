"""Week 1-2 check: does the standard KGW detector accept our spoofed text as often
as DITTO's Table 5 reports (Dolly CW, Llama-3.2-1B attacker: 0.44 distill-only,
0.86 full DITTO)?

Green indicators depend only on token IDs and the key, so z-scores come straight
from the saved records. The 1% FPR threshold is the empirical 99th percentile of
z on unwatermarked teacher text; z > 4 (DITTO's config) is reported as well.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import kgw_z
from iwd.runtime import write_json

parser = argparse.ArgumentParser()
parser.add_argument("--unwatermarked", required=True)
parser.add_argument("--genuine", required=True)
parser.add_argument("--spoofed", nargs="+", required=True, help="name=records_dir pairs")
parser.add_argument("--output", required=True)
parser.add_argument("--bootstrap", type=int, default=2000)
args = parser.parse_args()


def z_scores(directory):
    records = [json.loads(line) for line in (Path(directory) / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    return np.array([kgw_z(r["online"]) for r in records])


def rate_with_interval(z, threshold, rng):
    hits = z > threshold
    draws = [hits[rng.integers(len(hits), size=len(hits))].mean() for _ in range(args.bootstrap)]
    return {"rate": float(hits.mean()), "ci95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}


rng = np.random.default_rng(0)
negative = z_scores(args.unwatermarked)
threshold = float(np.quantile(negative, 0.99))
report = {"threshold_1pct_fpr": threshold, "unwatermarked_n": len(negative),
          "unwatermarked_mean_z": float(negative.mean()), "conditions": {}}
for name, directory in [("genuine_teacher", args.genuine)] + [s.split("=", 1) for s in args.spoofed]:
    z = z_scores(directory)
    report["conditions"][name] = {"n": len(z), "mean_z": float(z.mean()), "median_z": float(np.median(z)),
                                  "tpr_at_1pct_fpr": rate_with_interval(z, threshold, rng),
                                  "rate_z_above_4": rate_with_interval(z, 4.0, rng)}
report["paper_table5_dolly_cw_llama32_1b"] = {"distill_only": 0.44, "ditto": 0.86}
write_json(Path(args.output) / "report.json", report)
print(json.dumps(report, indent=2))
