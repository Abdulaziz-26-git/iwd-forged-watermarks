"""Gloaguen et al.'s regime: texts concatenated to a fixed token budget before
testing (their generate_pvalues.merge_analyzer_to_size), then one decision per
merged group. IWD and the repeat-aware KGW are scored on the same groups, so
the comparison is like for like. Thresholds: 99th percentile on merged genuine
calibration groups (1% FPR)."""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.baselines import gloaguen_z
from iwd.evaluate import auroc, entropy_boundaries, load_texts, make_scores, merge
from iwd.runtime import write_json

parser = argparse.ArgumentParser()
parser.add_argument("--genuine", required=True)
parser.add_argument("--calibration", required=True)
parser.add_argument("--spoofed", nargs="+", required=True, help="name=records_dir pairs")
parser.add_argument("--targets", type=int, nargs="+", default=[500, 1000, 2000])
parser.add_argument("--c4-counts", default="artifacts/c4_unigram/counts.npy")
parser.add_argument("--output", required=True)
args = parser.parse_args()

calibration, genuine = load_texts(args.calibration), load_texts(args.genuine)
counts = np.load(args.c4_counts)
scores = make_scores(entropy_boundaries([t["features"] for t in calibration], 4), unique=True)
scores = {"iwd_residual": scores["iwd_residual"], "green_count_unique": scores["green_count_unique"],
          "gloaguen": lambda f: gloaguen_z(f, counts)}


def values(groups, score):
    return np.array([-np.inf if (s := score(g)) is None else s for g in groups])


report = {"targets": {}}
spoofed = {name: load_texts(d) for name, d in (s.split("=", 1) for s in args.spoofed)}
for target in args.targets:
    cal, gen = merge(calibration, target, seed=1), merge(genuine, target, seed=2)
    row = {"calibration_groups": len(cal), "genuine_groups": len(gen)}
    for name, texts in spoofed.items():
        spo = merge(texts, target, seed=3)
        row[name] = {"groups": len(spo)}
        for score_name, score in scores.items():
            threshold = np.quantile(values(cal, score), 0.99)
            s, g = values(spo, score), values(gen, score)
            row[name][score_name] = {"auroc": auroc(list(s), list(g)), "tpr_at_1pct_fpr": float((s > threshold).mean()),
                                     "test_fpr": float((g > threshold).mean())}
    report["targets"][str(target)] = row
    print(json.dumps({"target": target, **{n: {k: round(v["auroc"], 3) for k, v in r.items() if isinstance(v, dict)}
                                            for n, r in row.items() if isinstance(r, dict)}}), flush=True)
write_json(Path(args.output) / "report.json", report)
