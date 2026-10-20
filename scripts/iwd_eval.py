"""First IWD numbers: genuine teacher text versus spoofed text, per length.

Prompts are split once by hash into calibration and test halves. Entropy bin
edges and the 1% FPR thresholds come from genuine calibration texts only; all
numbers are reported on the test half with prompt-level bootstrap intervals.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import load_texts as load, auroc, bootstrap, entropy_boundaries, make_scores, summarize, truncate, two_stage
from iwd.baselines import gloaguen_z
from iwd.runtime import write_json

parser = argparse.ArgumentParser()
parser.add_argument("--genuine", required=True)
parser.add_argument("--spoofed", nargs="+", required=True, help="name=records_dir pairs")
parser.add_argument("--output", required=True)
parser.add_argument("--lengths", type=int, nargs="+", default=[50, 100, 200, 500])
parser.add_argument("--bins", type=int, default=4)
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--gamma", type=float, default=0.5)
parser.add_argument("--features-name", default="features.jsonl", help="ablations: alternative teacher features")
parser.add_argument("--calibration", help="genuine texts on separate calibration prompts; default: half of --genuine by prompt hash")
parser.add_argument("--c4-counts", default="artifacts/c4_unigram/counts.npy", help="Gloaguen baseline; empty to skip")
args = parser.parse_args()


def calibration_side(prompt_id):
    return int(hashlib.sha256(prompt_id.encode()).hexdigest(), 16) % 2 == 0


genuine = load(args.genuine, args.features_name)
if args.calibration:
    # Dedicated calibration prompts (C4 setting): every genuine and spoofed test text is used.
    calibration, genuine_test = load(args.calibration, args.features_name), genuine
    calibration_side = lambda prompt_id: False  # noqa: E731
else:
    calibration = [t for t in genuine if calibration_side(t["prompt_id"])]
    genuine_test = [t for t in genuine if not calibration_side(t["prompt_id"])]
boundaries = entropy_boundaries([t["features"] for t in calibration], args.bins)
scores = make_scores(boundaries, gamma=args.gamma, unique=True)
if args.c4_counts:
    counts = np.load(args.c4_counts)
    scores["gloaguen"] = lambda f: gloaguen_z(f, counts)
report = {"genuine": args.genuine, "calibration_n": len(calibration), "genuine_test_n": len(genuine_test),
          "bins": args.bins, "entropy_boundaries": boundaries, "conditions": {}}
for name, directory in (s.split("=", 1) for s in args.spoofed):
    spoofed = [t for t in load(directory, args.features_name) if not calibration_side(t["prompt_id"])]
    condition = {"directory": directory, "test_n": len(spoofed), "lengths": {}}
    for length in args.lengths:
        row = {}
        for score_name, score in scores.items():
            plain = auroc([score(truncate(t["features"], length)) for t in spoofed],
                          [score(truncate(t["features"], length)) for t in genuine_test])
            result = two_stage(calibration, genuine_test, spoofed, score, length, gamma=args.gamma)
            row[score_name] = {"auroc_all_texts": plain, **summarize(result),
                               "ci95": bootstrap(result, args.bootstrap), "threshold": result["threshold"]}
        condition["lengths"][str(length)] = row
        print(json.dumps({"condition": name, "length": length, **{
            k: {"auroc": round(v["auroc_all_texts"], 3), "e2e_spoof_accept": round(v["end_to_end_spoof_acceptance"], 3),
                "e2e_genuine_accept": round(v["end_to_end_genuine_acceptance"], 3)} for k, v in row.items()}}), flush=True)
    report["conditions"][name] = condition
write_json(Path(args.output) / "report.json", report)
