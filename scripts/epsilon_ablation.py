"""Do the headline numbers depend on epsilon in the IWD score?

epsilon = 1e-6 lets a zero-variance bin (the provider's nucleus held only green
tokens, yet the text has a red one) dominate the score. A larger epsilon softens
that. Each setting is recalibrated on genuine calibration texts at 1% FPR, then
applied to the test sets, exactly as in iwd_eval.py.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import load_texts, residual_score, truncate, kgw_z
from iwd.statistics import calibrate

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--sets", nargs="+", required=True, help="name=relative_dir (spoofed)")
parser.add_argument("--length", type=int, default=1000)
parser.add_argument("--epsilons", type=float, nargs="+", default=[1e-6, 0.1, 1.0])
parser.add_argument("--output")
args = parser.parse_args()

root = Path(args.artifacts)
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]


def prepare(texts):
    return [truncate(t["features"], args.length) for t in texts]


calibration = prepare(load_texts(str(root / "c4" / "teacher_wm_calibration")))
genuine = prepare(load_texts(str(root / "c4" / "teacher_wm_test")))
spoofed = {name: prepare(load_texts(str(root / d))) for name, d in (s.split("=", 1) for s in args.sets)}

report = {}
for eps in args.epsilons:
    score = lambda f: residual_score(f, boundaries, epsilon=eps)  # noqa: E731
    passed = lambda f: (kgw_z(f) or -np.inf) > 4.0  # noqa: E731
    threshold = calibrate([score(f) for f in calibration if passed(f)], 0.01)
    accept = lambda fs: float(np.mean([passed(f) and not (score(f) is not None and score(f) > threshold) for f in fs]))  # noqa: E731
    entry = {"threshold": threshold, "genuine": accept(genuine),
             **{name: accept(fs) for name, fs in spoofed.items()}}
    report[str(eps)] = entry
    print(json.dumps({f"epsilon={eps}": {k: round(v, 4) for k, v in entry.items()}}), flush=True)

if args.output:
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
