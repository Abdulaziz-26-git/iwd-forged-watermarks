"""IWD and baselines on the contrastive watermark (Baseline 4), paraphrasing setting.

First stage: the scheme's own detector (candidate embedding, gated green
fraction) as a z-test, z > 4. Second stages, each calibrated to a 1% false-
rejection target on genuine calibration paraphrases that pass the first stage:
IWD (S with the source text's green list), the detector's own z recalibrated,
and teacher likelihood. Texts are used at full length (200-300 tokens).
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import auroc, entropy_boundaries, load_texts, residual_score

parser = argparse.ArgumentParser()
parser.add_argument("--genuine", required=True)
parser.add_argument("--calibration", required=True)
parser.add_argument("--spoofed", nargs="+", required=True, help="name=dir")
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--output", required=True)
args = parser.parse_args()

calibration, genuine = load_texts(args.calibration), load_texts(args.genuine)
spoofed = {n: load_texts(d) for n, d in (s.split("=", 1) for s in args.spoofed)}
boundaries = entropy_boundaries([t["features"] for t in calibration], 4)


def row(t):
    s = residual_score(t["features"], boundaries)
    return {"prompt_id": t["prompt_id"], "passed": t["detector"]["z"] > 4.0,
            "iwd": -np.inf if s is None else s, "detector": -t["detector"]["z"],
            "likelihood": -float(np.mean(t["features"]["teacher_logp"]))}


cal = [r for r in map(row, calibration) if r["passed"]]
gen = list(map(row, genuine))
rng = np.random.default_rng(0)
report = {"first_stage": "contrastive detector z > 4", "calibration_passing": len(cal), "statistics": {}}
for stat in ("iwd", "detector", "likelihood"):
    threshold = float(np.quantile([r[stat] for r in cal], 0.99, method="higher"))

    def accept(rows):
        return [float(r["passed"] and not r[stat] > threshold) for r in rows]

    def interval(rows):
        groups = {}
        for r, x in zip(rows, accept(rows)):
            groups.setdefault(r["prompt_id"], []).append(x)
        groups = list(groups.values())
        draws = [np.mean([x for i in rng.integers(len(groups), size=len(groups)) for x in groups[i]]) for _ in range(args.bootstrap)]
        return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]

    entry = {"threshold": threshold, "genuine_first_stage": float(np.mean([r["passed"] for r in gen])),
             "genuine_accepted": float(np.mean(accept(gen))), "conditions": {}}
    for name, texts in spoofed.items():
        rows = list(map(row, texts))
        entry["conditions"][name] = {"first_stage": float(np.mean([r["passed"] for r in rows])),
                                     "accepted": float(np.mean(accept(rows))), "ci95": interval(rows),
                                     "auroc": auroc([r[stat] for r in rows], [r[stat] for r in gen])}
    report["statistics"][stat] = entry
    print(json.dumps({stat: {"genuine": round(entry["genuine_accepted"], 3),
                             **{k: (round(v["first_stage"], 3), round(v["accepted"], 3)) for k, v in entry["conditions"].items()}}}), flush=True)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
