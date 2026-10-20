"""Windowed IWD: the defender's answer to a partly forged document.

Document-level IWD sums residuals over the whole text, so a forged segment is
averaged away by genuine tokens. The fix is to score windows and keep the worst
one. The threshold is calibrated the same way as before: 1% false-positive rate
on genuine calibration texts that pass the KGW first stage, using the same
windowed statistic, so the comparison with document-level IWD is honest.

Everything here runs on the cached teacher features; no GPU.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import load_texts, residual_score, truncate, kgw_z
from iwd.statistics import calibrate

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", required=True)
parser.add_argument("--genuine", default="c4/teacher_wm_test")
parser.add_argument("--calibration", default="c4/teacher_wm_calibration")
parser.add_argument("--conditions", nargs="+", required=True, help="name=relative_dir pairs")
parser.add_argument("--length", type=int, default=1000)
parser.add_argument("--windows", type=int, nargs="+", default=[100, 200])
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--output")
args = parser.parse_args()

root = Path(args.artifacts)
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]


def windowed(features, window, stride=None):
    """Worst (largest) per-window residual score; None if no window is scorable."""
    stride = stride or window // 2
    total = len(features["g"])
    if total < window:
        return residual_score(features, boundaries)
    best = None
    for start in range(0, total - window + 1, stride):
        piece = {name: values[start:start + window] for name, values in features.items()}
        score = residual_score(piece, boundaries)
        if score is not None and (best is None or score > best):
            best = score
    return best


def scorers():
    yield "document", lambda f: residual_score(f, boundaries)
    for window in args.windows:
        yield f"window{window}", (lambda w: lambda f: windowed(f, w))(window)


def rows(texts, score):
    out = []
    for text in texts:
        features = truncate(text["features"], args.length)
        out.append({"prompt_id": text["prompt_id"],
                    "passed": (kgw_z(features) or -np.inf) > 4.0,
                    "score": score(features)})
    return out


def acceptance(prepared, threshold):
    accepted = [r["passed"] and not (r["score"] is not None and r["score"] > threshold) for r in prepared]
    return float(np.mean(accepted)) if accepted else None


def interval(prepared, threshold, seed=0):
    rng = np.random.default_rng(seed)
    by_prompt = {}
    for row in prepared:
        by_prompt.setdefault(row["prompt_id"], []).append(row)
    prompts = list(by_prompt)
    draws = []
    for _ in range(args.bootstrap):
        picked = [r for i in rng.integers(len(prompts), size=len(prompts)) for r in by_prompt[prompts[i]]]
        draws.append(acceptance(picked, threshold))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


genuine = load_texts(str(root / args.genuine))
calibration = load_texts(str(root / args.calibration))
conditions = {name: load_texts(str(root / directory))
              for name, directory in (c.split("=", 1) for c in args.conditions)}

report = {"length": args.length, "windows": args.windows, "statistics": {}}
for name, score in scorers():
    cal = rows(calibration, score)
    threshold = calibrate([r["score"] for r in cal if r["passed"]], 0.01)
    gen = rows(genuine, score)
    entry = {"threshold": threshold,
             "genuine_accepted": acceptance(gen, threshold),
             "genuine_accepted_ci95": interval(gen, threshold),
             "conditions": {}}
    for condition_name, texts in conditions.items():
        prepared = rows(texts, score)
        entry["conditions"][condition_name] = {
            "spoof_accepted": acceptance(prepared, threshold),
            "ci95": interval(prepared, threshold),
            "first_stage_pass": float(np.mean([r["passed"] for r in prepared]))}
    report["statistics"][name] = entry
    print(json.dumps({name: {"threshold": round(threshold, 2),
                             "genuine": round(entry["genuine_accepted"], 3),
                             **{k: round(v["spoof_accepted"], 3)
                                for k, v in entry["conditions"].items()}}}), flush=True)

if args.output:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
