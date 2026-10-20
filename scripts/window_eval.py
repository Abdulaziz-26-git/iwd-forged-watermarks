"""Document-level and windowed IWD, alone and jointly calibrated.

Statistics per text (all on the cached teacher features):
  document   S over the whole text (the original IWD test)
  windowW    the largest S over windows of W tokens, stride W/2
  joint      reject if ANY of the chosen statistics exceeds its threshold

For the joint test the thresholds are the (1 - a) quantiles of each statistic on
genuine calibration texts that pass KGW, with one shared a chosen as large as
possible while the joint false-rejection rate on calibration stays <= 1%. So the
multiple-testing cost is paid on genuine data, never tuned on forgeries.
Acceptance on test sets uses the two-stage rule (KGW z > 4, then not rejected),
with prompt-level bootstrap intervals.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import load_texts, residual_score, truncate, kgw_z

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--genuine", default="c4/teacher_wm_test")
parser.add_argument("--calibration", default="c4/teacher_wm_calibration")
parser.add_argument("--conditions", nargs="+", required=True, help="name=relative_dir")
parser.add_argument("--length", type=int, default=1000)
parser.add_argument("--windows", type=int, nargs="+", default=[100, 200])
parser.add_argument("--target", type=float, default=0.01)
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--output", required=True)
args = parser.parse_args()

root = Path(args.artifacts)
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]


def windowed(features, window):
    total, best = len(features["g"]), -np.inf
    if total < window:
        s = residual_score(features, boundaries)
        return -np.inf if s is None else s
    for start in range(0, total - window + 1, window // 2):
        s = residual_score({k: v[start:start + window] for k, v in features.items()}, boundaries)
        if s is not None and s > best:
            best = s
    return best


def featurize(texts):
    """Per text: prompt id, first-stage pass, and every statistic's value."""
    rows = []
    for text in texts:
        f = truncate(text["features"], args.length)
        doc = residual_score(f, boundaries)
        row = {"prompt_id": text["prompt_id"], "passed": (kgw_z(f) or -np.inf) > 4.0,
               "document": -np.inf if doc is None else doc}
        for w in args.windows:
            row[f"window{w}"] = windowed(f, w)
        rows.append(row)
    return rows


names = ["document"] + [f"window{w}" for w in args.windows]
calibration = [r for r in featurize(load_texts(str(root / args.calibration))) if r["passed"]]
cal = {n: np.array([r[n] for r in calibration]) for n in names}


def thresholds_for(stats, a):
    return {n: float(np.quantile(cal[n], 1 - a, method="higher")) for n in stats}


def rejects(row, thresholds):
    return any(row[n] > t for n, t in thresholds.items())


def calibrate_joint(stats):
    """Largest shared tail mass a whose joint calibration rejection rate <= target."""
    best = None
    for a in np.linspace(args.target, args.target / len(stats) / 4, 400):
        t = thresholds_for(stats, a)
        rate = np.mean([rejects(r, t) for r in calibration])
        if rate <= args.target:
            best = (a, t, rate)
            break
    return best


systems = {"document": ["document"]}
for w in args.windows:
    systems[f"window{w}"] = [f"window{w}"]
    systems[f"document+window{w}"] = ["document", f"window{w}"]
if len(args.windows) > 1:
    systems["document+" + "+".join(f"window{w}" for w in args.windows)] = names

genuine = featurize(load_texts(str(root / args.genuine)))
conditions = {name: featurize(load_texts(str(root / d))) for name, d in (c.split("=", 1) for c in args.conditions)}
rng = np.random.default_rng(0)


def accepted(rows, t):
    return np.array([r["passed"] and not rejects(r, t) for r in rows], dtype=float)


def interval(rows, t):
    by_prompt = {}
    for r, a in zip(rows, accepted(rows, t)):
        by_prompt.setdefault(r["prompt_id"], []).append(a)
    groups = list(by_prompt.values())
    draws = [np.mean([x for i in rng.integers(len(groups), size=len(groups)) for x in groups[i]])
             for _ in range(args.bootstrap)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


report = {"length": args.length, "target": args.target, "systems": {}}
for system, stats in systems.items():
    a, t, cal_rate = calibrate_joint(stats)
    entry = {"statistics": stats, "tail_mass_each": float(a), "thresholds": t,
             "calibration_rejection": float(cal_rate),
             "genuine_accepted": float(accepted(genuine, t).mean()),
             "genuine_accepted_ci95": interval(genuine, t), "conditions": {}}
    for name, rows in conditions.items():
        entry["conditions"][name] = {"accepted": float(accepted(rows, t).mean()), "ci95": interval(rows, t)}
    report["systems"][system] = entry
    print(json.dumps({system: {"genuine": round(entry["genuine_accepted"], 3),
                               **{k: round(v["accepted"], 3) for k, v in entry["conditions"].items()}}}), flush=True)

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
