"""IWD and baselines on SynthID-Text, with the same two-stage protocol as KGW.

First stage: the SynthID mean-score detector as a z-test. Under the null each of
a token's 30 g-values is a fair coin, so the per-token mean has variance 0.25/30
and z = (sum_t y_t - 0.5 T) / sqrt(T * 0.25 / 30); a text passes if z > 4.
DITTO's own rule (mean score > 0.52) is reported as well, for the reproduction.

Second stages, each calibrated to a 1% false-rejection target on genuine
calibration texts that pass the first stage:
  iwd           S with SynthID's exact per-token variance
  iwd_joint     document S and the worst 200-token window, jointly calibrated
  mean_score    the SynthID score itself (the deployed detector, recalibrated)
  repeat_aware  the SynthID score with each (previous, token) pair counted once
  likelihood    mean teacher log-probability
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import auroc, entropy_boundaries, load_texts, residual_score, truncate

parser = argparse.ArgumentParser()
parser.add_argument("--genuine", required=True)
parser.add_argument("--calibration", required=True)
parser.add_argument("--spoofed", nargs="+", required=True, help="name=dir")
parser.add_argument("--lengths", type=int, nargs="+", default=[200, 1000])
parser.add_argument("--bins", type=int, default=4)
parser.add_argument("--window", type=int, default=200)
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--output", required=True)
parser.add_argument("--scheme", choices=["synthid", "dualguard"], default="synthid",
                    help="dualguard: per-token values are +-1 with null mean 0 and variance 1; "
                         "its own rule is mean > 0")
args = parser.parse_args()
# Null mean and per-token variance of the watermark's per-token score, and the
# scheme's own acceptance rule (SynthID as configured by DITTO; DualGuard's z_threshold 0).
NULL_MEAN, NULL_VAR, OWN_RULE = (0.5, 0.25 / 30, 0.52) if args.scheme == "synthid" else (0.0, 1.0, 0.0)


def synthid_z(f):
    y = np.asarray(f["green"])
    return (y.sum() - NULL_MEAN * len(y)) / np.sqrt(len(y) * NULL_VAR) if len(y) else -np.inf


def repeat_aware_mean(f):
    pairs = {}
    for p, t, y in zip(f["previous"], f["token"], f["green"]):
        pairs.setdefault((p, t), y)
    values = np.fromiter(pairs.values(), float)
    return (values.sum() - NULL_MEAN * len(values)) / np.sqrt(len(values) * NULL_VAR)


calibration = load_texts(args.calibration)
genuine = load_texts(args.genuine)
spoofed = {name: load_texts(d) for name, d in (s.split("=", 1) for s in args.spoofed)}
boundaries = entropy_boundaries([t["features"] for t in calibration], args.bins)


def iwd(f):
    s = residual_score(f, boundaries)
    return -np.inf if s is None else s


def worst_window(f):
    n, w, best = len(f["g"]), args.window, -np.inf
    if n < w:
        return iwd(f)
    for start in range(0, n - w + 1, w // 2):
        best = max(best, iwd({k: v[start:start + w] for k, v in f.items()}))
    return best


# Every statistic is oriented so that larger means "more likely forged".
single = {"iwd": iwd, "mean_score": lambda f: -synthid_z(f), "repeat_aware": lambda f: -repeat_aware_mean(f),
          "likelihood": lambda f: -float(np.mean(f["teacher_logp"]))}


def table(texts, length):
    rows = []
    for t in texts:
        f = truncate(t["features"], length)
        row = {"prompt_id": t["prompt_id"], "passed": synthid_z(f) > 4.0,
               "ditto_rule": float(np.mean(f["green"])) > OWN_RULE, **{k: s(f) for k, s in single.items()}}
        row["window"] = worst_window(f)
        rows.append(row)
    return rows


def threshold(values, a):
    return float(np.quantile(values, 1 - a, method="higher"))


rng = np.random.default_rng(0)


def interval(flags, prompt_ids):
    groups = {}
    for p, x in zip(prompt_ids, flags):
        groups.setdefault(p, []).append(x)
    groups = list(groups.values())
    draws = [np.mean([x for i in rng.integers(len(groups), size=len(groups)) for x in groups[i]])
             for _ in range(args.bootstrap)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


report = {"first_stage": f"{args.scheme} score z > 4", "conditions": {}, "genuine": {}}
for length in args.lengths:
    cal = [r for r in table(calibration, length) if r["passed"]]
    gen = table(genuine, length)
    rules = {name: {name: threshold([r[name] for r in cal], 0.01)} for name in single}
    # Joint document + window: one shared tail mass with joint calibration rejection <= 1%.
    for a in np.linspace(0.01, 0.0025, 200):
        t = {"iwd": threshold([r["iwd"] for r in cal], a), "window": threshold([r["window"] for r in cal], a)}
        if np.mean([any(r[k] > v for k, v in t.items()) for r in cal]) <= 0.01:
            rules["iwd_joint"] = t
            break

    def accept(rows, rule):
        return [float(r["passed"] and not any(r[k] > v for k, v in rule.items())) for r in rows]

    report["genuine"][str(length)] = {
        "first_stage_pass": float(np.mean([r["passed"] for r in gen])),
        **{name: float(np.mean(accept(gen, rule))) for name, rule in rules.items()}}
    for name, texts in spoofed.items():
        rows = table(texts, length)
        entry = {"first_stage_pass": float(np.mean([r["passed"] for r in rows])),
                 "ditto_rule_pass": float(np.mean([r["ditto_rule"] for r in rows]))}
        for rule_name, rule in rules.items():
            flags = accept(rows, rule)
            stat = "iwd" if rule_name == "iwd_joint" else rule_name
            entry[rule_name] = {"accepted": float(np.mean(flags)), "ci95": interval(flags, [r["prompt_id"] for r in rows]),
                                "auroc": auroc([r[stat] for r in rows], [r[stat] for r in gen])}
        report["conditions"].setdefault(name, {})[str(length)] = entry
        print(json.dumps({"condition": name, "length": length, "stage1": round(entry["first_stage_pass"], 3),
                          "ditto_rule": round(entry["ditto_rule_pass"], 3),
                          **{k: round(entry[k]["accepted"], 3) for k in rules}}), flush=True)
    print(json.dumps({"genuine": length, **{k: round(v, 3) for k, v in report["genuine"][str(length)].items()}}), flush=True)

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
