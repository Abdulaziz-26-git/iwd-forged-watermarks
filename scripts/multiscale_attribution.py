"""Multi-scale span attribution (ML8502 proposal, proposed work (i)).

Statistics: the document S and the largest S over windows of 50, 100 and 200
tokens (stride half the window), jointly calibrated with one shared tail mass so
the false rejection on genuine calibration texts stays <= 1% (window_eval.py).
For a rejected document, the reported span is the union of flagged windows at the
FINEST scale that fired, so a short forgery is localized to a short window when
the evidence allows. Compared against the single-scale (200) joint test on
detection, localization and the family-wise error on genuine documents.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import kgw_z, load_texts, residual_score, truncate

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--scales", type=int, nargs="+", default=[50, 100, 200])
parser.add_argument("--target", type=float, default=0.01)
parser.add_argument("--output", default="artifacts/multiscale_attribution")
args = parser.parse_args()
root = Path(args.artifacts)
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]
L = 1000
SPANS = {**{f"dilution {f} at end": (f"attacks_dilution/suffix{f}", (L - f, L)) for f in (25, 50, 100, 250, 500)},
         "dilution 100 in middle": ("attacks_dilution/middle100", (450, 550)),
         "dilution 100 at start": ("attacks_dilution/open100", (0, 100)),
         "ditto (whole text)": ("c4/ditto_test", (0, L))}


def featurize(texts):
    rows = []
    for t in texts:
        f = truncate(t["features"], L)
        n = len(f["g"])
        doc = residual_score(f, boundaries)
        row = {"prompt_id": t["prompt_id"], "passed": (kgw_z(f) or -np.inf) > 4.0,
               "document": -np.inf if doc is None else doc}
        for w in args.scales:
            starts = list(range(0, n - w + 1, w // 2))
            values = [residual_score({k: v[s:s + w] for k, v in f.items()}, boundaries) for s in starts]
            values = np.array([-np.inf if v is None else v for v in values])
            row[f"w{w}"], row[f"w{w}_starts"], row[f"w{w}_all"] = (float(values.max()) if len(values) else -np.inf,
                                                                 starts, values)
        rows.append(row)
    return rows


calibration = [r for r in featurize(load_texts(str(root / "c4/teacher_wm_calibration"))) if r["passed"]]


def calibrate(stats):
    cal = {n: np.array([r[n] for r in calibration]) for n in stats}
    for a in np.linspace(args.target, args.target / len(stats) / 4, 400):
        t = {n: float(np.quantile(cal[n], 1 - a, method="higher")) for n in stats}
        rejected = np.zeros(len(calibration), dtype=bool)
        for n in stats:
            rejected |= cal[n] > t[n]
        if rejected.mean() <= args.target:
            return float(a), t
    raise RuntimeError("no tail mass meets the target")


def evaluate(rows, t, span, scales):
    accepted, hits, precision, recall, widths = [], [], [], [], []
    for r in rows:
        rejected = any(r[n] > v for n, v in t.items())
        accepted.append(r["passed"] and not rejected)
        if not (r["passed"] and rejected) or span is None:
            continue
        mask = np.zeros(L, dtype=bool)
        for w in sorted(scales):  # finest scale that fired
            for s, v in zip(r[f"w{w}_starts"], r[f"w{w}_all"]):
                if v > t[f"w{w}"]:
                    mask[s:s + w] = True
            if mask.any():
                widths.append(w)
                break
        if not mask.any():
            continue
        forged = np.zeros(L, dtype=bool)
        forged[span[0]:span[1]] = True
        overlap = (mask & forged).sum()
        hits.append(overlap > 0)
        precision.append(overlap / mask.sum())
        recall.append(overlap / forged.sum())
    out = {"accepted": round(float(np.mean(accepted)), 4)}
    if hits:
        out.update(localized_documents=len(hits), hit_rate=round(float(np.mean(hits)), 4),
                   token_precision=round(float(np.mean(precision)), 4),
                   token_recall=round(float(np.mean(recall)), 4),
                   finest_scale_share={str(w): round(widths.count(w) / len(widths), 3) for w in sorted(set(widths))})
    return out


genuine = featurize(load_texts(str(root / "c4/teacher_wm_test")))
conditions = {name: (featurize(load_texts(str(root / d))), span) for name, (d, span) in SPANS.items()}
systems = {"document + w200 (single scale)": ["document", "w200"],
           "document + w50 + w100 + w200 (multi-scale)": ["document"] + [f"w{w}" for w in args.scales]}
report = {"target": args.target, "scales": args.scales, "systems": {}}
for name, stats in systems.items():
    a, t = calibrate(stats)
    scales = [int(s[1:]) for s in stats if s.startswith("w")]
    entry = {"tail_mass_each": a, "thresholds": t,
             "genuine_accepted": round(float(np.mean([r["passed"] and not any(r[n] > v for n, v in t.items())
                                                      for r in genuine])), 4),
             "genuine_any_window_flagged": round(float(np.mean([r["passed"] and any(r[f"w{w}"] > t[f"w{w}"] for w in scales)
                                                               for r in genuine])), 4),
             "conditions": {c: evaluate(rows, t, span, scales) for c, (rows, span) in conditions.items()}}
    report["systems"][name] = entry
    print(json.dumps({name: entry}), flush=True)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
