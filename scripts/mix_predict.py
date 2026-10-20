"""Analytic prediction of the dilution curve, from cached features only.

Per entropy bin the IWD residual is r_k = sum(y-g) / sqrt(sum g(1-g)). If a
fraction m of a document's tokens are forged and the rest are genuine, only the
forged tokens contribute bias to the numerator while the whole document
contributes to the denominator, so r_k scales like m and S = sum r_k^2 like m^2.

This script takes each DITTO text's S at full length, scales it by m^2, and asks
how many fall below the calibrated 1% threshold. It ignores the fact that mixing
also changes which bin a token lands in and the teacher's g in the spliced
context, so it is a prediction to check the measurement against, not a result.
"""
import json
import sys
from pathlib import Path
import numpy as np
from iwd.evaluate import load_texts, residual_score, truncate, kgw_z
from iwd.statistics import calibrate

root = Path(sys.argv[1])
length = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

report = json.loads((root / "iwd_c4" / "report.json").read_text())
boundaries = report["entropy_boundaries"]
threshold_saved = report["conditions"]["ditto"]["lengths"][str(length)]["iwd_residual"]["threshold"]

calibration = load_texts(str(root / "c4" / "teacher_wm_calibration"))
cal_scores = []
for text in calibration:
    features = truncate(text["features"], length)
    if (kgw_z(features) or -np.inf) > 4.0:
        cal_scores.append(residual_score(features, boundaries))
threshold = calibrate(cal_scores, 0.01)
print(f"threshold recomputed={threshold:.2f}  saved in report={threshold_saved:.2f}"
      f"  (calibration texts passing KGW: {len(cal_scores)})")

ditto = load_texts(str(root / "c4" / "ditto_test"))
rows = []
for text in ditto:
    features = truncate(text["features"], length)
    rows.append({"S": residual_score(features, boundaries),
                 "passed": (kgw_z(features) or -np.inf) > 4.0})
S = np.array([r["S"] for r in rows], dtype=float)
passed = np.array([r["passed"] for r in rows])
print(f"DITTO at {length} tokens: n={len(S)} passing KGW={passed.mean():.3f}")
print(f"  S percentiles 5/50/95: {np.percentile(S, 5):.0f} / {np.percentile(S, 50):.0f}"
      f" / {np.percentile(S, 95):.0f}   threshold={threshold:.1f}")
print(f"  margin S/threshold, median: {np.median(S) / threshold:.1f}x")
print(f"  accepted at m=1 (reproduces the measured cell):"
      f" {float(np.mean(passed & (S <= threshold))):.3f}")

print("\npredicted acceptance if a forged share m is diluted with genuine text:")
print("  (assumes the KGW first stage still passes, which genuine text only helps)")
for m in (0.02, 0.05, 0.075, 0.10, 0.15, 0.25, 0.50, 0.75, 1.0):
    predicted = float(np.mean(passed & (S * m * m <= threshold)))
    print(f"  m={m:<5} forged tokens={int(round(m * length)):4d}  predicted accepted={predicted:.3f}")

critical = np.sqrt(threshold / np.median(S))
print(f"\nm at which the median DITTO text drops to the threshold: {critical:.3f}"
      f"  ({int(round(critical * length))} forged tokens in {length})")
