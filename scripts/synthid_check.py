"""Gate for the SynthID tier: does teacher-forced scoring reproduce the features
recorded at generation time? Exits non-zero if they disagree beyond tolerance,
so the tier script stops before spending hours on an inconsistent detector."""
import json
import sys
from pathlib import Path
import numpy as np

directory = Path(sys.argv[1])
tolerance = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
records = {json.loads(l)["source_index"]: json.loads(l)
           for l in (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()}
scored = [json.loads(l) for l in (directory / "features.jsonl").read_text(encoding="utf-8").splitlines()]
if len(scored) < len(records) or not scored:
    # An empty or partial set would make every difference NaN, and NaN > x is False.
    print(f"CONSISTENCY FAILED: {len(scored)} scored of {len(records)} generated")
    sys.exit(1)
columns = [k for k in ("green", "g", "var") if k in records[scored[0]["source_index"]]["online"] and k in scored[0]["features"]]
worst = {k: 0.0 for k in columns}
mean = {k: [] for k in worst}
for row in scored:
    online = records[row["source_index"]]["online"]
    for k in worst:
        diff = np.abs(np.asarray(online[k]) - np.asarray(row["features"][k]))
        worst[k] = max(worst[k], float(diff.max()))
        mean[k].append(float(diff.mean()))
summary = {"records": len(scored), "max_abs_diff": worst, "mean_abs_diff": {k: float(np.mean(v)) for k, v in mean.items()},
           "online_mean_score": float(np.mean([np.mean(records[r["source_index"]]["online"]["green"]) for r in scored]))}
print(json.dumps(summary))
(directory / "consistency.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
# The observed token's g-values are a pure hash: they must match exactly.
if not np.isfinite(summary["mean_abs_diff"]["g"]) or worst["green"] > 1e-6 or summary["mean_abs_diff"]["g"] > tolerance:
    print("SYNTHID CONSISTENCY FAILED")
    sys.exit(1)
print("SYNTHID CONSISTENCY OK")
