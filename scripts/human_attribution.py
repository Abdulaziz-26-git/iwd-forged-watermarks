"""Where does IWD flag a document that opens with human text? (human_mix.py sets)

Uses the jointly calibrated window threshold of the IWD joint test
(combined_defense.py). For each document that passes KGW: is any window flagged,
does a flagged window overlap the human span [0, h), and is any window that lies
entirely in the model part [h, 1000) flagged? The model part is spliced (it
continues a context it was not generated in), so flags there measure the splice
artifact as well as any false alarm.
"""
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import kgw_z, load_texts, residual_score, truncate

root = Path("artifacts")
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]
joint = json.loads((root / "combined_defense" / "report.json").read_text())["systems"]["IWD joint (document + window)"]
threshold, W, L = joint["thresholds"]["window"], 200, 1000
report = {"window_threshold": threshold}
for name in ("human100_genuine", "human200_genuine", "human100_ditto", "human200_ditto"):
    h = int(name[5:8])
    rows = []
    for t in load_texts(str(root / "attacks_human" / name)):
        f = truncate(t["features"], L)
        if not (kgw_z(f) or -np.inf) > 4.0:
            continue
        flagged = []
        for s in range(0, len(f["g"]) - W + 1, W // 2):
            score = residual_score({k: v[s:s + W] for k, v in f.items()}, boundaries)
            if score is not None and score > threshold:
                flagged.append(s)
        rows.append({"any": bool(flagged), "human_overlap": any(s < h for s in flagged),
                     "model_only_window": any(s >= h for s in flagged),
                     "flagged_windows": len(flagged)})
    report[name] = {"passed_kgw": len(rows),
                    "any_window_flagged": round(float(np.mean([r["any"] for r in rows])), 4),
                    "flag_overlaps_human_span": round(float(np.mean([r["human_overlap"] for r in rows])), 4),
                    "flag_in_model_only_window": round(float(np.mean([r["model_only_window"] for r in rows])), 4),
                    "mean_flagged_windows": round(float(np.mean([r["flagged_windows"] for r in rows])), 2)}
    print(json.dumps({name: report[name]}), flush=True)
out = root / "human_attribution"
out.mkdir(exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
