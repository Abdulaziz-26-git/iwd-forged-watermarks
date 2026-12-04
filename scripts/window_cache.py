"""Compact per-token cache for the window/span analyses (position_window.py, span_decision.py).

For every text (first 1000 tokens) it stores the four columns the residual score
needs: residual, variance g(1-g), entropy bin, and green, plus the prompt id and
whether the text passes the first stage (KGW z > 4). One .npz per set, loaded
one set at a time so the full JSON features never sit in memory together.
"""
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import kgw_z, load_texts, truncate

root = Path("artifacts")
out = root / "position_window" / "cache"
out.mkdir(parents=True, exist_ok=True)
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]
L = 1000
SETS = {
    "calibration": "c4/teacher_wm_calibration", "genuine": "c4/teacher_wm_test",
    "ditto": "c4/ditto_test", "rank256": "attacks/r256_ditto", "fullft": "attacks/full_ditto",
    "alpha10": "attacks/alpha10",
    **{f"end{f}": f"attacks_dilution/suffix{f}" for f in (25, 50, 100, 250, 500)},
    "middle100": "attacks_dilution/middle100", "start100": "attacks_dilution/open100",
    **{n: f"attacks_human/{n}" for n in ("human100_genuine", "human200_genuine", "human100_ditto", "human200_ditto")},
}
for name, rel in SETS.items():
    path = out / f"{name}.npz"
    if path.exists():
        continue
    texts = load_texts(str(root / rel))
    n = len(texts)
    res = np.zeros((n, L), np.float32)
    var = np.zeros((n, L), np.float32)
    bins = np.full((n, L), -1, np.int8)
    green = np.zeros((n, L), np.int8)
    passed, prompts = np.zeros(n, bool), []
    for i, t in enumerate(texts):
        f = truncate(t["features"], L)
        m = len(f["g"])
        g = np.asarray(f["g"], np.float64)
        res[i, :m] = f["residual"]
        var[i, :m] = g * (1 - g)
        bins[i, :m] = np.searchsorted(boundaries, np.asarray(f["entropy"]), side="right")
        green[i, :m] = f["green"]
        passed[i] = (kgw_z(f) or -np.inf) > 4.0
        prompts.append(t["prompt_id"])
    del texts
    np.savez_compressed(path, residual=res, var=var, bins=bins, green=green, passed=passed,
                        prompt_id=np.array(prompts))
    print(json.dumps({name: n, "passed": float(passed.mean())}), flush=True)
