"""Case study: where in the teacher's uncertainty does IWD's evidence come from?

For each set, per entropy bin: the mean signed standardized residual
sum(r) / sqrt(sum g(1-g)) (positive = more green than the teacher predicts),
the mean green rate and the teacher's mean g, at 1000 tokens. Genuine text
should sit at ~0 in every bin; the profile of each attack shows how it departs.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import load_texts, truncate

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--sets", nargs="+", required=True, help="name=relative_dir")
parser.add_argument("--length", type=int, default=1000)
parser.add_argument("--output", required=True)
args = parser.parse_args()
root = Path(args.artifacts)
edges = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]

report = {"bin_edges_nats": edges, "sets": {}}
for name, rel in (s.split("=", 1) for s in args.sets):
    per_bin = {b: {"z": [], "green": [], "g": [], "share": []} for b in range(len(edges) + 1)}
    for t in load_texts(str(root / rel)):
        f = truncate(t["features"], args.length)
        r, g, y = np.asarray(f["residual"]), np.asarray(f["g"]), np.asarray(f["green"])
        bins = np.searchsorted(edges, np.asarray(f["entropy"]), side="right")
        for b in per_bin:
            m = bins == b
            per_bin[b]["share"].append(m.mean())
            if m.sum() >= 5:
                var = (g[m] * (1 - g[m])).sum()
                if var > 1e-3:
                    per_bin[b]["z"].append(r[m].sum() / np.sqrt(var))
                per_bin[b]["green"].append(y[m].mean())
                per_bin[b]["g"].append(g[m].mean())
    entry = {str(b): {"token_share": float(np.mean(v["share"])), "mean_signed_z": float(np.median(v["z"])) if v["z"] else None,
                      "green_rate": float(np.mean(v["green"])) if v["green"] else None,
                      "teacher_g": float(np.mean(v["g"])) if v["g"] else None} for b, v in per_bin.items()}
    report["sets"][name] = entry
    print(json.dumps({name: {b: {k: (round(x, 3) if x is not None else None) for k, x in e.items()} for b, e in entry.items()}}), flush=True)

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
