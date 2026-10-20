"""Control (b) of the CS8001 proposal: is IWD just measuring watermark strength?

Genuine and forged texts differ in KGW z on average, so any score correlated with
z separates them somewhat. Here texts are grouped into strata of KGW z (quantiles
of the pooled z values, so each stratum holds both classes), and IWD's AUROC is
computed inside each stratum. If IWD only tracked watermark strength, its AUROC
would fall to about 0.5 within strata; the green count itself is ~0.5 there by
construction, which is the reference.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import auroc, kgw_z, load_texts, residual_score, truncate

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--genuine", default="c4/teacher_wm_test")
parser.add_argument("--conditions", nargs="+", required=True, help="name=relative_dir")
parser.add_argument("--lengths", type=int, nargs="+", default=[200, 1000])
parser.add_argument("--strata", type=int, default=5)
parser.add_argument("--output", required=True)
args = parser.parse_args()

root = Path(args.artifacts)
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]


def stats(texts, length):
    z, s = [], []
    for t in texts:
        f = truncate(t["features"], length)
        z.append(kgw_z(f))
        score = residual_score(f, boundaries)
        s.append(-np.inf if score is None else score)
    return np.array(z), np.array(s)


genuine = load_texts(str(root / args.genuine))
report = {}
for name, directory in (c.split("=", 1) for c in args.conditions):
    spoofed = load_texts(str(root / directory))
    report[name] = {}
    for length in args.lengths:
        gz, gs = stats(genuine, length)
        sz, ss = stats(spoofed, length)
        edges = np.quantile(np.concatenate([gz, sz]), np.linspace(0, 1, args.strata + 1))
        rows = []
        for k in range(args.strata):
            lo, hi = edges[k], edges[k + 1]
            gm = (gz >= lo) & ((gz < hi) if k < args.strata - 1 else (gz <= hi))
            sm = (sz >= lo) & ((sz < hi) if k < args.strata - 1 else (sz <= hi))
            if gm.sum() >= 20 and sm.sum() >= 20:
                rows.append({"z_range": [round(float(lo), 2), round(float(hi), 2)],
                             "n_genuine": int(gm.sum()), "n_spoofed": int(sm.sum()),
                             "iwd_auroc": auroc(list(ss[sm]), list(gs[gm])),
                             "green_count_auroc": auroc(list(-sz[sm]), list(-gz[gm]))})
            else:
                rows.append({"z_range": [round(float(lo), 2), round(float(hi), 2)],
                             "n_genuine": int(gm.sum()), "n_spoofed": int(sm.sum()), "skipped": "fewer than 20 of a class"})
        overall = auroc(list(ss), list(gs))
        report[name][str(length)] = {"overall_iwd_auroc": overall, "strata": rows}
        scored = [r for r in rows if "iwd_auroc" in r]
        print(json.dumps({"condition": name, "length": length, "overall": round(overall, 3),
                          "within_strata_iwd": [round(r["iwd_auroc"], 3) for r in scored],
                          "within_strata_green_count": [round(r["green_count_auroc"], 3) for r in scored],
                          "skipped_strata": len(rows) - len(scored)}), flush=True)

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
