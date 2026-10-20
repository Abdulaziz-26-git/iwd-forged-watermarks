"""Segment scan statistics against dilution, jointly calibrated.

Mechanism (bin_profile.py, segment_profile.py): forgers are UNDER-green where
the teacher is most uncertain (the high-entropy bin), and nowhere else carries
much evidence. So besides the two-sided four-bin S, we test a signed, one-sided
statistic restricted to that bin:

  Z_top(segment) = sum_{t in top bin} r_t / sqrt(sum_{t in top bin} g_t (1 - g_t))

Statistics, all oriented "larger = more likely forged":
  S_doc            the original document score
  S_w{W}           max S over windows of W tokens (stride W/2)
  negZ_doc         -Z_top over the whole document
  negZ_w{W}        max over windows of -Z_top
  absZ_w{W}        max over windows of |Z_top| (two-sided, in case an attacker
                   over-greens on purpose)
Systems combine statistics with one shared tail mass so that the joint
false-rejection rate on genuine calibration texts (passing KGW) is <= 1%.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import load_texts, residual_score, truncate, kgw_z

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--conditions", nargs="+", required=True, help="name=relative_dir")
parser.add_argument("--length", type=int, default=1000)
parser.add_argument("--windows", type=int, nargs="+", default=[50, 100, 200])
parser.add_argument("--min-top", type=int, default=3, help="minimum top-bin tokens for a window to count")
parser.add_argument("--bootstrap", type=int, default=500)
parser.add_argument("--output", required=True)
args = parser.parse_args()
root = Path(args.artifacts)
edges = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]
TOP = len(edges)


def window_starts(n, w):
    return range(0, max(1, n - w + 1), max(1, w // 2))


def stats(features):
    f = truncate(features, args.length)
    n = len(f["g"])
    r, g = np.asarray(f["residual"]), np.asarray(f["g"])
    top = np.searchsorted(edges, np.asarray(f["entropy"]), side="right") == TOP
    rt = np.where(top, r, 0.0)
    vt = np.where(top, g * (1 - g), 0.0)
    ct = top.astype(int)
    cr, cv, cc = (np.concatenate([[0], np.cumsum(x)]) for x in (rt, vt, ct))
    out = {"passed": (kgw_z(f) or -np.inf) > 4.0}
    s = residual_score(f, edges)
    out["S_doc"] = -np.inf if s is None else s
    out["negZ_doc"] = -cr[-1] / np.sqrt(cv[-1]) if cv[-1] > 1e-3 else -np.inf
    for w in args.windows:
        best_s, best_neg, best_abs = -np.inf, -np.inf, -np.inf
        for a in window_starts(n, w):
            b = min(n, a + w)
            sw = residual_score({k: v[a:b] for k, v in f.items()}, edges)
            if sw is not None:
                best_s = max(best_s, sw)
            if cc[b] - cc[a] >= args.min_top and cv[b] - cv[a] > 1e-3:
                z = (cr[b] - cr[a]) / np.sqrt(cv[b] - cv[a])
                best_neg, best_abs = max(best_neg, -z), max(best_abs, abs(z))
        out[f"S_w{w}"], out[f"negZ_w{w}"], out[f"absZ_w{w}"] = best_s, best_neg, best_abs
    return out


def table(rel):
    texts = load_texts(str(root / rel))
    return [{"prompt_id": t["prompt_id"], **stats(t["features"])} for t in texts]


calibration = [r for r in table("c4/teacher_wm_calibration") if r["passed"]]
genuine = table("c4/teacher_wm_test")
conditions = {name: table(rel) for name, rel in (c.split("=", 1) for c in args.conditions)}

systems = {"S_doc": ["S_doc"], "negZ_doc": ["negZ_doc"]}
for w in args.windows:
    systems[f"S_doc+S_w{w}"] = ["S_doc", f"S_w{w}"]
    systems[f"negZ_w{w}"] = [f"negZ_w{w}"]
    systems[f"S_doc+negZ_w{w}"] = ["S_doc", f"negZ_w{w}"]
    systems[f"S_doc+absZ_w{w}"] = ["S_doc", f"absZ_w{w}"]
systems["S_doc+negZ_doc+negZ_w" + "+".join(map(str, args.windows))] = ["S_doc", "negZ_doc"] + [f"negZ_w{w}" for w in args.windows]


def thresholds(stats_names, a):
    return {s: float(np.quantile([r[s] for r in calibration], 1 - a, method="higher")) for s in stats_names}


def rejects(row, t):
    return any(row[s] > v for s, v in t.items())


def calibrate(stats_names):
    for a in np.linspace(0.01, 0.01 / len(stats_names) / 4, 400):
        t = thresholds(stats_names, a)
        if np.mean([rejects(r, t) for r in calibration]) <= 0.01:
            return t
    raise RuntimeError("no calibration found")


rng = np.random.default_rng(0)


def accept(rows, t):
    return [float(r["passed"] and not rejects(r, t)) for r in rows]


def interval(rows, t):
    groups = {}
    for r, x in zip(rows, accept(rows, t)):
        groups.setdefault(r["prompt_id"], []).append(x)
    groups = list(groups.values())
    draws = [np.mean([x for i in rng.integers(len(groups), size=len(groups)) for x in groups[i]])
             for _ in range(args.bootstrap)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


report = {"length": args.length, "systems": {}}
for name, stats_names in systems.items():
    t = calibrate(stats_names)
    entry = {"thresholds": t, "genuine": float(np.mean(accept(genuine, t))), "conditions": {}}
    for cname, rows in conditions.items():
        entry["conditions"][cname] = {"accepted": float(np.mean(accept(rows, t))), "ci95": interval(rows, t)}
    report["systems"][name] = entry
    print(json.dumps({name: {"genuine": round(entry["genuine"], 3),
                             **{k: round(v["accepted"], 3) for k, v in entry["conditions"].items()}}}), flush=True)

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
