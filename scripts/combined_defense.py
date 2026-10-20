"""Combined defense and span attribution (ML8502 proposal, proposed work (i) and (ii)).

Statistics per 1000-token text, all oriented "larger = more likely forged":
  document      IWD's S over the whole text
  window        the largest S over 200-token windows (stride 100)
  mlp_doc       the learned detector (one-hidden-layer MLP) on the whole text
  mlp_window    the largest MLP score over the same windows, from a second MLP
                trained on 200-token windows
Both MLPs train on the C4 *train* split only (genuine vs rank-8 raw student and
DITTO), so every evaluation set is prompt-disjoint and every stronger attack,
dilution included, is unseen. Systems reject if any of their statistics exceeds
its threshold; thresholds share one tail mass chosen on genuine calibration
texts (passing KGW) so the joint false rejection stays <= 1% (as window_eval.py).

Span attribution: for a document a system rejects, every window whose statistic
exceeds that statistic's threshold is reported as inconsistent. Because the
threshold controls the *maximum* over a genuine document's windows, the chance
that a genuine document has any flagged window is at most the tail mass: a
family-wise error guarantee over the windows. On the dilution sets the forged
span is known, so we measure whether the flagged windows land on it.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.classifier import MLP, text_features
from iwd.evaluate import kgw_z, load_texts, residual_score, truncate

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--length", type=int, default=1000)
parser.add_argument("--window", type=int, default=200)
parser.add_argument("--target", type=float, default=0.01)
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--mlp-seed", type=int, default=0)
parser.add_argument("--extra", nargs="*", default=[], help="name=relative_dir, wholly forged sets to add")
parser.add_argument("--output", default="artifacts/combined_defense")
args = parser.parse_args()

root = Path(args.artifacts)
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]
W, STRIDE, L = args.window, args.window // 2, args.length
STARTS = list(range(0, L - W + 1, STRIDE))

# name -> (directory, forged span [a, b) or None when the whole text is forged)
CONDITIONS = {
    "ditto": ("c4/ditto_test", None), "raw_student": ("c4/rawstudent_test", None),
    "rank256 + DITTO": ("attacks/r256_ditto", None), "full FT + DITTO": ("attacks/full_ditto", None),
    "alpha 10": ("attacks/alpha10", None), "entropy-gated": ("attacks/entropy1", None),
    "log-prob + DITTO": ("attacks/logprob_ditto", None),
    **{f"dilution {f} at end": (f"attacks_dilution/suffix{f}", (L - f, L)) for f in (25, 50, 100, 250, 500)},
    "dilution 100 in middle": ("attacks_dilution/middle100", (450, 550)),
    "dilution 100 at start": ("attacks_dilution/open100", (0, 100)),
}
CONDITIONS.update({name: (rel, None) for name, rel in (item.split("=", 1) for item in args.extra)})


def window_of(f, start):
    return {k: v[start:start + W] for k, v in f.items()}


def features_doc(f):
    return text_features(f, boundaries)


# --- train the two MLPs on the C4 train split --------------------------------
train_gen = load_texts(str(root / "c4/teacher_wm_train"))
train_spo = load_texts(str(root / "c4/rawstudent_train")) + load_texts(str(root / "c4/ditto_train"))


def doc_matrix(texts):
    return np.stack([features_doc(truncate(t["features"], L)) for t in texts])


def window_matrix(texts):
    rows = []
    for t in texts:
        f = truncate(t["features"], L)
        n = len(f["g"])
        rows += [features_doc(window_of(f, s)) for s in STARTS if s + W <= n]
    return np.stack(rows)


Xg, Xs = doc_matrix(train_gen), doc_matrix(train_spo)
mlp_doc = MLP(seed=args.mlp_seed).fit(np.concatenate([Xg, Xs]), np.r_[np.zeros(len(Xg)), np.ones(len(Xs))])
Wg, Ws = window_matrix(train_gen), window_matrix(train_spo)
mlp_win = MLP(seed=args.mlp_seed).fit(np.concatenate([Wg, Ws]), np.r_[np.zeros(len(Wg)), np.ones(len(Ws))])
print(json.dumps({"train_docs": [len(Xg), len(Xs)], "train_windows": [len(Wg), len(Ws)]}), flush=True)


# --- per-text statistics -----------------------------------------------------
def featurize(texts):
    rows = []
    for t in texts:
        f = truncate(t["features"], L)
        n = len(f["g"])
        starts = [s for s in STARTS if s + W <= n]
        doc = residual_score(f, boundaries)
        win_s = [residual_score(window_of(f, s), boundaries) for s in starts]
        win_s = np.array([-np.inf if s is None else s for s in win_s])
        win_m = mlp_win.decision(np.stack([features_doc(window_of(f, s)) for s in starts])) if starts else np.array([])
        rows.append({"prompt_id": t["prompt_id"], "passed": (kgw_z(f) or -np.inf) > 4.0, "starts": starts,
                     "document": -np.inf if doc is None else doc,
                     "mlp_doc": float(mlp_doc.decision(features_doc(f)[None])[0]),
                     "window_all": win_s, "mlp_window_all": win_m,
                     "window": float(win_s.max()) if len(win_s) else -np.inf,
                     "mlp_window": float(win_m.max()) if len(win_m) else -np.inf})
    return rows


names = ["document", "window", "mlp_doc", "mlp_window"]
calibration = [r for r in featurize(load_texts(str(root / "c4/teacher_wm_calibration"))) if r["passed"]]
cal = {n: np.array([r[n] for r in calibration]) for n in names}


def calibrate_joint(stats):
    for a in np.linspace(args.target, args.target / len(stats) / 4, 400):
        t = {n: float(np.quantile(cal[n], 1 - a, method="higher")) for n in stats}
        rejected = np.zeros(len(calibration), dtype=bool)
        for n in stats:
            rejected |= cal[n] > t[n]
        if rejected.mean() <= args.target:
            return float(a), t, float(rejected.mean())
    raise RuntimeError("no tail mass meets the target")


def rejects(row, t):
    return any(row[n] > v for n, v in t.items())


def accepted(rows, t):
    return np.array([r["passed"] and not rejects(r, t) for r in rows], dtype=float)


rng = np.random.default_rng(0)


def interval(rows, t):
    by_prompt = {}
    for r, a in zip(rows, accepted(rows, t)):
        by_prompt.setdefault(r["prompt_id"], []).append(a)
    groups = list(by_prompt.values())
    draws = [np.mean([x for i in rng.integers(len(groups), size=len(groups)) for x in groups[i]])
             for _ in range(args.bootstrap)]
    return [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]


def attribution(rows, t, span):
    """Over documents that pass KGW and are rejected with at least one flagged window:
    hit = some flagged window overlaps the forged span; precision = share of flagged
    tokens that are forged; recall = share of forged tokens covered by a flagged window."""
    hits, precision, recall, flagged_docs = [], [], [], 0
    for r in rows:
        if not (r["passed"] and rejects(r, t)):
            continue
        mask = np.zeros(L, dtype=bool)
        for n in ("window", "mlp_window"):
            if n in t:
                for s, v in zip(r["starts"], r[n + "_all"]):
                    if v > t[n]:
                        mask[s:s + W] = True
        if not mask.any():
            continue
        flagged_docs += 1
        forged = np.zeros(L, dtype=bool)
        forged[span[0]:span[1]] = True
        overlap = (mask & forged).sum()
        hits.append(overlap > 0)
        precision.append(overlap / mask.sum())
        recall.append(overlap / forged.sum())
    if not flagged_docs:
        return None
    return {"documents_with_flagged_windows": flagged_docs, "hit_rate": round(float(np.mean(hits)), 4),
            "token_precision": round(float(np.mean(precision)), 4), "token_recall": round(float(np.mean(recall)), 4)}


systems = {"IWD (document)": ["document"], "IWD joint (document + window)": ["document", "window"],
           "MLP (document)": ["mlp_doc"], "MLP window": ["mlp_window"],
           "MLP (document + window)": ["mlp_doc", "mlp_window"],
           "MLP document + IWD window": ["mlp_doc", "window"],
           "all four": names}
genuine = featurize(load_texts(str(root / "c4/teacher_wm_test")))
conditions = {name: (featurize(load_texts(str(root / d))), span) for name, (d, span) in CONDITIONS.items()}
# Genuine documents: how often any window is flagged (the family-wise error, measured).
report = {"length": L, "window": W, "stride": STRIDE, "target": args.target,
          "training": "C4 train split, genuine vs rank-8 raw student + DITTO", "systems": {}}
for system, stats in systems.items():
    a, t, cal_rate = calibrate_joint(stats)
    entry = {"statistics": stats, "tail_mass_each": a, "thresholds": t, "calibration_rejection": cal_rate,
             "genuine_accepted": round(float(accepted(genuine, t).mean()), 4),
             "genuine_accepted_ci95": interval(genuine, t), "conditions": {}}
    if any(n in stats for n in ("window", "mlp_window")):
        entry["genuine_any_window_flagged"] = round(float(np.mean(
            [r["passed"] and any(np.any(r[n + "_all"] > t[n]) for n in ("window", "mlp_window") if n in t)
             for r in genuine])), 4)
    for name, (rows, span) in conditions.items():
        c = {"accepted": round(float(accepted(rows, t).mean()), 4), "ci95": interval(rows, t)}
        if span is not None and any(n in stats for n in ("window", "mlp_window")):
            c["attribution"] = attribution(rows, t, span)
        entry["conditions"][name] = c
    report["systems"][system] = entry
    print(json.dumps({system: {"genuine": entry["genuine_accepted"],
                               **{k: v["accepted"] for k, v in entry["conditions"].items()}}}), flush=True)

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
