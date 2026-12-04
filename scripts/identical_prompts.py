"""Mid-point to-do item 6: every detector on identical held-out prompts, and the
robustness of the learned detectors and the repetition cut on attacks they were
not designed for.

learned_study.py evaluated the learned detectors on the prompt-hash evaluation
half of each forged set, while the calibrated IWD numbers in the reports come
from the full test sets. Here every system is scored on exactly the same texts:
the evaluation half (eval_half, as in learned_study.py) of the genuine test set
and of every forged set. Training data never shares a prompt with them (C4
train split; the stronger students' other half for "several students").

Systems (two-stage: KGW z > 4, then the system; thresholds from genuine
calibration texts that pass KGW):
  KGW alone            no second stage
  IWD                  calibrated S, 1% target
  IWD + repetition     IWD, then reject texts whose repeated-bigram share exceeds
                       the 99th percentile of genuine calibration texts (the cut
                       introduced after seeing looping SynthID/contrastive forgeries)
  logistic / MLP       learned detectors with hash features (as learned_study --hash),
                       trained on rank-8 students, or on several students

Sets never trained on are marked "(unseen)". The adaptive (loop-suppressed) and
disjoint-pool sets are the robustness test: they were generated after the
learned detectors and the repetition cut were designed.

Each set is reduced to a few numbers per text right after loading, to keep
memory low.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from iwd.classifier import MLP, Logistic, text_features
from iwd.evaluate import auroc, calibrate, kgw_z, load_texts, residual_score, truncate

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--lengths", type=int, nargs="+", default=[200, 1000])
parser.add_argument("--extra", nargs="*", default=[], help="name=relative_dir, extra unseen forged sets (skipped if missing)")
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--target", type=float, default=0.01)
parser.add_argument("--output", default="artifacts/identical_prompts")
args = parser.parse_args()
root = Path(args.artifacts)
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]


def eval_half(prompt_id):
    return int(hashlib.sha256(prompt_id.encode()).hexdigest(), 16) % 2 == 1


def hash_z(values):
    y = np.asarray(values, dtype=float)
    return (y.sum() - 0.5 * len(y)) / np.sqrt(0.25 * len(y)) if len(y) else 0.0


def compact(rel, keep=None):
    """Per text and length: prompt id, KGW pass, IWD S, repetition, learned features."""
    texts = load_texts(str(root / rel))
    side = {}
    for line in (root / rel / "hash_features.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        side[row["source_index"]] = row
    out = {L: [] for L in args.lengths}
    for t in texts:
        if keep is not None and eval_half(t["prompt_id"]) != keep:
            continue
        extra = side[t["source_index"]]
        for L in args.lengths:
            f = truncate(t["features"], L)
            n = len(f["g"])
            x = np.concatenate([text_features(f, boundaries),
                                [hash_z(extra["green_shift"][:n]), hash_z(extra["green_wrongkey"][:n])]])
            s = residual_score(f, boundaries)
            out[L].append({"prompt_id": t["prompt_id"], "passed": (kgw_z(f) or -np.inf) > 4.0,
                           "iwd": -np.inf if s is None else s, "rep": float(x[10]), "x": x})
    del texts
    print(json.dumps({"loaded": rel, "texts": len(out[args.lengths[0]])}), flush=True)
    return out


calibration = compact("c4/teacher_wm_calibration")
genuine = compact("c4/teacher_wm_test", keep=True)
genuine_train = compact("c4/teacher_wm_train")
r8_train = [compact("c4/rawstudent_train"), compact("c4/ditto_train")]
strong_train = [compact(f"attacks/{n}", keep=False) for n in ("r64_raw", "r64_ditto", "r256_raw", "r256_ditto")]
forged_rel = {"ditto": "c4/ditto_test", "raw_student": "c4/rawstudent_test", "r64_ditto": "attacks/r64_ditto",
              "r256_ditto": "attacks/r256_ditto", "full_ditto (unseen)": "attacks/full_ditto",
              "alpha10 (unseen)": "attacks/alpha10", "entropy1 (unseen)": "attacks/entropy1",
              "logprob_ditto (unseen)": "attacks/logprob_ditto", "authentic_on_student": "c4/small_wm_test",
              "dilution 100 end (unseen)": "attacks_dilution/suffix100",
              "dilution 100 middle (unseen)": "attacks_dilution/middle100",
              "dilution 100 start (unseen)": "attacks_dilution/open100",
              "ditto no-repeat-4 (unseen)": "attacks_adaptive/ditto_nrng4",
              "r256 no-repeat-4 (unseen)": "attacks_adaptive/r256_nrng4",
              "r256 penalty 1.2 (unseen)": "attacks_adaptive/r256_rep12",
              "full no-repeat-4 (unseen)": "attacks_adaptive/full_nrng4"}
for item in args.extra:
    name, rel = item.split("=", 1)
    forged_rel[name] = rel
forged = {}
for name, rel in forged_rel.items():
    if not (root / rel / "features.jsonl").exists() or not (root / rel / "hash_features.jsonl").exists():
        print(json.dumps({"missing": rel}), flush=True)
        continue
    forged[name] = compact(rel, keep=True)

rng = np.random.default_rng(0)


def interval(rows, key="accepted"):
    by_prompt = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], []).append(float(r[key]))
    groups = list(by_prompt.values())
    draws = [np.mean([x for i in rng.integers(len(groups), size=len(groups)) for x in groups[i]])
             for _ in range(args.bootstrap)]
    return [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]


report = {"lengths": {}, "genuine_eval_texts": len(genuine[args.lengths[0]]),
          "forged_eval_texts": {k: len(v[args.lengths[0]]) for k, v in forged.items()}}
for L in args.lengths:
    Xg = np.stack([r["x"] for r in genuine_train[L]])
    X8 = np.stack([r["x"] for s in r8_train for r in s[L]])
    Xstrong = np.stack([r["x"] for s in strong_train for r in s[L]])
    learned = {}
    for label, Xs in (("r8 students", X8), ("several students", np.concatenate([X8, Xstrong]))):
        X = np.concatenate([Xg, Xs])
        y = np.concatenate([np.zeros(len(Xg)), np.ones(len(Xs))])
        learned[f"logistic | {label}"] = Logistic().fit(X, y)
        learned[f"mlp | {label}"] = MLP(seed=0).fit(X, y)

    cal_pass = [r for r in calibration[L] if r["passed"]]
    rep_cut = float(np.percentile([r["rep"] for r in cal_pass], 99))
    systems = {"KGW alone": lambda r: 0.0, "IWD": lambda r: r["iwd"]}
    for name, model in learned.items():
        systems[name] = (lambda m: (lambda r: float(m.decision(r["x"][None])[0])))(model)
    thresholds = {name: (np.inf if name == "KGW alone" else calibrate([fn(r) for r in cal_pass], args.target))
                  for name, fn in systems.items()}

    def decide(rows, name):
        out = []
        for r in rows:
            if name == "IWD + repetition cut":
                rejected = r["iwd"] > thresholds["IWD"] or r["rep"] > rep_cut
            else:
                rejected = systems[name](r) > thresholds[name]
            out.append({"prompt_id": r["prompt_id"], "accepted": r["passed"] and not rejected})
        return out

    names = ["KGW alone", "IWD", "IWD + repetition cut"] + list(learned)
    table = {}
    for name in names:
        g = decide(genuine[L], name)
        row = {"genuine kept": round(float(np.mean([r["accepted"] for r in g])), 4)}
        for fname, sets in forged.items():
            d = decide(sets[L], name)
            row[fname] = round(float(np.mean([r["accepted"] for r in d])), 4)
            if name in ("IWD", "IWD + repetition cut", "mlp | r8 students", "mlp | several students") and args.bootstrap:
                row[fname + " ci95"] = interval(d)
        table[name] = row
    # conditional AUROC (among KGW passers) of IWD and the r8 MLP, for the record
    cond = {}
    for name in ("IWD", "mlp | r8 students"):
        gs = [systems[name](r) for r in genuine[L] if r["passed"]]
        cond[name] = {f: round(auroc([systems[name](r) for r in s[L] if r["passed"]], gs) or float("nan"), 4)
                      for f, s in forged.items()}
    report["lengths"][str(L)] = {"repetition_cut": rep_cut, "thresholds": {k: float(v) for k, v in thresholds.items()},
                                 "end_to_end_acceptance": table, "conditional_auroc": cond}
    print(json.dumps({"length": L, "IWD": table["IWD"], "mlp r8": table["mlp | r8 students"]}), flush=True)

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("wrote", out / "report.json")
