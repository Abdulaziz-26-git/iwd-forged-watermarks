"""Learned IWD: feature-family ablation, several training students, and an MLP.

Answers three commitments of the CS8001 proposal and mid-point report:
  1. ablation over feature families (drop one family at a time);
  2. whether a detector trained on several students closes the capacity gap;
  3. the MLP variant next to logistic regression.

Training data never shares a prompt with evaluation data. The C4 train split
gives genuine, raw-student and DITTO texts. The stronger students only exist on
the test prompts, so their sets are split by prompt hash: one half may be used
for training, and every system is evaluated on the other half only. The full
fine-tune and every injection/dilution attack are never trained on, so they test
generalization to unseen attackers. Thresholds come from genuine calibration
texts (1% target), as everywhere else.

With --hash, the hash-consistency family (scripts/hash_features.py) is added:
the KGW z of each text under a shifted hash context and under a wrong key.
Because the aggregate residual sum equals the green count minus the sum of g,
dropping the residual family alone leaves it recoverable from the strength and
distribution families; "residual+distribution" drops both.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from iwd.classifier import MLP, NAMES, Logistic, text_features
from iwd.evaluate import load_texts, summarize, truncate, two_stage

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--lengths", type=int, nargs="+", default=[200, 1000])
parser.add_argument("--extra-eval", nargs="*", default=[], help="name=relative_dir, evaluated on the eval half")
parser.add_argument("--hash", action="store_true", help="add the hash-consistency family")
parser.add_argument("--mlp-seeds", type=int, nargs="+", default=[0])
parser.add_argument("--bootstrap", type=int, default=0)
parser.add_argument("--output", required=True)
args = parser.parse_args()
root = Path(args.artifacts)

FAMILIES = {"residual": [0, 1, 2, 3, 4], "likelihood": [5], "distribution": [6, 7],
            "strength": [8, 9], "repetition": [10]}
names = list(NAMES)
if args.hash:
    FAMILIES["hash"] = [11, 12]
    names += ["z_shifted_context", "z_wrong_key"]
COMBINED = {"residual+distribution": FAMILIES["residual"] + FAMILIES["distribution"]}


def load(rel):
    texts = load_texts(str(root / rel))
    if args.hash:
        side = {}
        for line in (root / rel / "hash_features.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            side[row["source_index"]] = row
        for t in texts:
            extra = side[t["source_index"]]
            t["features"]["green_shift"] = extra["green_shift"]
            t["features"]["green_wrongkey"] = extra["green_wrongkey"]
    return texts


def eval_half(prompt_id):
    return int(hashlib.sha256(prompt_id.encode()).hexdigest(), 16) % 2 == 1


boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]


def feats(f):
    base = text_features(f, boundaries)
    if not args.hash:
        return base
    extra = []
    for key in ("green_shift", "green_wrongkey"):
        y = np.asarray(f[key], dtype=float)
        extra.append((y.sum() - 0.5 * len(y)) / np.sqrt(0.25 * len(y)) if len(y) else 0.0)
    return np.concatenate([base, extra])


calibration, genuine = load("c4/teacher_wm_calibration"), load("c4/teacher_wm_test")
genuine_train = load("c4/teacher_wm_train")
base_spoofed_train = load("c4/rawstudent_train") + load("c4/ditto_train")
strong = {name: load(f"attacks/{name}") for name in ("r64_raw", "r64_ditto", "r256_raw", "r256_ditto")}
strong_train = [t for texts in strong.values() for t in texts if not eval_half(t["prompt_id"])]
evaluation = {"ditto": load("c4/ditto_test"), "raw_student": load("c4/rawstudent_test"),
              "r64_ditto": strong["r64_ditto"], "r256_ditto": strong["r256_ditto"],
              "full_ditto (unseen)": load("attacks/full_ditto"), "alpha10 (unseen)": load("attacks/alpha10"),
              "entropy1 (unseen)": load("attacks/entropy1"), "logprob_ditto (unseen)": load("attacks/logprob_ditto"),
              "authentic_on_student": load("c4/small_wm_test")}
for item in args.extra_eval:
    name, rel = item.split("=", 1)
    evaluation[name] = load(rel)
evaluation = {k: [t for t in v if eval_half(t["prompt_id"])] for k, v in evaluation.items()}


rng = np.random.default_rng(0)


def interval(rows):
    by_prompt = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], []).append(float(r["accepted"]))
    groups = list(by_prompt.values())
    draws = [np.mean([x for i in rng.integers(len(groups), size=len(groups)) for x in groups[i]])
             for _ in range(args.bootstrap)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


report = {"families": FAMILIES, "feature_names": names, "lengths": {}}
for length in args.lengths:
    def matrix(texts):
        return np.stack([feats(truncate(t["features"], length)) for t in texts])

    Xg = matrix(genuine_train)
    Xs = {"r8 students": matrix(base_spoofed_train)}
    Xs["several students"] = np.concatenate([Xs["r8 students"], matrix(strong_train)])

    def run(train_name, columns, make_model, with_ci=False):
        X = np.concatenate([Xg, Xs[train_name]])[:, columns]
        y = np.concatenate([np.zeros(len(Xg)), np.ones(len(Xs[train_name]))])
        model = make_model().fit(X, y)
        score = lambda f: float(model.decision(feats(f)[None][:, columns])[0])  # noqa: E731
        out = {}
        for name, texts in evaluation.items():
            result = two_stage(calibration, genuine, texts, score, length)
            s = summarize(result)
            out[name] = s["end_to_end_spoof_acceptance"]
            out["_genuine"] = s["end_to_end_genuine_acceptance"]
            if with_ci and args.bootstrap:
                out[name + " ci95"] = interval(result["spoofed"])
        return out

    everything = list(range(len(names)))
    rows = {}
    for train_name in ("r8 students", "several students"):
        key = f"logistic | {train_name} | all features"
        rows[key] = run(train_name, everything, Logistic, with_ci=True)
        print(json.dumps({"length": length, key: {k: v if isinstance(v, list) else round(v, 3) for k, v in rows[key].items()}}), flush=True)
        for seed in args.mlp_seeds:
            key = f"mlp seed {seed} | {train_name} | all features"
            rows[key] = run(train_name, everything, lambda: MLP(seed=seed), with_ci=(seed == args.mlp_seeds[0]))
            print(json.dumps({"length": length, key: {k: v if isinstance(v, list) else round(v, 3) for k, v in rows[key].items()}}), flush=True)
        for family, columns in {**FAMILIES, **COMBINED}.items():
            kept = [c for c in everything if c not in columns]
            for model_name, make in (("logistic", Logistic), ("mlp seed 0", lambda: MLP(seed=0))):
                key = f"{model_name} | {train_name} | without {family}"
                rows[key] = run(train_name, kept, make)
                print(json.dumps({"length": length, key: {k: round(v, 3) for k, v in rows[key].items()}}), flush=True)
    report["lengths"][str(length)] = rows

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
