"""Capacity axis on Qwen: does the learned MLP close the rank-64 gap there too?

Two detectors, both calibrated on Qwen genuine texts (1% target):
  - trained on Qwen: genuine vs raw student + DITTO from the Qwen C4 train split
    (rank-8 student only; the rank-64 student is never seen);
  - trained on Llama only: the "several students" set of learned_study.py
    (cross-family transfer; never sees a Qwen text).
The Llama strong students used the C4 test prompts, so every system is evaluated
on the same prompt-hash half that learned_study.py evaluates on.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from iwd.classifier import MLP, Logistic, text_features
from iwd.evaluate import entropy_boundaries, load_texts, summarize, truncate, two_stage

parser = argparse.ArgumentParser()
parser.add_argument("--lengths", type=int, nargs="+", default=[200, 1000])
parser.add_argument("--mlp-seeds", type=int, nargs="+", default=[0, 1, 2])
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--output", default="artifacts/qwen_capacity_mlp")
args = parser.parse_args()


def eval_half(prompt_id):
    return int(hashlib.sha256(prompt_id.encode()).hexdigest(), 16) % 2 == 1


q = Path("artifacts/qwen")
calibration, genuine = load_texts(str(q / "teacher_wm_calibration")), load_texts(str(q / "teacher_wm_test"))
genuine = [t for t in genuine if eval_half(t["prompt_id"])]
qwen_bounds = entropy_boundaries([t["features"] for t in calibration], 4)
evaluation = {name: [t for t in load_texts(str(q / rel)) if eval_half(t["prompt_id"])]
              for name, rel in (("ditto", "ditto_test"), ("raw_student", "rawstudent_test"),
                                ("r64_raw (unseen)", "r64_raw_test"), ("r64_ditto (unseen)", "r64_ditto_test"))}
qwen_train = {"genuine": load_texts(str(q / "teacher_wm_train")),
              "spoofed": load_texts(str(q / "rawstudent_train")) + load_texts(str(q / "ditto_train"))}

a = Path("artifacts")
llama_bounds = json.loads((a / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]
strong = [t for name in ("r64_raw", "r64_ditto", "r256_raw", "r256_ditto")
          for t in load_texts(str(a / "attacks" / name)) if not eval_half(t["prompt_id"])]
llama_train = {"genuine": load_texts(str(a / "c4" / "teacher_wm_train")),
               "spoofed": load_texts(str(a / "c4" / "rawstudent_train")) + load_texts(str(a / "c4" / "ditto_train")) + strong}

rng = np.random.default_rng(0)


def interval(rows):
    by_prompt = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], []).append(float(r["accepted"]))
    groups = list(by_prompt.values())
    draws = [np.mean([x for i in rng.integers(len(groups), size=len(groups)) for x in groups[i]])
             for _ in range(args.bootstrap)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


report = {"evaluated_on": "prompt-hash eval half", "lengths": {}}
for length in args.lengths:
    rows = {}
    for train_name, data, bounds in (("trained on Qwen (r8)", qwen_train, qwen_bounds),
                                     ("trained on Llama (several students)", llama_train, llama_bounds)):
        X = np.stack([text_features(truncate(t["features"], length), bounds) for t in data["genuine"] + data["spoofed"]])
        y = np.concatenate([np.zeros(len(data["genuine"])), np.ones(len(data["spoofed"]))])
        models = [("logistic", Logistic().fit(X, y))] + [(f"mlp seed {s}", MLP(seed=s).fit(X, y)) for s in args.mlp_seeds]
        for model_name, model in models:
            # Qwen texts are always binned with Qwen's own calibration quartiles.
            score = lambda f: float(model.decision(text_features(f, qwen_bounds)[None])[0])  # noqa: E731
            out = {}
            for name, texts in evaluation.items():
                result = two_stage(calibration, genuine, texts, score, length)
                s = summarize(result)
                out[name] = round(s["end_to_end_spoof_acceptance"], 4)
                out["_genuine"] = round(s["end_to_end_genuine_acceptance"], 4)
                if args.bootstrap and model_name in ("logistic", f"mlp seed {args.mlp_seeds[0]}"):
                    out[name + " ci95"] = [round(v, 4) for v in interval(result["spoofed"])]
            key = f"{model_name} | {train_name}"
            rows[key] = out
            print(json.dumps({"length": length, key: out}), flush=True)
    report["lengths"][str(length)] = rows

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
