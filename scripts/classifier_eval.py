"""Learned IWD: train on the C4 train split (genuine vs raw student + full DITTO),
calibrate on genuine calibration texts, test on every test condition including
the adaptive attacks, which the classifier never saw."""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.classifier import NAMES, Logistic, text_features
from iwd.evaluate import auroc, entropy_boundaries, load_texts, summarize, truncate, two_stage
from iwd.runtime import write_json

parser = argparse.ArgumentParser()
parser.add_argument("--train-genuine", default="artifacts/c4/teacher_wm_train")
parser.add_argument("--train-spoofed", nargs="+", default=["artifacts/c4/rawstudent_train", "artifacts/c4/ditto_train"])
parser.add_argument("--calibration", default="artifacts/c4/teacher_wm_calibration")
parser.add_argument("--genuine", default="artifacts/c4/teacher_wm_test")
parser.add_argument("--spoofed", nargs="+", required=True, help="name=dir pairs")
parser.add_argument("--lengths", type=int, nargs="+", default=[100, 200, 1000])
parser.add_argument("--output", default="artifacts/classifier_c4")
parser.add_argument("--gamma", type=float, default=0.5, help="KGW green fraction (first stage and z features)")
args = parser.parse_args()

calibration, genuine = load_texts(args.calibration), load_texts(args.genuine)
boundaries = entropy_boundaries([t["features"] for t in calibration], 4)
train_gen = load_texts(args.train_genuine)
train_spo = [t for d in args.train_spoofed for t in load_texts(d)]
tests = {name: load_texts(d) for name, d in (s.split("=", 1) for s in args.spoofed)}
report = {"features": NAMES, "lengths": {}}
for length in args.lengths:
    def matrix(texts):
        return np.stack([text_features(truncate(t["features"], length), boundaries, args.gamma) for t in texts])
    X = np.concatenate([matrix(train_gen), matrix(train_spo)])
    y = np.concatenate([np.zeros(len(train_gen)), np.ones(len(train_spo))])
    model = Logistic().fit(X, y)
    row = {"weights": dict(zip(NAMES, model.w.round(3).tolist())), "conditions": {}}
    for name, texts in tests.items():
        result = two_stage(calibration, genuine, texts, lambda f: float(model.decision(text_features(f, boundaries, args.gamma)[None])[0]),
                           length, gamma=args.gamma)
        row["conditions"][name] = {"auroc": auroc([r["score"] for r in result["spoofed"]], [r["score"] for r in result["genuine"]]),
                                   **summarize(result)}
        print(json.dumps({"length": length, "condition": name, "auroc": round(row["conditions"][name]["auroc"], 3),
                          "accepted": round(row["conditions"][name]["end_to_end_spoof_acceptance"], 3),
                          "genuine_accepted": round(row["conditions"][name]["end_to_end_genuine_acceptance"], 3)}), flush=True)
    report["lengths"][str(length)] = row
write_json(Path(args.output) / "report.json", report)
