"""Why is an in-context forged segment so much harder to catch?

Compares 100 forged tokens in three situations, using the teacher's own
features at those positions:
  native_start   DITTO's first 100 tokens (forging from the prompt);
  native_tail    DITTO's tokens 900-1000 (forging after 900 tokens of its own text);
  in_context     the 100 tokens DITTO wrote after 900 genuine teacher tokens.
Reported: share of tokens in the high-entropy bin, green rate vs the teacher's
expected g there, the segment's own signed z per bin, its residual score S,
and its repeated-bigram share.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import load_texts, residual_score

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--output", required=True)
args = parser.parse_args()
root = Path(args.artifacts)
edges = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]
TOP = len(edges)


def segment(features, start, end):
    return {k: v[start:end] for k, v in features.items()}


def profile(segments):
    shares, green, g, scores, repeats, z_top = [], [], [], [], [], []
    for f in segments:
        e = np.asarray(f["entropy"])
        bins = np.searchsorted(edges, e, side="right")
        top = bins == TOP
        shares.append(top.mean())
        if top.sum() >= 3:
            green.append(np.mean(np.asarray(f["green"])[top]))
            g.append(np.mean(np.asarray(f["g"])[top]))
            r, gg = np.asarray(f["residual"])[top], np.asarray(f["g"])[top]
            var = (gg * (1 - gg)).sum()
            if var > 1e-3:
                z_top.append(r.sum() / np.sqrt(var))
        s = residual_score(f, edges)
        scores.append(np.inf if s is None else s)
        pairs = list(zip(f["previous"], f["token"]))
        repeats.append(1 - len(set(pairs)) / len(pairs))
    scores = np.asarray(scores)
    return {"n": len(segments), "high_entropy_share": float(np.mean(shares)),
            "green_rate_high_entropy": float(np.mean(green)), "teacher_g_high_entropy": float(np.mean(g)),
            "median_signed_z_high_entropy": float(np.median(z_top)),
            "median_segment_S": float(np.median(scores[np.isfinite(scores)])),
            "repeat_share": float(np.mean(repeats))}


ditto = load_texts(str(root / "c4/ditto_test"))[:1000]
genuine = load_texts(str(root / "c4/teacher_wm_test"))[:1000]
in_context = load_texts(str(root / "attacks_dilution/suffix100"))
report = {
    "native_start (DITTO tokens 0-100)": profile([segment(t["features"], 0, 100) for t in ditto]),
    "native_tail (DITTO tokens 900-1000)": profile([segment(t["features"], 900, 1000) for t in ditto]),
    "in_context (DITTO after 900 genuine tokens)": profile([segment(t["features"], 900, 1000) for t in in_context]),
    "genuine (teacher tokens 900-1000)": profile([segment(t["features"], 900, 1000) for t in genuine]),
}
for name, entry in report.items():
    print(json.dumps({name: {k: round(v, 3) if isinstance(v, float) else v for k, v in entry.items()}}), flush=True)
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
