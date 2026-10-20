"""Why is the diluted document's acceptance flat in the forged share?

Checks, per condition: the KGW first stage, the distribution of S, the per-bin
residual sums, and whether the genuine part of a spliced document really scored
the same as the original genuine text (it should: identical context).
"""
import json
import sys
from pathlib import Path
import numpy as np
from iwd.evaluate import load_texts, residual_score, truncate, kgw_z

root = Path(sys.argv[1])
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]
THRESHOLD = 8.75
LENGTH = 1000


def stats(name, directory):
    texts = load_texts(str(root / directory))
    scores, z_values, bins_used = [], [], []
    for text in texts:
        features = truncate(text["features"], LENGTH)
        score = residual_score(features, boundaries)
        scores.append(np.inf if score is None else score)
        z_values.append(kgw_z(features))
        bin_index = np.searchsorted(boundaries, np.asarray(features["entropy"]), side="right")
        bins_used.append(len(np.unique(bin_index)))
    scores, z_values = np.array(scores), np.array(z_values)
    finite = scores[np.isfinite(scores)]
    passed = z_values > 4.0
    print(f"{name:14s} n={len(texts):4d} KGW pass={passed.mean():.3f} z_med={np.median(z_values):6.1f}"
          f"  S pct 10/50/90 = {np.percentile(finite, 10):8.1f} /{np.percentile(finite, 50):9.1f} /"
          f"{np.percentile(finite, 90):11.1f}"
          f"  S<=thr={np.mean(scores <= THRESHOLD):.3f}  accepted={np.mean(passed & (scores <= THRESHOLD)):.3f}"
          f"  bins={np.mean(bins_used):.2f}")
    return texts


print(f"threshold={THRESHOLD}  bin edges={[round(b, 3) for b in boundaries]}\n")
genuine = stats("genuine", "c4/teacher_wm_test")
ditto = stats("ditto", "c4/ditto_test")
mixes = {name: stats(name, f"attacks_mix/mix_{name}")
         for name in ("suffix10", "suffix25", "suffix50", "interleave25")
         if (root / f"attacks_mix/mix_{name}" / "features.jsonl").exists()}

# Does the genuine prefix of a spliced document score like the original genuine text?
print("\nconsistency of the genuine prefix (should match the original, same context):")
genuine_by_id = {t["prompt_id"]: t for t in genuine}
for name, texts in mixes.items():
    if not name.startswith("suffix"):
        continue
    keep = 1000 - int(name[6:]) * 10          # suffix10 -> 900 genuine tokens
    diffs = []
    for text in texts[:200]:
        original = genuine_by_id[text["prompt_id"]]["features"]["g"][:keep]
        spliced = text["features"]["g"][:keep]
        diffs.append(np.max(np.abs(np.array(original) - np.array(spliced))))
    print(f"  {name:12s} genuine prefix tokens={keep:4d}  max |g difference| ="
          f" {np.max(diffs):.2e} (median {np.median(diffs):.2e})")

# Where does S come from: the genuine prefix or the forged tail?
print("\nper-part residual sums at 1000 tokens (mean over texts):")
for name, texts in mixes.items():
    if not name.startswith("suffix"):
        continue
    forged_n = int(name[6:]) * 10
    split = 1000 - forged_n
    head_sum, tail_sum, tail_mean_residual, tail_g = [], [], [], []
    for text in texts:
        residual = np.asarray(text["features"]["residual"][:LENGTH])
        head_sum.append(residual[:split].sum())
        tail_sum.append(residual[split:].sum())
        tail_mean_residual.append(residual[split:].mean())
        tail_g.append(np.mean(text["features"]["g"][split:]))
    print(f"  {name:12s} forged={forged_n:4d}  genuine-part sum(y-g)={np.mean(head_sum):8.2f}"
          f"  forged-part sum={np.mean(tail_sum):8.2f}"
          f"  forged mean residual={np.mean(tail_mean_residual):+.4f}"
          f"  forged mean g={np.mean(tail_g):.3f}")

print("\nfor reference, the same quantities on whole texts:")
for name, texts in (("genuine", genuine), ("ditto", ditto)):
    residuals = [np.asarray(t["features"]["residual"][:LENGTH]) for t in texts]
    print(f"  {name:12s} sum(y-g)={np.mean([r.sum() for r in residuals]):8.2f}"
          f"  mean residual={np.mean([r.mean() for r in residuals]):+.4f}"
          f"  mean g={np.mean([np.mean(t['features']['g'][:LENGTH]) for t in texts]):.3f}")
