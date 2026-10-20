"""Where do IWD scores near 1e6 come from, and are they evidence or noise?

S divides each bin's squared residual sum by sum g(1-g) + epsilon (1e-6). When a
bin's tokens all have g within ~1e-3 of 0 or 1, the denominator collapses and any
residual makes S huge. That is the right verdict if the residual is real: a
genuine sampler with g = 0.9999 almost never emits a red token. It is the wrong
verdict if the residual comes from scoring noise.

Reports, per set: how often S > 1e4, which bin causes it, the denominator and
numerator there, and whether genuine texts ever reach it.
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
parser.add_argument("--output")
args = parser.parse_args()

root = Path(args.artifacts)
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]
EPS, MIN_COUNT, HUGE = 1e-6, 5, 1e4


def per_bin(features):
    residual, g = np.asarray(features["residual"]), np.asarray(features["g"])
    bins = np.searchsorted(boundaries, np.asarray(features["entropy"]), side="right")
    rows = []
    for b in range(len(boundaries) + 1):
        chosen = bins == b
        if chosen.sum() >= MIN_COUNT:
            numerator = residual[chosen].sum()
            variance = (g[chosen] * (1 - g[chosen])).sum()
            rows.append((b, int(chosen.sum()), numerator, variance, numerator ** 2 / (variance + EPS)))
    return rows


report = {}
for name, directory in (s.split("=", 1) for s in args.sets):
    texts = load_texts(str(root / directory))
    huge, culprit_bins, culprit_var, culprit_num, red_at_certain = 0, [], [], [], []
    for text in texts:
        features = truncate(text["features"], args.length)
        rows = per_bin(features)
        if sum(r[4] for r in rows) > HUGE:
            huge += 1
            worst = max(rows, key=lambda r: r[4])
            culprit_bins.append(worst[0])
            culprit_var.append(worst[3])
            culprit_num.append(worst[2])
        g, green = np.asarray(features["g"]), np.asarray(features["green"])
        # Tokens the teacher was sure were green (g > 0.999) that came out red.
        red_at_certain.append(int(((g > 0.999) & (green == 0)).sum()))
    entry = {"n": len(texts), "share_S_over_1e4": huge / len(texts),
             "culprit_bin_counts": {str(b): culprit_bins.count(b) for b in sorted(set(culprit_bins))},
             "culprit_variance_median": float(np.median(culprit_var)) if culprit_var else None,
             "culprit_numerator_median": float(np.median(culprit_num)) if culprit_num else None,
             "texts_with_red_token_where_g_over_0.999": float(np.mean(np.array(red_at_certain) > 0)),
             "red_tokens_where_g_over_0.999_mean": float(np.mean(red_at_certain))}
    report[name] = entry
    print(json.dumps({name: entry}), flush=True)

if args.output:
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
