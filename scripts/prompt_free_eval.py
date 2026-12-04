"""Mid-point to-do item 1: a prompt-free variant of IWD and its false-rejection cost.

IWD normally re-reads a text after the exact logged prompt. When the provider
cannot link a text to its request, it can score the text
  - after no prompt at all (BOS only; the earlier ablation),
  - after a fixed generic prompt (the proposal's generic-system-prompt setting),
  - after the nearest logged prompt (scripts/nearest_prompt.py: TF-IDF retrieval
    over all prompts the provider served; a forgery's own prompt is not in the log),
and, on top of each, it can
  - drop the first k tokens, whose teacher distribution depends most on the
    missing context,
  - use only the high-entropy bins (b >= 2, or only the top bin b = 3).
Every variant rescores the calibration texts in the same way, so its threshold
keeps the 1% target for genuine texts scored without the prompt. Two-stage as
everywhere: KGW z > 4 (computed on all tokens, it does not need the prompt),
then the variant's S. Entropy-bin boundaries are the fixed ones of iwd_c4.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import auroc, calibrate, kgw_z, residual_score, truncate

parser = argparse.ArgumentParser()
parser.add_argument("--artifacts", default="artifacts")
parser.add_argument("--lengths", type=int, nargs="+", default=[200, 1000])
parser.add_argument("--skips", type=int, nargs="+", default=[0, 10, 25, 50, 100])
parser.add_argument("--bootstrap", type=int, default=1000)
parser.add_argument("--output", default="artifacts/prompt_free")
args = parser.parse_args()
root = Path(args.artifacts)
boundaries = json.loads((root / "iwd_c4" / "report.json").read_text())["entropy_boundaries"]

SETTINGS = {"logged prompt": "features.jsonl", "no prompt": "features_noprompt.jsonl",
            "generic prompt": "features_generic.jsonl", "nearest logged prompt": "features_nearest.jsonl"}
BINS = {"all bins": None, "bins 2-3": {2, 3}, "bin 3 only": {3}}
SETS = {"genuine calibration": "c4/teacher_wm_calibration", "genuine": "c4/teacher_wm_test",
        "ditto": "c4/ditto_test", "raw_student": "c4/rawstudent_test", "authentic_on_student": "c4/small_wm_test",
        "r256_ditto": "attacks/r256_ditto", "full_ditto": "attacks/full_ditto", "alpha10": "attacks/alpha10"}
KEEP = ("green", "g", "residual", "entropy")


def subset(f, start, bins):
    """Tokens from position `start` on, optionally only those in the given entropy bins."""
    out = {k: np.asarray(f[k][start:], dtype=float) for k in KEEP}
    if bins is not None:
        mask = np.isin(np.searchsorted(boundaries, out["entropy"], side="right"), list(bins))
        out = {k: v[mask] for k, v in out.items()}
    return out


def scores(rel, features_name):
    """{(length, skip, bins): [(prompt_id, passed, S)]} for one set and one setting."""
    path = root / rel / features_name
    if not path.exists():
        return None
    result = {}
    # KGW pass is decided on the logged-prompt features (same tokens, prompt-independent up to the
    # first token's hash context), so every setting shares the first stage.
    passed = {}
    for line in (root / rel / "features.jsonl").read_text(encoding="utf-8").splitlines():
        t = json.loads(line)
        for L in args.lengths:
            passed[(t["source_index"], L)] = (kgw_z(truncate(t["features"], L)) or -np.inf) > 4.0
    for line in path.read_text(encoding="utf-8").splitlines():
        t = json.loads(line)
        for L in args.lengths:
            f = truncate(t["features"], L)
            for skip in args.skips:
                if skip >= L:
                    continue
                for bname, bins in BINS.items():
                    s = residual_score(subset(f, skip, bins), boundaries)
                    # No bin with enough tokens means no evidence against the text: score 0.
                    result.setdefault((L, skip, bname), []).append(
                        (t["prompt_id"], passed[(t["source_index"], L)], 0.0 if s is None else s))
    return result


rng = np.random.default_rng(0)


def interval(rows):
    by_prompt = {}
    for pid, acc in rows:
        by_prompt.setdefault(pid, []).append(float(acc))
    groups = list(by_prompt.values())
    draws = [np.mean([x for i in rng.integers(len(groups), size=len(groups)) for x in groups[i]])
             for _ in range(args.bootstrap)]
    return [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]


report = {"retrieval": json.loads((root / "prompt_free" / "retrieval.json").read_text()) if (root / "prompt_free" / "retrieval.json").exists() else None,
          "settings": {}}
for setting, fname in SETTINGS.items():
    data = {}
    for name, rel in SETS.items():
        s = scores(rel, fname)
        if s is None:
            print(json.dumps({"missing": f"{rel}/{fname}"}), flush=True)
            continue
        data[name] = s
    if "genuine calibration" not in data or "genuine" not in data:
        continue
    rows = {}
    for key in data["genuine calibration"]:
        L, skip, bname = key
        cal = [s for _, p, s in data["genuine calibration"][key] if p]
        threshold = calibrate(cal, 0.01)
        entry = {}
        gen_pass = [s for _, p, s in data["genuine"][key] if p]
        for name, s in data.items():
            if name == "genuine calibration" or key not in s:
                continue
            accepted = [(pid, p and sc <= threshold) for pid, p, sc in s[key]]
            entry[name] = round(float(np.mean([a for _, a in accepted])), 4)
            if name != "genuine":
                spo_pass = [sc for _, p, sc in s[key] if p]
                entry[name + " auroc"] = round(auroc(spo_pass, gen_pass) or float("nan"), 4)
            if args.bootstrap and name in ("genuine", "ditto", "r256_ditto") and skip in (0, 25) and bname != "bin 3 only":
                entry[name + " ci95"] = interval(accepted)
        rows[f"L={L} | skip {skip} | {bname}"] = entry
    report["settings"][setting] = rows
    best = rows.get(f"L=1000 | skip 0 | all bins", {})
    print(json.dumps({"setting": setting, "1000 all": {k: v for k, v in best.items() if "ci95" not in k}}), flush=True)

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("wrote", out / "report.json")
