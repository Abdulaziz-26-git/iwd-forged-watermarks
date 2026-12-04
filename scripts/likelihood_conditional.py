"""Mid-point to-do item 2: a two-sided teacher-likelihood baseline, and the
conditional view (Table 2 of the mid-point) for every attack and scheme.

Two-sided likelihood. The one-sided baseline (iwd.evaluate.make_scores,
-mean teacher log-prob) rejects only *unlikely* text, so looping forgeries,
which the teacher finds *more* likely than its own samples, pass it. The
two-sided version rejects a text whose mean teacher log-prob falls outside the
central interval of genuine calibration texts that pass Stage 1: 0.5% in each
tail, 1% in total, as every other second stage.

Conditional view. Among texts that pass Stage 1 (the scheme's own detector,
z > 4): TPR on forged text, false rejection on genuine text, and AUROC between
the two groups. End-to-end acceptance is reported next to it.

Every statistic is recomputed from the saved teacher features with one code
path, for the KGW C4 sets (attacks, adaptive attacks, CDG-KD, dilution),
SynthID, DualGuard and the contrastive watermark. Thresholds follow the script
that produced each scheme's published numbers, so IWD reproduces them:
KGW (iwd_eval.py) uses the conservative order statistic iwd.statistics.calibrate,
the other schemes (synthid_eval.py, semantic_eval.py) np.quantile(method="higher").
Features are streamed one text at a time and only per-text statistics are kept.

Statistics, all oriented "larger = more likely forged":
  iwd              S (iwd.evaluate.residual_score; SynthID/DualGuard use their exact variance)
  watermark_z      -z of the scheme's own detector, recalibrated (KGW z for KGW)
  repeat_aware     -z with each (previous, token) pair counted once (not for contrastive)
  likelihood       -mean teacher log-prob, one-sided (the existing baseline)
  likelihood_2s    two-sided; for AUROC the statistic is |F(x) - 1/2|, F the
                   mid-rank CDF of calibration passers' mean log-prob
"""
import argparse
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import bootstrap, residual_score, summarize
from iwd.statistics import calibrate
from iwd.runtime import write_json

parser = argparse.ArgumentParser()
parser.add_argument("--alpha", type=float, default=0.01)
parser.add_argument("--bootstrap", type=int, default=200, help="prompt-level draws, for iwd and likelihood_2s only")
parser.add_argument("--schemes", nargs="+", default=["kgw", "synthid", "dualguard", "contrastive"])
parser.add_argument("--output", default="artifacts/likelihood_two_sided")
parser.add_argument("--conditional-output", default="artifacts/conditional_view")
args = parser.parse_args()

ALL = [50, 100, 200, 500, 1000]
A = "artifacts"
KGW_SETS = [("raw_student", f"{A}/c4/rawstudent_test", ALL), ("ditto", f"{A}/c4/ditto_test", ALL),
            ("authentic_on_student", f"{A}/c4/small_wm_test", ALL),
            ("r256_ditto", f"{A}/attacks/r256_ditto", ALL), ("full_ditto", f"{A}/attacks/full_ditto", ALL),
            ("alpha10", f"{A}/attacks/alpha10", ALL), ("cdgkd", f"{A}/attacks/cdgkd_raw", ALL)]
KGW_SETS += [(f"adaptive_{n}", f"{A}/attacks_adaptive/{n}", ALL) for n in ("ditto_nrng4", "r256_nrng4", "r256_rep12", "full_nrng4")]
KGW_SETS += [(f"dilution_{n}", f"{A}/attacks_dilution/{n}", [1000])
             for n in ("suffix25", "suffix50", "suffix100", "suffix250", "suffix500", "middle100", "open100")]
SCHEME_SETS = [("raw_student", "rawstudent_test", ALL), ("ditto", "ditto_test", ALL),
               ("authentic_on_student", "small_wm_test", ALL), ("dilution100", "suffix100", [1000])]
SCHEMES = {
    "kgw": {"calibration": f"{A}/c4/teacher_wm_calibration", "genuine": f"{A}/c4/teacher_wm_test", "lengths": ALL,
            "null": (0.5, 0.25), "threshold": "conservative", "sets": KGW_SETS},
    "synthid": {"calibration": f"{A}/synthid/teacher_wm_calibration", "genuine": f"{A}/synthid/teacher_wm_test",
                "lengths": ALL, "null": (0.5, 0.25 / 30), "threshold": "quantile",
                "sets": [(n, f"{A}/synthid/{d}", L) for n, d, L in SCHEME_SETS]},
    "dualguard": {"calibration": f"{A}/dualguard/teacher_wm_calibration", "genuine": f"{A}/dualguard/teacher_wm_test",
                  "lengths": ALL, "null": (0.0, 1.0), "threshold": "quantile",
                  "sets": [(n, f"{A}/dualguard/{d}", L) for n, d, L in SCHEME_SETS]},
    # Paraphrases of 200-300 tokens, used at full length (length key "full").
    "contrastive": {"calibration": f"{A}/contrastive/teacher_calibration", "genuine": f"{A}/contrastive/teacher_test",
                    "lengths": [None], "null": None, "threshold": "quantile",
                    "sets": [(n, f"{A}/contrastive/{d}", [None]) for n, d, _ in SCHEME_SETS[:3]]},
}
STATS = ["iwd", "watermark_z", "repeat_aware", "likelihood", "likelihood_2s"]
BOOT = {"iwd", "likelihood_2s"}


def stream(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def token_ids(directory):
    """(previous, token) id arrays per source_index, for the repeat-aware statistic."""
    path = Path(directory) / "records.jsonl"
    if not path.exists():
        return {}
    out = {}
    for r in stream(path):
        if "generated_ids" in r and "prompt_ids" in r:
            ids = np.asarray(r["prompt_ids"][-1:] + r["generated_ids"], dtype=np.int64)
            out[r["source_index"]] = ids
    return out


def z_of(values, null):
    mean, var = null
    n = len(values)
    return (float(np.sum(values)) - mean * n) / np.sqrt(n * var) if n else -np.inf


def text_stats(row, length, boundaries, cfg, ids):
    f = row["features"]
    if length is not None:
        f = {k: v[:length] for k, v in f.items() if isinstance(v, list)}
    else:
        f = {k: v for k, v in f.items() if isinstance(v, list)}
    y = np.asarray(f["green"], dtype=float)
    if cfg["null"] is None:  # contrastive: the detector's own z, stored per text
        z = float(row["detector"]["z"])
    else:
        z = z_of(y, cfg["null"])
    s = residual_score(f, boundaries)
    out = {"prompt_id": row["prompt_id"], "passed": bool(z > 4.0), "iwd": -np.inf if s is None else float(s),
           "watermark_z": -z, "likelihood": -float(np.mean(f["teacher_logp"])), "repeat_aware": None}
    pair_ids = ids.get(row["source_index"]) if cfg["null"] is not None else None
    if pair_ids is not None and len(pair_ids) - 1 >= len(y):
        prev, tok = pair_ids[:-1][: len(y)], pair_ids[1:][: len(y)]
        first = {}
        for p, t, v in zip(prev.tolist(), tok.tolist(), y.tolist()):
            first.setdefault((p, t), v)
        out["repeat_aware"] = -z_of(np.fromiter(first.values(), float), cfg["null"])
    return out


def load_set(directory, cfg, lengths, boundaries):
    ids = token_ids(directory) if cfg["null"] is not None else {}
    table = {L: [] for L in lengths}
    for row in stream(Path(directory) / "features.jsonl"):
        for L in lengths:
            table[L].append(text_stats(row, L, boundaries, cfg, ids))
    return table


def boundaries_of(directory, bins=4):
    values = np.concatenate([np.asarray(r["features"]["entropy"], dtype=np.float64)
                             for r in stream(Path(directory) / "features.jsonl")])
    return np.quantile(values, np.arange(1, bins) / bins).tolist()


def upper(values, a, method):
    values = [-np.inf if v is None else v for v in values]
    if method == "conservative":
        return calibrate(values, a)
    return float(np.quantile(values, 1 - a, method="higher"))


def build_rules(cal_rows, method):
    """Thresholds from calibration passers; likelihood_2s gets a lower and an upper bound."""
    passers = [r for r in cal_rows if r["passed"]]
    rules = {}
    for stat in ("iwd", "watermark_z", "repeat_aware", "likelihood"):
        vals = [r[stat] for r in passers]
        rules[stat] = None if any(v is None for v in vals) else upper(vals, args.alpha, method)
    lik = np.array([r["likelihood"] for r in passers])
    rules["likelihood_2s"] = {"upper": upper(lik.tolist(), args.alpha / 2, method),
                              "lower": -upper((-lik).tolist(), args.alpha / 2, method),
                              "reference": np.sort(lik)}
    return rules


def decide(row, stat, rules):
    """(statistic for AUROC, rejected?) for one text."""
    if stat == "likelihood_2s":
        rule = rules[stat]
        x, ref = row["likelihood"], rule["reference"]
        cdf = (np.searchsorted(ref, x, side="left") + np.searchsorted(ref, x, side="right")) / (2 * len(ref))
        return abs(cdf - 0.5), bool(x > rule["upper"] or x < rule["lower"])
    value = row[stat]
    return value, bool(value is not None and value > rules[stat])


def result_for(rows, stat, rules):
    out = []
    for r in rows:
        score, rejected = decide(r, stat, rules)
        out.append({"prompt_id": r["prompt_id"], "passed": r["passed"], "score": score,
                    "rejected": rejected, "accepted": r["passed"] and not rejected})
    return out


def r3(x):
    return None if x is None else round(float(x), 4)


report = {"alpha": args.alpha, "bootstrap": args.bootstrap, "schemes": {}}
for scheme in args.schemes:
    cfg = SCHEMES[scheme]
    boundaries = boundaries_of(cfg["calibration"])
    lengths = cfg["lengths"]
    cal = load_set(cfg["calibration"], cfg, lengths, boundaries)
    gen = load_set(cfg["genuine"], cfg, lengths, boundaries)
    rules = {L: build_rules(cal[L], cfg["threshold"]) for L in lengths}
    entry = {"calibration": cfg["calibration"], "genuine": cfg["genuine"], "threshold_method": cfg["threshold"],
             "entropy_boundaries": boundaries, "calibration_passing": {("full" if L is None else str(L)): int(sum(r["passed"] for r in cal[L])) for L in lengths},
             "thresholds": {("full" if L is None else str(L)): {k: (None if v is None else float(v) if not isinstance(v, dict) else {"upper": float(v["upper"]), "lower": float(v["lower"])})
                                     for k, v in rules[L].items()} for L in lengths},
             "conditions": {}}
    for name, directory, set_lengths in cfg["sets"]:
        if not (Path(directory) / "features.jsonl").exists():
            print(json.dumps({"missing": directory}), flush=True)
            continue
        spo = load_set(directory, cfg, set_lengths, boundaries)
        cond = {"directory": directory, "n": len(next(iter(spo.values()))), "lengths": {}}
        for L in set_lengths:
            row = {}
            for stat in STATS:
                if stat == "repeat_aware" and (rules[L]["repeat_aware"] is None or any(r["repeat_aware"] is None for r in spo[L])):
                    continue
                res = {"genuine": result_for(gen[L], stat, rules[L]), "spoofed": result_for(spo[L], stat, rules[L])}
                summary = {k: r3(v) for k, v in summarize(res).items()}
                if stat in BOOT and args.bootstrap:
                    summary["ci95"] = {k: [r3(x) for x in v] if v else None
                                       for k, v in bootstrap(res, args.bootstrap).items()
                                       if k in ("conditional_tpr", "end_to_end_spoof_acceptance", "end_to_end_genuine_acceptance")}
                row[stat] = summary
            cond["lengths"]["full" if L is None else str(L)] = row
            print(json.dumps({"scheme": scheme, "set": name, "length": L,
                              **{s: (v["conditional_tpr"], v["end_to_end_spoof_acceptance"]) for s, v in row.items()}}), flush=True)
        entry["conditions"][name] = cond
        del spo
    report["schemes"][scheme] = entry
    write_json(Path(args.output) / "report.json", report)

# The conditional view as its own, smaller report: one row per (scheme, set, length).
view = {"note": "Among texts passing Stage 1 (scheme detector z > 4): conditional TPR on forged text, "
                "conditional FPR on genuine text (= false rejection), conditional AUROC; plus Stage-1 pass rates.",
        "rows": []}
for scheme, entry in report["schemes"].items():
    for name, cond in entry["conditions"].items():
        for L, row in cond["lengths"].items():
            any_stat = next(iter(row.values()))
            view["rows"].append({"scheme": scheme, "set": name, "length": L,
                                 "stage1_pass_forged": any_stat["first_stage_pass_spoofed"],
                                 "stage1_pass_genuine": any_stat["first_stage_pass_genuine"],
                                 **{stat: {"tpr": v["conditional_tpr"], "frr": v["conditional_fpr"],
                                           "auroc": v["conditional_auroc"]} for stat, v in row.items()}})
write_json(Path(args.conditional_output) / "report.json", view)
print("DONE", flush=True)
