"""Mid-point to-do item 4: window thresholds that depend on position and entropy.

The joint test (window_eval.py / combined_defense.py) compares the largest S over
200-token windows (stride 100) with ONE threshold. Genuine windows differ a lot
by position: early windows hold most of the high-entropy tokens and have larger
S, late windows are low-entropy with S near zero. Short forged endings land in
the last window, where one shared threshold is loose. Variants, each a window
statistic that is joined with the document S under one shared tail mass so the
joint false rejection on genuine calibration texts (passing KGW) stays <= 1%:

  shared        max_w S_w (the current joint test; reference)
  position      max_w S_w / c_w, c_w = 99th percentile of S at window position w
  entropy       max_w S_w / c(h_w), c = 99th percentile of S among calibration
                windows in the same stratum of h_w, the window's count of
                top-entropy-bin tokens (6 quantile strata)
  pos+entropy   c from strata of (early/late half) x (3 strata of h_w)
  position100   as `position`, 100-token windows, stride 50
  suffix        joined with `shared`: max_m S(last m tokens) / c_m, m in 50..500
                (windows anchored at the end, aimed at forged endings)
  oracle        S over the true forged span only, at 1% of genuine calibration
                S over the same span: a ceiling for any window method

Normalisers and thresholds come from calibration texts only; acceptance is the
two-stage rule on test sets with prompt-level bootstrap intervals.
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from segstats import L, Segments, bootstrap_ci, load  # noqa: E402

TARGET = 0.01
STARTS200 = list(range(0, L - 200 + 1, 100))
STARTS100 = list(range(0, L - 100 + 1, 50))
SUFFIX = [50, 100, 150, 200, 300, 500]
SPANS = {"end25": (975, 1000), "end50": (950, 1000), "end100": (900, 1000), "end250": (750, 1000),
         "end500": (500, 1000), "middle100": (450, 550), "start100": (0, 100)}
TEST = ["genuine", "ditto", "rank256", "fullft", "alpha10", "end25", "end50", "end100", "end250", "end500",
        "middle100", "start100"]


def raw(s):
    """Per text: document S, window S (200 and 100), window high-entropy counts, suffix S."""
    out = {"document": s.score(0, L)}
    out["w200"] = np.stack([s.score(a, a + 200) for a in STARTS200], 1)
    out["h200"] = np.stack([s.high_count(a, a + 200) for a in STARTS200], 1)
    out["w100"] = np.stack([s.score(a, a + 100) for a in STARTS100], 1)
    out["suffix"] = np.stack([s.score(L - m, L) for m in SUFFIX], 1)
    return out


def q99(x):
    x = x[np.isfinite(x)]
    return max(float(np.quantile(x, 0.99)), 1e-3) if len(x) else 1.0


cal_seg = Segments(load("calibration"))
keep = cal_seg.passed
C = {k: v[keep] for k, v in raw(cal_seg).items()}
del cal_seg

# Normalisers, fitted on calibration only.
c_pos200 = np.array([q99(C["w200"][:, j]) for j in range(len(STARTS200))])
c_pos100 = np.array([q99(C["w100"][:, j]) for j in range(len(STARTS100))])
c_suffix = np.array([q99(C["suffix"][:, j]) for j in range(len(SUFFIX))])
h_edges = np.quantile(C["h200"].ravel(), np.linspace(0, 1, 7)[1:-1])
h_stratum = lambda h: np.searchsorted(h_edges, h, side="right")  # noqa: E731
c_ent = np.array([q99(C["w200"][h_stratum(C["h200"]) == k]) for k in range(len(h_edges) + 1)])
h_edges3 = np.quantile(C["h200"].ravel(), [1 / 3, 2 / 3])
late = (np.array(STARTS200) >= 500)[None, :]


def pe_stratum(h):
    return late * 3 + np.searchsorted(h_edges3, h, side="right")


c_pe = np.array([q99(C["w200"][pe_stratum(C["h200"]) == k]) for k in range(6)])


def statistics(r):
    return {
        "document": r["document"],
        "shared": r["w200"].max(1),
        "position": (r["w200"] / c_pos200).max(1),
        "entropy": (r["w200"] / c_ent[h_stratum(r["h200"])]).max(1),
        "pos+entropy": (r["w200"] / c_pe[pe_stratum(r["h200"])]).max(1),
        "position100": (r["w100"] / c_pos100).max(1),
        "suffix": (r["suffix"] / c_suffix).max(1),
    }


cal = statistics(C)
SYSTEMS = {
    "document only": ["document"],
    "document + shared window (current joint test)": ["document", "shared"],
    "document + position window": ["document", "position"],
    "document + entropy window": ["document", "entropy"],
    "document + position-and-entropy window": ["document", "pos+entropy"],
    "document + position window (100 tokens)": ["document", "position100"],
    "document + shared window + suffix scan": ["document", "shared", "suffix"],
    "document + position window + suffix scan": ["document", "position", "suffix"],
}


def calibrate(stats):
    for a in np.linspace(TARGET, TARGET / len(stats) / 4, 400):
        t = {n: float(np.quantile(cal[n], 1 - a, method="higher")) for n in stats}
        rej = np.zeros(len(cal["document"]), bool)
        for n in stats:
            rej |= cal[n] > t[n]
        if rej.mean() <= TARGET:
            return float(a), t, float(rej.mean())
    raise RuntimeError("target not reachable")


calibrated = {name: calibrate(stats) for name, stats in SYSTEMS.items()}
report = {"target": TARGET, "normalisers": {"position200": c_pos200.round(3).tolist(),
                                            "position100": c_pos100.round(3).tolist(),
                                            "suffix": dict(zip(map(str, SUFFIX), c_suffix.round(3).tolist())),
                                            "entropy_strata_edges": h_edges.tolist(),
                                            "entropy": c_ent.round(3).tolist(), "pos+entropy": c_pe.round(3).tolist()},
          "systems": {name: {"statistics": SYSTEMS[name], "tail_mass_each": a, "thresholds": t,
                             "calibration_rejection": rate, "sets": {}}
                      for name, (a, t, rate) in calibrated.items()},
          "oracle": {}, "notes": {}}

# Oracle: the forged span's own S at 1% of genuine calibration S over the same span.
cal_seg = Segments(load("calibration"))
oracle_t = {k: float(np.quantile(cal_seg.score(a, b)[keep], 1 - TARGET, method="higher")) for k, (a, b) in SPANS.items()}
del cal_seg

for name in TEST:
    data = load(name)
    seg = Segments(data)
    st = statistics(raw(seg))
    for system, (a, t, _) in calibrated.items():
        rej = np.zeros(seg.n, bool)
        for n in SYSTEMS[system]:
            rej |= st[n] > t[n]
        acc = (seg.passed & ~rej).astype(float)
        report["systems"][system]["sets"][name] = {"accepted": round(float(acc.mean()), 4),
                                                   "ci95": bootstrap_ci(acc, seg.prompt_id, samples=500)}
    if name in SPANS:
        a, b = SPANS[name]
        span_s = seg.score(a, b)
        acc = (seg.passed & ~(span_s > oracle_t[name])).astype(float)
        zero = float(np.mean(span_s[seg.passed] <= 1e-9))
        v, res = data["var"][:, a:b], data["residual"][:, a:b]
        impossible = ((v == 0) & (np.abs(res) > 0.5)).any(1)
        report["oracle"][name] = {"accepted": round(float(acc.mean()), 4), "threshold": oracle_t[name],
                                  "forged_span_S_zero": round(zero, 4),
                                  "forged_span_high_entropy_tokens_mean": round(float(seg.high_count(a, b).mean()), 2),
                                  "forged_tokens_with_zero_variance_share": round(float((v == 0).mean()), 4),
                                  "span_has_impossible_token": round(float(impossible[seg.passed].mean()), 4)}
    print(json.dumps({name: {s: report["systems"][s]["sets"][name]["accepted"] for s in SYSTEMS}}), flush=True)
    del seg, data

out = Path("artifacts") / "position_window"
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps({"oracle": report["oracle"]}), flush=True)
