"""Mid-point to-do item 5: a span-level decision instead of rejecting the whole document.

Two ways to say WHICH tokens are provider-written:

  windows      the joint test's flagged 200-token windows (threshold from
               combined_defense.py); tokens outside every flagged window are
               labelled provider-written (the current attribution).
  changepoint  a one-boundary model. Under the provider's sampler the per-bin
               residual sums of any segment have mean 0; if a segment [0, b) (or
               [b, L)) came from someone else its bins have a free mean shift.
               The Gaussian log-likelihood ratio of that model is S(segment)/2,
               so the maximum-likelihood boundary is argmax_b S([0, b)) (prefix
               model) or argmax_b S([b, L)) (suffix model), b on a 10-token grid.
               A boundary is reported only if the scan maximum
               M = max_b max(S([0,b)), S([b,L))) exceeds its 1% quantile on genuine
               calibration documents, so the spurious-boundary rate is controlled
               on genuine text. The rest of the document is then CERTIFIED as
               provider-written only if it passes on its own: KGW z > 4 and S over
               it at most the 99th percentile of genuine calibration S over the
               same token range. Otherwise nothing is certified. Optionally the
               first k tokens after the boundary are left unlabelled (the spliced
               text continues a context it was not generated in).

Evaluated on human-text mixing (human h tokens, then provider or DITTO text),
on genuine test documents and on the dilution sets (known forged span).
Token labels: provider (certified) or not. Precision/recall of "provider".
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from segstats import L, Segments, load  # noqa: E402

GRID = np.arange(10, L, 10)
CONFIGS = [(0, 0.0), (20, 0.0), (50, 0.0), (50, 2.0), (50, 5.0), (50, 10.0), (50, 20.0)]
TARGET = 0.01
W, STRIDE = 200, 100
root = Path("artifacts")
WINDOW_T = json.loads((root / "combined_defense" / "report.json").read_text())[
    "systems"]["IWD joint (document + window)"]["thresholds"]["window"]

# set -> (true provider token range or None if no provider tokens, forged/human range)
SETS = {
    "genuine": ((0, L), None),
    "human100_genuine": ((100, L), (0, 100)), "human200_genuine": ((200, L), (0, 200)),
    "human100_ditto": (None, (0, L)), "human200_ditto": (None, (0, L)),
    "end25": ((0, 975), (975, L)), "end100": ((0, 900), (900, L)), "end250": ((0, 750), (750, L)),
    "middle100": (((0, 450), (550, L)), (450, 550)), "start100": ((100, L), (0, 100)),
    "ditto": (None, (0, L)),
}


class Doc(Segments):
    def __init__(self, data):
        super().__init__(data)
        self.cg = np.zeros((self.n, L + 1))
        self.cg[:, 1:] = np.cumsum(data["green"], axis=1)
        self.length = (data["bins"] >= 0).sum(1)

    def z(self, a, b):
        n = np.maximum(np.asarray(b) - np.asarray(a), 1)
        g = (self.cg[np.arange(self.n), b] if not np.isscalar(b) else self.cg[:, b]) - \
            (self.cg[np.arange(self.n), a] if not np.isscalar(a) else self.cg[:, a])
        return (g - 0.5 * n) / np.sqrt(0.25 * n)


def scans(d):
    pre = np.stack([d.score(0, b) for b in GRID], 1)   # S([0, b))
    suf = np.stack([d.score(b, L) for b in GRID], 1)   # S([b, L))
    return pre, suf


def q99(x):
    return float(np.quantile(x[np.isfinite(x)], 1 - TARGET, method="higher"))


cal = Doc(load("calibration"))
keep = cal.passed
cpre, csuf = scans(cal)
cpre, csuf = cpre[keep], csuf[keep]
M_cal = np.maximum(cpre.max(1), csuf.max(1))
M_T = q99(M_cal)
# Certification thresholds for the provider part: [c, L) after a prefix boundary, [0, c) before a suffix one.
cert_suf = np.array([q99(csuf[:, j]) for j in range(len(GRID))])   # span [GRID[j], L)
cert_pre = np.array([q99(cpre[:, j]) for j in range(len(GRID))])   # span [0, GRID[j])
cert_doc = q99(cal.score(0, L)[keep])
del cal


def window_labels(d, data_n):
    """Provider labels from the joint test's flagged windows (no certification)."""
    lab = np.ones((data_n, L), bool)
    any_flag = np.zeros(data_n, bool)
    for s in range(0, L - W + 1, STRIDE):
        f = d.score(s, s + W) > WINDOW_T
        lab[f, s:s + W] = False
        any_flag |= f
    return lab, any_flag


def info(d, i, a, b):
    """Watermark information of a span: total Bernoulli variance sum g(1-g). A span with
    little of it cannot show a forgery, so passing the test there is no evidence."""
    return float(sum(d.cv[k][i, b] - d.cv[k][i, a] for k in range(len(d.cv))))


def changepoint_labels(d, k, min_info=0.0):
    pre, suf = scans(d)
    M = np.maximum(pre.max(1), suf.max(1))
    doc_s = d.score(0, L)
    boundary = M > M_T
    use_pre = pre.max(1) >= suf.max(1)
    b = np.where(use_pre, GRID[pre.argmax(1)], GRID[suf.argmax(1)])
    lab = np.zeros((d.n, L), bool)
    certified = np.zeros(d.n, bool)
    for i in range(d.n):
        if not boundary[i]:
            # No boundary: the whole document is provider-written iff it passes the document test.
            certified[i] = d.passed[i] and doc_s[i] <= cert_doc
            if certified[i]:
                lab[i] = True
            continue
        if use_pre[i]:
            c = min(b[i] + k, L - 10)
            j = int(np.searchsorted(GRID, c))
            j = min(j, len(GRID) - 1)
            c = int(GRID[j])
            ok = d.z(c, L)[i] > 4 and d.score(c, L)[i] <= cert_suf[j] and info(d, i, c, L) >= min_info
            if ok:
                lab[i, c:] = True
        else:
            c = max(b[i] - k, 10)
            j = int(np.searchsorted(GRID, c, side="right") - 1)
            c = int(GRID[j])
            ok = d.z(0, c)[i] > 4 and d.score(0, c)[i] <= cert_pre[j] and info(d, i, 0, c) >= min_info
            if ok:
                lab[i, :c] = True
        certified[i] = ok
    return lab, boundary, b, use_pre, certified


def truth_mask(provider):
    m = np.zeros(L, bool)
    if provider is None:
        return m
    if isinstance(provider[0], tuple):
        for a, b in provider:
            m[a:b] = True
    else:
        m[provider[0]:provider[1]] = True
    return m


def metrics(lab, truth, passed):
    """Over documents passing KGW: token precision/recall of the provider label and
    the share of non-provider tokens (human or forged) labelled provider."""
    lab = lab[passed]
    tp = (lab & truth).sum(1)
    out = {"docs": int(passed.sum()),
           "docs_with_provider_label": round(float((lab.sum(1) > 0).mean()), 4)}
    labelled = lab.sum(1)
    if truth.any():
        out["provider_recall"] = round(float((tp / truth.sum()).mean()), 4)
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = np.where(labelled > 0, tp / np.maximum(labelled, 1), np.nan)
        out["provider_precision_when_labelled"] = round(float(np.nanmean(prec)), 4) if np.isfinite(prec).any() else None
    if (~truth).any():
        out["nonprovider_tokens_labelled_provider"] = round(float((lab & ~truth).sum(1).mean() / (~truth).sum()), 4)
        out["docs_with_any_nonprovider_token_labelled_provider"] = round(float(((lab & ~truth).sum(1) > 0).mean()), 4)
    return out


report = {"grid_step": 10, "scan_threshold": M_T, "window_threshold": WINDOW_T, "sets": {}}
for name, (provider, other) in SETS.items():
    data = load(name)
    d = Doc(data)
    truth = truth_mask(provider)
    entry = {}
    wl, any_flag = window_labels(d, d.n)
    entry["windows"] = {**metrics(wl, truth, d.passed),
                        "any_window_flagged": round(float(any_flag[d.passed].mean()), 4)}
    if other is not None and provider is not None and not isinstance(provider[0], tuple):
        pa, pb = provider
        model_only = np.zeros(d.n, bool)
        for s in range(0, L - W + 1, STRIDE):
            if s >= pa and s + W <= pb:
                model_only |= d.score(s, s + W) > WINDOW_T
        entry["windows"]["window_wholly_in_provider_text_flagged"] = round(float(model_only[d.passed].mean()), 4)
    for k, min_info in CONFIGS:
        lab, boundary, b, use_pre, certified = changepoint_labels(d, k, min_info)
        e = {**metrics(lab, truth, d.passed), "boundary_reported": round(float(boundary[d.passed].mean()), 4),
             "certified": round(float(certified[d.passed].mean()), 4)}
        if other is not None and other != (0, L):
            true_b = other[1] if other[0] == 0 else other[0]
            direction_ok = use_pre if other[0] == 0 else ~use_pre
            sel = d.passed & boundary
            if sel.any():
                e["boundary_direction_correct"] = round(float(direction_ok[sel].mean()), 4)
                e["boundary_abs_error_median"] = float(np.median(np.abs(b[sel] - true_b)))
                # Boundary placed >= 100 tokens on the wrong side, inside provider text
                # (cf. the window metric "window wholly in provider text flagged").
                over = (b[sel] - true_b >= 100) if other[0] == 0 else (true_b - b[sel] >= 100)
                e["boundary_overshoot_into_provider_ge100"] = round(float((over | ~direction_ok[sel]).mean()), 4)
                e["boundary_within_50"] = round(float((np.abs(b[sel] - true_b) <= 50)[direction_ok[sel]].mean()), 4) \
                    if direction_ok[sel].any() else None
            if provider is not None and not isinstance(provider[0], tuple):
                # Provider tokens wrongly left out by >= 100 tokens (cf. window flags wholly in provider text).
                missing = (truth & ~lab).sum(1)
                e["provider_tokens_lost_ge100"] = round(float((missing[d.passed] >= 100).mean()), 4)
        entry[f"changepoint_k{k}" + (f"_info{min_info:g}" if min_info else "")] = e
    report["sets"][name] = entry
    print(json.dumps({name: entry}), flush=True)
    del d, data

out = root / "span_decision"
out.mkdir(exist_ok=True)
(out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
