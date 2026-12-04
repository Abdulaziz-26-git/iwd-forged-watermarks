"""Markdown tables from artifacts/likelihood_two_sided/report.json (item 2)."""
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/likelihood_two_sided/report.json").read_text())


def pct(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}"


def ci(v, key):
    c = (v.get("ci95") or {}).get(key)
    return f" [{pct(c[0])}, {pct(c[1])}]" if c else ""


lines = []
for scheme, entry in report["schemes"].items():
    conds = entry["conditions"]
    any_cond = next(iter(conds.values()))
    lengths = list(any_cond["lengths"])
    # A. two-sided likelihood vs one-sided vs IWD, end to end, per set at the longest length
    lines.append(f"\n### {scheme}: end-to-end acceptance of forged text (%), two-stage, 1% target\n")
    lines.append("| Set | Length | Stage 1 | Likelihood (1-sided) | Likelihood (2-sided) [CI] | IWD [CI] |")
    lines.append("|---|---|---|---|---|---|")
    for name, cond in conds.items():
        for L, row in cond["lengths"].items():
            if L not in ("200", "1000", "full"):
                continue
            iwd, l1, l2 = row["iwd"], row["likelihood"], row["likelihood_2s"]
            lines.append(f"| {name} | {L} | {pct(iwd['first_stage_pass_spoofed'])} | {pct(l1['end_to_end_spoof_acceptance'])} | "
                         f"{pct(l2['end_to_end_spoof_acceptance'])}{ci(l2, 'end_to_end_spoof_acceptance')} | "
                         f"{pct(iwd['end_to_end_spoof_acceptance'])}{ci(iwd, 'end_to_end_spoof_acceptance')} |")
    g = {L: next(iter(conds.values()))["lengths"].get(L) for L in lengths}
    kept = ", ".join(f"{L}: 2-sided {pct(r['likelihood_2s']['end_to_end_genuine_acceptance'])} / IWD {pct(r['iwd']['end_to_end_genuine_acceptance'])}"
                     for L, r in g.items() if r)
    lines.append(f"\nGenuine kept end to end — {kept}.\n")
    # B. conditional view
    lines.append(f"\n### {scheme}: conditional view (among Stage-1 passers): TPR % / AUROC\n")
    stats = ["watermark_z", "repeat_aware", "likelihood", "likelihood_2s", "iwd"]
    lines.append("| Set | Length | " + " | ".join(stats) + " |")
    lines.append("|---|---|" + "---|" * len(stats))
    for name, cond in conds.items():
        for L, row in cond["lengths"].items():
            cells = []
            for s in stats:
                v = row.get(s)
                if v is None:
                    cells.append("–")
                    continue
                auc = v["conditional_auroc"]
                cells.append(f"{pct(v['conditional_tpr'])} / " + ("–" if auc is None else f"{auc:.3f}"))
            lines.append(f"| {name} | {L} | " + " | ".join(cells) + " |")
    frr = ", ".join(f"{L}: {pct(r['iwd']['conditional_fpr'])} (2-sided lik. {pct(r['likelihood_2s']['conditional_fpr'])})"
                    for L, r in g.items() if r)
    lines.append(f"\nConditional false rejection of genuine passers, IWD — {frr}.\n")
print("\n".join(lines))
