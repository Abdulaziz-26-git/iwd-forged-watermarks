"""Final-report figures (mid-point to-do item 7) as pgfplots code.

Writes reports/figures/*.tex, each one tikzpicture that the report \\input{}s
(needs \\usepackage{pgfplots}). Numbers are read from the evaluation reports,
never typed in:
  fig_lengths.tex  forgery acceptance against length for every scheme: the
                   scheme's own detector (first stage) alone vs the two-stage
                   system with IWD (iwd_c4, iwd_synthid, iwd_dualguard, iwd_cdgkd)
  fig_bins.tex     per entropy bin, observed green rate minus the teacher's
                   expected rate g (bin_profile): zero for genuine text
  fig_span.tex     span attribution: window S along one diluted document
                   (100 forged tokens at the end) and one genuine document,
                   with the joint window threshold (combined_defense)
"""
import json
from pathlib import Path
import numpy as np
from iwd.evaluate import load_texts, residual_score

root = Path("artifacts")
out = Path("reports/figures")
out.mkdir(parents=True, exist_ok=True)
load = lambda rel: json.loads((root / rel / "report.json").read_text())  # noqa: E731
FLOOR = 0.05  # percent; zero acceptance is drawn at the floor of the log axis


def pct(x):
    return max(100.0 * x, FLOOR)


# ---------- lengths ----------
series = {}
kgw = load("iwd_c4")["conditions"]["ditto"]["lengths"]
series["KGW"] = {int(L): (v["iwd_residual"]["first_stage_pass_spoofed"], v["iwd_residual"]["end_to_end_spoof_acceptance"])
                 for L, v in kgw.items()}
for name, rel in (("SynthID", "iwd_synthid"), ("DualGuard", "iwd_dualguard")):
    d = load(rel)["conditions"]["ditto"]
    series[name] = {int(L): (v["first_stage_pass"], v["iwd"]["accepted"]) for L, v in d.items()}
cd = load("iwd_cdgkd")["conditions"]["cdgkd"]["lengths"]
series["KGW, CDG-KD"] = {int(L): (v["iwd_residual"]["first_stage_pass_spoofed"], v["iwd_residual"]["end_to_end_spoof_acceptance"])
                         for L, v in cd.items()}
colors = {"KGW": "blue!70!black", "SynthID": "red!70!black", "DualGuard": "green!50!black", "KGW, CDG-KD": "orange!80!black"}
marks = {"KGW": "*", "SynthID": "square*", "DualGuard": "triangle*", "KGW, CDG-KD": "diamond*"}
lines = [r"\begin{tikzpicture}",
         r"\begin{axis}[width=0.98\linewidth, height=4.5cm, xmode=log, ymode=log, log basis x=10,",
         r"  xtick={50,100,200,500,1000}, xticklabels={50,100,200,500,1000}, xlabel={Tokens},",
         r"  ytick={0.1,1,10,100}, yticklabels={0.1,1,10,100}, ymin=0.04, ymax=150,",
         r"  ylabel={Forgeries accepted (\%)}, legend columns=2, legend style={font=\scriptsize, at={(0.5,1.03)}, anchor=south, draw=none, cells={anchor=west}},",
         r"  tick label style={font=\scriptsize}, label style={font=\small}]"]
for name, pts in series.items():
    first = " ".join(f"({L},{pct(a):.3f})" for L, (a, _) in sorted(pts.items()))
    second = " ".join(f"({L},{pct(b):.3f})" for L, (_, b) in sorted(pts.items()))
    lines.append(rf"\addplot[{colors[name]}, dashed, mark={marks[name]}, mark options={{solid, fill=white}}] coordinates {{{first}}};")
    lines.append(rf"\addlegendentry{{{name} detector}}")
    lines.append(rf"\addplot[{colors[name]}, thick, mark={marks[name]}] coordinates {{{second}}};")
    lines.append(rf"\addlegendentry{{{name} + IWD}}")
lines += [r"\end{axis}", r"\end{tikzpicture}"]
(out / "fig_lengths.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------- bins ----------
bp = load("bin_profile")["sets"]
labels = {"genuine": "Genuine", "raw_student": "Raw student", "ditto": "DITTO", "r256_ditto": "Rank 256 + DITTO",
          "authentic_on_student": "1B, true key"}
styles = {"genuine": "black!60", "raw_student": "gray!40", "ditto": "red!70!black", "r256_ditto": "orange!80!black",
          "authentic_on_student": "blue!50"}
lines = [r"\begin{tikzpicture}",
         r"\begin{axis}[ybar, bar width=5pt, width=0.98\linewidth, height=3.9cm, xtick={0,1,2,3},",
         r"  xticklabels={{bin 0 (lowest)}, bin 1, bin 2, {bin 3 (highest)}}, xlabel={Teacher entropy bin},",
         r"  ylabel={Green $-$ expected}, ymin=-0.42, ymax=0.05, legend columns=5,",
         r"  legend image code/.code={\fill[#1] (0cm,-0.08cm) rectangle (0.25cm,0.12cm);},",
         r"  legend style={font=\scriptsize, at={(0.5,1.03)}, anchor=south, draw=none, cells={anchor=west}},",
         r"  tick label style={font=\scriptsize}, label style={font=\small}, enlarge x limits=0.15]"]
for key, label in labels.items():
    pts = " ".join(f"({b},{bp[key][str(b)]['green_rate'] - bp[key][str(b)]['teacher_g']:.4f})" for b in range(4))
    lines.append(rf"\addplot[fill={styles[key]}, draw=none] coordinates {{{pts}}};")
    lines.append(rf"\addlegendentry{{{label}}}")
lines += [r"\end{axis}", r"\end{tikzpicture}"]
(out / "fig_bins.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------- span ----------
cdr = load("combined_defense")["systems"]["IWD joint (document + window)"]["thresholds"]
window_threshold = cdr["window"]
boundaries = load("iwd_c4")["entropy_boundaries"]


def window_scores(f, window=200, stride=100):
    total = len(f["g"])
    return [(start + window // 2, residual_score({k: v[start:start + window] for k, v in f.items()
                                                  if k in ("green", "g", "residual", "entropy")}, boundaries) or 0.0)
            for start in range(0, total - window + 1, stride)]


def pick(rel, want_flag):
    for t in load_texts(str(root / rel)):
        f = {k: np.asarray(v[:1000], dtype=float) for k, v in t["features"].items() if k in ("green", "g", "residual", "entropy")}
        ws = window_scores(f)
        flagged = max(s for _, s in ws) > window_threshold
        # a readable example: the forged window is flagged without impossible tokens (S < 1000)
        if flagged == want_flag and (not want_flag or window_threshold < ws[-1][1] < 1000):
            return ws
    raise SystemExit(f"no suitable document in {rel}")


forged, genuine = pick("attacks_dilution/suffix100", True), pick("c4/teacher_wm_test", False)
ymax = max(max(s for _, s in forged), window_threshold) * 2
floor = lambda s: max(s, 0.1)  # noqa: E731  S <= 0 drawn at the axis floor
lines = [r"\begin{tikzpicture}",
         r"\begin{axis}[width=0.98\linewidth, height=4.6cm, ymode=log, xmin=0, xmax=1000, ymin=0.1, ymax=" + f"{ymax:.1f}" + ",",
         r"  xlabel={Window centre (token)}, ylabel={Window score $S$}, legend style={font=\scriptsize, at={(0.5,1.03)}, anchor=south, draw=none, cells={anchor=west}},",
         r"  tick label style={font=\scriptsize}, label style={font=\small}]",
         r"\fill[red!10] (axis cs:900,0.1) rectangle (axis cs:1000," + f"{ymax:.1f}" + ");",
         r"\addplot[red!70!black, thick, mark=*, mark size=1.5pt] coordinates {" + " ".join(f"({c},{floor(s):.2f})" for c, s in forged) + "};",
         r"\addlegendentry{100 forged tokens at the end (shaded)}",
         r"\addplot[black!60, thick, mark=o, mark size=1.5pt] coordinates {" + " ".join(f"({c},{floor(s):.2f})" for c, s in genuine) + "};",
         r"\addlegendentry{genuine document}",
         rf"\addplot[dashed, black] coordinates {{(0,{window_threshold:.2f}) (1000,{window_threshold:.2f})}};",
         r"\addlegendentry{joint window threshold}",
         r"\end{axis}", r"\end{tikzpicture}"]
(out / "fig_span.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"written": [str(p) for p in sorted(out.glob("fig_*.tex"))], "window_threshold": window_threshold}))
