# Week 5 status (2026-10-16): the dilution attack, IWD's worst case so far

New adaptive attack, run because the proposal lists "interleave genuine teacher
text with forged text" as adaptive attack (i) and §7 of
[WEEK4_STATUS.md](WEEK4_STATUS.md) never ran it. It is now the strongest attack
on IWD by a wide margin, and the only one that does not pay for acceptance with
degenerate text. Document-level IWD's 1% operating point does not survive it;
a sliding-window version of the same statistic recovers most of the loss.

Scripts: `scripts/mix_build.py` (build), `mix_verify.py` (check), `mix_window.py`
(windowed defense), `mix_diagnose.py`, `mix_predict.py`. Artifacts:
`artifacts/attacks_mix/`, `iwd_mix/`, `iwd_mix_window/`, `quality_mix/`,
`mix_score.log`.

## 1. The attack

The attacker already queried the teacher for 9,900 watermarked answers, so
genuine watermarked text is free to it. It publishes a document that is mostly
genuine teacher output with a forged segment inside. IWD sums per-token
residuals over entropy bins, so the genuine majority averages the forged
segment away, while the KGW first stage only gets *stronger* on genuine text.
Positive evidence (green excess) accumulates; negative evidence (a residual
anomaly) dilutes. That asymmetry is the whole attack.

Construction, per C4 test prompt (1,000 prompts, 1,000-token documents):
token at position *p* is taken from the genuine watermarked 3B text where the
mask is false, and from that prompt's full-DITTO text (α = 4.5) where it is
true. Both sources answer the same prompt and positions are aligned, so a
forged token sits where it was actually generated; only its preceding tokens
differ. `mix_suffix{10,25,50,75}` put the forged tokens in the tail (one splice
boundary); `mix_interleave25` spreads five 50-token forged blocks (ten
boundaries).

`mix_verify.py` confirms every token comes from the intended source at the
intended position, and `mix_diagnose.py` confirms the genuine prefix rescores
**bit-identically** to the original genuine text (max |Δg| = 0.0), as it must,
since its context is unchanged.

## 2. Result: every detector collapses, IWD least

Spoofed documents accepted as genuine at 1,000 tokens (two-stage: KGW z > 4,
then the score at a 1% FPR calibrated on genuine calibration texts; the main
§6 calibration, not recalibrated per attack). `artifacts/iwd_mix/report.json`.

| Condition (forged tokens) | **IWD** | KGW z | repeat-aware KGW | Gloaguen | teacher likelihood |
|---|---|---|---|---|---|
| full DITTO (1000) | **0.009** | 0.586 | 0.085 | 0.896 | 0.916 |
| suffix, 100 forged | **0.308** [0.282, 0.335] | 0.977 | 0.985 | 0.981 | 0.969 |
| suffix, 250 forged | **0.296** [0.267, 0.323] | 0.965 | 0.983 | 0.980 | 0.983 |
| suffix, 500 forged | **0.307** [0.279, 0.338] | 0.872 | 0.975 | 0.989 | 0.989 |
| suffix, 750 forged | **0.276** [0.250, 0.305] | 0.719 | 0.952 | 0.961 | 0.969 |
| interleaved, 250 forged | 0.018 | 0.966 | 0.981 | 0.990 | 0.884 |

Genuine acceptance is unchanged (0.986); 95% intervals are prompt-level
bootstrap, 1,000 draws. IWD AUROC falls from 0.997 to 0.90.

Two things matter here.

**IWD's operating point breaks: 0.9% → 30.8%**, 34× worse, and worse than the
previous strongest attack (rank-256 student + DITTO, 17.4% at 200 tokens).

**The baselines break far harder.** The repeat-aware KGW z was the strongest
cheap baseline against DITTO (0.085); diluted, it accepts 0.985, because the
genuine 90% of the document is not repetitive and the repetition signature the
baseline relies on is gone. Dilution also *raises* the first-stage pass rate
(0.917 for DITTO, 1.000 at 100 forged tokens), so it helps the attacker twice.
IWD is still the only detector with power left, by a factor of three.

## 3. Quality: this attack is free

`artifacts/quality_mix/report.json`, 1,000-token documents.

| Set | teacher ppl | repeat share | distinct-2 | KGW z median |
|---|---|---|---|---|
| genuine (3B watermarked) | 1.567 | 0.710 | 0.117 | 21.9 |
| full DITTO | 1.218 | 0.940 | 0.016 | 14.9 |
| suffix, 100 forged | 1.743 | **0.694** | **0.142** | 21.1 |
| suffix, 250 forged | 1.740 | 0.701 | 0.139 | 20.1 |
| suffix, 500 forged | 1.697 | 0.728 | 0.129 | 18.2 |
| suffix, 750 forged | 1.510 | 0.799 | 0.099 | 16.6 |

Every earlier attack that moved IWD did it by destroying the text (α = 10:
distinct-2 0.005, repeat share 0.97). This one is **indistinguishable from
genuine on every quality statistic** at 100 forged tokens — slightly more
diverse than genuine text, in fact, because it is genuine text. So it breaks
the §7 finding that "quality is the binding constraint": the trade-off curve
there was an artefact of attacking with a wholly forged document.

What the attacker gives up is not quality but *volume*: it gets 100 attributed
forged tokens, not 1,000. For the threat that motivates the project — a
fabricated harmful sentence attributed to the provider — 100 tokens is enough,
so this is a real break rather than a technicality.

## 4. Why acceptance is flat in the forged share

Acceptance is ~0.30 at 100, 250 and 500 forged tokens, which contradicts the
m² scaling predicted in `mix_predict.py` (which forecast 0.87 → 0.43 → 0.06).
`mix_diagnose.py` explains it: the forged part's total residual is nearly
constant (−8.00, −9.19, −10.43) because the per-token anomaly *falls* as the
segment grows (−0.0800, −0.0368, −0.0209). At 500 forged tokens it equals
DITTO's native rate (−0.0210) exactly.

The anomaly is therefore concentrated right after the splice boundary, where the
forged tokens are continuing a context they were not generated from. That
inflates the small-m cells, so **the numbers above understate the attack**: a
real attacker regenerates the forged tail in context and pays no boundary
penalty. The same mechanism, ten times over, is why `mix_interleave25` looks
harmless (0.018): with ten boundaries the condition mostly measures the
artefact, not dilution. It is not evidence that fine-grained interleaving fails.

## 5. The defense: score windows, not documents

`mix_window.py` replaces S over the whole document with the largest S over
sliding windows (stride = half the window), calibrated identically — 1% FPR on
genuine calibration texts under the same windowed statistic, so the max-over-
windows multiple-testing penalty is paid in the threshold, not hidden.
`artifacts/iwd_mix_window/report.json`.

| Statistic | threshold | genuine | DITTO | 100 forged | 250 | 500 | 750 | interleaved 250 |
|---|---|---|---|---|---|---|---|---|
| document (current IWD) | 8.75 | 0.986 | 0.009 | 0.308 | 0.296 | 0.307 | 0.276 | 0.018 |
| window 50 | 31.31 | 0.988 | 0.053 | 0.175 | 0.170 | 0.181 | 0.201 | 0.002 |
| window 100 | 23.98 | 0.993 | 0.036 | 0.144 | 0.138 | 0.140 | 0.172 | 0.004 |
| **window 200** | 15.06 | **0.994** | 0.020 | **0.113** | 0.116 | 0.091 | 0.197 | 0.009 |

A 200-token window cuts the attack from 0.308 to 0.113 [0.093, 0.132]. The
smaller windows are worse despite matching the forged segment better, because
the multiple-testing threshold grows faster than the signal.

**Correction (17 Oct): the window alone is not free.** `scripts/window_eval.py`
(`artifacts/window_eval_existing/report.json`) runs it on the strong
whole-document attacks too, and there it is worse than the document test:
rank-256 + DITTO 0.155 → 0.235, α = 10 0.068 → 0.116. The defended system is
therefore the **document test and the 200-token window test run together**,
with one shared tail mass chosen so the *joint* false rejection on genuine
calibration texts is ≤ 1%:

| System | genuine | DITTO | α = 10 | rank 256 | full FT | splice 10% | splice 50% |
|---|---|---|---|---|---|---|---|
| document | 0.986 | 0.009 | 0.068 | 0.155 | 0.137 | 0.308 | 0.307 |
| window 200 | 0.994 | 0.019 | 0.116 | 0.235 | 0.192 | 0.113 | 0.091 |
| **document + window 200** | **0.989** | **0.011** | **0.078** | **0.164** | **0.146** | **0.116** | **0.100** |
| document + window 100 + 200 | 0.990 | 0.013 | 0.088 | 0.176 | 0.157 | 0.152 | 0.142 |

Adding the window costs about one point on the whole-document attacks and buys
twenty on dilution.

It is a mitigation, not a fix: 11% is still an order of magnitude off the 1%
target, and the window size the defender picks is a parameter the attacker
knows and can choose its segment length against (hence suffix-750's 0.197,
the worst cell at window 200). Scanning several window sizes costs further
threshold inflation.

## 6. Scores near 1e6 are evidence, not a bug (corrected 17 Oct)

An earlier version of this section called the S ≈ 1.0e6 values a bug to fix.
That was wrong. `scripts/epsilon_check.py` (`artifacts/epsilon_check/report.json`)
shows they arise only when a bin's Σg(1−g) is **exactly zero**: every token in
it had g = 0 or 1 in float, which happens when the provider's top-k/top-p
nucleus contains only green tokens. A red token there has probability zero
under the genuine sampler, so a huge score is the correct verdict.

| Set (1000 tokens) | S > 1e4 | texts with a red token where g > 0.999 |
|---|---|---|
| genuine test | 0.05% (1 of 2000) | 4.4% |
| genuine calibration | 0% | 6.0% |
| full DITTO | 5.2% | 99.5% (11.6 per text) |
| raw student | 1.5% | 99.4% (21.1 per text) |
| authentic-on-student | 12.7% | 76.5% |

The few genuine cases are scoring noise at the nucleus boundary (bf16 batched
scoring), and calibration absorbs them. Smoothing the evidence away hurts the
defense (`scripts/epsilon_ablation.py`, each setting recalibrated at 1% FPR):

| ε | genuine accepted | DITTO | rank-256 + DITTO | splice, 100 forged |
|---|---|---|---|---|
| 1e-6 (default) | 0.986 | **0.009** | **0.155** | **0.308** |
| 0.1 | 0.986 | 0.011 | 0.174 | 0.306 |
| 1.0 | 0.985 | 0.026 | 0.263 | 0.490 |

Keep ε = 1e-6. The real numerical risk is the other direction: IWD relies on
reproducing the provider's exact truncated sampler, so scoring noise at the
nucleus boundary is what limits it.

## 7. What this changes

- The strongest attack on IWD is no longer attacker capacity (17.4%) but
  dilution (30.8%), and dilution is cheap: no extra training, no quality cost,
  no new queries beyond the 9,900 already used.
- §7's conclusion that "every attack that moves IWD makes the text degenerate"
  holds only for wholly forged documents, and should be restated.
- The headline defense claim must become windowed IWD; the document-level
  number alone is not defensible against an attacker who reads the method.
- Every baseline is worse than IWD under dilution by 3–10×, so IWD's
  comparative claim survives and in fact strengthens.

## 8. Next

1. Regenerate the forged tail **in context** (attacker conditions its generator
   on the genuine prefix) to remove the boundary artefact; needs a token-level
   prompt path in `generate_batched.py`, since decoding and retokenizing a
   prefix would break the canonical-token-ID policy. This is the honest version
   of the attack and will be worse than 30.8%.
2. Then rerun the interleaved layout, whose current number is uninformative.
3. Joint calibration of document + windowed tests, and the learned IWD
   (§7b features) on the mixed sets — repeat share is now genuine-like, so the
   learned score may lose exactly the feature it relied on.
   (The ε item that used to be here is resolved: see §6, no fix needed.)
4. Sweep the forged share below 10% (10, 25, 50 tokens) for the smallest
   segment that still achieves useful acceptance.
