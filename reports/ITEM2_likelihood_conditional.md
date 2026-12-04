# Item 2: two-sided likelihood baseline and the conditional view (2026-10-24)

Mid-point to-do item 2. Script: `scripts/likelihood_conditional.py` (tables:
`scripts/likelihood_conditional_tables.py`). Outputs: `artifacts/likelihood_two_sided/report.json`
(all numbers, prompt-level bootstrap with 200 draws for IWD and the two-sided likelihood),
`artifacts/likelihood_two_sided/tables.md` (every set and length), and
`artifacts/conditional_view/report.json` (one row per scheme, set and length).

All statistics are recomputed from the saved teacher features with one code path, using
the same calibration sets, entropy bins and threshold rule as the script behind each
published number. They reproduce the existing reports exactly:
- **KGW (C4):** DITTO end-to-end 0.9% at 1000 tokens. Table 2 of the mid-point (conditional TPR, IWD 90.0/97.9/98.5/98.9/99.1) reproduces to the digit.
- **Other attacks:** rank 256 15.5%, full FT 13.7%, CDG-KD 0.5%, 100-token dilution 65.9%.
- **Other schemes:** SynthID 8.2%, DualGuard 10.2%, contrastive 34.0%.

**Two-sided likelihood.** The second stage rejects if a text's mean teacher log-prob lies
outside the central 99% of genuine calibration texts that pass Stage 1 (0.5% per tail). The
existing likelihood baseline is one-sided: it only rejects text the teacher finds unlikely.

## 1. End to end: share of forged texts accepted (%), 1000 tokens (contrastive: full paraphrase)

| Scheme / set | Stage 1 | Likelihood, one-sided | **Likelihood, two-sided** [95% CI] | IWD [95% CI] |
|---|---|---|---|---|
| KGW: DITTO | 91.6 | 91.6 | 90.1 [88.9, 91.4] | 0.9 [0.5, 1.2] |
| KGW: raw student | 34.2 | 34.2 | 30.0 [28.1, 32.0] | 0.1 [0.0, 0.2] |
| KGW: rank 256 + DITTO | 99.0 | 99.0 | 96.0 [94.7, 97.0] | 15.5 [13.5, 18.2] |
| KGW: full FT + DITTO | 98.2 | 98.2 | 94.7 [93.1, 96.3] | 13.7 [11.9, 15.9] |
| KGW: α = 10 | 81.4 | 81.4 | 78.4 [76.0, 80.8] | 6.8 [5.3, 8.5] |
| KGW: CDG-KD | 43.3 | 43.3 | 35.4 [32.6, 38.7] | 0.5 [0.1, 0.8] |
| KGW: adaptive (no-repeat / penalty), 4 sets | 99.6–100 | 0.0–0.6 | 0.0–0.7 | 0.0 |
| KGW: dilution, 100 forged at end | 100.0 | 97.0 | 98.6 [97.9, 99.3] | 65.9 [63.2, 68.8] |
| KGW: dilution, 100 forged at start | 96.4 | 96.0 | 95.0 [93.5, 96.4] | 1.5 [0.9, 2.2] |
| KGW: 1B model with true key (control c) | 99.9 | 96.8 | 97.9 [97.3, 98.6] | 69.0 [66.6, 70.9] |
| SynthID: DITTO | 76.1 | 76.1 | 75.1 [72.1, 77.6] | 8.2 [6.6, 9.7] |
| DualGuard: DITTO | 88.7 | 88.7 | 81.5 [78.7, 83.7] | 10.2 [8.4, 11.9] |
| Contrastive: DITTO | 91.0 | 90.6 | **58.0** [54.4, 62.2] | 34.0 [30.2, 37.2] |

Genuine texts kept at 1000 tokens: KGW 98.7% (two-sided) vs 98.6% (IWD), SynthID 89.6 vs 89.8,
DualGuard 98.6 vs 97.8, contrastive 91.4 vs 92.0.

## 2. Conditional view at 1000 tokens: TPR % / AUROC among texts that pass Stage 1

| Scheme / set | Detector z (recal.) | Repeat-aware | Likelihood 1-sided | Likelihood 2-sided | **IWD** |
|---|---|---|---|---|---|
| KGW: DITTO | 36.1 / 0.795 | 90.7 / 0.993 | 0.0 / 0.140 | 1.6 / 0.752 | **99.1 / 0.997** |
| KGW: raw student | 92.8 / 0.990 | 100.0 / 1.000 | 0.0 / 0.077 | 12.1 / 0.864 | 99.7 / 0.998 |
| KGW: rank 256 + DITTO | 6.1 / 0.403 | 55.5 / 0.975 | 0.0 / 0.118 | 3.0 / 0.791 | **84.3** / 0.953 |
| KGW: full FT + DITTO | 8.3 / 0.442 | 57.6 / **0.976** | 0.0 / 0.122 | 3.6 / 0.783 | **86.1** / 0.952 |
| KGW: α = 10 | 27.5 / 0.652 | **94.8 / 0.995** | 0.0 / 0.072 | 3.7 / 0.875 | 91.6 / 0.970 |
| KGW: CDG-KD | 84.8 / 0.965 | **99.8** / 0.999 | 0.0 / 0.046 | 18.2 / 0.922 | 98.9 / 0.998 |
| KGW: rank 256, no-repeat 4-gram | 0.2 / 0.332 | 0.3 / 0.636 | 100.0 / 1.000 | 100.0 / 0.999 | 100.0 / 1.000 |
| KGW: rank 256, penalty 1.2 | 0.2 / 0.702 | 0.0 / 0.071 | 99.4 / 0.999 | 99.3 / 0.996 | 100.0 / 1.000 |
| KGW: dilution, 100 at end | 1.4 / 0.525 | 1.9 / 0.506 | 3.0 / 0.562 | 1.4 / 0.481 | **34.1 / 0.733** |
| KGW: dilution, 100 at start | 12.1 / 0.564 | 44.0 / 0.872 | 0.4 / 0.303 | 1.5 / 0.606 | **98.4 / 0.996** |
| KGW: 1B with true key (control c) | 0.9 / 0.400 | 3.2 / 0.617 | 3.0 / 0.464 | 2.0 / 0.538 | 30.9 / 0.748 |
| SynthID: DITTO | 1.2 / 0.386 | 31.1 / 0.948 | 0.0 / 0.269 | 1.3 / 0.523 | **89.2 / 0.969** |
| SynthID: dilution, 100 at end | 1.5 / 0.506 | 0.5 / 0.506 | 4.8 / 0.595 | 2.7 / 0.534 | **60.6 / 0.803** |
| SynthID: 1B with true key | 0.5 / 0.380 | 1.2 / 0.530 | 4.0 / 0.480 | 3.5 / 0.515 | 62.6 / 0.883 |
| DualGuard: DITTO | 3.8 / 0.622 | 86.1 / **0.993** | 0.0 / 0.091 | 8.1 / 0.833 | **88.5** / 0.958 |
| DualGuard: dilution, 100 at end | 0.3 / 0.522 | 1.3 / 0.498 | 1.0 / 0.561 | 0.4 / 0.504 | **27.3 / 0.681** |
| DualGuard: 1B with true key | 0.4 / 0.347 | 2.2 / 0.618 | 1.2 / 0.440 | 0.8 / 0.501 | 30.6 / 0.755 |
| Contrastive: DITTO | 4.8 / 0.875 | – | 0.4 / 0.070 | 36.3 / 0.916 | **62.6 / 0.918** |
| Contrastive: raw student | 29.4 / 0.980 | – | 0.0 / 0.253 | 1.2 / 0.646 | 99.4 / 1.000 |
| Contrastive: 1B with true key | 0.9 / 0.466 | – | 68.9 / 0.940 | 65.9 / 0.934 | 10.5 / 0.665 |

Conditional false rejection of genuine passers at 1000 tokens: IWD 1.3% (KGW), 1.1% (SynthID),
1.7% (DualGuard), 0.4% (contrastive); two-sided likelihood 1.2, 1.3, 0.9, 1.1%. All lengths
(50–1000 tokens) are in `artifacts/likelihood_two_sided/tables.md`. For the two-sided
likelihood, AUROC uses |F(x) − 1/2|, where F is the genuine calibration CDF. Repeat-aware is
not defined for the contrastive scheme, whose detector only scores gated tokens.

## Takeaways

- **The two-sided likelihood test fixes the baseline's direction but not its power on KGW.**
  - On DITTO at 1000 tokens its conditional AUROC rises from 0.14 to 0.75, but it rejects only 1.6% of passers.
  - Genuine 1000-token answers loop as well. Their mean log-prob reaches −0.07 nats per token (perplexity 1.07), so the genuine interval's upper end already covers almost every looping forgery.
  - End to end it accepts 90% of DITTO forgeries, against IWD's 0.9%.
- **It helps most on the contrastive watermark.** There the genuine paraphrases are short and do not loop: it cuts DITTO from 90.6% to 58.0%. IWD still does better (34.0%), and the repetition cut does better still (0.4%, WEEK6 §9).
- **The two-sided test adds nothing where the second stage already works.**
  - Adaptive attacks that suppress loops make text the teacher finds unlikely, so the one-sided test already rejects 99–100%. IWD does too.
  - Dilution keeps the document's average likelihood genuine, so both likelihood tests accept about 98%.
- **The conditional view confirms the pattern of Table 2 for every attack and scheme.**
  - On injected forgeries, the recalibrated detector z carries little information once Stage 1 has passed (AUROC 0.33–0.88). Only the weakly watermarked raw students and CDG-KD are separated by it (0.97–0.99).
  - IWD has the highest TPR at the 1% operating point on DITTO under every scheme, on capacity attacks, on dilution, and on SynthID/DualGuard/contrastive.
  - Repeat-aware KGW beats it on three sets, each of which loops heavily: α = 10 (94.8 vs 91.6%), CDG-KD (99.8 vs 98.9%) and the raw student (100 vs 99.7%).
  - Repeat-aware also ranks better on capacity attacks and DualGuard DITTO (AUROC 0.975–0.993 vs 0.95–0.96), but rejects far fewer at 1% (55.5% vs 84.3% on rank 256).
- **The likelihood tests reject more of control (c) than IWD only on the contrastive scheme** (66–69% vs 10.5%). On KGW, SynthID and DualGuard at 1000 tokens, IWD rejects 31–63% of control (c) and the likelihood tests reject 1–4%. IWD tests the provider's sampler, not the key (as in WEEK6 §6/§9/§10). At 50–200 tokens the likelihood tests do reject more of control (c) on KGW (19–30% vs 9–16%).

## Deviations and notes

- Bootstrap draws are 200 (iwd_eval used 200–1000), and CIs are only given for IWD and the two-sided likelihood.
- Thresholds follow each scheme's original script: the conservative order statistic for KGW (iwd_eval.py), `np.quantile(method="higher")` for SynthID, DualGuard and contrastive. This is so that published numbers reproduce.
- The dilution sets are evaluated at 1000 tokens only, since a shorter cut would remove the forged part.
- `artifacts/iwd_dualguard/report.json` labels its first stage "SynthID mean-score z > 4". This is the old label bug noted in WEEK6 §10; the numbers are DualGuard's.
