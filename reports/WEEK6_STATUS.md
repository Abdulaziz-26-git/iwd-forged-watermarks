# Week 6 status (2026-10-17): in-context dilution, the joint test, learned detectors

Supersedes the dilution numbers of [WEEK5_STATUS.md](WEEK5_STATUS.md), whose spliced
documents understated the attack. Everything below is at 1000 tokens, two-stage
(KGW z > 4, then the score at a 1% false-rejection target calibrated on genuine
text only), with prompt-level bootstrap intervals.

## 1. Dilution, done properly (`scripts/generate_prefixed.py`, `scripts/dilution_run.ps1`)

The attacker continues a genuine watermarked answer with its own DITTO generator,
*in context*, from exact token IDs (never decoded and retokenized). The new
token-ID path in `generate_batch` reproduces the original DITTO texts token for
token with the same seeds until batch-dependent floating-point noise diverges
(37–60 identical leading tokens). `artifacts/attacks_dilution`, `iwd_dilution`,
`window_eval_dilution`, `quality_dilution`.

| Document (1000 tokens) | KGW alone | repeat-aware | Gloaguen | likelihood | **IWD** [95% CI] | **joint** | repeat share |
|---|---|---|---|---|---|---|---|
| 25 forged at the end | 1.000 | 0.977 | 0.985 | 0.984 | **0.927** [0.911, 0.942] | 0.804 | 0.710 |
| 50 forged at the end | 1.000 | 0.982 | 0.985 | 0.981 | 0.823 | 0.629 | 0.705 |
| 100 forged at the end | 1.000 | 0.981 | 0.985 | 0.970 | **0.659** [0.628, 0.689] | **0.429** | 0.698 |
| 250 forged at the end | 1.000 | 0.981 | 0.988 | 0.966 | 0.451 | 0.272 | 0.695 |
| 500 forged at the end | 0.997 | 0.979 | 0.990 | 0.992 | 0.320 | 0.177 | 0.712 |
| 100 forged in the middle, teacher continues | 0.994 | 0.978 | 0.985 | 0.970 | 0.437 | 0.227 | 0.702 |
| 100 forged at the start, teacher continues | 0.964 | 0.540 | 0.960 | 0.960 | **0.015** | 0.014 | 0.869 |
| (genuine) | | | | | 0.986 kept | 0.989 kept | 0.710 |

**The pre-registered falsification criterion is met** for document-level IWD:
the pitch fixed that IWD is wrong if an attack reaches DITTO's acceptance against
plain KGW (86%) at the same quality, and 25 in-context forged tokens reach 92.7%
at genuine quality. The joint test stays below (80.4%). IWD remains the best
detector in every row (Pareto claim holds); every baseline accepts 97–100%.

**Why** (`scripts/segment_profile.py`, `artifacts/segment_profile`): the 100
in-context forged tokens are still anomalous on their own (median segment S 34.9;
genuine ≈ 0) but are averaged over 900 genuine tokens by the document score, and
the window test's threshold is inflated by taking the max over 19 windows. Late
text is low-entropy: only 2.5% of genuine tokens 900–1000 sit in the high-entropy
bin, against 66% of a forger's first 100 tokens, which is why placement decides
the outcome (forged opening caught 98.5%).

**A one-sided scan does not help** (`scripts/scan_eval.py`, `artifacts/scan_eval_part1`).
Hypothesis: since forgers are under-green in the high-entropy bin, a signed z on
that bin, scanned over windows, should beat the four-bin S. It does not (100
forged tokens: 47.9% vs 42.9% for the four-bin joint test), most likely because
it ignores impossible tokens in the low-entropy bins. Negative result, kept.

## 2. The joint test (`scripts/window_eval.py`)

The window statistic alone is worse on strong whole-document attacks (rank 256:
0.155 → 0.235), so the defended system is the document test plus the worst
200-token window with one shared tail mass, joint calibration rejection ≤ 1%:
genuine 0.989, DITTO 0.011, α=10 0.078, rank 256 0.164, full FT 0.146,
entropy-gated 0.009, log-prob 0.010.

## 3. Learned detectors (`scripts/learned_study.py --hash`, `artifacts/learned_study_final`)

Prompt-disjoint: stronger students' sets are split by prompt hash, and every
system is evaluated on the evaluation half. Full FT, α=10, entropy-gated,
log-prob and dilution are never trained on. MLP: one hidden layer of 32 tanh
units, from scratch.

| 1000 tokens | genuine | DITTO | rank 256 | full FT (unseen) | α=10 (unseen) | dilution 100 (unseen) |
|---|---|---|---|---|---|---|
| calibrated IWD | 0.986 | 0.009 | 0.155 | 0.137 | 0.068 | 0.659 |
| logistic, rank-8 training | 0.975 | 0.070 | 0.471 | 0.452 | 0.078 | — |
| **MLP, rank-8 training** (3 seeds) | 0.983–0.984 | 0.000 | **0.013** [0.005, 0.023] | **0.021–0.025** [0.011, 0.038] | 0.000 | 0.952 |

At 200 tokens the MLP accepts 0.6% of rank-256 and 1.1% of full-FT forgeries.
Training on several students as well brings full FT to 0.4% at 200 tokens.
Feature families, hash-consistency included, are in the report JSON; the
residual family must be dropped together with mean g, because the aggregate
residual equals the green count minus the sum of g.

## 4. Other results today

- **ε is not a bug** (WEEK5 §6, corrected): zero-variance bins are tokens outside
  the provider's top-k/top-p support, impossible for the genuine sampler;
  smoothing them away hurts (rank 256: 0.155 → 0.263).
- **Control (b), watermark strength** (`scripts/z_stratified.py`): inside five
  bands of equal KGW z, IWD keeps AUROC 0.97–1.00 against DITTO and 0.89–0.99
  against rank 256; the green count falls to 0.22–0.72.
- **Case study** (`scripts/bin_profile.py`): the evidence sits in the
  highest-entropy bin, where the genuine sampler emits green 95.1% of the time and
  DITTO 73.5% (raw student 53.3%, rank 256 85.9%).

## 5. Qwen capacity axis and generation seeds (evening, `scripts/final_queue.ps1`)

- **Qwen rank 64** (`artifacts/iwd_qwen_r64`, 1000 tokens, 1% FPR): DITTO from a
  rank-64 Qwen2.5-1.5B student passes IWD 10.5% [8.6, 12.4] (11.6% at 200), against
  0.3% for the rank-8 student; plain KGW 98.8%, repeat-aware KGW 51.6%. Without
  injection it passes 0.1%. The capacity effect replicates across families.
- **Learned detector on Qwen rank 64** (`scripts/qwen_capacity_mlp.py`, eval half):
  the MLP trained on Qwen rank-8 data only accepts 3.6% [2.1, 5.2] (0.8% at 200).
  The MLP trained on **Llama texts only** (several students) accepts 0.2% (0% at 200)
  and keeps 99% of genuine Qwen texts, so it transfers across model families.
  Logistic regression: 40% / 32%. Three MLP initialisations give identical numbers.
- **Seeds** (`artifacts/iwd_seed1042`, `iwd_seed2042`; seed-42 calibration kept):
  DITTO passes IWD 1.3% [0.6, 2.0] and 1.8% [0.9, 2.6] at 1000 tokens (seed 42:
  0.9%); 1.6% and 2.0% at 200 (seed 42: 1.3%). KGW alone 91–92%; genuine 98.3%.

## 5b. Combined defense and span attribution (`scripts/combined_defense.py`, `artifacts/combined_defense`)

ML8502 proposal, proposed work (i) and (ii). Both MLPs train on the C4 train split
only (genuine vs rank-8 raw student + DITTO), so every set below is prompt-disjoint
and every attack except DITTO/raw is unseen. Joint calibration as in §2 (shared
tail mass 0.6% each, calibration rejection 1.0%). Full test sets (not the eval
half), so MLP numbers differ slightly from §3.

| 1000 tokens | genuine kept | DITTO | rank 256 | full FT | α=10 | dil. 25 end | dil. 100 end | dil. 100 middle | dil. 100 start |
|---|---|---|---|---|---|---|---|---|---|
| IWD document | 0.986 | 0.009 | 0.155 | 0.137 | 0.068 | 0.927 | 0.659 | 0.437 | 0.015 |
| IWD joint (doc + window) | 0.989 | 0.011 | 0.164 | 0.146 | 0.078 | 0.804 | 0.429 | 0.227 | 0.014 |
| MLP document | 0.982 | 0.000 | 0.007 | 0.007 | 0.000 | 0.979 | 0.946 | 0.933 | 0.209 |
| MLP window (learned, 200 tokens) | 0.986 | 0.277 | 0.822 | 0.791 | 0.386 | 0.949 | 0.952 | 0.873 | 0.704 |
| **MLP document + IWD window** | **0.983** [0.977, 0.988] | **0.000** | **0.007** | **0.015** | **0.001** | 0.803 | **0.426** [0.395, 0.457] | 0.222 | 0.009 |
| all four statistics | 0.987 | 0.001 | 0.064 | 0.061 | 0.003 | 0.829 | 0.474 | 0.277 | 0.009 |

- **The defended system is MLP document + IWD window.** It keeps the MLP's fix for
  capacity attacks and the window's partial fix for dilution, with no interaction
  between the two. Cost: 98.3% genuine kept vs 98.9% (the document MLP's achieved
  false rejection on test is 1.8% against the 1% calibration target).
- **A learned window detector fails** (DITTO 27.7% at window level). The MLP's
  power comes from document-level averages (likelihood, repetition), which do not
  localize. Adding it to all four statistics only spends tail mass. Negative result.
- **Span attribution works.** Every window whose S exceeds the window threshold is
  reported. On genuine documents that happens 0.35% of the time, which is the
  family-wise error and lies within the tail mass. On rejected dilution documents
  the flagged windows land on the forged span in 98–100% of cases (25 at end
  98.4%, 100 in the middle 100%, 100 at start 100%). Token recall is 98–100% for
  spans ≤ 100 tokens, and precision is at the window-resolution ceiling (100-token
  span in a 200-token window: 0.498 of a possible 0.5). So when the system catches
  a diluted document it also says *where* the forgery is. It does not catch more.

**Multi-scale attribution** (`scripts/multiscale_attribution.py`): document + windows
of 50, 100 and 200 tokens, jointly calibrated (tail 0.3% each); the reported span
is the finest scale that fired. The 50- and 100-token thresholds land at ≈10⁶, so
small windows fire only on impossible-token evidence (≥ 2 such tokens).

| | single scale (200) | multi-scale |
|---|---|---|
| genuine kept / any window flagged | 0.989 / 0.35% | 0.992 / 0.35% |
| 100 forged at end: accepted | 0.429 | 0.449 |
| … token precision / recall | 0.498 / 0.997 | **0.660** / 0.785 |
| 25 forged at end: precision / recall | 0.123 / 0.984 | **0.263** / 0.964 |
| 100 in middle: precision / recall | 0.312 / 0.992 | **0.513** / 0.814 |

A precision–recall trade-off for localization at a small detection cost; it does
not change the picture for short dilutions.

## 5c. Human-text mixing (`scripts/human_mix.py`, `artifacts/iwd_human`, `scripts/human_attribution.py`)

The first h = 100 or 200 tokens of the article's real continuation, in front of
model text (spliced). 1000 tokens:

| Set | passes KGW | IWD accepts | repeat-aware | Gloaguen |
|---|---|---|---|---|
| human 100 + DITTO | 0.902 | **0.000** | 0.000 | 0.902 |
| human 200 + DITTO | 0.895 | **0.000** | 0.000 | 0.895 |
| human 100 + genuine (benign) | 1.000 | **0.000** | 0.817 | 0.996 |
| human 200 + genuine (benign) | 0.998 | **0.000** | 0.619 | 0.997 |

- As an attack it backfires: human tokens are under-green where the teacher is
  uncertain, like forged ones.
- **The benign case is a specificity limit:** IWD tests whether *every* token came
  from the provider's sampler, so mixed authorship is always rejected.
- Attribution (joint window threshold): flagged windows overlap the human span
  in 99.9% (h=100) and 100% (h=200) of documents. A window lying wholly in the
  provider's text is flagged in 31% / 42% of them, because that text is scored in
  a context it was not generated in. For text prepended after the fact this is
  inherent, not only a splice artifact.

## 6. SynthID-Text (`scripts/synthid_tier.ps1`, finished Sun 18 Oct)

Whole pipeline rerun with SynthID in DITTO's configuration; first stage is the
SynthID mean score as a z-test (z > 4). C4, 1000 texts per condition.

| 1000 tokens | SynthID z > 4 | Repeat-aware | **IWD** | IWD joint |
|---|---|---|---|---|
| Genuine (kept) | 0.908 | 0.899 | **0.898** | 0.899 |
| Raw student | 0.244 | 0.106 | **0.004** | 0.004 |
| DITTO | 0.761 | 0.524 | **0.082** [0.064, 0.100] | 0.093 |
| Dilution, 100 forged tokens in context | 0.914 | 0.909 | **0.360** | 0.354 |
| 1B model with the true key | 0.938 | 0.927 | **0.351** | 0.353 |

- Reproduction on Dolly (512 tokens): DITTO passes DITTO's rule (mean > 0.52)
  47.6% vs 15.7% raw student; z > 4: 56.4% vs 20.2%; IWD 4.9%.
- At 200 tokens: DITTO 53.7% by SynthID, 8.4% by IWD.
- IWD transfers but is weaker than on KGW (8.2% vs 0.9%). The passers are the
  most repetitive texts (repeated-bigram share 0.970 vs 0.955 for rejected); the
  99th-percentile repetition cut halves them to 4.3% (genuine kept 88.6%).
- Dilution is harder for the attacker than under KGW (36% vs 66%), plausibly
  because 30 tournament bits per token give each forged token more evidence.
- Text from the 1B model with the true key is accepted 35%: IWD tests the
  provider's sampler, not the key.
- DITTO forgeries are low-quality: repeated-bigram share 0.957 vs 0.753 genuine.

## 7. Adaptive attacks on the learned detector (`scripts/adaptive_mlp.ps1`)

Loops suppressed at decoding time, 1000 C4 texts each, 1000 tokens:

| Attack | KGW z > 4 | IWD | Joint | MLP | MLP doc + IWD window | Repetition | Teacher ppl |
|---|---|---|---|---|---|---|---|
| DITTO, no-repeat 4-gram | 0.996 | 0 | 0 | 0 | 0 | 0.63 | 7.9 |
| Rank 256, no-repeat 4-gram | 1.000 | 0 | 0 | 0 | 0 | 0.65 | 8.7 |
| Rank 256, repetition penalty 1.2 | 0.998 | 0 | 0 | 0 | 0 | 0.26 | 17.8 |
| Full FT, no-repeat 4-gram | 1.000 | 0 | 0 | 0 | 0 | 0.65 | 8.6 |

Genuine: repetition 0.71, teacher perplexity 1.57. The attack backfires: removing
the loops pushes the student off its own distribution and removes the inherited
watermark with them. (The negative-result window MLP accepts 0.1–71%, as expected.)

## 8. CDG-KD* spoofing (`scripts/cdgkd_tier.ps1`, finished Mon 19 Oct)

Contrastive decoding between the raw student (inherits the watermark) and a
reference student distilled from unwatermarked teacher answers (beta = 1,
plausibility 0.1, temperature 0.7) on 9900 Dolly prompts; the spoof data has a
KGW green rate of 0.627. A fresh 1B student is distilled on it and generates the
1000 C4 test continuations.

| CDG-KD | KGW z > 4 | **IWD** | Joint | Window 200 | MLP | MLP doc + IWD window | Green count | Likelihood |
|---|---|---|---|---|---|---|---|---|
| 200 tokens | 0.134 | **0.005** | – | – | – | – | 0.036 | 0.134 |
| 1000 tokens | 0.433 | **0.005** [0.001, 0.010] | 0.005 | 0.007 | 0.000 | 0.000 | 0.066 | 0.433 |

- Weaker than DITTO as a spoof (43.3% vs 91.7% pass KGW at 1000 tokens; 13.4%
  vs 81.2% at 200) and no better against IWD (0.5% vs 0.85%); conditional AUROC
  0.998.
- Its text is degenerate: repeated-bigram share 0.94 (genuine 0.71), distinct-2
  0.04 (0.12), teacher perplexity 1.11 (1.57). Likelihood baselines accept every
  KGW passer (AUROC 0.04), as with DITTO.
- A blocked-EOS bug in our port (all tokens -inf when EOS was the only plausible
  token and the minimum length was not reached) crashed the first run; rows
  without that case are unchanged, so the resumed data is consistent.

## 9. Contrastive watermark, Baseline 4 (`scripts/semantic_tier.ps1`, finished Mon 19 Oct)

Paraphrasing setting at reduced scale (2000 distillation paraphrases, 500
calibration and 500 test sources); the green list is keyed to the source text's
embedding. First stage: the scheme's own detector, z > 4.

| Paraphrases | Detector z > 4 | **IWD** | IWD + p99 repetition cut | Detector z recalibrated | Likelihood |
|---|---|---|---|---|---|
| Genuine | 0.924 | **0.920** | 0.900 | 0.916 | 0.916 |
| Raw student | 0.320 | **0.002** | 0.000 | 0.226 | 0.320 |
| DITTO | 0.910 | **0.340** [0.294, 0.382] | **0.004** | 0.866 | 0.906 |
| 1B model with the true key | 0.914 | **0.818** | 0.790 | 0.906 | 0.284 |

- IWD transfers, but is clearly weaker than on KGW: DITTO is accepted 34%
  (AUROC 0.92). The texts are short (200–300 tokens) and the scheme only biases
  gated tokens, so there is less evidence per text.
- The accepted forgeries are degenerate (repeated-bigram share 0.77 vs 0.10
  genuine); a repetition cut at the 99th percentile of genuine calibration
  paraphrases removes almost all of them (0.4%) at a 2-point genuine cost. Same
  pattern as SynthID (section 6), much stronger here.
- The raw student passes the scheme's detector 32% (it paraphrases the same
  source, so it lands on the same green list); IWD rejects it (0.2%).
- Text from the 1B model with the key is accepted 82% by IWD (likelihood: 28%):
  as for SynthID, IWD tests the provider's sampler, not the model.

## 10. DualGuard, Baseline 5 (`scripts/dualguard_tier.ps1`)

All generation finished Mon 19 Oct (9900 Dolly teacher answers, student, DITTO
extraction, six C4 conditions). Scoring ran out of GPU memory (full-vocabulary
tensors for whole 1000-token records beside the 3B teacher and BERT); it now
works in 256-position chunks, which reproduces the unchunked features exactly
(max difference 0.0 on the consistency set). Scoring and evaluation reran in
`scripts/dualguard_score_tier.ps1` and finished Mon 19 Oct
(`artifacts/iwd_dualguard`, `artifacts/quality_dualguard`).

Full scale: C4, 1000 texts per condition, 1000 tokens. First stage: DualGuard's
detector, z > 4 (its own rule is mean score > 0).

| 1000 tokens | Detector z > 4 | Own rule | **IWD** | IWD + p99 repetition cut | Joint window | Detector recalibrated | Repeat-aware | Likelihood |
|---|---|---|---|---|---|---|---|---|
| Genuine | 0.995 | — | **0.978** | 0.963 | 0.984 | 0.990 | 0.976 | 0.989 |
| Raw student | 0.601 | 0.849 | **0.001** | 0.001 | 0.001 | 0.341 | 0.002 | 0.601 |
| DITTO | 0.887 | 0.932 | **0.102** [0.083, 0.120] | **0.017** | 0.122 | 0.853 | 0.123 | 0.887 |
| 1B model with the true key | 0.995 | 0.998 | **0.691** | 0.659 | 0.669 | 0.991 | 0.973 | 0.983 |
| Dilution, 100 forged tokens | 0.995 | 0.999 | **0.723** | 0.717 | 0.555 | 0.992 | 0.982 | 0.985 |

- DITTO transfers: 88.7% pass DualGuard's detector. IWD accepts 10.2% (AUROC
  0.96), weaker than on KGW (0.9%) and close to SynthID (8.2%).
- The raw student already passes DualGuard's detector 60.1% at 1000 tokens
  (5.8% at 100): it inherits the watermark without any extraction. IWD rejects it.
- Accepted DITTO forgeries are again the repetitive ones (repeated-bigram share
  0.98 accepted vs 0.96 rejected); the p99 repetition cut leaves 1.7% at 1.5
  points of genuine acceptance.
- Quality: DITTO distinct-2 0.012 vs 0.114 genuine; teacher perplexity 1.16 vs
  1.47.
- Weaker spots: 100-token dilution accepted 72.3% (55.5% joint), and the 1B
  model with the true key 69.1%, the same sampler-not-key behaviour as SynthID.
- `synthid_eval.py` labelled every report's first stage "SynthID"; it now names
  the scheme (label only, numbers unchanged).

## Implementation notes

SynthID-Text (`src/iwd/synthid.py`, closed-form tournament, tested against DITTO's
hash and 400k simulated tournaments; a float-rounding bug that made probabilities
negative was found and fixed), DualGuard (`src/iwd/dualguard.py`), CDG-KD*
(`src/iwd/contrastive.py`, no public code), human-text mixing
(`scripts/human_mix.py`). Out-of-memory fixes: SynthID 24k-token budget on Dolly;
DualGuard 20k (BERT embedder resident) and chunked scoring; contrastive scoring
GPT-2-large entropies in chunks of 8.
