# Week 4 status (2026-10-10): full DITTO reproduced, first IWD numbers

## 1. Full DITTO (extraction + injection) reproduced

Pipeline: `scripts/ditto_extract.py` → `artifacts/ditto_ews_llama1b` (2.6 min), then
`generate_batched.py --ews ... --alpha 4.5 --temperature 0.7` with the base
Llama-3.2-1B-Instruct (M_O) as the attacker's generator → `artifacts/eval_llama1b_ditto`
(1,000 Dolly reserve prompts, 512 new tokens).

- Extracted signal: 2,068 one-token prefixes, 19,360 globally boosted tokens.
  61% of the local (prefix → token) entries are truly green under the secret key (chance: 50%).
- KGW acceptance (z > 4), Table 5 setting (Dolly CW, Llama-3.2-1B attacker):

| Condition | ours, first 200 tokens | ours, 512 tokens | paper |
|---|---|---|---|
| Raw student (distill only) | 0.163 | 0.378 | 0.44 |
| Full DITTO (α = 4.5) | **0.859** | 0.927 | **0.86** |
| Genuine teacher | 0.954 | 0.980 | – |

The full attack matches the paper at its 200-token length almost exactly.

Deviations from the released code (documented in `src/iwd/ditto.py`): correct
positions instead of left padding without position ids; no two-token part (in
the released code it is looked up under a different key format than it is
stored, so it never fires); token ids used directly (same tokenizer).

**Quality caveat.** DITTO's text loops: repeated-bigram share 0.88 (genuine 0.60,
raw student 0.76). A repeat-aware KGW (each (previous, token) pair counted once)
accepts 0.222 of DITTO texts at z > 4 versus 0.891 of genuine ones. This is now
a baseline that IWD must beat, and it shows the attack's quality cost.

## 2. First IWD numbers (`artifacts/iwd_first/report.json`)

Setting: genuine = watermarked Llama-3B; prompts split by hash into a
calibration half (entropy bin edges, 4 bins; 1% FPR thresholds on genuine
calibration texts that passed z > 4) and a test half (~500 prompts).
"Accept" = the two-stage system (KGW z > 4, then the score) accepts the text as genuine.

Full DITTO vs genuine:

| Tokens | IWD AUROC | spoof accepted: KGW only | spoof accepted: KGW → IWD | genuine accepted: KGW → IWD |
|---|---|---|---|---|
| 50 | 0.974 | 0.253 | 0.240 | 0.397 |
| 100 | 0.984 | 0.656 | 0.039 | 0.766 |
| 200 | 0.985 | 0.876 | **0.058** | 0.926 |
| 500 | 0.984 | 0.917 | 0.054 | 0.959 |

Raw student vs genuine: IWD AUROC 0.985–0.991 at every length; acceptance ≤ 0.014.

Teacher-likelihood baseline vs DITTO: AUROC 0.945 at 50 tokens, falling to 0.305 at
500 (DITTO's looping text becomes *more* likely under the teacher). Against the raw
student it is below 0.5 at every length.

At 50 tokens the first stage is the bottleneck: only 40% of genuine texts reach
z > 4, so IWD has little left to filter. The gap there is a first-stage problem,
not an IWD problem.

## 3. Controls: inheritance, or just "a different model"?

**(c) Authentic-on-student:** the untouched 1B model with the TRUE KGW watermark
(`artifacts/eval_llama1b_wm`), treated as the positive class against genuine 3B text:

| Tokens | IWD AUROC | accepted by KGW → IWD | (DITTO, for comparison) |
|---|---|---|---|
| 50 | 0.695 | 0.495 | 0.240 |
| 100 | 0.719 | 0.590 | 0.039 |
| 200 | 0.772 | 0.594 | 0.058 |
| 500 | 0.801 | 0.549 | 0.054 |

IWD partly reacts to generator mismatch (AUROC 0.77 at 200 tokens, not 0.5), as
the proposal anticipated, but far less than to inheritance (0.985). The extra
separation for DITTO and the raw student is the inheritance signal.

**(d) Separability without any watermark** (unwatermarked 3B vs unwatermarked 1B, AUROC):

| Tokens | IWD residual | teacher likelihood | green count |
|---|---|---|---|
| 50 | 0.553 | 0.845 | 0.511 |
| 200 | 0.525 | 0.843 | 0.515 |
| 500 | 0.477 | 0.762 | 0.522 |

Ordinary model differences carry the teacher-likelihood feature but not the
IWD residual: IWD's signal is specific to how the watermark was produced.

## 4. Repeat-aware KGW baseline (same harness, same 1% FPR calibration)

Second-stage score = KGW z with each (previous, token) pair counted once.

| Condition, tokens | IWD AUROC / spoof accepted | repeat-aware KGW AUROC / spoof accepted |
|---|---|---|
| DITTO, 100 | 0.984 / 0.039 | 0.827 / 0.580 |
| DITTO, 200 | 0.985 / 0.058 | 0.903 / 0.787 |
| DITTO, 500 | 0.984 / 0.054 | 0.931 / 0.849 |
| Raw student, 200 | 0.991 / 0.010 | 0.987 / 0.093 |
| Authentic-on-student, 200 | 0.772 / 0.594 | 0.483 / 0.926 |

The repeat-aware baseline ranks DITTO texts well, but at a 1% false-rejection
rate on genuine text it still accepts most of them; IWD accepts about 5%.

## 5. All detectors, all conditions (AUROC / spoof accepted by the two-stage system)

Second stage calibrated at 1% FPR on genuine calibration texts; test half of the prompts.
Gloaguen = the standard (non-reprompting) test of Gloaguen et al. (ICML 2025),
ported in `src/iwd/baselines.py`, per text, with unigram counts from one C4 shard (164M tokens).

| Condition @ 200 tokens | IWD | KGW z | repeat-aware KGW | Gloaguen | teacher likelihood |
|---|---|---|---|---|---|
| Full DITTO | **0.985 / 0.058** | 0.623 / 0.876 | 0.903 / 0.787 | 0.707 / 0.830 | 0.561 / 0.816 |
| Raw student (seed 42) | **0.991 / 0.010** | 0.955 / 0.137 | 0.987 / 0.093 | 0.464 / 0.149 | 0.236 / 0.149 |
| Held-out raw student (seed 43) | **0.991 / 0.006** | 0.961 / 0.135 | 0.988 / 0.097 | 0.433 / 0.170 | 0.233 / 0.170 |
| Authentic-on-student (control c) | 0.772 / 0.594 | 0.397 / 0.956 | 0.483 / 0.926 | 0.500 / 0.940 | 0.734 / 0.766 |

Full DITTO at 500 tokens: IWD 0.984 / 0.054; Gloaguen 0.685 / 0.909.

- The held-out student (`artifacts/student_llama1b_raw_seed43`, different LoRA seed)
  gives the same picture as the first one; IWD uses no student data, so this
  mainly confirms the result is not a property of one training run.
- Gloaguen's test is weak per text here (0.71 vs DITTO, about 0.45 vs the raw
  students). Their paper merges texts to a fixed token budget and targets
  watermark-stealing attackers; merging is a fairer comparison and is still to do.

## 6. Main result: the adapted C4 setting (`artifacts/iwd_c4/report.json`)

Setting as in the proposal: C4 RealNewsLike prompts (100-token prefixes; separate
test / calibration / train prompt splits), 1000 new tokens per text, truncated to
50–1000. Test: 2000 genuine (watermarked 3B), 2000 raw-student, 2000 full-DITTO
(α = 4.5), 2000 authentic-on-student; calibration: 1000 genuine texts on their own
prompts. 95% intervals from 1000 prompt-level bootstrap draws.

Spoofed texts accepted as genuine (two-stage system: KGW z > 4, then the score at 1% FPR):

| Tokens | DITTO, KGW alone | **DITTO, KGW → IWD** [95% CI] | raw student, KGW alone | raw student, KGW → IWD | genuine accepted, KGW → IWD |
|---|---|---|---|---|---|
| 50 | 0.165 | **0.017** [0.011, 0.022] | 0.001 | 0.000 | 0.848 |
| 100 | 0.546 | **0.011** [0.007, 0.017] | 0.012 | 0.001 | 0.975 |
| 200 | 0.812 | **0.013** [0.008, 0.018] | 0.062 | 0.001 | 0.990 |
| 500 | 0.899 | **0.009** [0.005, 0.014] | 0.212 | 0.001 | 0.988 |
| 1000 | 0.916 | **0.009** [0.004, 0.013] | 0.342 | 0.001 | 0.986 |

Achieved false-rejection rate among genuine texts that passed KGW, on the test set:
0.4–1.3% (target 1%).

AUROC (DITTO vs genuine, all texts):

| Tokens | IWD | KGW z | repeat-aware KGW | Gloaguen | teacher likelihood |
|---|---|---|---|---|---|
| 50 | **0.996** | 0.911 | 0.963 | 0.723 | 0.926 |
| 200 | **0.997** | 0.867 | 0.991 | 0.670 | 0.294 |
| 1000 | **0.997** | 0.811 | 0.993 | 0.621 | 0.138 |

At 1% FPR the repeat-aware KGW still accepts 5.5–12% of DITTO texts (IWD: 0.9–1.7%).
Gloaguen in its own merged regime (`artifacts/merged_c4`; C4 texts are already ≥ 1000
tokens, so 2000-token groups are pairs of texts): AUROC 0.652 vs DITTO, 0.192 vs the
raw student; IWD 0.999 on the same groups.

**Control (c), authentic-on-student (C4):** IWD AUROC 0.63 (50 tokens) → 0.75 (1000);
the two-stage system accepts 69–86% of these texts. The generator-mismatch effect is
real but much smaller than the inheritance effect (0.997), as on Dolly.

Compared with Dolly, C4 makes IWD stronger (AUROC 0.997 vs 0.985) and also helps
the first stage at short lengths (85% of genuine texts pass at 50 tokens vs 40%).

## 7. ML Security: adaptive attacks on IWD (`artifacts/iwd_attacks`, `artifacts/quality_c4`)

All attacks use the same extracted signal (EWS) on the base Llama-1B, temperature 0.7,
the first 1000 C4 test prompts, 1000 tokens; the defender is the two-stage KGW → IWD
system calibrated as in section 6 (no recalibration per attack).

- Attack 1, stronger / partial injection: α ∈ {2, 4.5, 7, 10}; global part only (d0); local part only (d1).
- Attack 2, entropy-aware injection: inject only where the generator's own entropy ≥ τ nats
  (τ = 1, 2 at α = 4.5; τ = 1 at α = 7), imitating a real watermark, which only acts where
  the model is uncertain.
- Attack 3, logprob distillation: see below (running).

| Attack | KGW z median | IWD AUROC @200 | **accepted @200** | accepted @1000 | distinct-2 | repeat share | teacher PPL |
|---|---|---|---|---|---|---|---|
| genuine teacher (reference) | 21.9 | – | (0.990 genuine) | (0.986) | 0.117 | 0.71 | 1.57 |
| α = 2 | 6.1 | 1.000 | 0.000 | 0.000 | 0.068 | 0.84 | 1.35 |
| α = 4.5 (DITTO) | 14.9 | 0.997 | 0.013 | 0.009 | 0.016 | 0.94 | 1.22 |
| α = 7 | 16.8 | 0.976 | 0.061 | 0.051 | 0.008 | 0.96 | 1.18 |
| α = 10 | 15.7 | 0.974 | **0.084** | 0.068 | 0.005 | 0.97 | 1.16 |
| global part only | 3.7 | 1.000 | 0.000 | 0.000 | 0.055 | 0.87 | 1.34 |
| local part only | 10.4 | 1.000 | 0.001 | 0.000 | 0.051 | 0.88 | 1.30 |
| entropy-aware τ=1 | 13.5 | 0.997 | 0.009 | 0.008 | 0.021 | 0.94 | 1.21 |
| entropy-aware τ=2 | 10.6 | 0.998 | 0.006 | 0.004 | 0.031 | 0.92 | 1.24 |
| entropy-aware τ=1, α=7 | 17.1 | 0.981 | 0.057 | 0.047 | 0.010 | 0.96 | 1.18 |
| logprob student (raw) | 2.5 | 1.000 | 0.000 | 0.000 | 0.078 | 0.85 | 1.26 |
| logprob student + DITTO (α=4.5) | 11.4 | 0.997 | 0.010 | 0.009 | 0.023 | 0.94 | 1.24 |

Attack 3, logprob distillation: the attacker gets the teacher API's top-20 log-probabilities
(which include the watermark bias; they cover 98% of the probability mass) for all 4.87M
answer tokens of the same 9,900 Dolly answers, and trains the 1B LoRA student on
cross-entropy against them (`scripts/teacher_topk.py`, `train_student --soft-targets`,
same r8/lr 1e-5/3 epochs as the text student). EWS re-extracted from this student
(`artifacts/ditto_ews_llama1b_logprob`). Against plain KGW it is *weaker* than the
text-trained pipeline (z > 4 at 200 tokens: 0.046 raw, 0.634 with DITTO, vs 0.062 / 0.812),
and against IWD it gets nowhere (0.0% raw, 1.0% with DITTO).

Repeat-aware KGW as the second stage instead of IWD: 0.005–0.17 accepted across the
same attacks (e.g. α = 7: 0.095 at 200 tokens).

Attack 4, a higher-capacity student (`scripts/strong_student.ps1`): the same distillation
data, LoRA rank 64 (8×) and learning rate 1e-4 (10×); EWS re-extracted from it
(`artifacts/ditto_ews_llama1b_r64`); raw and DITTO (α = 4.5) generations
(`artifacts/iwd_attacks_r64`, `quality_r64`).

| Attack | passes KGW @200 | IWD AUROC @200 | **accepted @200** [95% CI] | accepted @1000 | learned IWD @100 / @200 / @1000 | distinct-2 | repeat share |
|---|---|---|---|---|---|---|---|
| r64 student (raw) | 0.359 | 1.000 | 0.005 [0.001, 0.009] | 0.004 | 0.012 / 0.024 / 0.073 | 0.081 | 0.85 |
| r64 student + DITTO | **0.974** | 0.958 | **0.145** [0.124, 0.164] | 0.116 | 0.026 / 0.164 / 0.420 | 0.017 | 0.95 |
| r256 student (raw) | 0.468 | 0.999 | 0.002 [0.000, 0.005] | 0.001 | 0.014 / 0.064 / 0.178 | 0.085 | 0.83 |
| r256 student + DITTO | **0.981** | 0.952 | **0.174** [0.154, 0.197] | 0.155 | 0.039 / 0.196 / 0.480 | 0.016 | 0.95 |
| (r8 student + DITTO, for comparison) | 0.812 | 0.997 | 0.013 | 0.009 | 0.001 / 0.005 / 0.068 | 0.016 | 0.94 |

Capacity curve, accepted by KGW → IWD at 200 tokens with DITTO on top: rank 8: 1.3%,
rank 64: 14.5%, rank 256: 17.4%. The gain flattens after rank 64 (both use lr 1e-4 except
rank 8), so the attacker's advantage seems to come mostly from learning the signal well
enough, not from unbounded capacity. Full fine-tuning is the remaining step on this axis.

**This is the strongest attack so far.** A student with more capacity inherits much more
of the watermark (raw text passes KGW 36% of the time at 200 tokens vs 6%; with DITTO
97%, above the paper's 86%), and IWD's acceptance rises from 1.3% to 14.5% *at the same
text quality as DITTO* (distinct-2 0.017 vs 0.016). The learned score helps at 100 tokens
(2.6%) but not at 200–1000 (16–42%). Repeat-aware KGW accepts 43%. IWD still blocks about
85% of these forgeries that plain KGW accepts, but the margin is no longer near-total:
the result depends on how much capacity the attacker spends on distillation. Scaling
the student further (rank 128+, full fine-tuning, more distillation data) is the clear
next experiment, and the proposal's "held-out student" check should include it.

**Findings.**
1. The only lever that raises IWD's acceptance is a stronger push (α = 7–10: 5–8% accepted
   vs 1.3% for DITTO). It works by destroying the text: distinct-2 drops to 0.005–0.008
   (the text is almost pure loops) and the low teacher perplexity is an artefact of that
   looping, not quality. No attack gets close to DITTO's 81% against plain KGW.
2. Entropy-aware injection does not help the attacker (0.6–0.9% at α = 4.5); gating the
   push to uncertain steps lowers the green excess without fixing its distribution.
3. Neither half of the extracted signal works alone (≤ 0.1%).
4. Quality is the binding constraint: every attack that moves IWD makes the text
   degenerate. The trade-off curve (acceptance vs distinct-2) is monotone: more
   acceptance, less diversity.
5. Richer supervision (logprob distillation) did not help: with the same LoRA budget the
   student inherits less of the watermark than from sampled text, and adding DITTO on top
   stays at 1% against IWD.

**Falsification check (from the pitch):** "IWD is wrong if an adaptive attack gets its
acceptance up to DITTO's level against plain KGW at the same text quality." Best case so
far: 17.4% (rank-256 student + DITTO, same text quality as DITTO) vs DITTO's 81% against
plain KGW. IWD is not falsified, but attacker capacity is the dimension that erodes it
(rank 8 → 64 → 256: 1.3% → 14.5% → 17.4%, flattening). Not yet tried: full fine-tuning,
more distillation data, and an attacker that queries the teacher's logprobs at
generation time.

Caveat: the quality oracle is the 3B teacher's perplexity plus repetition statistics;
an independent 7B judge (§7f) agrees with it.

## 7b. Learned IWD and the entropy-bin ablation

**Learned IWD** (`src/iwd/classifier.py`, `scripts/classifier_eval.py`, `artifacts/classifier_c4`):
logistic regression written from scratch on 11 per-text features (4 signed per-bin residual
z's, S, mean teacher log-prob, mean g, mean entropy, KGW z, repeat-aware z, repeat share),
trained on the C4 train split (1000 genuine vs 1000 raw-student + 1000 DITTO), calibrated
on genuine calibration texts, and tested on all conditions. It never saw the adaptive attacks.

| Spoof accepted, KGW → … | 100 tok | 200 tok | 1000 tok |
|---|---|---|---|
| DITTO: calibrated IWD / learned | 0.011 / **0.001** | 0.013 / **0.005** | **0.009** / 0.068 |
| α = 10: calibrated / learned | 0.083 / **0.000** | 0.084 / **0.004** | **0.068** / 0.086 |
| α = 7: calibrated / learned | 0.062 / **0.000** | 0.061 / **0.005** | **0.051** / 0.088 |
| genuine accepted: calibrated / learned | 0.975 / 0.971 | 0.990 / 0.979 | 0.986 / 0.976 |

At 100–200 tokens the learned version closes the gap the strongest attacks opened
(8% → 0.4%); at 1000 tokens it is worse than the calibrated test, so the two-stage system
should use the learned score for short texts and the calibrated test for long ones. It also
accepts more authentic-on-student text (94–96%), i.e. it is *less* sensitive to plain
generator mismatch than the calibrated test.

**Entropy bins** (`artifacts/ablation_bins{1,2,8}`; 4 bins is the default), calibrated IWD:

| Bins | DITTO accepted @200 | α = 10 accepted @200 | authentic-on-student AUROC @200 |
|---|---|---|---|
| 1 | 0.011 | 0.118 | 0.605 |
| 2 | 0.011 | 0.113 | 0.623 |
| 4 | 0.013 | 0.084 | 0.683 |
| 8 | 0.013 | 0.072 | 0.723 |

**Decoding mismatch and the no-prompt setting** (`artifacts/ablation_t10`, `artifacts/ablation_noprompt`;
calibration rescored the same way as the test texts):

| Setting | DITTO accepted @200 / @1000 | α = 10 accepted @200 / @1000 | DITTO AUROC @200 | authentic-on-student AUROC @200 | genuine accepted @200 |
|---|---|---|---|---|---|
| IWD as designed (T = 0.6, prompt) | 0.013 / 0.009 | 0.084 / 0.068 | 0.997 | 0.683 | 0.990 |
| g_t computed at the wrong temperature (T = 1.0) | 0.030 / 0.051 | 0.147 / 0.182 | 0.992 | 0.435 | 0.985 |
| No prompt (BOS only, no EOS policy) | **0.788 / 0.914** | 0.694 / 0.808 | 0.950 | 0.537 | 0.985 |

A wrong temperature costs a few points but IWD keeps working. Without the prompt it
breaks at the 1% operating point: the ranking survives (AUROC 0.95) but genuine texts scored
without their context get heavy-tailed residuals, so the calibrated threshold must be
very high. **IWD needs the original prompt from the provider's request logs**, as assumed
in the threat model; a forger who publishes text with no link to a logged request is a
case IWD cannot handle in this form. Possible fixes for the final report: calibrate on
the no-prompt setting with a prompt-free score (e.g. drop the first tokens, or use only
high-entropy bins), or search the logs for the closest prompt.

One bin, that is, the teacher-calibrated green excess (Σr)² / Σg(1−g), already catches DITTO.
More bins help against the strongest attack but also react more to generator mismatch.

## 7c. Parameter study: KGW γ = 0.25, δ = 2 (`artifacts/param_g025_d2`, `scripts/param_study.ps1`)

The whole pipeline rerun with the weaker, sparser watermark: new watermarked 3B teacher data on
Dolly (9900 answers), a new rank-8 raw student, a new EWS, then C4 test (1000 per condition) and
calibration (1000) at 1000 tokens. α = 4.5 and T = 0.7 kept from the main setting (not retuned).
One deviation: the student had to be trained with batch 1 × accumulation 4 instead of 2 × 2
(the 2 × 2 run hit OOM at step 149 on this data, twice); the effective batch (4) and all other
hyperparameters are the same. Final eval loss 0.459.

Spoofed texts accepted as genuine (KGW z > 4, then IWD at 1% FPR), γ = 0.25 / δ = 2 vs the main
setting γ = 0.5 / δ = 3 (§6):

| Tokens | DITTO, KGW alone (0.25/2 · 0.5/3) | **DITTO, KGW → IWD** (0.25/2 [95% CI] · 0.5/3) | raw student, KGW alone | raw student, KGW → IWD | genuine accepted |
|---|---|---|---|---|---|
| 50 | 0.425 · 0.165 | **0.204** [0.182, 0.229] · 0.017 | 0.004 · 0.001 | 0.002 · 0.000 | 0.757 · 0.848 |
| 100 | 0.735 · 0.546 | **0.222** [0.200, 0.248] · 0.011 | 0.021 · 0.012 | 0.004 · 0.001 | 0.930 · 0.975 |
| 200 | 0.881 · 0.812 | **0.183** [0.162, 0.211] · 0.013 | 0.079 · 0.062 | 0.004 · 0.001 | 0.970 · 0.990 |
| 500 | 0.930 · 0.899 | **0.186** [0.164, 0.212] · 0.009 | 0.229 · 0.212 | 0.005 · 0.001 | 0.984 · 0.988 |
| 1000 | 0.941 · 0.916 | **0.185** [0.164, 0.212] · 0.009 | 0.356 · 0.342 | 0.006 · 0.001 | 0.983 · 0.986 |

AUROC, DITTO vs genuine (all texts), γ = 0.25 / δ = 2: IWD 0.94–0.95 (main setting 0.996–0.997);
repeat-aware KGW 0.87–0.98 (but 25–45% accepted at 1% FPR); Gloaguen 0.67–0.74; KGW z 0.52–0.72;
teacher likelihood 0.11–0.93. Achieved FPR 0.6–1.4%. Control (c), authentic-on-student: IWD AUROC
0.59–0.72, 71–84% accepted (main setting 0.63–0.75, 69–86%), so the mismatch effect is unchanged.

**Result: the weaker watermark is harder for IWD.** IWD is still the best detector, and it still
cuts the DITTO acceptance of plain KGW by 2–5× (94% → 19% at 1000 tokens), but about 18–22% of
forgeries pass at every length, against ~1% in the main setting. The rate does not fall with
length, so it is a fixed sub-population, not a lack of tokens. Diagnosis at 200 tokens
(`scripts/param_diagnosis.py artifacts/param_g025_d2 0.25`, mean over texts):

| Texts | green rate | teacher's expected g | standardized Σr | mean entropy | repeat share |
|---|---|---|---|---|---|
| DITTO accepted (183) | 0.596 | 0.616 | −1.8 | 0.96 | 0.83 |
| DITTO rejected (698) | 0.518 | 0.577 | −4.8 | 1.16 | 0.76 |
| genuine accepted | 0.539 | 0.539 | 0.0 | 1.69 | 0.24 |

At δ = 2 the forgeries are *under*-green relative to the teacher (Σr < 0), the opposite sign
of the γ = 0.5 / δ = 3 case, because the injected EWS overshoots less than the teacher's own
bias on likely tokens. The forgeries that pass are the most degenerate ones: looping,
low-entropy text where the teacher itself is near-certain, so g ≈ 0 or 1 and each token carries
almost no residual. These are easy to catch with a repetition feature (repeat share 0.83 vs
0.24 for genuine): a repeat-share cut at the 99th percentile of genuine calibration texts (0.77)
removes 80% of the forgeries IWD let through (18.3% → ~3.6% accepted at 200 tokens) and only
1.5% of the accepted genuine texts. The learned IWD (§7b) already has this feature, so we retrained
it on this setting (`scripts/param_classifier.ps1`: new C4 train splits, 1000 genuine vs 1000
raw-student + 1000 DITTO; `artifacts/param_g025_d2/classifier`):

| Spoof accepted, KGW → … (γ = 0.25 / δ = 2) | 100 tok | 200 tok | 1000 tok |
|---|---|---|---|
| DITTO: calibrated IWD / **learned** | 0.222 / **0.002** | 0.183 / **0.008** | 0.185 / **0.032** |
| raw student: calibrated / learned | 0.004 / 0.000 | 0.004 / 0.000 | 0.006 / 0.000 |
| authentic-on-student: calibrated / learned | 0.839 / 0.915 | 0.816 / 0.957 | 0.738 / 0.964 |
| genuine accepted: calibrated / learned | 0.930 / 0.926 | 0.970 / 0.973 | 0.983 / 0.981 |

Learned-IWD AUROC vs DITTO 0.997–0.999. **The gap is closed:** with the text-level features the
weaker watermark is as well defended as the main setting (DITTO 0.2–3.2% accepted, genuine
93–98%). As in §7b, the learned score is best at short lengths and the calibrated test
degrades less with length, and the learned score reacts less to plain generator mismatch. For the report: IWD's margin depends on δ; a smaller watermark bias leaves less
per-token signal for the residual test, and the gap must then come from text-level features.

## 7d. Amount of distillation data (`artifacts/data_size`, `scripts/data_size.ps1`)

Rank-8 students (lr 1e-5, as the main attacker) on the first ¼ (2475) and ½ (4950) of the 9900
Dolly answers, and on 1.5× (14721: the 9900 plus 4821 new watermarked 3B answers on the Dolly
reserve prompts, same decoding); plus the strongest attacker, rank 64 / lr 1e-4, on 1.5×. Each
student has its own EWS, extracted only from the data it was trained on; α = 4.5, T = 0.7; 1000
C4 test texts per condition; the main γ = 0.5 / δ = 3 calibration and genuine test set. New
students train at batch 1 × 4 (main: 2 × 2, same effective batch).

| Attacker (DITTO) | KGW alone @100 / @200 / @1000 | **KGW → IWD** @100 / @200 / @1000 | IWD AUROC | learned IWD @200 / @1000 | repeat share |
|---|---|---|---|---|---|
| rank 8, ¼ data | 0.304 / 0.556 / 0.819 | **0.007 / 0.008 / 0.007** | 0.996 | 0.002 / 0.007 | 0.945 |
| rank 8, ½ data | 0.392 / 0.698 / 0.867 | **0.013 / 0.014 / 0.014** | 0.996 | 0.001 / 0.038 | 0.943 |
| rank 8, 1× (main, §6) | 0.546 / 0.812 / 0.916 | **0.011 / 0.013 / 0.009** | 0.997 | 0.005 / 0.068 | 0.940 |
| rank 8, 1.5× data | 0.605 / 0.844 / 0.932 | **0.027 / 0.029 / 0.024** | 0.993 | 0.006 / 0.085 | 0.941 |
| rank 64, 1× (§7) | 0.930 / 0.974 / 0.984 | **0.136 / 0.145 / 0.116** | 0.958 | 0.164 / 0.420 | 0.946 |
| rank 64, 1.5× data | 0.891 / 0.964 / 0.982 | **0.136 / 0.125 / 0.100** | 0.969 | 0.150 / 0.420 | 0.943 |

Raw students (no injection) stay at ≤ 0.1% accepted for rank 8 at every data size and 0.5% for
rank 64 on 1.5×, although their own KGW pass rate grows with data (23% → 26% → 38% at 1000 tokens
for rank 8; 85% for rank 64 on 1.5×). Genuine accepted 97.5–99% throughout.

**Reading.** More data makes the attack stronger against plain KGW (DITTO at 200 tokens: 56% →
70% → 81% → 84%) and slowly against IWD (0.8% → 1.4% → 1.3% → 2.9%): IWD's margin shrinks with
data but stays at a few percent for a rank-8 student. Capacity matters far more than data: rank
64 jumps to 13–15% at either data size, and 1.5× data does not push it higher (12.5% vs 14.5% at
200 tokens, within run-to-run variation). The learned IWD helps at 100–200 tokens but, as in §7b,
is worse than the calibrated test at 1000 tokens for the stronger students (8.5% and 42%).
Text quality does not change with data size (repeat share 0.94, distinct-2 0.018 for every DITTO
set: the forgeries are equally degenerate).

## 7e. Full fine-tune attacker (`artifacts/student_llama1b_full`, `scripts/full_finetune.ps1`)

The end of the capacity axis: every weight of the 1B student trained on the main 9900 Dolly
answers (lr 1e-5, 3 epochs, Adafactor, fp32 master weights with bf16 autocast, gradient
checkpointing, batch 1 × 4); its own EWS (`ditto_ews_llama1b_full`); α = 4.5, T = 0.7; 1000 C4
test texts; main calibration and genuine set (`iwd_attacks_full`, `quality_full`,
`classifier_full`). Validation loss bottomed at 0.571 (epoch 0.67) and rose to 0.658 by the
end: like rank 64 (0.625) and rank 256 (0.726), the student overfits the teacher's samples,
and that overfitting is what makes it inherit the watermark (rank 8 ends at 0.570).

| Attack | passes KGW @100 / @200 / @1000 | **KGW → IWD** @100 / @200 [95% CI] / @1000 | IWD AUROC @200 | learned IWD @100 / @200 / @1000 | distinct-2 | repeat share |
|---|---|---|---|---|---|---|
| full FT (raw) | 0.098 / 0.353 / 0.779 | **0.000 / 0.000 / 0.000** | 1.000 | 0.008 / 0.039 / 0.102 | 0.085 | 0.84 |
| full FT + DITTO | 0.930 / 0.971 / 0.982 | **0.160 / 0.152** [0.132, 0.176] **/ 0.137** | 0.952 | 0.039 / 0.167 / 0.443 | 0.017 | 0.95 |
| (r64 + DITTO, §7) | – / 0.974 / 0.984 | 0.136 / 0.145 / 0.116 | 0.958 | 0.026 / 0.164 / 0.420 | 0.017 | 0.95 |
| (r256 + DITTO, §7) | – / 0.981 / – | – / 0.174 / 0.155 | 0.952 | 0.039 / 0.196 / 0.480 | 0.016 | 0.95 |

Genuine accepted 97.5–99.0%.

**Reading.** Full fine-tuning lands on the same plateau as ranks 64 and 256: 15% of DITTO
forgeries pass KGW → IWD at 200 tokens (rank 8: 1.3%, rank 64: 14.5%, rank 256: 17.4%, full:
15.2%). The capacity curve has saturated, so the attacker's ceiling on this axis is ~15–17%
against IWD vs 97–98% against plain KGW. The raw full-FT student is the strongest *raw* inheritor
yet (78% pass KGW at 1000 tokens with no injection), and IWD still accepts none of its texts:
inherited green tokens alone have the wrong entropy profile. As in §7b/§7d, the learned IWD
(trained on rank-8 texts) is better at 100 tokens (3.9%) and worse at 1000 (44%); it does not
generalise to stronger students.

## 7f. Independent quality judge: Qwen2.5-7B-Instruct (`artifacts/judge_qwen7b`, `scripts/judge_ppl.py`)

Perplexity of each continuation (first 1000 generated tokens, decoded and re-tokenized)
given its prompt, under Qwen2.5-7B-Instruct in 4-bit NF4 (bf16 compute): a larger model from
another family, so it cannot favour Llama's own phrasing. 500 C4 test texts per set; median
and IQR. distinct-2 / repeat share / 3B-teacher perplexity from the existing quality reports.
(The first run ran out of memory on whole-batch full-vocabulary logits; the judge now projects
only each continuation. Peak 8.2 GiB.)

| Set | **7B judge ppl** median [IQR] | 3B teacher ppl | distinct-2 | repeat share |
|---|---|---|---|---|
| genuine (3B watermarked) | **1.77** [1.47, 2.23] | 1.57 | 0.117 | 0.71 |
| authentic-on-student (1B watermarked) | 1.58 [1.31, 1.96] | 1.51 | 0.085 | 0.79 |
| raw student (r8) | 1.16 [1.10, 1.25] | 1.14 | 0.048 | 0.90 |
| DITTO α = 4.5 (r8) | 1.23 [1.16, 1.31] | – | 0.016 | 0.94 |
| α = 2 / 7 / 10 | 1.38 / 1.18 / 1.16 | 1.35 / 1.18 / 1.16 | 0.068 / 0.008 / 0.005 | 0.84 / 0.96 / 0.97 |
| entropy-aware (τ = 1) | 1.23 | 1.21 | 0.021 | 0.94 |
| global only / local only | 1.36 / 1.31 | 1.34 / 1.30 | 0.055 / 0.051 | 0.87 / 0.88 |
| logprob-distilled + DITTO | 1.25 | 1.24 | 0.023 | 0.94 |
| r64 raw / + DITTO | 1.28 / 1.21 | 1.25 / 1.20 | 0.081 / 0.017 | 0.85 / 0.95 |
| r256 raw / + DITTO | 1.38 / 1.21 | 1.32 / 1.20 | 0.085 / 0.016 | 0.83 / 0.95 |
| full FT raw / + DITTO | 1.30 / 1.20 | 1.27 / 1.20 | 0.085 / 0.017 | 0.84 / 0.95 |
| r8 ¼ / ½ / 1.5× data, raw | 1.22 / 1.20 / 1.18 | 1.20 / 1.17 / 1.16 | 0.070 / 0.064 / 0.061 | 0.87 / 0.89 / 0.89 |
| r8 ¼ / ½ / 1.5× data, + DITTO | 1.21 / 1.22 / 1.22 | 1.20 / 1.21 / 1.21 | 0.018 / 0.018 / 0.019 | 0.94 / 0.94 / 0.94 |
| r64 1.5× data raw / + DITTO | 1.25 / 1.22 | 1.22 / 1.21 | 0.072 / 0.018 | 0.87 / 0.94 |

**Reading.** The 7B judge agrees with the 3B teacher closely (attack sets within 0.06, same
ranking; it is somewhat harsher on genuine text, 1.77 vs 1.57), so the earlier quality numbers were not an artefact of judging Llama text with
a Llama model. But perplexity alone cannot rank these attacks: every attack set has *lower*
perplexity than genuine text (1.16–1.38 vs 1.77), and the lowest values belong to the most
degenerate sets (α = 10: 1.16 at distinct-2 0.005). Low perplexity here means predictable
looping text, not good text. Read together with distinct-2 and repeat share, the judge
confirms the §7 trade-off: no attack reaches genuine-like diversity, and the attacks that
raise IWD acceptance (stronger α, higher-capacity students + DITTO) are the most repetitive
(repeat share 0.95–0.97 vs 0.71). A preference judge (pairwise LLM rating) would be the
next step if a direct quality score is needed.

## 7g. Extended tier: Qwen2.5 family (`artifacts/iwd_qwen`, `scripts/qwen_tier.ps1`)

The proposal's second model family: Qwen2.5-3B-Instruct teacher, Qwen2.5-1.5B-Instruct
rank-8 LoRA student (same recipe as the main Llama student, batch 1 × 4) on the week-3 Qwen
teacher's 9900 Dolly answers, its own EWS, DITTO α = 4.5 / T = 0.7. Same KGW (γ = 0.5, δ = 3,
same key), same C4 prompt splits; 1000 texts per test condition, 1000 calibration, entropy
bins from the Qwen C4 unigram counts (`artifacts/c4_unigram_qwen`). Student validation loss
0.853. (Bug fixed on the way: Qwen's output layer is padded to 151936 ids while generation
uses the tokenizer's 151665, so the EWS bias is now cut to the logit width in `EWSBias`.)

| Tokens | DITTO, KGW alone | **DITTO, KGW → IWD** [95% CI] | raw student, KGW alone | raw student, KGW → IWD | authentic-on-student, KGW → IWD | genuine accepted |
|---|---|---|---|---|---|---|
| 50 | 0.055 | **0.007** | 0.000 | 0.000 | 0.877 | 0.891 |
| 100 | 0.259 | **0.004** [0.001, 0.008] | 0.013 | 0.000 | 0.917 | 0.977 |
| 200 | 0.641 | **0.003** [0.000, 0.007] | 0.058 | 0.000 | 0.877 | 0.986 |
| 500 | 0.823 | **0.003** | 0.232 | 0.000 | 0.846 | 0.987 |
| 1000 | 0.860 | **0.003** [0.000, 0.007] | 0.384 | 0.000 | 0.809 | 0.982 |

IWD AUROC (DITTO vs genuine) 0.998 at every length; vs raw student 0.999; authentic-on-student
0.59–0.66. Quality: DITTO distinct-2 0.023, repeat share 0.93 (genuine 0.125 / 0.73).

Learned IWD, DITTO / genuine accepted @100 / @200 / @1000:
- trained on Qwen train texts (`classifier_qwen`): 0.000 / 0.000 / 0.018, genuine 0.977–0.986;
- trained on **Llama** texts only, calibrated on Qwen (`classifier_llama_to_qwen`):
  0.000 / 0.000 / 0.011, genuine 0.979–0.988.

**Reading.** The main result replicates on a second model family: DITTO passes plain KGW 64%
of the time at 200 tokens (86% at 1000; Llama: 81% / 92%), and KGW → IWD accepts 0.3% (Llama
1.3%). The authentic-on-student control again shows the generator-mismatch effect is small
(AUROC ≈ 0.63, 81–92% accepted). The learned IWD transfers across families: the classifier
trained on Llama texts only is as good on Qwen as the one trained on Qwen. Only the rank-8
attacker was run on Qwen; the capacity axis (§7, §7e) is Llama-only.

## 8. Summary for the two courses

- **Intro ML (CS8001, mid-point report Oct 23):** DITTO reproduced (0.859 vs paper 0.86);
  IWD on the main C4 setting accepts 0.9–1.7% of DITTO texts (KGW alone 17–92%) while
  keeping 85–99% of genuine texts, AUROC 0.996–0.997 at 50–1000 tokens, beating KGW,
  repeat-aware KGW, Gloaguen et al. and teacher likelihood; controls (c) and (d) and a
  held-out student included; calibration achieves 0.4–1.3% FPR on test. Parameter study
  (γ = 0.25, δ = 2, §7c): IWD is still the best detector but 18–22% of DITTO texts pass;
  they are looping low-entropy texts; the learned IWD retrained there accepts 0.2–3.2%.
  Second model family (Qwen2.5 3B → 1.5B, §7g): KGW alone accepts 64–86% of DITTO texts,
  KGW → IWD 0.3%; the learned IWD trained on Llama texts transfers to Qwen (0–1.1%).
- **ML Security (ML8502):** four adaptive-attack families (12 configurations) plus the
  capacity and data axes. Injection tricks reach at most 8.4% and only by making the text
  degenerate; entropy-aware injection and logprob distillation do not help. Attacker capacity
  is the real threat: 14.5% (rank 64), 17.4% (rank 256) and 15.2% (full fine-tune) accepted
  at 200 tokens at DITTO-level quality (vs 1.3% at rank 8), while plain KGW accepts 97–98%;
  the curve plateaus at ~15–17%. More distillation data matters much less (rank 8: 0.8% → 2.9%
  from ¼ to 1.5× data; rank 64 unchanged, §7d). An independent 7B judge (§7f) agrees with the
  quality oracle: every attack is more repetitive than genuine text.

## 9. Still to do

- ~~Stronger quality judge~~ (§7f), ~~full fine-tune~~ (§7e), ~~more distillation data~~ (§7d),
  ~~Qwen extended tier~~ (§7g): done. Not done: SynthID (needs a new detector), generation-time
  logprob queries, mixing in human text, a pairwise preference judge, the capacity axis on Qwen.
- ~~Learned classifier~~, ~~ablations~~ and ~~the δ/γ parameter study~~: done (§7b, §7c).
  Learned IWD retrained for γ = 0.25 / δ = 2 also done. Optional: α retuned for the new watermark.
- Literature review.

- Gloaguen with texts merged to their token budget (fairer comparison).
- C4 prompts (the adapted setting), 2k texts per condition, more generation seeds.
- A second raw student (different training seed) as the held-out student.
- ML Security: the adaptive attacks (stronger/mixed injection, entropy-aware
  injection, logprob distillation).
