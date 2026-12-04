# Week 7 status (2026-10-24): the mid-point to-do list

Work on the nine items of the mid-point report's to-do list (Section 7 of the
submitted report). Numbers are at 1000 tokens unless stated, two-stage (first-stage
detector z > 4, then the second stage at a 1% false-rejection target calibrated
on genuine calibration texts that pass the first stage), with prompt-level
bootstrap intervals.

| Item | Status | Where |
|---|---|---|
| 1 Prompt-free IWD | done |  `scripts/nearest_prompt.py`, `scripts/prompt_free_eval.py`, `artifacts/prompt_free` |
| 2 Two-sided likelihood, conditional view | done | [ITEM2_likelihood_conditional.md](ITEM2_likelihood_conditional.md) |
| 3 Disjoint-pool student | done | `scripts/final_work.ps1` part A, `artifacts/disjoint` |
| 4 Short forged endings | done (negative result) | [ITEM4_5_window_span.md](ITEM4_5_window_span.md) |
| 5 Span-level decision | done | [ITEM4_5_window_span.md](ITEM4_5_window_span.md) |
| 6 Robustness, identical prompts | done | `scripts/identical_prompts.py`, `artifacts/identical_prompts` |
| 7 Figures | done | `scripts/export_figures.py`, `reports/figures` |
| 8 Repository | done; clean-checkout rerun done | `README.md`, §8, github.com/Abdulaziz-26-git/iwd-forged-watermarks |
| 9 Final report and presentation | done (9-page report plus appendix; presentation) | course submissions, not in this repository |

## 1. Prompt-free IWD (item 1)

**Where the evidence sits.** Even with the logged prompt, IWD's evidence comes
almost entirely from the first ~100 tokens of a forgery. Scoring only from token k
on (DITTO, accepted end to end):

| skip k | 0 | 10 | 25 | 50 | 100 |
|---|---|---|---|---|---|
| logged prompt, 1000 tokens | 0.9% (AUROC 0.997) | 2.8% | 7.5% | 19.0% | 46.6% (AUROC 0.65) |
| no prompt, 1000 tokens | 89.8% (0.915) | 90.1% | 90.4% | 90.3% | 89.2% (0.53) |

The forger writes high-entropy text only at the start (66% of its first 100 tokens
are in the top entropy bin) and then locks into loops, where the teacher's
truncated distribution is almost entirely green and a green token carries no
evidence. This is the same mechanism that limits item 4.

**Variants without the prompt.** Each variant rescores the calibration texts the
same way, so genuine false rejection stays at the 1% target.

- **Settings:**
  - *No prompt:* BOS + text.
  - *Generic prompt:* "The following is an excerpt from a news article:".
  - *Nearest logged prompt:* the provider keeps a log of the 4000 prompts it served. It retrieves the one whose words best match the text's first 150 words (TF-IDF cosine), and scores the text after it.
- **Retrieval for forgeries:** a forgery's own prompt is removed from the log, because the attacker never sent it.
- **Retrieval quality:** it finds the true prompt for 87.5% of genuine calibration texts. For DITTO it would find it 23% of the time, if the prompt were in the log. The forger drifts off topic.

Accepted end to end, skip 0 (AUROC among texts that pass KGW in brackets; 95% CI for DITTO):

| Setting, bins | 200: genuine | 200: DITTO | 200: rank 256 | 1000: genuine | 1000: DITTO | 1000: raw student | 1000: rank 256 | 1000: α = 10 | 1000: 1B, true key |
|---|---|---|---|---|---|---|---|---|---|
| logged prompt, all | 0.990 | 0.013 | 0.174 | 0.986 | 0.009 [0.005, 0.013] (0.997) | 0.001 | 0.155 | 0.068 | 0.690 |
| no prompt, all | 0.989 | 0.793 | 0.940 | 0.998 | 0.898 (0.915) | 0.334 | 0.985 | 0.808 | 0.978 |
| no prompt, bins 2–3 | 0.979 | 0.118 | 0.584 | 0.994 | 0.309 [0.289, 0.330] (0.985) | 0.025 | 0.803 | 0.652 | 0.990 |
| generic prompt, all | 0.987 | 0.794 | 0.951 | 0.996 | 0.900 (0.911) | 0.336 | 0.984 | 0.809 | 0.982 |
| generic prompt, bins 2–3 | 0.973 | 0.101 | 0.554 | 0.992 | 0.291 [0.273, 0.312] (0.982) | 0.024 | 0.819 | 0.626 | 0.988 |
| nearest prompt, all | 0.990 | 0.035 | 0.309 | 0.991 | 0.855 (0.987) | 0.326 | 0.912 | 0.749 | 0.891 |
| **nearest prompt, bins 2–3** | 0.993 | **0.035** | 0.308 | 0.994 | **0.030** [0.023, 0.038] (0.997) | 0.002 | 0.287 | 0.161 | 0.828 |

- **A generic prompt is no better than none.** Both lose most of the evidence: the teacher's predictions for the first tokens, where the forger writes high-entropy text, depend on the real prompt.
  - Keeping only the two high-entropy bins recovers part of it (DITTO 29–31% at 1000 tokens, 10–12% at 200), because low-entropy tokens without context mostly add noise.
- **The nearest logged prompt recovers almost all of IWD.** With bins 2–3, DITTO is accepted 3.0% at 1000 tokens and 3.5% at 200, against 0.9% and 1.3% with the logged prompt, and genuine acceptance stays at 99.4%. The cost is mainly on capacity attacks: rank 256 is accepted 28.7% vs 15.5%.
- **With all bins, the nearest prompt breaks at 1000 tokens (85.5%) because of the calibration tail.**
  - The 12.5% of genuine calibration texts with a wrong retrieved prompt average 4.4 off-support tokens per 1000, against 0.13 when retrieval is right.
  - When one of them falls in a low-entropy bin, where the variance is near zero, S jumps to ~10⁶. More than 1% of calibration texts have one, so the 99th-percentile threshold becomes ~10⁶ and nothing is rejected.
  - Dropping bins 0–1 removes this tail. This is the variant to report, with the caveat that the bin choice was made after seeing this failure. The 200-token result, where the tail does not appear, agrees with it.
- **Deployment:** the provider must keep its prompt log, but it does not need to link a text to its request. Item 1 is done.

## 2. Two-sided likelihood baseline and conditional view (item 2)

- **The two-sided likelihood test helps little on KGW.** Its genuine interval covers looping forgeries because genuine 1000-token answers loop too.
  - It accepts 90.1% of DITTO, against 91.6% for the one-sided test and 0.9% for IWD.
- **It only matters on the contrastive scheme,** whose short paraphrases do not loop: 58.0% accepted vs 90.6% one-sided. IWD accepts 34.0%, and IWD with the repetition cut 0.4%.
- **The conditional view (Table 2 of the mid-point) now covers every attack and scheme.**
  - IWD has the highest TPR at the 1% operating point on DITTO under every scheme, and on capacity attacks and dilution.
  - Repeat-aware KGW beats it on three heavily looping sets: α = 10, CDG-KD and the raw student.

Full tables: [ITEM2_likelihood_conditional.md](ITEM2_likelihood_conditional.md).

## 3. Held-out student on a disjoint pool of teacher answers (item 3)

A rank-8 student trained only on the 4821 teacher answers to the Dolly *reserve*
prompts, which share no prompt with the 9900 answers of every other student. It
gets its own EWS. The same-size counterpart from the main pool is the data-size
study's 4950-answer student.

- **Training:** batch 1 × accumulation 4, the same as the data-size students; 3 epochs, final validation loss 0.60.
- **Evaluation:** `artifacts/iwd_disjoint` (full test sets, 1000 bootstrap draws) and `artifacts/identical_prompts_disjoint` (learned detectors, evaluation half).

| Accepted (end to end) | 200 tokens: KGW alone | 200: IWD | 1000: KGW alone | 1000: IWD [95% CI] | 1000: MLP (r8), eval half | cond. AUROC (IWD, 1000) |
|---|---|---|---|---|---|---|
| disjoint pool, raw | 0.051 | 0.002 | 0.269 | 0.001 [0.000, 0.003] | 0.000 | 0.999 |
| disjoint pool, DITTO | 0.686 | 0.010 | 0.886 | **0.008** [0.003, 0.014] | 0.000 | 0.997 |
| main pool (4950 answers), raw | 0.041 | 0.001 | 0.257 | 0.001 [0.000, 0.003] | 0.000 | 0.999 |
| main pool (4950 answers), DITTO | 0.698 | 0.014 | 0.867 | 0.014 [0.007, 0.022] | 0.000 | 0.995 |
| main student (9900 answers), DITTO | 0.812 | 0.013 | 0.916 | 0.009 [0.004, 0.013] | 0.000 | 0.997 |

- **A disjoint pool of teacher answers does not help the attacker.** The student inherits the watermark as well as a same-size main-pool student (DITTO passes KGW 88.6% vs 86.7%), and IWD rejects it just as well (0.8% vs 1.4% accepted, intervals overlap).
- **The learned detectors generalize to this student without seeing it.** Logistic regression accepts 1.9% and the MLP 0%. This closes the extended-tier held-out-student commitment of the proposal: IWD's calibration never sees a student, and the learned detectors are not tied to the training student's data.

## 4–5. Short forged endings, span-level decision (items 4, 5)

- **Item 4 is a negative result.** Window thresholds that depend on position or entropy do not help: 100 forged tokens at the end are accepted 41.2% and 48.0%, against 42.9% for the current joint test.
- **A suffix scan reaches the ceiling of any S-based method** (37.8%; an oracle that tests only the true forged span gets 37.4%). It costs about 1.5 points on wholly forged capacity attacks.
- **Why the ceiling is low:** in 92–95% of forged ending tokens the teacher's truncated watermarked distribution is entirely green, and 36% of 100-token forged endings contain no impossible token.
- **Item 5: a changepoint span decision.**
  - It uses one boundary, and certifies the remaining span only if it passes on its own and carries at least 5 units of watermark information Σ g(1−g).
  - It certifies the provider span in 32% (h = 100) and 19% (h = 200) of human-mixed documents with precision 1.000. Document-level IWD certifies 0%.
  - Wholly forged DITTO gets a provider span in 0.8% of documents (the document-level rate), and spurious boundaries on genuine documents stay at 0.9%.
  - Labelling unflagged windows as provider-written is unsafe: 99.7% of DITTO documents would get a provider span.
  - The power threshold was chosen after seeing DITTO; the sweep is reported.

Full tables: [ITEM4_5_window_span.md](ITEM4_5_window_span.md).

## 6. Identical held-out prompts and robustness (item 6)

`scripts/identical_prompts.py`, `artifacts/identical_prompts/report.json`.

- **Same texts for every system.** Every system is scored on the same texts: the prompt-hash evaluation half of the genuine test set (1046 texts) and of every forged set (524–1046).
- **Training is prompt-disjoint.** The learned detectors use hash features and train on the C4 train split, plus the other half of the strong students for "several students".
- **The repetition cut** rejects texts whose repeated-bigram share exceeds the 99th percentile of genuine calibration texts. It is applied after IWD.

| Accepted, 1000 tokens | KGW alone | IWD | IWD + rep. cut | logistic (r8) | MLP (r8) | MLP (several) |
|---|---|---|---|---|---|---|
| genuine kept | 0.999 | 0.987 | 0.974 | 0.977 | 0.987 | 0.985 |
| DITTO | 0.905 | 0.007 | 0.000 | 0.070 | 0.000 | 0.000 |
| rank 64 + DITTO | 0.981 | 0.113 | 0.025 | 0.443 | 0.009 | 0.008 |
| rank 256 + DITTO | 0.992 | 0.147 | 0.029 | 0.471 | 0.013 | 0.004 |
| full FT + DITTO (unseen) | 0.985 | 0.136 | 0.030 | 0.452 | 0.021 | 0.013 |
| α = 10 (unseen) | 0.824 | 0.069 | 0.000 | 0.078 | 0.000 | 0.000 |
| 1B with true key | 0.998 | 0.702 | 0.670 | 0.954 | 0.895 | 0.812 |
| dilution 100 at end (unseen) | 1.000 | 0.651 | 0.639 | 0.973 | 0.952 | 0.937 |
| dilution 100 at start (unseen) | 0.954 | 0.017 | 0.009 | 0.551 | 0.208 | 0.176 |
| DITTO, no-repeat 4-gram (unseen) | 0.996 | 0.000 | 0.000 | **0.977** | 0.000 | 0.000 |
| rank 256, no-repeat 4-gram (unseen) | 1.000 | 0.000 | 0.000 | **1.000** | 0.000 | 0.000 |
| rank 256, penalty 1.2 (unseen) | 0.998 | 0.000 | 0.000 | **0.998** | 0.000 | 0.000 |
| full FT, no-repeat 4-gram (unseen) | 1.000 | 0.000 | 0.000 | **1.000** | 0.000 | 0.000 |

- **On identical prompts the earlier comparison holds.** The MLP beats calibrated IWD on capacity attacks (rank 256: 1.3% vs 14.7%) at the same genuine cost (98.7%).
- **The repetition cut also fixes most of the capacity gap for calibrated IWD** (rank 256: 2.9%), at 1.3 points of genuine acceptance. Unlike the MLP, it needs no training on forgeries.
- **Logistic regression is not robust.** It learned "less repetition means genuine", so loop-suppressed forgeries pass it 98–100%. The MLP and IWD reject all of them.
  - The repetition cut is one-sided and does not fire on these texts. They are caught by IWD itself, because suppressing loops pushes the student off its distribution.
- **Weak spots of the learned detectors:**
  - Dilution: the MLP lets through 95% of 100 forged tokens at the end, where IWD lets through 65%.
  - Control (c): the MLP accepts 90% of text from the 1B model with the true key, where IWD accepts 70%.
  - So the MLP is the better document test against capacity attacks and IWD's window remains the better tool against dilution, as in the combined defense (WEEK6 §5b).

**Milder loop suppression** (part C of `scripts/final_work.ps1`; `artifacts/identical_prompts_mild`, `artifacts/quality_adaptive_mild`). Rank 256 + DITTO, evaluation half, 1000 tokens:

| Accepted | KGW alone | IWD | IWD + rep. cut | logistic (r8) | MLP (r8) | MLP (several) | repeat share | teacher ppl |
|---|---|---|---|---|---|---|---|---|
| no suppression | 0.992 | 0.147 | 0.029 | 0.471 | 0.013 | 0.004 | 0.95 | 1.6 |
| no-repeat 8-gram | 1.000 | 0.000 | 0.000 | 0.970 | 0.000 | 0.000 | 0.83 | 3.5 |
| penalty 1.05 | 0.996 | 0.051 | 0.025 | 0.792 | 0.015 | 0.006 | 0.90 | 1.39 |
| penalty 1.1 | 1.000 | 0.006 | 0.004 | 0.966 | 0.006 | 0.002 | 0.79 | 2.0 |

- **Even mild suppression helps the defender.** It keeps repetition above genuine text (0.79–0.90 vs 0.71) and still lowers IWD's acceptance from 14.7% to 0–5.1%. The MLP stays at 0–1.5%.
- **Logistic regression fails here too** (79–97% accepted).
- **The attacker's best setting** is the weakest penalty (1.05): it is closest to the unsuppressed student and keeps 5.1% past IWD. That is still a third of the unsuppressed rate.

## 7. Figures (item 7)

`scripts/export_figures.py` writes pgfplots code read from the reports, never typed in:
- `reports/figures/fig_lengths.tex`: forgery acceptance against length for every scheme, detector alone vs + IWD.
- `fig_bins.tex`: green rate minus expected g per entropy bin. It is zero for genuine text; the inherited watermark falls short in the top bin.
- `fig_span.tex`: window S along a diluted document, with the joint window threshold.

## 8. Repository (item 8)

- **README:** rewritten as the repository README. It covers setup, a table mapping every result to the script and output that reproduce it, design choices, and attribution for reused code.
- **Third-party code:** `third_party/` is git-ignored and fetched at pinned revisions. The three upstreams without a license are run and cited only, and our modules re-implement their methods.
- **Before publishing:** a token scan found no secrets in the files to be published.
- **Clean-checkout rerun (done, 2026-10-24):**
  - The files that would be published (everything except the git-ignored `.venv`, `cache`, `third_party` and `artifacts`, 1.2 MB) were copied to an empty folder. A fresh venv was installed there by following the README.
  - `scripts/doctor.py` passes (CUDA, bf16 matmul).
  - `pytest` gives 48 passed and 6 skipped. After `scripts/fetch_upstream.py`, it gives 52 passed and 2 skipped (the 2 are opt-in slow tests). The fetched revisions match `reports/upstream.json`.
  - The main table was rerun from the clean copy with the clean venv on the saved C4 generations (`iwd_eval.py`, same command as `scripts/attacks_run.ps1`). All 1,207 numbers in `report.json` are identical to `artifacts/iwd_c4/report.json`; only the four stored directory strings differ.
  - Not rerun: the GPU generation and training steps (days of compute). Their outputs are the saved `artifacts/`.
- **Hosted** at github.com/Abdulaziz-26-git/iwd-forged-watermarks.
