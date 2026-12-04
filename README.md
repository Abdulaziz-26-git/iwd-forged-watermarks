# IWD: Detecting Inherited Watermarks

Code for the project *Detecting Inherited Watermarks* (also titled *Catching a Forged Watermark*), MBZUAI, Fall 2026: the CS8001 Introduction to ML for CS group project (Abdulaziz Alblooshi and Arina Kharlamova) and the ML8502 Machine Learning Security final project (Abdulaziz Alblooshi).

A watermarked language model (the provider's *teacher*) can be imitated: a smaller *student* model is distilled on the teacher's watermarked answers and inherits the watermark. The DITTO attack additionally extracts the watermark signal and injects it into the student's output. The student's text then passes the provider's watermark detector, so a third party can attribute text to the provider that the provider never wrote.

**IWD** (the Inherited-Watermark Detector) is a second-stage test for texts that pass the watermark detector. The provider re-reads the text with its own teacher and the logged prompt. It computes, for every token, the exact probability g_t that its own watermarked sampler would have produced a green token. Then it tests whether the observed green indicators match those probabilities. Genuine text matches them by construction. Inherited text does not: the student learned the watermark as soft preferences and puts green tokens in the wrong places, in particular where the teacher is uncertain.

```
r_t = 1[x_t green] - g_t,      S = sum over entropy bins b of (sum_b r_t)^2 / (sum_b g_t (1 - g_t) + eps)
```

The threshold on S is calibrated on genuine texts only, at a 1% false-rejection target among texts that pass the first stage.

## Setup

Windows 11, one RTX 5080 (16 GB), Python 3.12.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -e .
.\.venv\Scripts\python.exe scripts\doctor.py          # checks CUDA with a real GPU operation
.\.venv\Scripts\python.exe -m pytest -q               # unit tests (watermark, statistics, DITTO, SynthID, ...)
.\.venv\Scripts\python.exe scripts\fetch_upstream.py  # DITTO, MarkLLM and the baselines at pinned commits
.\.venv\Scripts\python.exe scripts\prepare_dolly.py   # Dolly prompts and splits
```

Without `scripts\fetch_upstream.py`, the tests that compare against the upstream code are skipped.

- **Package versions:** `requirements-lock.txt` records the exact versions used.
- **Model access:** the Llama-3.2 weights are gated on Hugging Face. Log in with your own approved account (`huggingface-cli login`); never put the token in a file.
- **Offline runs:** the package sets `HF_HUB_OFFLINE=1`, so cached models load without a token.
- **Import order:** every script imports `iwd` before `torch`, `transformers` or `peft`. This sets the local cache and offline mode first.

## Data and models

No data is stored in this repository.

| What | Source | Used by |
|---|---|---|
| Dolly prompts (distillation data, DITTO setting): DITTO's `datasets/dolly_cw.jsonl`, a version of [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | fetched with the pinned DITTO snapshot by `scripts/fetch_upstream.py` | `scripts/prepare_dolly.py` |
| C4 RealNewsLike, `realnewslike/c4-train.00000-of-00512.json.gz` (evaluation prompts) | [allenai/c4](https://huggingface.co/datasets/allenai/c4) (revision `1588ec45`) | `scripts/prepare_c4.py --shard <file>` |
| C4 en, `en/c4-train.00000-of-01024.json.gz` (unigram counts for the Gloaguen baseline) | [allenai/c4](https://huggingface.co/datasets/allenai/c4) | `scripts/count_c4.py --shard <file>` |
| Teacher and student (gated: accept the license on Hugging Face first) | [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | all main experiments |
| Second model family | [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | `scripts/qwen_tier.ps1` |
| Independent judge | [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | `scripts/judge_ppl.py` |

Generated texts, per-token features and trained adapters are written to `artifacts/` (tens of GB) and are not distributed.

## Reproducing the results

- **Resuming:** every long step can be resumed. Rerun the same command after an interruption.
- **Outputs:** they go to `artifacts/`, which is not versioned. It holds generations, per-token features and `report.json` files.
- **Script types:** the PowerShell scripts chain the GPU steps; the Python scripts do the evaluation.

| Result | Script(s) | Output |
|---|---|---|
| Upstream code (pinned) and Dolly splits | `scripts/fetch_upstream.py`, `scripts/prepare_dolly.py` | `third_party/`, `artifacts/dolly_splits` |
| Teacher data (9,900 watermarked Llama-3.2-3B answers) | `scripts/generate_batched.py` | `artifacts/teacher_llama3b_dolly` |
| Raw student (LoRA, DITTO's config) | `python -m iwd.train_student` | `artifacts/student_llama1b_raw` |
| DITTO extraction and injection | `scripts/ditto_extract.py`, `generate_batched.py --ews` | `artifacts/ditto_ews_llama1b` |
| DITTO reproduction on Dolly | `scripts/ditto_check.py`, `scripts/after_ditto.ps1` | `artifacts/ditto_check` |
| C4 main setting (prompts, generations, teacher features) | `scripts/prepare_c4.py`, `scripts/c4_run.ps1`, `scripts/score_records.py` | `artifacts/c4` |
| Main table: IWD vs baselines, both views | `scripts/iwd_eval.py` | `artifacts/iwd_c4` |
| Controls (a)–(d) | `scripts/controls.ps1`, `scripts/z_stratified.py` | `artifacts/iwd_c4`, `artifacts/z_stratified` |
| Window test and joint calibration | `scripts/window_eval.py` | `artifacts/window_eval*` |
| Learned detectors (logistic, MLP), feature-family ablation | `scripts/hash_features.py`, `scripts/learned_study.py --hash` | `artifacts/learned_study_final` |
| Combined defense and span attribution | `scripts/combined_defense.py`, `scripts/multiscale_attribution.py` | `artifacts/combined_defense` |
| Adaptive attacks (α, entropy-gated, log-prob distillation, capacity) | `scripts/attacks_run.ps1`, `scripts/strong_student*.ps1`, `scripts/full_finetune.ps1` | `artifacts/attacks`, `artifacts/iwd_attacks` |
| Loop-suppressed attacks (strong and mild) | `scripts/adaptive_mlp.ps1`, `scripts/final_work.ps1` (part C), `scripts/identical_prompts.py` | `artifacts/attacks_adaptive`, `artifacts/identical_prompts_mild`, `artifacts/quality_adaptive_mild` |
| In-context dilution | `scripts/generate_prefixed.py`, `scripts/dilution_run.ps1` | `artifacts/attacks_dilution`, `artifacts/iwd_dilution` |
| Human-text mixing | `scripts/human_mix.py`, `scripts/human_attribution.py` | `artifacts/iwd_human` |
| Parameter study (γ, δ, bins, data size, temperature, no prompt) | `scripts/param_study.ps1`, `scripts/data_size.ps1`, `scripts/ablations.ps1` | `artifacts/param_study`, `artifacts/data_size`, `artifacts/ablation_*` |
| Second model family (Qwen2.5) | `scripts/qwen_tier.ps1`, `scripts/qwen_capacity_mlp.py` | `artifacts/iwd_qwen*` |
| SynthID-Text | `scripts/synthid_tier.ps1`, `scripts/synthid_eval.py` | `artifacts/iwd_synthid` |
| DualGuard | `scripts/dualguard_tier.ps1`, `scripts/dualguard_score_tier.ps1` | `artifacts/iwd_dualguard` |
| CDG-KD-style spoofing | `scripts/cdgkd_tier.ps1` | `artifacts/iwd_cdgkd` |
| Contrastive (semantic) watermark | `scripts/semantic_tier.ps1`, `scripts/semantic_eval.py` | `artifacts/iwd_contrastive` |
| Held-out student on a disjoint pool of teacher answers | `scripts/final_work.ps1` (part A) | `artifacts/disjoint` |
| Prompt-free IWD | `scripts/nearest_prompt.py`, `scripts/final_work.ps1` (part B), `scripts/prompt_free_eval.py` | `artifacts/prompt_free` |
| All detectors on identical held-out prompts | `scripts/identical_prompts.py` | `artifacts/identical_prompts` |
| Two-sided likelihood baseline, conditional view | `scripts/likelihood_conditional.py` | `artifacts/likelihood_two_sided`, `artifacts/conditional_view` |
| Position/entropy window thresholds, suffix scan, oracle; span decision | `scripts/window_cache.py`, `scripts/segstats.py`, `scripts/position_window.py`, `scripts/span_decision.py` | `artifacts/position_window`, `artifacts/span_decision` |
| Text quality (repetition, perplexity, 7B judge) | `scripts/quality.py`, `scripts/judge_ppl.py` | `artifacts/quality_*`, `artifacts/judge_qwen7b` |
| Figures of the final report | `scripts/export_figures.py` | `reports/figures` |

`reports/` holds the dated status notes (`WEEK*_STATUS.md`) with every number and the reasoning behind each design decision.

## Design choices that matter

- **Token IDs are canonical.** Generations store token IDs, and scoring never decodes and re-tokenizes, because green lists are defined over token IDs.
- **The KGW configuration follows DITTO/MarkLLM:** one-token context, γ = 0.5, δ = 3, hash key 15485863.
  - Green lists come from a CUDA permutation, so generation and detection must both run on CUDA.
- **The teacher's sampling policy is fixed:** temperature 0.6, top-k 50, top-p 0.9, forced minimum length.
  - IWD's g_t is computed under exactly this policy.
  - Tokens outside the top-k/top-p support have zero variance and give "impossible" evidence. The ε in the score keeps them finite but decisive.
- **Calibration and evaluation sets never share a prompt.** Confidence intervals resample prompts.
- **Abstentions are accepted.** A text with too few tokens in every bin counts as accepted in the end-to-end view.

## Code reuse and attribution

Upstream code is downloaded by `scripts/fetch_upstream.py` into `third_party/` at pinned revisions (`reports/upstream.json`). It is **not** redistributed in this repository.

| Upstream | License | How it is used here |
|---|---|---|
| [DITTO](https://github.com/hsannn/ditto) (An et al., EACL 2026) | Apache-2.0 | Training config and Dolly data. `src/iwd/ditto.py` is a port of its watermark extraction and injection, with deviations documented in its docstring. |
| [MarkLLM](https://github.com/THU-BPM/MarkLLM) (Pan et al., EMNLP 2024 demo) | Apache-2.0 | `src/iwd/watermark.py` implements the same KGW construction and is tested against it. |
| [watermark-spoofing-detection](https://github.com/eth-sri/watermark-spoofing-detection) (Gloaguen et al., ICML 2025) | none stated | Run and cited only. `src/iwd/baselines.py` re-implements its test statistic. |
| [contrastive-watermark](https://github.com/UCSB-NLP-Chang/contrastive-watermark) (An et al., 2025) | none stated | Run and cited only. `src/iwd/semantic_wm.py` re-implements the scheme. |
| [DualGuard](https://github.com/hlee-top/DualGuard) (Li et al., Findings of ACL 2026) | none stated | Run and cited only. `src/iwd/dualguard.py` re-implements the scheme and loads the authors' released mapping weights from `third_party/`. |

- **SynthID-Text** (Dathathri et al., Nature 2024): `src/iwd/synthid.py` is our own closed-form implementation of the tournament sampler. It is tested against DITTO's hash and against simulated tournaments.
- **CDG-KD** (Yi et al., 2025): there is no public code. `src/iwd/contrastive.py` follows the paper's description.

## Repository layout

```
src/iwd/        package: watermarks, batched generation and scoring, statistics, evaluation, students, attacks
scripts/        experiment drivers (Python) and GPU chains (PowerShell)
tests/          unit tests
configs/        pilot configuration
reports/        status notes, pinned upstream revisions, data split summary, figures
```

## Ethics

The victim is a local model with a key we generated; no live provider, commercial
detector or API is probed. We release code and rates, not forged corpora or
attacker checkpoints.
