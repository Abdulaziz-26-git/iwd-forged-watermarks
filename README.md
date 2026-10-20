# Catching a Forged Watermark

Code for the Inherited-Watermark Detector (IWD), a provider-side defense against
watermark spoofing by distillation (DITTO). Project for ML8502 Machine Learning
Security and CS8001 Introduction to ML for CS, MBZUAI, Fall 2026.

The provider re-scores a disputed text with its own model and checks whether the
green tokens appear with the exact per-token probabilities of its watermarked
sampler. A distilled imitator only learns an averaged green preference, so its
forgeries fail the test. The detector needs no forged training data and is
calibrated on genuine text only.

No data, model weights or generated texts are included. Third-party code is
fetched at pinned commits by `scripts/fetch_upstream.py` and is never
redistributed.

## Setup

Python 3.12 and a CUDA GPU (all results were produced on one RTX 5080, 16 GB).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts\doctor.py          # environment and GPU check
.\.venv\Scripts\python.exe -m pytest -q               # unit tests
.\.venv\Scripts\python.exe scripts\fetch_upstream.py  # DITTO, MarkLLM and baselines at pinned commits
.\.venv\Scripts\python.exe scripts\prepare_dolly.py   # Dolly prompts and splits
```

`requirements-lock.txt` records the exact package versions used.

## Layout

| Path | Contents |
|---|---|
| `src/iwd/watermark.py` | KGW watermark, matching DITTO/MarkLLM's construction |
| `src/iwd/ditto.py` | DITTO extraction and injection |
| `src/iwd/statistics.py`, `evaluate.py` | IWD residual score, KGW z, entropy bins, calibration, bootstrap intervals, baselines |
| `src/iwd/classifier.py` | Learned detector (MLP) on the same per-token quantities |
| `src/iwd/baselines.py` | Port of the Gloaguen et al. (2025) spoofing test |
| `src/iwd/synthid.py` | SynthID-Text with a closed-form tournament distribution |
| `src/iwd/semantic_wm.py`, `dualguard.py` | Contrastive watermark and DualGuard |
| `src/iwd/contrastive.py` | CDG-KD (our port; no public code) |
| `scripts/*.py` | Generation, student training, scoring and evaluation steps |
| `scripts/*.ps1` | Full experiment pipelines, each resumable |
| `tests/` | Unit tests, including checks against the upstream implementations |

## Experiment pipelines

| Script | Experiment |
|---|---|
| `c4_run.ps1` | Main C4 evaluation: DITTO vs. genuine, IWD and baselines |
| `controls.ps1`, `second_student.ps1` | Model-identity controls and a held-out student |
| `attacks_run.ps1`, `logprob_run.ps1`, `strong_student*.ps1`, `full_finetune.ps1`, `data_size.ps1` | Adaptive attacks on wholly forged text |
| `dilution_run.ps1` | Dilution: forged segments inside genuine text |
| `adaptive_mlp.ps1` | Attacks on the learned detector |
| `ablations.ps1`, `param_study.ps1`, `param_classifier.ps1` | Ablations and the gamma/delta parameter study |
| `qwen_tier.ps1` | Second model family (Qwen2.5) |
| `synthid_tier.ps1`, `semantic_tier.ps1`, `dualguard_tier.ps1` | Other watermarks |
| `cdgkd_tier.ps1` | CDG-KD spoofing attack |

Models: Llama-3.2-3B/1B-Instruct, Qwen2.5-3B/1.5B-Instruct, and
Qwen2.5-7B-Instruct (4-bit) as an independent quality judge.

## Ethics

The victim is a local model with a key we generated; no live provider, commercial
detector or API is probed. We release code and rates, not forged corpora or
attacker checkpoints.
