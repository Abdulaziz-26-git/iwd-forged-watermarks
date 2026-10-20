# Controls (c) and (d) from the proposal on the same 1,000 reserve prompts:
# (c) the untouched 1B model with the TRUE KGW watermark (authentic-on-student),
# (d) the untouched 1B model without a watermark (vs. the unwatermarked teacher).
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
$eval = @("--prompts", "artifacts\dolly_splits\reserve.jsonl", "--limit", "1000")
& $py scripts\generate_batched.py --model meta-llama/Llama-3.2-1B-Instruct @eval --output artifacts\eval_llama1b_wm
& $py scripts\generate_batched.py --model meta-llama/Llama-3.2-1B-Instruct @eval --no-watermark --output artifacts\eval_llama1b_nowm
& $py scripts\score_records.py --records artifacts\eval_llama1b_wm artifacts\eval_llama1b_nowm
& $py scripts\iwd_eval.py --genuine artifacts\eval_llama3b_wm --spoofed raw_student=artifacts\eval_llama1b_rawstudent ditto=artifacts\eval_llama1b_ditto authentic_on_student=artifacts\eval_llama1b_wm --output artifacts\iwd_first
