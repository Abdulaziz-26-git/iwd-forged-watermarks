# Waits for the raw-student training to finish, then runs the DITTO check.
# Every step is resumable if rerun. Models load from the local cache only.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Test-Path artifacts\student_llama1b_raw\report.json)) { Start-Sleep 60 }
$eval = @("--prompts", "artifacts\dolly_splits\reserve.jsonl", "--limit", "1000")
& $py scripts\generate_batched.py --model meta-llama/Llama-3.2-3B-Instruct @eval --output artifacts\eval_llama3b_wm
& $py scripts\generate_batched.py --model meta-llama/Llama-3.2-3B-Instruct @eval --no-watermark --output artifacts\eval_llama3b_nowm
& $py scripts\generate_batched.py --model meta-llama/Llama-3.2-1B-Instruct @eval --no-watermark --adapter artifacts\student_llama1b_raw\adapter --output artifacts\eval_llama1b_rawstudent
& $py scripts\ditto_check.py --unwatermarked artifacts\eval_llama3b_nowm --genuine artifacts\eval_llama3b_wm --spoofed raw_student=artifacts\eval_llama1b_rawstudent --output artifacts\ditto_check
