# Waits for the DITTO spoofed generations, then runs the KGW check, teacher
# scoring of every evaluation set, and the first IWD numbers. Each step skips
# work that is already done.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Test-Path artifacts\eval_llama1b_ditto\report.json)) { Start-Sleep 30 }
& $py scripts\ditto_check.py --unwatermarked artifacts\eval_llama3b_nowm --genuine artifacts\eval_llama3b_wm --spoofed raw_student=artifacts\eval_llama1b_rawstudent ditto=artifacts\eval_llama1b_ditto --output artifacts\ditto_check
& $py scripts\score_records.py --records artifacts\eval_llama3b_wm artifacts\eval_llama1b_rawstudent artifacts\eval_llama1b_ditto artifacts\eval_llama3b_nowm
& $py scripts\iwd_eval.py --genuine artifacts\eval_llama3b_wm --spoofed raw_student=artifacts\eval_llama1b_rawstudent ditto=artifacts\eval_llama1b_ditto --output artifacts\iwd_first
