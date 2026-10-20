# Rerun of the 7B quality judge (the first run in full_finetune.ps1 ran out of memory on the
# full-vocabulary logits; judge_ppl.py now projects only the continuations). Waits for the
# Qwen tier so the two jobs do not share the GPU.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Test-Path artifacts\qwen_tier.log) -or -not (Select-String -Path artifacts\qwen_tier.log -Pattern "QWEN DONE|FAILED" -Quiet)) { Start-Sleep 60 }
$sets = @("genuine=artifacts\c4\teacher_wm_test", "small_wm=artifacts\c4\small_wm_test", "raw_student=artifacts\c4\rawstudent_test", "ditto=artifacts\c4\ditto_test")
$sets += foreach ($a in "alpha2", "alpha7", "alpha10", "entropy1", "global_only", "local_only", "logprob_ditto", "r64_raw", "r64_ditto", "r256_raw", "r256_ditto", "full_raw", "full_ditto") { "$a=artifacts\attacks\$a" }
$sets += foreach ($name in "n2475", "n4950", "n14721", "r64_n14721") { "${name}_raw=artifacts\data_size\${name}_raw"; "${name}_ditto=artifacts\data_size\${name}_ditto" }
& $py scripts\judge_ppl.py --sets @sets --output artifacts\judge_qwen7b
if (Test-Path artifacts\judge_qwen7b\report.json) { "JUDGE DONE" } else { "JUDGE FAILED" }
