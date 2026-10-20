# Step 4 of dualguard_tier.ps1 on its own. The first full run finished every
# generation step but ran out of memory while scoring (full-vocabulary tensors for
# a whole 1000-token record at once); score_batch now works in 256-position chunks,
# which reproduces the unchunked features exactly on the consistency set.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
$root = "artifacts\dualguard"
$sets = @("teacher_wm_test", "teacher_wm_calibration", "ditto_test", "rawstudent_test", "small_wm_test", "suffix100")
& $py scripts\score_dualguard.py --records ($sets | ForEach-Object { "$root\$_" })
if ($LASTEXITCODE -ne 0) { "DUALGUARD FAILED: scoring"; exit 1 }
& $py scripts\synthid_eval.py --scheme dualguard --genuine "$root\teacher_wm_test" --calibration "$root\teacher_wm_calibration" --spoofed "raw_student=$root\rawstudent_test" "ditto=$root\ditto_test" "authentic_on_student=$root\small_wm_test" "dilution100=$root\suffix100" --lengths 50 100 200 500 1000 --output artifacts\iwd_dualguard
if ($LASTEXITCODE -ne 0) { "DUALGUARD FAILED: evaluation"; exit 1 }
& $py scripts\quality.py --sets "genuine=$root\teacher_wm_test" "ditto=$root\ditto_test" "raw_student=$root\rawstudent_test" "dilution100=$root\suffix100" --output artifacts\quality_dualguard
if ($LASTEXITCODE -ne 0) { "DUALGUARD FAILED: quality"; exit 1 }
"DUALGUARD DONE"
