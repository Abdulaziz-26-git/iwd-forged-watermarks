# Ablations needing the teacher: decoding-temperature mismatch (g computed at T = 1.0
# instead of the provider's 0.6) and the no-prompt setting (BOS only, no EOS policy).
# Calibration and test are rescored the same way. Waits for strong_student.ps1.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Select-String -Path artifacts\strong_student.log -Pattern "STRONG DONE|FAILED" -Quiet)) { Start-Sleep 60 }
$dirs = @("artifacts\c4\teacher_wm_calibration", "artifacts\c4\teacher_wm_test", "artifacts\c4\ditto_test", "artifacts\attacks\alpha10", "artifacts\c4\small_wm_test")
$sp = @("ditto=artifacts\c4\ditto_test", "alpha10=artifacts\attacks\alpha10", "authentic_on_student=artifacts\c4\small_wm_test")
& $py scripts\score_records.py --records @dirs --temperature 1.0 --features-name features_t10.jsonl
& $py scripts\iwd_eval.py --genuine artifacts\c4\teacher_wm_test --calibration artifacts\c4\teacher_wm_calibration --spoofed @sp --lengths 200 1000 --bootstrap 100 --features-name features_t10.jsonl --output artifacts\ablation_t10
& $py scripts\score_records.py --records @dirs --no-prompt --features-name features_noprompt.jsonl
& $py scripts\iwd_eval.py --genuine artifacts\c4\teacher_wm_test --calibration artifacts\c4\teacher_wm_calibration --spoofed @sp --lengths 200 1000 --bootstrap 100 --features-name features_noprompt.jsonl --output artifacts\ablation_noprompt
"ABLATIONS DONE"
