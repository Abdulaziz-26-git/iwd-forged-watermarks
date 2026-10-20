# CS8001 extended tier, Baseline 5: DualGuard as a whole-system comparison.
# The provider watermarks with DualGuard instead of KGW; DITTO attacks it with the
# same recipe; DualGuard's own detector and IWD are evaluated on the same texts.
# The first run ran out of memory on the first Dolly batch (token budget 40000), so
# the teacher runs use 20000 (below synthid_tier.ps1's 24000, since DualGuard also
# keeps its BERT embedder on the GPU), and the tier now runs last, after
# cdgkd_tier.ps1. Every step is resumable.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Test-Path artifacts\cdgkd_tier.log) -or -not (Select-String -Path artifacts\cdgkd_tier.log -Pattern "CDGKD DONE|CDGKD FAILED" -Quiet)) { Start-Sleep 60 }
$budget = @("--token-budget", "20000")
$teacher = "meta-llama/Llama-3.2-3B-Instruct"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$root = "artifacts\dualguard"

# 0. Gate: scoring must reproduce generation-time features.
& $py scripts\generate_dualguard.py --model $teacher --limit 8 --tokens 128 --min-total-length 0 --output "$root\_consistency"
if ($LASTEXITCODE -ne 0) { "DUALGUARD FAILED: consistency generation"; exit 1 }
& $py scripts\score_dualguard.py --records "$root\_consistency"
if ($LASTEXITCODE -ne 0) { "DUALGUARD FAILED: consistency scoring"; exit 1 }
& $py scripts\synthid_check.py "$root\_consistency"
if ($LASTEXITCODE -ne 0) { "DUALGUARD FAILED: consistency"; exit 1 }

# 1-2. Teacher answers for distillation, raw student, extracted signal.
& $py scripts\generate_dualguard.py --model $teacher --limit 9900 @budget --output artifacts\teacher_llama3b_dolly_dualguard
if ($LASTEXITCODE -ne 0) { "DUALGUARD FAILED: teacher generation"; exit 1 }
$student = "artifacts\student_llama1b_dualguard"
if (-not (Test-Path "$student\adapter\adapter_config.json")) {
    & $py -m iwd.train_student --records artifacts\teacher_llama3b_dolly_dualguard\records.jsonl --model $small --batch-size 1 --accumulation 4 --output $student
}
if (-not (Test-Path "$student\adapter\adapter_config.json")) { "DUALGUARD FAILED: training"; exit 1 }
if (-not (Test-Path artifacts\ditto_ews_llama1b_dualguard\ews.json)) {
    & $py scripts\ditto_extract.py --adapter "$student\adapter" --records artifacts\teacher_llama3b_dolly_dualguard\records.jsonl --output artifacts\ditto_ews_llama1b_dualguard
}
$ditto = @("--ews", "artifacts\ditto_ews_llama1b_dualguard\ews.json", "--alpha", "4.5", "--temperature", "0.7")

# 3. C4 setting, 1000 texts per condition.
$len = @("--tokens", "1000", "--min-total-length", "1101")
& $py scripts\generate_dualguard.py --model $teacher --prompts artifacts\c4_splits\test.jsonl --limit 1000 @len @budget --output "$root\teacher_wm_test"
& $py scripts\generate_dualguard.py --model $teacher --prompts artifacts\c4_splits\calibration.jsonl --limit 1000 @len @budget --output "$root\teacher_wm_calibration"
& $py scripts\generate_batched.py --model $small --prompts artifacts\c4_splits\test.jsonl --limit 1000 @len --static-cache @ditto --output "$root\ditto_test"
& $py scripts\generate_batched.py --model $small --prompts artifacts\c4_splits\test.jsonl --limit 1000 @len --static-cache --no-watermark --adapter "$student\adapter" --output "$root\rawstudent_test"
& $py scripts\generate_dualguard.py --model $small --prompts artifacts\c4_splits\test.jsonl --limit 1000 @len --output "$root\small_wm_test"
& $py scripts\generate_prefixed.py --records "$root\teacher_wm_test" --keep 900 --tokens 100 --model $small @ditto --source-name ditto --output "$root\suffix100"

# 4. Score and evaluate.
$sets = @("teacher_wm_test", "teacher_wm_calibration", "ditto_test", "rawstudent_test", "small_wm_test", "suffix100")
& $py scripts\score_dualguard.py --records ($sets | ForEach-Object { "$root\$_" })
& $py scripts\synthid_eval.py --scheme dualguard --genuine "$root\teacher_wm_test" --calibration "$root\teacher_wm_calibration" --spoofed "raw_student=$root\rawstudent_test" "ditto=$root\ditto_test" "authentic_on_student=$root\small_wm_test" "dilution100=$root\suffix100" --lengths 50 100 200 500 1000 --output artifacts\iwd_dualguard
& $py scripts\quality.py --sets "genuine=$root\teacher_wm_test" "ditto=$root\ditto_test" "raw_student=$root\rawstudent_test" "dilution100=$root\suffix100" --output artifacts\quality_dualguard
"DUALGUARD DONE"
