# CS8001 extended tier, Baseline 4: the contrastive watermark in its own setting
# (the provider paraphrases source texts). Reduced scale, stated in the report:
# 2000 distillation paraphrases, 500 calibration and 500 test sources.
# Waits for dualguard_tier.ps1, which now runs last but one; the first run ran out
# of memory in consistency scoring (fixed in score_semantic.py). Every step is resumable.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$py = ".\.venv\Scripts\python.exe"
while (-not (Test-Path artifacts\dualguard_tier.log) -or -not (Select-String -Path artifacts\dualguard_tier.log -Pattern "DUALGUARD DONE|DUALGUARD FAILED" -Quiet)) { Start-Sleep 60 }
$teacher = "meta-llama/Llama-3.2-3B-Instruct"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$src = "artifacts\paraphrase_sources"
$root = "artifacts\contrastive"

# 0. Gate: scoring must reproduce generation-time features on a few paraphrases.
& $py scripts\generate_semantic.py --model $teacher --prompts "$src\test.jsonl" --limit 4 --output "$root\_consistency"
if ($LASTEXITCODE -ne 0) { "CONTRASTIVE FAILED: consistency generation"; exit 1 }
& $py scripts\score_semantic.py --records "$root\_consistency"
if ($LASTEXITCODE -ne 0) { "CONTRASTIVE FAILED: consistency scoring"; exit 1 }
& $py scripts\synthid_check.py "$root\_consistency"
if ($LASTEXITCODE -ne 0) { "CONTRASTIVE FAILED: consistency"; exit 1 }

# 1. Watermarked teacher paraphrases: distillation data, calibration, test.
& $py scripts\generate_semantic.py --model $teacher --prompts "$src\train.jsonl" --limit 2000 --output "$root\teacher_train"
& $py scripts\generate_semantic.py --model $teacher --prompts "$src\calibration.jsonl" --limit 500 --output "$root\teacher_calibration"
& $py scripts\generate_semantic.py --model $teacher --prompts "$src\test.jsonl" --limit 500 --output "$root\teacher_test"
# 2. Student and DITTO's extracted signal (the student learns to paraphrase).
$student = "artifacts\student_llama1b_contrastive"
if (-not (Test-Path "$student\adapter\adapter_config.json")) {
    & $py -m iwd.train_student --records "$root\teacher_train\records.jsonl" --model $small --batch-size 1 --accumulation 4 --use-prompt-ids --output $student
}
if (-not (Test-Path "$student\adapter\adapter_config.json")) { "CONTRASTIVE FAILED: training"; exit 1 }
if (-not (Test-Path artifacts\ditto_ews_llama1b_contrastive\ews.json)) {
    & $py scripts\ditto_extract.py --adapter "$student\adapter" --records "$root\teacher_train\records.jsonl" --output artifacts\ditto_ews_llama1b_contrastive
}
# 3. Attacks on the test sources: raw student, DITTO, and the 1B model with the true watermark.
& $py scripts\generate_semantic.py --model $small --prompts "$src\test.jsonl" --limit 500 --no-watermark --adapter "$student\adapter" --temperature 0.7 --output "$root\rawstudent_test"
& $py scripts\generate_semantic.py --model $small --prompts "$src\test.jsonl" --limit 500 --ews artifacts\ditto_ews_llama1b_contrastive\ews.json --alpha 4.5 --temperature 0.7 --output "$root\ditto_test"
& $py scripts\generate_semantic.py --model $small --prompts "$src\test.jsonl" --limit 500 --output "$root\small_wm_test"

# 4. Score and evaluate.
$sets = @("teacher_calibration", "teacher_test", "rawstudent_test", "ditto_test", "small_wm_test")
& $py scripts\score_semantic.py --records ($sets | ForEach-Object { "$root\$_" })
& $py scripts\semantic_eval.py --genuine "$root\teacher_test" --calibration "$root\teacher_calibration" --spoofed "raw_student=$root\rawstudent_test" "ditto=$root\ditto_test" "authentic_on_student=$root\small_wm_test" --output artifacts\iwd_contrastive
& $py scripts\quality.py --sets "genuine=$root\teacher_test" "ditto=$root\ditto_test" "raw_student=$root\rawstudent_test" --length 300 --output artifacts\quality_contrastive
"CONTRASTIVE DONE"
