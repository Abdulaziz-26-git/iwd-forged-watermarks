# Extended tier (optional experiment): the second model family from the proposal,
# Qwen2.5-3B-Instruct teacher and Qwen2.5-1.5B-Instruct student, same KGW (gamma 0.5,
# delta 3) and the same C4 setting. Reuses the week-3 Qwen teacher data on Dolly.
# The learned IWD is evaluated twice: trained on Qwen, and trained on Llama only
# (cross-family: Qwen calibration and test texts, Llama training texts).
# Waits for the full fine-tune chain. Every step is resumable.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Test-Path artifacts\full_finetune.log) -or -not (Select-String -Path artifacts\full_finetune.log -Pattern "JUDGE DONE|FAILED" -Quiet)) { Start-Sleep 60 }
$teacher = "Qwen/Qwen2.5-3B-Instruct"
$small = "Qwen/Qwen2.5-1.5B-Instruct"
$records = "artifacts\teacher_qwen3b_dolly\records.jsonl"
$student = "artifacts\student_qwen1p5b_raw"
$out = "artifacts\qwen"
if (-not (Test-Path "$student\adapter\adapter_config.json")) {
    & $py -m iwd.train_student --records $records --model $small --batch-size 1 --accumulation 4 --output $student
}
if (-not (Test-Path "$student\adapter\adapter_config.json")) { "QWEN TRAINING FAILED"; exit 1 }
if (-not (Test-Path artifacts\ditto_ews_qwen1p5b\ews.json)) { & $py scripts\ditto_extract.py --base $small --adapter "$student\adapter" --records $records --output artifacts\ditto_ews_qwen1p5b }
$len = @("--tokens", "1000", "--min-total-length", "1101", "--static-cache")
$ditto = @("--ews", "artifacts\ditto_ews_qwen1p5b\ews.json", "--alpha", "4.5", "--temperature", "0.7")
function Gen($split, $limit, $name, $model, $extra) {
    & $py scripts\generate_batched.py --model $model --prompts "artifacts\c4_splits\$split.jsonl" --limit $limit @len @extra --output "$out\${name}_$split"
}
Gen test 1000 teacher_wm $teacher @()
Gen calibration 1000 teacher_wm $teacher @()
Gen test 1000 ditto $small $ditto
Gen test 1000 rawstudent $small @("--no-watermark", "--adapter", "$student\adapter")
Gen test 1000 small_wm $small @()
Gen train 1000 teacher_wm $teacher @()
Gen train 1000 ditto $small $ditto
Gen train 1000 rawstudent $small @("--no-watermark", "--adapter", "$student\adapter")
& $py scripts\score_records.py --model $teacher --records (Get-ChildItem $out -Directory | ForEach-Object { $_.FullName })
$spoofed = @("raw_student=$out\rawstudent_test", "ditto=$out\ditto_test", "authentic_on_student=$out\small_wm_test")
& $py scripts\iwd_eval.py --genuine "$out\teacher_wm_test" --calibration "$out\teacher_wm_calibration" --c4-counts artifacts\c4_unigram_qwen\counts.npy --spoofed @spoofed --lengths 50 100 200 500 1000 --bootstrap 200 --output artifacts\iwd_qwen
& $py scripts\quality.py --sets genuine=$out\teacher_wm_test @spoofed --output artifacts\quality_qwen
$qwenEval = @("--calibration", "$out\teacher_wm_calibration", "--genuine", "$out\teacher_wm_test", "--spoofed") + $spoofed
& $py scripts\classifier_eval.py --train-genuine "$out\teacher_wm_train" --train-spoofed "$out\rawstudent_train" "$out\ditto_train" @qwenEval --output artifacts\classifier_qwen
& $py scripts\classifier_eval.py @qwenEval --output artifacts\classifier_llama_to_qwen
"QWEN DONE"
