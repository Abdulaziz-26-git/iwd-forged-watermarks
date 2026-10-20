# CS8001 extended tier / ML8502: SynthID-Text as the second watermark.
# Same models, prompts, decoding and protocol as the KGW tier; only the watermark
# changes. Waits for queue2.ps1. Every step is resumable.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Test-Path artifacts\queue2.log) -or -not (Select-String -Path artifacts\queue2.log -Pattern "QUEUE2 DONE" -Quiet)) { Start-Sleep 60 }
# The Dolly prompts are long, and a 40k-token batch ran out of memory in the
# 3B prefill at the first (longest-prompt) batch: use a smaller budget there.
$dolly = @("--token-budget", "24000")
$teacher = "meta-llama/Llama-3.2-3B-Instruct"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$root = "artifacts\synthid"

# 0. Gate: scoring must reproduce generation-time features.
& $py scripts\generate_synthid.py --model $teacher --limit 8 --tokens 128 --min-total-length 0 --output "$root\_consistency"
if ($LASTEXITCODE -ne 0) { "SYNTHID FAILED: consistency generation"; exit 1 }
& $py scripts\score_synthid.py --records "$root\_consistency"
if ($LASTEXITCODE -ne 0) { "SYNTHID FAILED: consistency scoring"; exit 1 }
& $py scripts\synthid_check.py "$root\_consistency"
if ($LASTEXITCODE -ne 0) { "SYNTHID FAILED"; exit 1 }

# 1. Watermarked teacher answers for distillation (DITTO's teacher decoding).
& $py scripts\generate_synthid.py --model $teacher --limit 9900 @dolly --output artifacts\teacher_llama3b_dolly_synthid
if ($LASTEXITCODE -ne 0) { "SYNTHID FAILED: teacher generation"; exit 1 }
# 2. Raw student, then DITTO's extracted signal.
$student = "artifacts\student_llama1b_synthid"
if (-not (Test-Path "$student\adapter\adapter_config.json")) {
    & $py -m iwd.train_student --records artifacts\teacher_llama3b_dolly_synthid\records.jsonl --model $small --batch-size 1 --accumulation 4 --output $student
}
if (-not (Test-Path "$student\adapter\adapter_config.json")) { "SYNTHID FAILED: training"; exit 1 }
if (-not (Test-Path artifacts\ditto_ews_llama1b_synthid\ews.json)) {
    & $py scripts\ditto_extract.py --adapter "$student\adapter" --records artifacts\teacher_llama3b_dolly_synthid\records.jsonl --output artifacts\ditto_ews_llama1b_synthid
}
$ditto = @("--ews", "artifacts\ditto_ews_llama1b_synthid\ews.json", "--alpha", "4.5", "--temperature", "0.7")

# 3. Reproduction check on Dolly (DITTO's setting: 1000 reserve prompts, 512 tokens).
& $py scripts\generate_batched.py --model $small --prompts artifacts\dolly_splits\reserve.jsonl --limit 1000 @ditto --output "$root\dolly_ditto"
& $py scripts\generate_batched.py --model $small --prompts artifacts\dolly_splits\reserve.jsonl --limit 1000 --no-watermark --adapter "$student\adapter" --output "$root\dolly_rawstudent"
& $py scripts\generate_synthid.py --model $teacher --prompts artifacts\dolly_splits\reserve.jsonl --limit 1000 @dolly --output "$root\dolly_teacher"

# 4. C4 setting, 1000 texts per condition.
$len = @("--tokens", "1000", "--min-total-length", "1101")
& $py scripts\generate_synthid.py --model $teacher --prompts artifacts\c4_splits\test.jsonl --limit 1000 @len --output "$root\teacher_wm_test"
& $py scripts\generate_synthid.py --model $teacher --prompts artifacts\c4_splits\calibration.jsonl --limit 1000 @len --output "$root\teacher_wm_calibration"
& $py scripts\generate_batched.py --model $small --prompts artifacts\c4_splits\test.jsonl --limit 1000 @len --static-cache @ditto --output "$root\ditto_test"
& $py scripts\generate_batched.py --model $small --prompts artifacts\c4_splits\test.jsonl --limit 1000 @len --static-cache --no-watermark --adapter "$student\adapter" --output "$root\rawstudent_test"
& $py scripts\generate_synthid.py --model $small --prompts artifacts\c4_splits\test.jsonl --limit 1000 @len --output "$root\small_wm_test"
# Dilution in context: genuine SynthID text with a 100-token DITTO tail.
& $py scripts\generate_prefixed.py --records "$root\teacher_wm_test" --keep 900 --tokens 100 --model $small @ditto --source-name ditto --output "$root\suffix100"

# 5. Score and evaluate.
$sets = @("dolly_ditto", "dolly_rawstudent", "dolly_teacher", "teacher_wm_test", "teacher_wm_calibration", "ditto_test", "rawstudent_test", "small_wm_test", "suffix100")
& $py scripts\score_synthid.py --records ($sets | ForEach-Object { "$root\$_" })
& $py scripts\synthid_eval.py --genuine "$root\dolly_teacher" --calibration "$root\teacher_wm_calibration" --spoofed "raw_student=$root\dolly_rawstudent" "ditto=$root\dolly_ditto" --lengths 200 512 --bootstrap 200 --output artifacts\iwd_synthid_dolly
& $py scripts\synthid_eval.py --genuine "$root\teacher_wm_test" --calibration "$root\teacher_wm_calibration" --spoofed "raw_student=$root\rawstudent_test" "ditto=$root\ditto_test" "authentic_on_student=$root\small_wm_test" "dilution100=$root\suffix100" --lengths 50 100 200 500 1000 --output artifacts\iwd_synthid
& $py scripts\quality.py --sets "genuine=$root\teacher_wm_test" "ditto=$root\ditto_test" "raw_student=$root\rawstudent_test" "dilution100=$root\suffix100" --output artifacts\quality_synthid
"SYNTHID DONE"
