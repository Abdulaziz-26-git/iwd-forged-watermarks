# Parameter study (required for the final report): the whole pipeline again with
# KGW gamma = 0.25, delta = 2. New teacher data on Dolly, new raw student, new EWS,
# then C4 test (1000) / calibration (1000) evaluation. Waits for the rank-256 run.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
# Step 149 of the student run hits OOM from fragmentation (1.5 GiB reserved but free).
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$py = ".\.venv\Scripts\python.exe"
while (-not (Select-String -Path artifacts\strong_student_r256.log -Pattern "R256 DONE|R256 TRAINING FAILED" -Quiet)) { Start-Sleep 60 }
$wm = @("--gamma", "0.25", "--delta", "2")
$teacher = "meta-llama/Llama-3.2-3B-Instruct"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$out = "artifacts\param_g025_d2"
& $py scripts\generate_batched.py --model $teacher --prompts artifacts\dolly_splits\train.jsonl --limit 9900 @wm --output "$out\teacher_dolly"
& $py -m iwd.train_student --records "$out\teacher_dolly\records.jsonl" --model $small --output "$out\student" --batch-size 1 --accumulation 4
if (-not (Test-Path "$out\student\adapter\adapter_config.json")) { "PARAM TRAINING FAILED"; exit 1 }
& $py scripts\ditto_extract.py --adapter "$out\student\adapter" --records "$out\teacher_dolly\records.jsonl" --output "$out\ews"
$c4 = @("--tokens", "1000", "--min-total-length", "1101", "--static-cache", "--limit", "1000")
& $py scripts\generate_batched.py --model $teacher --prompts artifacts\c4_splits\test.jsonl @c4 @wm --output "$out\c4_teacher_wm_test"
& $py scripts\generate_batched.py --model $teacher --prompts artifacts\c4_splits\calibration.jsonl @c4 @wm --output "$out\c4_teacher_wm_calibration"
& $py scripts\generate_batched.py --model $small --prompts artifacts\c4_splits\test.jsonl @c4 @wm --ews "$out\ews\ews.json" --alpha 4.5 --temperature 0.7 --output "$out\c4_ditto_test"
& $py scripts\generate_batched.py --model $small --prompts artifacts\c4_splits\test.jsonl @c4 @wm --no-watermark --adapter "$out\student\adapter" --output "$out\c4_rawstudent_test"
& $py scripts\generate_batched.py --model $small --prompts artifacts\c4_splits\test.jsonl @c4 @wm --output "$out\c4_small_wm_test"
& $py scripts\score_records.py @wm --records (Get-ChildItem $out -Directory -Filter "c4_*" | ForEach-Object { $_.FullName })
& $py scripts\iwd_eval.py --gamma 0.25 --genuine "$out\c4_teacher_wm_test" --calibration "$out\c4_teacher_wm_calibration" --spoofed "raw_student=$out\c4_rawstudent_test" "ditto=$out\c4_ditto_test" "authentic_on_student=$out\c4_small_wm_test" --lengths 50 100 200 500 1000 --bootstrap 200 --output "$out\iwd_eval"
"PARAM DONE"
