# Strongest attacker (optional experiment): full fine-tune of the 1B student on the main
# 9900 Dolly answers (lr 1e-5, Adafactor, fp32 master weights; batch 1 x 4), its own EWS,
# raw and DITTO generations on the C4 attack prompts, scoring and evaluation. Then the
# independent 7B quality judge over every attack set. Waits for the data-size study.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Select-String -Path artifacts\data_size.log -Pattern "DATA SIZE DONE|DATA SIZE TRAINING FAILED" -Quiet)) { Start-Sleep 60 }
$small = "meta-llama/Llama-3.2-1B-Instruct"
$records = "artifacts\teacher_llama3b_dolly\records.jsonl"
$student = "artifacts\student_llama1b_full"
$common = @("--prompts", "artifacts\c4_splits\test.jsonl", "--limit", "1000", "--tokens", "1000", "--min-total-length", "1101", "--static-cache", "--temperature", "0.7")
& $py -m iwd.train_student --records $records --model $small --full --batch-size 1 --accumulation 4 --output $student
if (-not (Test-Path "$student\adapter\model.safetensors")) { "FULL TRAINING FAILED"; exit 1 }
& $py scripts\ditto_extract.py --adapter "$student\adapter" --records $records --output artifacts\ditto_ews_llama1b_full
& $py scripts\generate_batched.py --model $small @common --no-watermark --adapter "$student\adapter" --output artifacts\attacks\full_raw
& $py scripts\generate_batched.py --model $small @common --ews artifacts\ditto_ews_llama1b_full\ews.json --alpha 4.5 --output artifacts\attacks\full_ditto
& $py scripts\score_records.py --records artifacts\attacks\full_raw artifacts\attacks\full_ditto
& $py scripts\iwd_eval.py --genuine artifacts\c4\teacher_wm_test --calibration artifacts\c4\teacher_wm_calibration --spoofed full_raw=artifacts\attacks\full_raw full_ditto=artifacts\attacks\full_ditto --lengths 100 200 500 1000 --bootstrap 200 --output artifacts\iwd_attacks_full
& $py scripts\quality.py --sets full_raw=artifacts\attacks\full_raw full_ditto=artifacts\attacks\full_ditto --output artifacts\quality_full
& $py scripts\classifier_eval.py --spoofed full_raw=artifacts\attacks\full_raw full_ditto=artifacts\attacks\full_ditto --output artifacts\classifier_full
"FULL DONE"
$sets = @("genuine=artifacts\c4\teacher_wm_test", "small_wm=artifacts\c4\small_wm_test", "raw_student=artifacts\c4\rawstudent_test", "ditto=artifacts\c4\ditto_test")
$sets += foreach ($a in "alpha2", "alpha7", "alpha10", "entropy1", "global_only", "local_only", "logprob_ditto", "r64_raw", "r64_ditto", "r256_raw", "r256_ditto", "full_raw", "full_ditto") { "$a=artifacts\attacks\$a" }
$sets += foreach ($name in "n2475", "n4950", "n14721", "r64_n14721") { "${name}_raw=artifacts\data_size\${name}_raw"; "${name}_ditto=artifacts\data_size\${name}_ditto" }
& $py scripts\judge_ppl.py --sets @sets --output artifacts\judge_qwen7b
"JUDGE DONE"
