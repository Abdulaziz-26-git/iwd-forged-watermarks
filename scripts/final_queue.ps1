# Remaining GPU work after the SynthID tier, in order:
#   1. hash-consistency features for the learned-detector study (light GPU use);
#   2. capacity axis on Qwen (rank-64 student, as scripts/strong_student.ps1 did for Llama);
#   3. generation-seed variability: genuine and DITTO texts with two more seeds.
# Every step is resumable.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Select-String -Path artifacts\synthid_tier.log -Pattern "SYNTHID DONE|SYNTHID FAILED" -Quiet)) { Start-Sleep 60 }

# 1. Hash-consistency features.
$hashSets = @("c4\teacher_wm_train", "c4\rawstudent_train", "c4\ditto_train", "c4\teacher_wm_calibration",
              "c4\teacher_wm_test", "c4\ditto_test", "c4\rawstudent_test", "c4\small_wm_test",
              "attacks\r64_raw", "attacks\r64_ditto", "attacks\r256_raw", "attacks\r256_ditto", "attacks\full_ditto",
              "attacks\alpha10", "attacks\entropy1", "attacks\logprob_ditto", "attacks_mix\mix_suffix10",
              "attacks_dilution\suffix100", "attacks_dilution\middle100", "attacks_dilution\open100")
& $py scripts\hash_features.py --records ($hashSets | ForEach-Object { "artifacts\$_" })
"HASH DONE"

# 2. Capacity axis on Qwen.
$qwenSmall = "Qwen/Qwen2.5-1.5B-Instruct"
$qwenTeacher = "Qwen/Qwen2.5-3B-Instruct"
$qrec = "artifacts\teacher_qwen3b_dolly\records.jsonl"
$qstudent = "artifacts\student_qwen1p5b_r64"
if (-not (Test-Path "$qstudent\adapter\adapter_config.json")) {
    & $py -m iwd.train_student --records $qrec --model $qwenSmall --rank 64 --lr 1e-4 --batch-size 1 --accumulation 4 --output $qstudent
}
if (Test-Path "$qstudent\adapter\adapter_config.json") {
    if (-not (Test-Path artifacts\ditto_ews_qwen1p5b_r64\ews.json)) {
        & $py scripts\ditto_extract.py --base $qwenSmall --adapter "$qstudent\adapter" --records $qrec --output artifacts\ditto_ews_qwen1p5b_r64
    }
    $common = @("--prompts", "artifacts\c4_splits\test.jsonl", "--limit", "1000", "--tokens", "1000", "--min-total-length", "1101", "--static-cache", "--temperature", "0.7")
    & $py scripts\generate_batched.py --model $qwenSmall @common --no-watermark --adapter "$qstudent\adapter" --output artifacts\qwen\r64_raw_test
    & $py scripts\generate_batched.py --model $qwenSmall @common --ews artifacts\ditto_ews_qwen1p5b_r64\ews.json --alpha 4.5 --output artifacts\qwen\r64_ditto_test
    & $py scripts\score_records.py --model $qwenTeacher --records artifacts\qwen\r64_raw_test artifacts\qwen\r64_ditto_test
    & $py scripts\iwd_eval.py --genuine artifacts\qwen\teacher_wm_test --calibration artifacts\qwen\teacher_wm_calibration --c4-counts artifacts\c4_unigram_qwen\counts.npy --spoofed "ditto=artifacts\qwen\ditto_test" "r64_raw=artifacts\qwen\r64_raw_test" "r64_ditto=artifacts\qwen\r64_ditto_test" --lengths 100 200 500 1000 --bootstrap 1000 --output artifacts\iwd_qwen_r64
    & $py scripts\quality.py --sets "genuine=artifacts\qwen\teacher_wm_test" "ditto=artifacts\qwen\ditto_test" "r64_raw=artifacts\qwen\r64_raw_test" "r64_ditto=artifacts\qwen\r64_ditto_test" --output artifacts\quality_qwen_r64
    "QWEN CAPACITY DONE"
} else { "QWEN CAPACITY FAILED: training" }

# 3. Generation-seed variability (Llama, first 1000 C4 test prompts).
$teacher = "meta-llama/Llama-3.2-3B-Instruct"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$len = @("--prompts", "artifacts\c4_splits\test.jsonl", "--limit", "1000", "--tokens", "1000", "--min-total-length", "1101", "--static-cache")
foreach ($seed in 1042, 2042) {
    & $py scripts\generate_batched.py --model $teacher @len --seed $seed --output "artifacts\seeds\teacher_wm_test_s$seed"
    & $py scripts\generate_batched.py --model $small @len --seed $seed --ews artifacts\ditto_ews_llama1b\ews.json --alpha 4.5 --temperature 0.7 --output "artifacts\seeds\ditto_test_s$seed"
}
& $py scripts\score_records.py --records (Get-ChildItem artifacts\seeds -Directory | ForEach-Object { $_.FullName })
foreach ($seed in 1042, 2042) {
    & $py scripts\iwd_eval.py --genuine "artifacts\seeds\teacher_wm_test_s$seed" --calibration artifacts\c4\teacher_wm_calibration --spoofed "ditto=artifacts\seeds\ditto_test_s$seed" --lengths 200 1000 --bootstrap 1000 --output "artifacts\iwd_seed$seed"
}
"QUEUE DONE"
