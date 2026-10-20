# Second GPU queue, after final_queue.ps1:
#   1. human-text mixing (stretch item): score and evaluate the spliced sets;
#   2. CDG-KD* spoofing (stretch item): reference student, contrastive data,
#      spoofing student, C4 evaluation. Its data step ran out of memory here;
#      cdgkd_tier.ps1 reruns it (from the reference student on) with a token budget.
# Every step is resumable.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
$teacher = "meta-llama/Llama-3.2-3B-Instruct"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$genuine = "artifacts\c4\teacher_wm_test"
$cal = "artifacts\c4\teacher_wm_calibration"

# 1. Human-text mixing.
$human = Get-ChildItem artifacts\attacks_human -Directory | ForEach-Object { $_.FullName }
& $py scripts\score_records.py --records @human
$hsets = Get-ChildItem artifacts\attacks_human -Directory | ForEach-Object { "$($_.Name)=$($_.FullName)" }
& $py scripts\iwd_eval.py --genuine $genuine --calibration $cal --spoofed @hsets --lengths 200 1000 --bootstrap 1000 --output artifacts\iwd_human
& $py scripts\window_eval.py --conditions (Get-ChildItem artifacts\attacks_human -Directory | ForEach-Object { "$($_.Name)=attacks_human\$($_.Name)" }) --windows 200 --output artifacts\window_eval_human
"HUMAN DONE"

# 2. CDG-KD*.
& $py scripts\generate_batched.py --model $teacher --limit 9900 --no-watermark --output artifacts\teacher_llama3b_dolly_nowm
$reference = "artifacts\student_llama1b_nowm"
if (-not (Test-Path "$reference\adapter\adapter_config.json")) {
    & $py -m iwd.train_student --records artifacts\teacher_llama3b_dolly_nowm\records.jsonl --model $small --batch-size 1 --accumulation 4 --include-unwatermarked --output $reference
}
& $py scripts\cdgkd_generate.py --student artifacts\student_llama1b_raw\adapter --reference "$reference\adapter" --limit 9900 --output artifacts\cdgkd_data
$spoof = "artifacts\student_llama1b_cdgkd"
if (-not (Test-Path "$spoof\adapter\adapter_config.json")) {
    & $py -m iwd.train_student --records artifacts\cdgkd_data\records.jsonl --model $small --batch-size 1 --accumulation 4 --include-unwatermarked --output $spoof
}
$common = @("--prompts", "artifacts\c4_splits\test.jsonl", "--limit", "1000", "--tokens", "1000", "--min-total-length", "1101", "--static-cache", "--temperature", "0.7")
& $py scripts\generate_batched.py --model $small @common --no-watermark --adapter "$spoof\adapter" --output artifacts\attacks\cdgkd_raw
& $py scripts\score_records.py --records artifacts\attacks\cdgkd_raw
& $py scripts\iwd_eval.py --genuine $genuine --calibration $cal --spoofed "cdgkd=artifacts\attacks\cdgkd_raw" "ditto=artifacts\c4\ditto_test" --lengths 200 1000 --bootstrap 1000 --output artifacts\iwd_cdgkd
& $py scripts\window_eval.py --conditions "cdgkd=attacks\cdgkd_raw" --windows 200 --output artifacts\window_eval_cdgkd
& $py scripts\quality.py --sets "genuine=$genuine" "cdgkd=artifacts\attacks\cdgkd_raw" --output artifacts\quality_cdgkd
"QUEUE2 DONE"
