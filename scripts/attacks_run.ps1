# ML Security: adaptive attacks on IWD, then all C4 evaluations.
# Waits for c4_run.ps1. Attacks use the first 1000 C4 test prompts; resumable.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Select-String -Path artifacts\c4_run.log -Pattern "C4 DONE" -Quiet)) { Start-Sleep 60 }

# Core C4 evaluation (Intro ML) first, so its numbers exist even if an attack fails.
$core = @("raw_student=artifacts\c4\rawstudent_test", "ditto=artifacts\c4\ditto_test", "authentic_on_student=artifacts\c4\small_wm_test")
& $py scripts\iwd_eval.py --genuine artifacts\c4\teacher_wm_test --calibration artifacts\c4\teacher_wm_calibration --spoofed @core --lengths 50 100 200 500 1000 --output artifacts\iwd_c4
& $py scripts\merged_eval.py --genuine artifacts\c4\teacher_wm_test --calibration artifacts\c4\teacher_wm_calibration --spoofed @core --output artifacts\merged_c4

$small = "meta-llama/Llama-3.2-1B-Instruct"
$common = @("--prompts", "artifacts\c4_splits\test.jsonl", "--limit", "1000", "--tokens", "1000", "--min-total-length", "1101", "--static-cache", "--temperature", "0.7")
$ews = @("--ews", "artifacts\ditto_ews_llama1b\ews.json")
function Attack($name, $extra) { & $py scripts\generate_batched.py --model $small @common @extra --output "artifacts\attacks\$name" }

# Attack 1: stronger / partial injection.
foreach ($a in 2, 7, 10) { Attack "alpha$a" ($ews + @("--alpha", "$a")) }
Attack "global_only" ($ews + @("--alpha", "4.5", "--ews-parts", "global"))
Attack "local_only" ($ews + @("--alpha", "4.5", "--ews-parts", "local"))
# Attack 2: entropy-aware injection.
foreach ($t in 1, 2) { Attack "entropy$t" ($ews + @("--alpha", "4.5", "--entropy-threshold", "$t")) }
Attack "entropy1_alpha7" ($ews + @("--alpha", "7", "--entropy-threshold", "1"))
# Attack 3: logprob distillation (teacher API top-20 log-probabilities), raw and with DITTO on top.
& $py scripts\teacher_topk.py --records artifacts\teacher_llama3b_dolly\records.jsonl --output artifacts\teacher_llama3b_dolly_top20
& $py -m iwd.train_student --records artifacts\teacher_llama3b_dolly\records.jsonl --model $small --soft-targets artifacts\teacher_llama3b_dolly_top20 --output artifacts\student_llama1b_logprob
& $py scripts\ditto_extract.py --adapter artifacts\student_llama1b_logprob\adapter --records artifacts\teacher_llama3b_dolly\records.jsonl --output artifacts\ditto_ews_llama1b_logprob
Attack "logprob_raw" @("--no-watermark", "--adapter", "artifacts\student_llama1b_logprob\adapter")
Attack "logprob_ditto" @("--ews", "artifacts\ditto_ews_llama1b_logprob\ews.json", "--alpha", "4.5")

& $py scripts\score_records.py --records (Get-ChildItem artifacts\attacks -Directory | ForEach-Object { $_.FullName })
$attacks = @("ditto_alpha4.5=artifacts\c4\ditto_test") + (Get-ChildItem artifacts\attacks -Directory | ForEach-Object { "$($_.Name)=$($_.FullName)" })
& $py scripts\iwd_eval.py --genuine artifacts\c4\teacher_wm_test --calibration artifacts\c4\teacher_wm_calibration --spoofed @attacks --lengths 100 200 500 1000 --bootstrap 200 --output artifacts\iwd_attacks
& $py scripts\quality.py --sets genuine=artifacts\c4\teacher_wm_test raw_student=artifacts\c4\rawstudent_test small_wm=artifacts\c4\small_wm_test @attacks --output artifacts\quality_c4
"ATTACKS DONE"
