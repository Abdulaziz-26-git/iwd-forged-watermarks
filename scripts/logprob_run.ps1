# Attack 3 (logprob distillation), rerun after teacher_topk ran out of memory at a
# 24k token budget. Waits for attacks_run.ps1, then re-evaluates all attacks.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Select-String -Path artifacts\attacks_run.log -Pattern "ATTACKS DONE" -Quiet)) { Start-Sleep 60 }
$small = "meta-llama/Llama-3.2-1B-Instruct"
$common = @("--prompts", "artifacts\c4_splits\test.jsonl", "--limit", "1000", "--tokens", "1000", "--min-total-length", "1101", "--static-cache", "--temperature", "0.7")
& $py scripts\teacher_topk.py --records artifacts\teacher_llama3b_dolly\records.jsonl --output artifacts\teacher_llama3b_dolly_top20
& $py -m iwd.train_student --records artifacts\teacher_llama3b_dolly\records.jsonl --model $small --soft-targets artifacts\teacher_llama3b_dolly_top20 --output artifacts\student_llama1b_logprob
if (-not (Test-Path artifacts\student_llama1b_logprob\adapter\adapter_config.json)) { "LOGPROB TRAINING FAILED"; exit 1 }
& $py scripts\ditto_extract.py --adapter artifacts\student_llama1b_logprob\adapter --records artifacts\teacher_llama3b_dolly\records.jsonl --output artifacts\ditto_ews_llama1b_logprob
& $py scripts\generate_batched.py --model $small @common --no-watermark --adapter artifacts\student_llama1b_logprob\adapter --output artifacts\attacks\logprob_raw
& $py scripts\generate_batched.py --model $small @common --ews artifacts\ditto_ews_llama1b_logprob\ews.json --alpha 4.5 --output artifacts\attacks\logprob_ditto
& $py scripts\score_records.py --records artifacts\attacks\logprob_raw artifacts\attacks\logprob_ditto
$attacks = @("ditto_alpha4.5=artifacts\c4\ditto_test") + (Get-ChildItem artifacts\attacks -Directory | ForEach-Object { "$($_.Name)=$($_.FullName)" })
& $py scripts\iwd_eval.py --genuine artifacts\c4\teacher_wm_test --calibration artifacts\c4\teacher_wm_calibration --spoofed @attacks --lengths 100 200 500 1000 --bootstrap 200 --output artifacts\iwd_attacks
& $py scripts\quality.py --sets genuine=artifacts\c4\teacher_wm_test raw_student=artifacts\c4\rawstudent_test small_wm=artifacts\c4\small_wm_test @attacks --output artifacts\quality_c4
"LOGPROB DONE"
