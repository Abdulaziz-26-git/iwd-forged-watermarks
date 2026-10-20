# Stronger attacker: 8x LoRA rank and 10x learning rate on the same distillation data,
# then raw and DITTO generations on the C4 attack prompts, scoring and evaluation.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$common = @("--prompts", "artifacts\c4_splits\test.jsonl", "--limit", "1000", "--tokens", "1000", "--min-total-length", "1101", "--static-cache", "--temperature", "0.7")
& $py -m iwd.train_student --records artifacts\teacher_llama3b_dolly\records.jsonl --model $small --rank 64 --lr 1e-4 --output artifacts\student_llama1b_r64
if (-not (Test-Path artifacts\student_llama1b_r64\adapter\adapter_config.json)) { "STRONG TRAINING FAILED"; exit 1 }
& $py scripts\ditto_extract.py --adapter artifacts\student_llama1b_r64\adapter --records artifacts\teacher_llama3b_dolly\records.jsonl --output artifacts\ditto_ews_llama1b_r64
& $py scripts\generate_batched.py --model $small @common --no-watermark --adapter artifacts\student_llama1b_r64\adapter --output artifacts\attacks\r64_raw
& $py scripts\generate_batched.py --model $small @common --ews artifacts\ditto_ews_llama1b_r64\ews.json --alpha 4.5 --output artifacts\attacks\r64_ditto
& $py scripts\score_records.py --records artifacts\attacks\r64_raw artifacts\attacks\r64_ditto
& $py scripts\iwd_eval.py --genuine artifacts\c4\teacher_wm_test --calibration artifacts\c4\teacher_wm_calibration --spoofed r64_raw=artifacts\attacks\r64_raw r64_ditto=artifacts\attacks\r64_ditto --lengths 100 200 500 1000 --bootstrap 200 --output artifacts\iwd_attacks_r64
& $py scripts\quality.py --sets r64_raw=artifacts\attacks\r64_raw r64_ditto=artifacts\attacks\r64_ditto --output artifacts\quality_r64
"STRONG DONE"
