# Held-out student from the proposal: a second LoRA run with a different training
# seed on the same 10k teacher answers, then its raw outputs, teacher scoring and IWD.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
& $py -m iwd.train_student --records artifacts\teacher_llama3b_dolly\records.jsonl --model meta-llama/Llama-3.2-1B-Instruct --seed 43 --output artifacts\student_llama1b_raw_seed43
& $py scripts\generate_batched.py --model meta-llama/Llama-3.2-1B-Instruct --prompts artifacts\dolly_splits\reserve.jsonl --limit 1000 --no-watermark --adapter artifacts\student_llama1b_raw_seed43\adapter --output artifacts\eval_llama1b_rawstudent_seed43
& $py scripts\score_records.py --records artifacts\eval_llama1b_rawstudent_seed43
& $py scripts\iwd_eval.py --genuine artifacts\eval_llama3b_wm --spoofed raw_student=artifacts\eval_llama1b_rawstudent ditto=artifacts\eval_llama1b_ditto authentic_on_student=artifacts\eval_llama1b_wm raw_student_seed43=artifacts\eval_llama1b_rawstudent_seed43 --output artifacts\iwd_first
