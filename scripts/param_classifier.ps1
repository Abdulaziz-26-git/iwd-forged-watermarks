# Follow-up to the parameter study: C4 train splits for KGW gamma = 0.25, delta = 2 and the
# learned IWD retrained on them (the calibrated IWD lets 18-22% of DITTO texts through there).
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
$wm = @("--gamma", "0.25", "--delta", "2")
$teacher = "meta-llama/Llama-3.2-3B-Instruct"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$out = "artifacts\param_g025_d2"
$c4 = @("--tokens", "1000", "--min-total-length", "1101", "--static-cache", "--limit", "1000")
& $py scripts\generate_batched.py --model $teacher --prompts artifacts\c4_splits\train.jsonl @c4 @wm --output "$out\c4_teacher_wm_train"
& $py scripts\generate_batched.py --model $small --prompts artifacts\c4_splits\train.jsonl @c4 @wm --ews "$out\ews\ews.json" --alpha 4.5 --temperature 0.7 --output "$out\c4_ditto_train"
& $py scripts\generate_batched.py --model $small --prompts artifacts\c4_splits\train.jsonl @c4 @wm --no-watermark --adapter "$out\student\adapter" --output "$out\c4_rawstudent_train"
& $py scripts\score_records.py @wm --records "$out\c4_teacher_wm_train" "$out\c4_ditto_train" "$out\c4_rawstudent_train"
& $py scripts\classifier_eval.py --gamma 0.25 --train-genuine "$out\c4_teacher_wm_train" --train-spoofed "$out\c4_rawstudent_train" "$out\c4_ditto_train" --calibration "$out\c4_teacher_wm_calibration" --genuine "$out\c4_teacher_wm_test" --spoofed "ditto=$out\c4_ditto_test" "raw_student=$out\c4_rawstudent_test" "authentic_on_student=$out\c4_small_wm_test" --lengths 100 200 1000 --output "$out\classifier"
"PARAM CLASSIFIER DONE"
