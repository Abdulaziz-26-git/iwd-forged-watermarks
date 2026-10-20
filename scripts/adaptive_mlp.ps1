# ML8502 proposed work (ii): adaptive attacks on the combined detector.
# The learned detector leans on repetition and teacher likelihood, so the attacker
# suppresses loops at decoding time (repetition penalty, no-repeat n-grams) on top
# of its strongest students. Same prompts, lengths and DITTO settings as the
# capacity attacks (strong_student_r256.ps1, full_finetune.ps1).
# Waits for semantic_tier.ps1 (the end of the GPU queue). Every step is resumable.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
while (-not (Test-Path artifacts\semantic_tier.log) -or -not (Select-String -Path artifacts\semantic_tier.log -Pattern "CONTRASTIVE DONE|CONTRASTIVE FAILED" -Quiet)) { Start-Sleep 60 }
$small = "meta-llama/Llama-3.2-1B-Instruct"
$common = @("--model", $small, "--prompts", "artifacts\c4_splits\test.jsonl", "--limit", "1000", "--tokens", "1000",
            "--min-total-length", "1101", "--static-cache", "--temperature", "0.7", "--alpha", "4.5")
$root = "artifacts\attacks_adaptive"
& $py scripts\generate_batched.py @common --ews artifacts\ditto_ews_llama1b\ews.json --no-repeat-ngram 4 --output "$root\ditto_nrng4"
& $py scripts\generate_batched.py @common --ews artifacts\ditto_ews_llama1b_r256\ews.json --no-repeat-ngram 4 --output "$root\r256_nrng4"
& $py scripts\generate_batched.py @common --ews artifacts\ditto_ews_llama1b_r256\ews.json --repetition-penalty 1.2 --output "$root\r256_rep12"
& $py scripts\generate_batched.py @common --ews artifacts\ditto_ews_llama1b_full\ews.json --no-repeat-ngram 4 --output "$root\full_nrng4"
$sets = @("ditto_nrng4", "r256_nrng4", "r256_rep12", "full_nrng4")
& $py scripts\score_records.py --records ($sets | ForEach-Object { "$root\$_" })
& $py scripts\combined_defense.py --extra ($sets | ForEach-Object { "$_=attacks_adaptive\$_" }) --output artifacts\combined_defense_adaptive
& $py scripts\quality.py --sets "genuine=artifacts\c4\teacher_wm_test" ($sets | ForEach-Object { "$_=$root\$_" }) --output artifacts\quality_adaptive
"ADAPTIVE DONE"
