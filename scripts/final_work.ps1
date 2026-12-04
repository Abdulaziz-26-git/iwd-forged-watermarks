# GPU work for the final report (mid-point to-do items 1, 3 and 6). Every step is
# resumable: rerun the script to continue after an interruption. Log: artifacts\final_work.log
#  A. Item 3, held-out student on a disjoint pool: rank 8 on the 4821 reserve-prompt teacher
#     answers only (no prompt shared with the 9900 main answers), with its own EWS. Its
#     same-size main-pool counterpart is data_size\n4950 (4950 main answers).
#  B. Item 1, prompt-free IWD: rescore with a fixed generic prompt, with the nearest logged
#     prompt (scripts\nearest_prompt.py writes prompt_map.jsonl), and without any prompt for the
#     sets that lack it (drop-first-tokens and high-entropy-only variants are computed on CPU).
#  C. Item 6, milder loop suppression on the strongest student (rank 256 + DITTO): the earlier
#     adaptive attacks (no-repeat 4-gram, penalty 1.2) left the student's distribution entirely.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$common = @("--model", $small, "--prompts", "artifacts\c4_splits\test.jsonl", "--limit", "1000", "--tokens", "1000",
            "--min-total-length", "1101", "--static-cache", "--temperature", "0.7")

# A. disjoint-pool student
$records = "artifacts\teacher_llama3b_dolly_reserve\records.jsonl"
$student = "artifacts\student_llama1b_disjoint"
$out = "artifacts\disjoint"
if (-not (Test-Path "$student\adapter\adapter_config.json")) {
    & $py -m iwd.train_student --records $records --model $small --batch-size 1 --accumulation 4 --output $student
}
if (-not (Test-Path "$student\adapter\adapter_config.json")) { "DISJOINT TRAINING FAILED"; exit 1 }
if (-not (Test-Path "$out\ews\ews.json")) {
    & $py scripts\ditto_extract.py --adapter "$student\adapter" --records $records --output "$out\ews"
}
& $py scripts\generate_batched.py @common --no-watermark --adapter "$student\adapter" --output "$out\raw"
& $py scripts\generate_batched.py @common --ews "$out\ews\ews.json" --alpha 4.5 --output "$out\ditto"
& $py scripts\score_records.py --records "$out\raw" "$out\ditto"
& $py scripts\hash_features.py --records "$out\raw" "$out\ditto" artifacts\data_size\n4950_raw artifacts\data_size\n4950_ditto
"DISJOINT DONE"

# B. prompt-free scoring
$c4 = "artifacts\c4"
$dirs = @("$c4\teacher_wm_calibration", "$c4\teacher_wm_test", "$c4\ditto_test", "$c4\rawstudent_test", "$c4\small_wm_test",
          "artifacts\attacks\r256_ditto", "artifacts\attacks\full_ditto", "artifacts\attacks\alpha10")
& $py scripts\score_records.py --records @dirs --prompt-map prompt_map.jsonl --features-name features_nearest.jsonl
& $py scripts\score_records.py --records @dirs --generic-prompt "The following is an excerpt from a news article:" --features-name features_generic.jsonl
& $py scripts\score_records.py --records @dirs --no-prompt --features-name features_noprompt.jsonl
"PROMPT-FREE DONE"

# C. milder loop suppression, rank 256 + DITTO
$root = "artifacts\attacks_adaptive"
$ews = "artifacts\ditto_ews_llama1b_r256\ews.json"
& $py scripts\generate_batched.py @common --alpha 4.5 --ews $ews --no-repeat-ngram 8 --output "$root\r256_nrng8"
& $py scripts\generate_batched.py @common --alpha 4.5 --ews $ews --repetition-penalty 1.05 --output "$root\r256_rep105"
& $py scripts\generate_batched.py @common --alpha 4.5 --ews $ews --repetition-penalty 1.1 --output "$root\r256_rep11"
$sets = @("r256_nrng8", "r256_rep105", "r256_rep11")
& $py scripts\score_records.py --records ($sets | ForEach-Object { "$root\$_" })
& $py scripts\hash_features.py --records ($sets | ForEach-Object { "$root\$_" })
& $py scripts\quality.py --sets "genuine=artifacts\c4\teacher_wm_test" ($sets | ForEach-Object { "$_=$root\$_" }) --output artifacts\quality_adaptive_mild
"FINAL WORK DONE"
