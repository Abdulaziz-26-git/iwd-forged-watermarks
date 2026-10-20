# Distillation-data study (optional experiment): how does the attack scale with the amount
# of watermarked teacher text? Rank-8 students on 1/4, 1/2 and 1.5x the main 9900 Dolly answers
# (1.5x adds 4821 answers on the Dolly reserve prompts, same decoding), plus the strongest
# attacker (rank 64, lr 1e-4) on 1.5x. Each student gets its own EWS, extracted only from the
# data it saw; then raw and DITTO generations on the C4 attack prompts, scoring, evaluation.
# New students train at batch 1 x accumulation 4 (2 x 2 OOMs on some data; same effective batch).
# Every step is resumable; rerun the script to continue after an interruption.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
$teacher = "meta-llama/Llama-3.2-3B-Instruct"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$out = "artifacts\data_size"
$common = @("--prompts", "artifacts\c4_splits\test.jsonl", "--limit", "1000", "--tokens", "1000", "--min-total-length", "1101", "--static-cache", "--temperature", "0.7")
& $py scripts\generate_batched.py --model $teacher --prompts artifacts\dolly_splits\reserve.jsonl --limit 4821 --output artifacts\teacher_llama3b_dolly_reserve
& $py -c @"
from pathlib import Path
out = Path(r'$out'); out.mkdir(parents=True, exist_ok=True)
main = Path(r'artifacts\teacher_llama3b_dolly\records.jsonl').read_text(encoding='utf-8').splitlines()
extra = Path(r'artifacts\teacher_llama3b_dolly_reserve\records.jsonl').read_text(encoding='utf-8').splitlines()
assert len(main) == 9900 and len(extra) == 4821, (len(main), len(extra))
for n, lines in ((2475, main[:2475]), (4950, main[:4950]), (14721, main + extra)):
    (out / f'records_{n}.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
"@
function Attack($name, $extra) {
    $student = "artifacts\student_llama1b_$name"
    & $py -m iwd.train_student --records "$out\records_$($extra.n).jsonl" --model $small --batch-size 1 --accumulation 4 @($extra.train) --output $student
    if (-not (Test-Path "$student\adapter\adapter_config.json")) { "DATA SIZE TRAINING FAILED ($name)"; exit 1 }
    & $py scripts\ditto_extract.py --adapter "$student\adapter" --records "$out\records_$($extra.n).jsonl" --output "$out\ews_$name"
    & $py scripts\generate_batched.py --model $small @common --no-watermark --adapter "$student\adapter" --output "$out\${name}_raw"
    & $py scripts\generate_batched.py --model $small @common --ews "$out\ews_$name\ews.json" --alpha 4.5 --output "$out\${name}_ditto"
    & $py scripts\score_records.py --records "$out\${name}_raw" "$out\${name}_ditto"
}
Attack "n2475" @{n = 2475; train = @()}
Attack "n4950" @{n = 4950; train = @()}
Attack "n14721" @{n = 14721; train = @()}
Attack "r64_n14721" @{n = 14721; train = @("--rank", "64", "--lr", "1e-4")}
$sets = foreach ($name in "n2475", "n4950", "n14721", "r64_n14721") { "${name}_raw=$out\${name}_raw"; "${name}_ditto=$out\${name}_ditto" }
& $py scripts\iwd_eval.py --genuine artifacts\c4\teacher_wm_test --calibration artifacts\c4\teacher_wm_calibration --spoofed @sets --lengths 100 200 500 1000 --bootstrap 200 --output "$out\iwd_eval"
& $py scripts\quality.py --sets @sets --output "$out\quality"
& $py scripts\classifier_eval.py --spoofed @sets --output "$out\classifier"
"DATA SIZE DONE"
