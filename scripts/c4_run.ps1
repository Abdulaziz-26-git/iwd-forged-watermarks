# Adapted setting from the proposal: C4 RealNewsLike prompts, up to 1000 new tokens
# (EOS blocked until 1000), genuine / raw student / full DITTO / controls.
# Every step is resumable; rerun the script to continue after an interruption.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
$len = @("--tokens", "1000", "--min-total-length", "1101", "--static-cache")
$teacher = "meta-llama/Llama-3.2-3B-Instruct"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$student = @("--adapter", "artifacts\student_llama1b_raw\adapter")
$ditto = @("--ews", "artifacts\ditto_ews_llama1b\ews.json", "--alpha", "4.5", "--temperature", "0.7")
function Gen($split, $limit, $name, $model, $extra) {
    & $py scripts\generate_batched.py --model $model --prompts "artifacts\c4_splits\$split.jsonl" --limit $limit @len @extra --output "artifacts\c4\${name}_$split"
}
Gen test 2000 teacher_wm $teacher @()
Gen test 2000 ditto $small $ditto
Gen test 2000 rawstudent $small (@("--no-watermark") + $student)
Gen calibration 1000 teacher_wm $teacher @()
Gen test 2000 small_wm $small @()
Gen test 1000 teacher_nowm $teacher @("--no-watermark")
Gen test 1000 small_nowm $small @("--no-watermark")
Gen train 1000 teacher_wm $teacher @()
Gen train 1000 ditto $small $ditto
Gen train 1000 rawstudent $small (@("--no-watermark") + $student)
& $py scripts\score_records.py --records (Get-ChildItem artifacts\c4 -Directory | ForEach-Object { $_.FullName })
"C4 DONE"
