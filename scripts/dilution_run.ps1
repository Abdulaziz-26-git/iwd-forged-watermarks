# ML Security: the dilution attack with every forged token generated in context.
# Replaces the spliced version (mix_build.py), whose forged tails continued a
# context they were not generated in. 1000 C4 test prompts, 1000-token documents.
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:HF_HUB_OFFLINE = "1"
$py = ".\.venv\Scripts\python.exe"
$small = "meta-llama/Llama-3.2-1B-Instruct"
$teacher = "meta-llama/Llama-3.2-3B-Instruct"
$genuine = "artifacts\c4\teacher_wm_test"
$ditto = @("--model", $small, "--ews", "artifacts\ditto_ews_llama1b\ews.json", "--alpha", "4.5",
           "--temperature", "0.7", "--source-name", "ditto")
$wm = @("--model", $teacher, "--temperature", "0.6", "--source-name", "teacher")
$root = "artifacts\attacks_dilution"

# Forged tail of f tokens: genuine [0, 1000-f), DITTO [1000-f, 1000).
foreach ($f in 25, 50, 100, 250, 500) {
    & $py scripts\generate_prefixed.py --records $genuine --keep (1000 - $f) --tokens $f @ditto --output "$root\suffix$f"
}
# Forged segment in the middle: genuine [0, 450), DITTO [450, 550), teacher [550, 1000).
& $py scripts\generate_prefixed.py --records $genuine --keep 450 --tokens 100 @ditto --output "$root\_sandwich_step1"
& $py scripts\generate_prefixed.py --records "$root\_sandwich_step1" --keep 550 --tokens 450 @wm --output "$root\middle100"
# Forged opening, then the attacker asks the teacher to continue: DITTO [0, 100), teacher [100, 1000).
& $py scripts\generate_prefixed.py --records artifacts\c4\ditto_test --keep 100 --tokens 900 @wm --input-label ditto --output "$root\open100"

$sets = @("suffix25", "suffix50", "suffix100", "suffix250", "suffix500", "middle100", "open100")
& $py scripts\score_records.py --records ($sets | ForEach-Object { "$root\$_" })
$spoofed = @("ditto=artifacts\c4\ditto_test") + ($sets | ForEach-Object { "$_=$root\$_" })
& $py scripts\iwd_eval.py --genuine $genuine --calibration artifacts\c4\teacher_wm_calibration --spoofed @spoofed --lengths 200 500 1000 --bootstrap 1000 --output artifacts\iwd_dilution
& $py scripts\quality.py --sets "genuine=$genuine" @spoofed --output artifacts\quality_dilution
"DILUTION DONE"
