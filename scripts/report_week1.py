"""Build a human-readable status report from measured pilot artifacts."""
import json
from pathlib import Path
from iwd.runtime import ROOT

def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))

teacher = read("artifacts/qwen_teacher_long/report.json")
student = read("artifacts/qwen_student_verified/report.json")
training = read("artifacts/lora_smoke/report.json")
long_training = read("artifacts/lora_long_smoke/report.json")
mismatch = read("artifacts/mismatch_pilot/report.json")
hours_generation = 10_000_000 / teacher["aggregate_tokens_per_second"] / 3600
hours_scoring = 10_000_000 / teacher["cached_scoring_tokens_per_second"] / 3600
rows = []
for name, report in [("Qwen 3B teacher", teacher), ("Qwen 1.5B student", student)]:
    rows.append(f'| {name} | {report["aggregate_tokens_per_second"]:.1f} | '
                f'{report["cached_scoring_tokens_per_second"]:.1f} | '
                f'{report["peak_reserved_gib"]:.2f} |')
epoch = training["estimated_9900_example_epoch_seconds_at_observed_lengths"]
text = f'''# Week-one pilot status

The local environment, watermark implementation, data split, generation, scoring,
LoRA backward pass, and preliminary model-mismatch control have been exercised.
This is an initial compute/correctness pilot, not completion of the week 1–2
DITTO reproduction milestone and not evidence of IWD detection performance.

## Actual hardware and measurements

Windows, RTX 5080 with 15.89 GiB VRAM, Python 3.12.14, PyTorch 2.8.0+cu128.
The proposal assumed a 24 GB GPU; this machine has 16 GB. The tested configurations fit.

| Run | Generation tokens/s | Cached scoring tokens/s | Peak reserved GiB |
| --- | ---: | ---: | ---: |
{chr(10).join(rows)}

Teacher: one prompt, two conditions (watermarked/unwatermarked), 1,000 tokens each,
with EOS suppressed until that length. Student: four prompts, two conditions,
up to 200 tokens with natural EOS. Batch size is one. Timing excludes model download
and load; each run includes a warmup. Peak memory includes diagnostic full-pass
scoring as well as generation/replay. These are small, workload-specific measurements.

LoRA: {training["steps"]} optimizer steps on eight genuine 3B-teacher Dolly outputs,
1.5B student, prompt loss masked, rank 8, q/v projections, AdamW, checkpointing.
All losses and gradients were finite; the adapter is saved. Peak reserved memory:
{training["peak_reserved_gib"]:.2f} GiB. Steady-state input throughput:
{training["steady_state_input_tokens_per_second"]:.0f} tokens/s.
At these short observed sequence lengths, 9,900 examples extrapolate to
{epoch / 60:.1f} minutes per epoch. This is NOT a measured full epoch or a validated
estimate for 1,000-token training examples or DITTO's final LoRA configuration.

A separate {long_training["steps"]}-step long-sequence stress test used a
1,000-token teacher continuation and peaked at
{long_training["peak_reserved_gib"]:.2f} GiB reserved memory. This repeats one
example and is not a representative epoch. Saved-adapter reload maximum next-token
logit differences were {training["adapter_reload_max_logit_error"]} (short) and
{long_training["adapter_reload_max_logit_error"]} (long).
The forced-length watermarked answer contains repeated table rows. It is useful
as a memory stress test, not evidence of output quality or a representative
training-loss benchmark. Review repetition and quality before scaling generation.

## Correctness finding and resolution

Generation colours match the pinned upstream KGW algorithm in CPU and CUDA tests.
Independent cached replay reproduced generation-time green mass exactly on these runs:
teacher maximum error {teacher["cached_replay_max_g_error"]},
student maximum error {student["cached_replay_max_g_error"]}.
The detector features now use cached replay.

Full-sequence bf16 scoring did NOT reproduce generation-time probabilities closely:
teacher maximum absolute green-mass difference {teacher["max_g_error"]:.4f},
student {student["max_g_error"]:.4f}. The failed initial check remains in
`artifacts/qwen_student_pilot/`. Full-pass outputs are diagnostic only.
The small 0.5B fp32 check differed by roughly 1.2e-5, but this does not establish
an fp32 solution for all larger models or lengths.

## Compute implication

At the measured teacher rate, generating 10M tokens alone would take approximately
{hours_generation:.1f} GPU-hours; replay-scoring 10M tokens would take another
{hours_scoring:.1f} hours. This illustrative serial estimate excludes distillation
generation/training, extraction, injection, controls, failures, and other overhead.
Actual mixed teacher/student workloads differ. Batching and a validated faster
scoring method may reduce the cost, but their gains have not been measured.
The proposal's “few tens of GPU-hours” and “scoring is cheaper” assumptions are
not supported by this implementation's current measurements. No proposal files
were edited.

Keep the first experiment to one model family and gamma=0.5/delta=3. Postpone the
extended parameter grid until batching, longer training, and attack extraction
memory have been profiled. The final full grid remains provisional.

## Data and control checks

The pinned Dolly file has 15,011 rows and 14,821 unique normalized prompts.
The deterministic split uses 9,900 training prompts, 100 held-out prompts, and
4,821 reserve prompts. Human answers are not teacher targets. Token IDs, revisions,
sampling configuration, seeds and stop reasons are retained.

The mismatch control scored {len(mismatch["records"])} teacher outputs under the 1.5B
model with matching token-ID mappings. Results are in
`artifacts/mismatch_pilot/report.json`. It is descriptive and cannot isolate size
from other model differences. No calibrated error-rate claim is made.

Natural EOS outputs keep their actual lengths; they are not padded into longer
evaluation bins. A forced-length run is a separately recorded decoding condition.
Future evaluation must report completion rates and group all truncations by prompt.

## Remaining work and blockers

1. Both Llama repositories are gated; this machine has no configured access.
   Qwen is the proposal's fallback, not the Llama Table 5 reproduction.
2. Validate student generation from the saved adapter and benchmark a representative
   training sample before 10k-example distillation. Adapter reload and short/long
   backward passes have been checked.
3. Match the documented DITTO generation/LoRA settings, train the full raw student,
   then integrate extraction and alpha=4.5 injection. The current smoke adapter
   is not a trained DITTO attack. Profile extraction with one worker first.
4. Reproduce the raw-student and full-DITTO TPR results with independent FPR
   calibration and prompt-level uncertainty. This has not been attempted yet.
5. Implement the remaining evaluation/classifier pipeline and baseline adapters.
   Residual-score/calibration primitives exist, but a complete calibrated IWD
   experiment does not.

Upstream revisions, archive hashes and licenses are retained. See README.md for
commands, policy differences and attribution. The test suite checks sampling,
upstream colours, residual scores, calibration and split integrity; model pilots
provide separate integration evidence.
'''
(ROOT / "reports" / "WEEK1_STATUS.md").write_text(text, encoding="utf-8")
print(ROOT / "reports" / "WEEK1_STATUS.md")
