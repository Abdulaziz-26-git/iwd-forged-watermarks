# Week-three status: first DITTO check (raw student)

## What ran

| Step | Output | Size |
| --- | --- | --- |
| Batched generation (`src/iwd/batched.py`) | about 550–650 tok/s on Llama/Qwen 3B; 15x the week-1 rate | tests: `tests/test_batched.py` |
| Llama-3.2-3B watermarked teacher, Dolly train prompts | `artifacts/teacher_llama3b_dolly` | 9,900 answers, 4.87M tokens, green 0.80 |
| Qwen2.5-3B watermarked teacher (extended tier) | `artifacts/teacher_qwen3b_dolly` | 9,900 answers, 5.02M tokens, green 0.76 |
| Llama-3.2-1B raw student, DITTO's LoRA recipe | `artifacts/student_llama1b_raw` | r8, all linear layers, lr 1e-5, 3 epochs |
| Evaluation texts on 1,000 held-out reserve prompts | `artifacts/eval_llama3b_wm`, `eval_llama3b_nowm`, `eval_llama1b_rawstudent` | about 0.5M tokens each |

Decoding follows DITTO's teacher setting: temperature 0.6, top-k 50, top-p 0.9, 512 new tokens, and EOS blocked until prompt plus answer reach 542 tokens.

## Result (`artifacts/ditto_check/report.json`)

KGW detector acceptance of the raw student's text (paper, Table 5, Dolly, Llama-3.2-1B, distill-only: 0.44):

| Detector rule | Genuine teacher | Raw student |
| --- | ---: | ---: |
| DITTO's rule: all tokens, z > 4 | 0.980 | **0.378** (95% CI 0.349–0.410) |
| All tokens, empirical 1% FPR (threshold z = 7.16) | 0.931 | 0.155 (0.133–0.178) |
| Repeated (previous, token) pairs counted once, empirical 1% FPR (z = 2.14) | 0.983 | 0.163 |
| Repeated pairs counted once, z > 4 | 0.889 | 0.002 |

Under DITTO's own detection rule we get 0.38 against the paper's 0.44: the same regime, slightly lower and outside our interval. Likely causes: our held-out prompts, LoRA settings copied from the repository's example YAML (which may differ from the paper's runs), and per-row rather than padded-batch minimum length.

## Finding: the forced length makes repetition dominate

Because EOS is blocked until about 512 tokens, outputs loop. Repeated (previous, token) pairs make up 49% of unwatermarked teacher text, 60% of watermarked teacher text, and **76% of raw-student text**. Under the all-token count, unwatermarked text has a heavy z tail (99th percentile 7.16 rather than about 2.3). Most of the raw student's acceptance at z > 4 disappears once repeats are counted once (0.378 → 0.002). Much of the "inherited watermark" in this setting is degenerate repetition of green bigrams.

Implications:
1. Report DITTO-comparable numbers with DITTO's rule, and always next to the repeat-aware calibrated rule.
2. The repeat-aware KGW detector is itself a strong, cheap baseline against raw distillation. IWD must be compared with it, not only with the naive z-score.
3. Full DITTO (extraction plus injection) may produce less repetitive text; check this before drawing conclusions.
4. Our own evaluation setting (C4 prefixes, natural stopping) should avoid forced-length repetition.

## Next

- DITTO extraction and injection (alpha = 4.5) on the trained student, then the 0.86 check.
- C4 RealNewsLike prompts for the adapted evaluation set; score with `score_batch`; first IWD numbers.
