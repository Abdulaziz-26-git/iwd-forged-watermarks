# Items 4 and 5 (2026-10-24): position/entropy windows, and a span-level decision

CPU-only analyses on the existing teacher features, at 1000 tokens. Scripts:
`scripts/window_cache.py` (compact per-token cache, `artifacts/position_window/cache/`),
`scripts/segstats.py` (vectorised S over any segment, identical to
`iwd.evaluate.residual_score`), `scripts/position_window.py` →
`artifacts/position_window/report.json`, and `scripts/span_decision.py` →
`artifacts/span_decision/report.json`. Spot check: the cache reproduces the joint
test exactly (genuine kept 0.989, 100 forged tokens at the end accepted 0.429).

## Item 4: defense against short forged endings

All systems: two-stage (KGW z > 4, then the statistics), one shared tail mass per
statistic, joint false rejection on genuine calibration texts ≤ 1%. Normalisers
and thresholds come from calibration only. Accepted share on test sets, with
prompt-level bootstrap 95% intervals.

| System | genuine kept | DITTO | rank 256 | full FT | α=10 | end 25 | end 50 | end 100 | end 250 | end 500 | middle 100 | start 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| document only | 0.986 | 0.009 | 0.155 | 0.137 | 0.068 | 0.927 | 0.823 | 0.659 | 0.451 | 0.320 | 0.437 | 0.015 |
| doc + shared window (current joint test) | 0.989 [0.984, 0.994] | 0.011 | 0.164 | 0.146 | 0.078 | 0.804 | 0.629 | 0.429 [0.399, 0.459] | 0.272 | 0.177 | 0.227 | 0.014 |
| doc + position-normalised window | 0.988 | 0.011 | 0.165 | 0.146 | 0.078 | 0.797 | 0.614 | 0.412 [0.381, 0.444] | 0.266 | 0.177 | 0.234 | 0.015 |
| doc + entropy-normalised window | 0.985 | 0.011 | 0.165 | 0.146 | 0.078 | 0.831 | 0.670 | 0.480 | 0.303 | 0.216 | 0.286 | 0.015 |
| doc + position-and-entropy window | 0.985 | 0.011 | 0.165 | 0.146 | 0.078 | 0.833 | 0.668 | 0.478 | 0.303 | 0.216 | 0.286 | 0.015 |
| doc + position window, 100 tokens | 0.987 | 0.011 | 0.162 | 0.143 | 0.078 | 0.799 | 0.615 | 0.416 | 0.266 | 0.203 | 0.227 | 0.011 |
| **doc + shared window + suffix scan** | **0.989** [0.985, 0.994] | 0.013 | 0.179 | 0.160 | 0.088 | **0.728** [0.699, 0.755] | **0.552** | **0.378** [0.349, 0.411] | 0.258 | 0.177 | 0.258 | 0.017 |
| oracle: S over the true forged span only, 1% | – | – | – | – | – | 0.762 | 0.554 | 0.374 | 0.234 | 0.148 | 0.191 | 0.009 |

The suffix scan is the largest S over the last m tokens, m ∈ {50, 100, 150, 200, 300, 500},
each divided by its 99th percentile on calibration. The oracle knows where the
forgery is and tests only those tokens. It is a ceiling for any method built on S.

Why the ceiling is low (forged span, documents passing KGW):

| Forged span | share of forged tokens with g(1−g) = 0 | spans with S = 0 exactly | spans containing an impossible token | mean top-entropy-bin tokens |
|---|---|---|---|---|
| last 25 | 0.95 | 0.72 | 0.28 | 3.3 |
| last 100 | 0.92 | 0.33 | 0.64 | 21.2 |
| last 500 | 0.96 | 0.11 | 0.86 | 50.7 |
| middle 100 | 0.87 | 0.16 | 0.81 | 36.0 |
| first 100 | 0.75 | 0.00 | 0.99 | 65.9 |

Takeaways:
1. **Thresholds that depend on position or entropy do not help materially.**
   Position-normalised windows move 100 forged tokens at the end from 42.9% to
   41.2% (intervals overlap). Entropy normalisation makes it worse (48.0%),
   because a forged ending has more high-entropy tokens than genuine late text,
   so it gets compared with the looser early-window strata.
2. **A suffix scan helps a little and reaches the oracle ceiling.** It cuts
   acceptance of 25 forged tokens at the end from 80.4% to 72.8%, and of 100 from
   42.9% to 37.8%, with genuine kept unchanged (98.9%). The cost is spread over
   the wholly forged attacks (rank 256 16.4 → 17.9%, full FT 14.6 → 16.0%, DITTO
   1.1 → 1.3%) and over a forgery in the middle (22.7 → 25.8%). Whether to adopt
   it is a judgement call; it targets one attack placement.
3. **The limit is evidence, not thresholds.** After 900 tokens the provider's
   truncated, watermarked distribution is almost always entirely green
   (g(1−g) = 0 for 99% of genuine tokens 900–1000). A forger who emits a green
   token there leaves no trace in a green-indicator statistic. Evidence comes
   only from "impossible" red tokens, which 36% of 100-token forged endings
   never emit. No window or threshold design on S can catch those, so short
   forged endings remain a stated limitation (negative result).
4. A remaining direction outside S: within the provider's support, a token's
   teacher log-probability still carries information (which green token was
   chosen), e.g. a span-level two-sided likelihood test. Not tried here.

## Item 5: span-level decision for mixed authorship

Sets: human h ∈ {100, 200} tokens, then provider text (benign) or DITTO text,
spliced (`attacks_human/`); genuine test documents; dilution sets.
"Provider label" = tokens the method states are provider-written.

**Methods.**
- *Windows* (current): tokens outside every flagged 200-token window are labelled provider-written.
- *Changepoint*: one boundary, either a non-provider prefix or a non-provider
  suffix, on a 10-token grid. The maximum-likelihood boundary under the Gaussian
  mean-shift model is argmax_b S([0,b)) (or S([b,L))).
- *Boundary reporting*: a boundary is reported only if the scan maximum exceeds
  its 1% quantile on genuine calibration.
- *Certification*: the remaining span is labelled provider-written only if it
  passes on its own. That means KGW z > 4, and S at most the 99th percentile of
  calibration S over the same token range.
- The variant reported below also skips k = 50 tokens after the boundary.
- *Power requirement (info ≥ v)*: the certified span must hold at least v units
  of watermark information, Σ g(1−g). Passing a test that had no power is not
  evidence.

| | genuine: boundary reported / provider recall | human 100 + provider: docs with provider span certified / precision | human 200 + provider: same | human 100 + DITTO: docs with any forged token labelled provider | human 200 + DITTO: same | DITTO (whole): same |
|---|---|---|---|---|---|---|
| windows (unflagged = provider) | 0.35% / 0.999 | 1.000 / 1.000 | 1.000 / 1.000 | 0.996 | 0.993 | 0.997 |
| changepoint, k=50 | 0.9% / 0.986 | 0.649 / 1.000 | 0.540 / 1.000 | 0.482 | 0.463 | 0.515 |
| changepoint, k=50, info ≥ 2 | 0.9% / 0.985 | 0.476 / 1.000 | 0.313 / 1.000 | 0.029 | 0.030 | 0.031 |
| **changepoint, k=50, info ≥ 5** | 0.9% / 0.984 | **0.323 / 1.000** | **0.186 / 1.000** | **0.000** | **0.001** | **0.008** |
| changepoint, k=50, info ≥ 10 | 0.9% / 0.982 | 0.154 / 1.000 | 0.072 / 1.000 | 0.000 | 0.000 | 0.008 |

For comparison, document-level IWD accepts 0.9% of DITTO. Today it certifies no
provider tokens in any human-mixed document, because it rejects them all.

Boundary localization (changepoint, documents with a reported boundary):

| | boundary reported | right direction | median error | within 50 tokens | lands ≥ 100 tokens inside provider text | windows: a window wholly in provider text flagged |
|---|---|---|---|---|---|---|
| human 100 + provider | 1.000 | 0.951 | 10 | 0.735 | **0.108** | 0.308 |
| human 200 + provider | 1.000 | 0.942 | 10 | 0.726 | **0.096** | 0.424 |
| forged first 100 | 0.983 | 0.888 | 40 | 0.690 | 0.118 | 0.008 |
| forged middle 100 | 0.736 | 0.975 | 30 | 0.660 | 0.253 | – |
| forged last 100 | 0.592 | 0.993 | 90 | 0.296 | 0.500 | 0.003 |

Takeaways:
1. **Labelling unflagged windows as provider-written is unsafe.** On wholly
   forged DITTO documents, 99.7% have tokens that no window flags. That is the
   item-4 problem again: much forged text carries no evidence. Windows should
   only say *where* a rejected document is inconsistent, never certify the rest.
2. **Certifying the leftover span is also unsafe without a power requirement.**
   Plain certification gives forged text a provider-written span in about half
   of DITTO documents (51.5%), because selecting the boundary leaves the
   evidence-free part behind.
3. **With a power requirement the span decision is safe and useful.** Requiring
   info ≥ 5 brings DITTO back to 0.8% (the document-level rate) and human + DITTO
   to 0–0.1%. It still certifies the provider span in 32% (h = 100) and 19%
   (h = 200) of benign human-mixed documents, with precision 1.000, where
   document-level IWD certifies 0%. Spurious boundaries on genuine documents stay
   at 0.9% (≤ 1% target), and genuine provider recall is 0.984.
4. **The changepoint localizes better than windows.** The boundary is within 10
   tokens (median) for human prefixes. It lands ≥ 100 tokens inside provider text
   in 10–11% of documents, against 31–42% for the window flags (problem (c) of
   the to-do item). For short forged endings it is poor (last 100: within 50
   tokens 30%), for the same no-evidence reason.
5. The main loss of recall is certification failing on spliced provider text,
   which continues a context it was not generated in. Skipping k = 50 tokens after
   the boundary raises certification from 50% to 65% (h = 100, no info
   requirement) at no cost in precision. The power requirement then trades about
   half of that recall for safety.

## Deviations and caveats
- Info thresholds (2, 5, 10, 20) and k (0, 20, 50) are swept and reported
  together; "info ≥ 5, k = 50" is chosen after seeing DITTO results. A clean
  choice would fix v on a held-out attack. The table shows the full trade-off.
- The human-mix sets are spliced, so the context mismatch after the boundary is
  partly an artefact of the construction (as in WEEK6 §5c).
- Certification thresholds are per-range 99th percentiles on calibration. They
  are not corrected for the boundary selection, which is why the power
  requirement is needed.
