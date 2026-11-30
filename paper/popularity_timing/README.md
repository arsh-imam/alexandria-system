# Post-outcome popularity and timing diagnostics

Run `python3 paper/popularity_timing/verify.py` (also included in the main reviewer command). The aggregate snapshot contains no raw questions, answers, prompts or question IDs. Public checks reproduce absolute benchmark arm scores from existing public data, quartile margins and differences, resource arithmetic, and tail/zone aggregate consistency. The quartile join and timing correlations themselves were calculated from authorized archived records, not reconstructed from public marginals.

## Popularity

All selected EXT07/08 PopQA items have subject popularity at least 109; all local items with s_pop below 100 were already ineligible in the exposure audit. The historical long-tail sample is different and not pooled. Rank the 200 selected PopQA items by s_pop, ties in original manifest order, and split into four groups of 50 questions (150 generations per arm). This grouping is post-outcome and does not preserve the original property allocation. It does not establish direct subject membership in the top-200,000 Wikipedia title list.

| Quartile | s_pop range | EXT07 Full minus Archive-off (pp) | EXT08 Full minus native-only (pp) | EXT08 prompt difference (pp) | Full auxiliary Wikipedia alias exposure (%) |
|---|---|---:|---:|---:|---:|
| 1 | 109–407 | +25.33 | +0.67 | 0 | 6 |
| 2 | 423–1,180 | +12.67 | +5.33 | +8 | 12 |
| 3 | 1,188–8,132 | +2.00 | +6.00 | +12 | 16 |
| 4 | 8,438–1,291,432 | −2.00 | +12.67 | +22 | 40 |

The opposing gradients are consistent with popularity-associated utility of the auxiliary representation and native search; they do not isolate causality, quantify the pooling penalty, estimate long-tail deployment effects, or establish semantic relevance. The EXT07 prompt counts were recovered from prompt_alias_visible in the archived resource ledger, reconciled against its frozen arm totals; its observed SHA-256 is retained in the original authorized report. The full report identity pins that value, rather than inventing a pre-outcome digest.

## Timing

All 2,400 EXT08 records contain one streaming completion. The ordinary streaming path records elapsed time to first visible content (including retrieval and other work), elapsed time after first visible content until stream completion, message-content token counts (excluding chat serialization overhead), and a count of content-bearing stream chunks, **not generated model tokens**. The residual wall minus search minus post-visible duration is arithmetic, not isolated prefill time. See the [evaluated engine](../replay/harness/native_only_model_engine_ext08_v2.py), and the [Full engine](../../src/model_engine.py).

Full/native-only means: search 4.300/2.135 s; time to first visible content 18.662/16.185 s; post-visible duration 3.535/3.876 s; message-content tokens 773.96/757.19; content-bearing chunks 31.01/31.48. Across the 1,200 paired differences, the wall-delay Pearson correlations are 0.8170 with message-content length, 0.8985 with time to first visible content, 0.3607 with post-visible duration and 0.2612 with chunk count. Correlations with constituent durations and residuals are partly mechanical, not independent explanatory tests.

Among the 60 pairs at or above the empirical paired wall-delay p95, 58 move from a Full grounded/tentative operating zone to native-only unverified (41/17 respectively), compared with 23/1,140 among other pairs. Tail medians: +556 message-content tokens, zero chunk difference, +15.48 s time to first visible content, +0.12 s post-visible duration and +15.22 s wall delay. This supports an association with evidence-bearing prompt length and time before visible output, not a claim of isolated prefill cost or causal mediation. Cache, order, thermal and other generation effects remain uncontrolled.

Runtime search timings are recovered from last_diag.timings, excluding the nine stale native-only dictionaries (Full n=1200; native-only n=1191). Mean rerank duration 3.505/1.691 s, deep retrieval 0.521/0.458 s, Full title/BM25/vector 0.034/0.056/0.088 s; native-only title/BM25/vector zero in valid dictionaries. These are instrumented stage durations with different denominators; do not sum medians or treat absent timing keys as zero. Independent archive-wrapper durations cover all observations and overlap deep retrieval. No new latency benchmark or exact prefill timing was performed.

## Authorized audit

```sh
python3 paper/popularity_timing/verify.py --report /path/to/D1412_FINAL_DIAGNOSTICS_V1.json
```

This verifies the exact original report hash and compares the public snapshot to all reported quartile endpoints, selected/prompt exposure, timing summaries, zone counts and retrieval-stage timings. The original archival script (d1412_final_diagnostics.py) was run on the original Pi records with a matching raw record-set digest; it is retained separately with the report and inputs, not executed by the public verifier. See counts.json for pinned inputs and report identity. The reported logical/physical storage distinctions and statistical limitations in earlier diagnostics still apply. No new inference, retrieval evaluation, judging, or hardware benchmark.
