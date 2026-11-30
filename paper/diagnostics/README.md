# Post-outcome deployment diagnostics

These are additional analyses of the archived EXT08 comparison (400 questions, three paired replicates, 2,400 responses). They are not new experiments and were not preregistered primary endpoints. Run from the repository root:

```sh
python3 paper/diagnostics/verify.py
```

The public [counts](counts.json) contain only aggregate counts, archived audit coverage and input hashes. The verifier recomputes rates, missing-value bounds and cross-tab margins, and reconciles the answer margins, selected slots and directly observed reranker workload with existing public inputs. It does not replay raw events or independently rescore omitted answer text. For authorized reviewers with the private handoff:

```sh
python3 paper/diagnostics/export_counts.py /path/to/ALEXANDRIA_D149_FINAL_EVALUATION_HANDOFF_V1.zip
```

This verifies the private handoff and its members and checks the reduction against the public aggregate snapshot. It does not redistribute that handoff. The public counts are a transcription of the verified archived summaries; the exporter provides a separate exact check of the transcription.

## Exposure and outcomes

An exposure is the presence of at least one complete accepted reference alias in passage text, using the frozen whole-token matcher. It is not semantic support or factual correctness. The prompt stage uses the saved system messages matched to actual completion messages and the first 120 whitespace-separated words of each selected passage. Titles and the question are not counted as passage-text exposure. All selected and prompt observations are available. Nine native-only candidate-stage observations (three questions, three replicates) are conservatively unavailable in the original diagnostic export. Bounds assign missing binary values in both directions over the scheduled denominator; they are not confidence intervals.

| Benchmark | Full prompt | Native-only prompt | Difference |
|---|---:|---:|---:|
| PopQA | 297/600 | 234/600 | +10.50 pp |
| EntityQuestions | 318/600 | 306/600 | +2.00 pp |

The corresponding selected-passage differences were +10.00 and +1.00 pp; answer containment differences were +6.17 and −0.83 pp. The candidate-stage advantages do not survive selection equally in both benchmarks. These are associations, not isolated component effects.

The paired prompt cross-tabs include all 1,200 pairs. In 39/66 Full-only answer positives, only Full's prompt contained an alias; in 6/34 native-only answer positives, only the native-only prompt contained one. Both concordant categories are retained. Operational zones are names of engine rules, not verified grounding.

## Recorded collection labels

66/1,200 Full responses had a visible alias-positive non-Wikipedia auxiliary passage. In 18 (all PopQA) that channel alone contained an alias within Full's visible passage text. In 15 of these 18 the native-only prompt had no alias: 12 Full-only answer positives and three native-only answer positives. This does not establish that the underlying information was unique to those collections, that the generator relied on the passage, or a causal contribution. Source labels are recorded metadata, not an independent corpus-lineage audit.

## Repeatability and archived rescoring

Across EXT07 and EXT08 Full, all 1,200 corresponding question–replicate pairs had identical ordered selected passage title/source/origin/text, saved prompts, operational zone and temperature. The requested generation seeds differed in every corresponding pair. The questions were reused, not an independent benchmark population.

The archived rescoring audit checked 9,600 original answers and 19,200 deterministic containment/F1 values with zero mismatches, using separate scoring arithmetic and preserved normalization; it also checked footer extraction and input identities. See [authorized raw rescoring](../rescoring/README.md). The public aggregate check validates the archived report's coverage, not the original raw inputs.

## Instrumentation correction

See [the separate defect note](instrumentation.md). The frozen source and resource ledger are preserved. Table IV's directly observed reranker counts do not need this candidate-pool correction.
