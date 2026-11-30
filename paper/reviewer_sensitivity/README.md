# Additional post-outcome sensitivity analyses

These diagnostics use the preserved studies and were developed after observing the outcomes. No new generation, retrieval, judging, human assessment, or timed hardware experiment was performed. From the repository root:

```sh
python3 paper/reviewer_sensitivity/verify.py
```

The public script recomputes question-level tests and unstratified resampling from existing paired vectors, reconciles cross-protocol marginal means against public arm totals, and recomputes storage arithmetic. Timing correlations and cross-protocol question histograms are archived aggregate exports; public checks cannot reconstruct their original observation-level joins. The authorized check below reconstructs them from the exact frozen inputs. No raw text or question identifiers are exported.

## Question-level containment

Each question contributes its mean difference across the three replicates, rather than treating 1,200 pairs as independent questions.

| Scope | Full higher / lower / tied | Exact sign p | Exact sign-flip p | Unstratified empirical 95% range (pp) |
|---|---|---:|---:|---:|
| All | 25 / 13 / 362 | 0.0730 | 0.0654 | -0.08 to +5.42 |
| PopQA | 20 / 7 / 173 | 0.0192 | 0.0085 | +1.83 to +10.67 |
| EntityQuestions | 5 / 6 / 189 | 1.0000 | 0.7539 | -4.00 to +2.17 |

Two-sided tests are exploratory, unadjusted for multiple comparisons. The sign test assumes independent question signs with equal probability of either sign conditional on nonzero differences. Sign-flip assumes independent symmetric question effects under its null; this is not random treatment assignment or a design-based randomization test. Neither establishes factual correctness or a general population effect. The pooled unstratified resampling changes the original stratum and source composition, using whole question clusters; within-source results disregard property/relation allocation. Quantiles use exact convolution of the observed integer difference distribution (floating-point probabilities), not the originally frozen bootstrap. These are additional empirical composition ranges, not population confidence intervals. Singleton strata cannot estimate within-stratum variation; unstratified resampling does not repair that limitation. The primary frozen ranges are unchanged.

## Cross-protocol comparison

Native-only (EXT08) minus MQ-off (EXT07) containment: +3.83 pp overall, -0.67 PopQA, +8.33 EntityQuestions. Question-level directions are 40/24/336 overall, 19/20/161 PopQA, 21/4/175 EntityQuestions (higher/lower/tied). J1/J2 differences on EntityQuestions are +10.00/+9.83 pp. Full rerun containment counts agree on 395/400 questions, not necessarily answer text. This is a comparison on the same already examined questions across separately seeded protocols, not a matched-budget or component-isolating experiment.

## Logical storage by source

The read-only SQLite query counts UTF-8 bytes of the stored title, text and source fields. Its file size matches the preserved inventory (3,538,796,544 bytes), and all seven passage counts match the recorded build. This is not a cryptographic whole-file identity check. Logical payload totals 1,927,403,902 bytes; Wikipedia accounts for 54.95%, other sources 45.05%. Shared SQLite B-trees/FTS and Annoy trees are not attributed to individual sources. An illustrative proportional scenario scales the two index/store file sizes by Wikipedia's passage fraction and retains the full embedding file size: about 66.085 GiB total model/data storage. It is not a measured or predicted rebuilt footprint, and there is no associated accuracy result. A 65 GiB budget leaves about 3.135 GiB above native-only.

## Major faults and delay

Paired differences use process_majflt_delta, engine_search_s and wall_s from the original resource ledger. Across 1,200 pairs, Pearson/Spearman correlations with search time are 0.2374/0.1556, and with wall time 0.0205/0.0782. At the 400-question averaged level, Pearson correlations are 0.2797 and 0.0322 respectively. The 60 pairs at or above the empirical paired wall-time p95 have median fault difference 60.5 versus 64 in the remaining pairs; median delay is 15.22 vs 1.33 s. This does not support a simple fault-count explanation of the upper tail. Fault service time, mapped-file identity, cache state, output length and thermal effects are not isolated. These descriptive associations do not rule out causal I/O effects. No new timing run occurred.

## Authorized reconstruction

```sh
python3 paper/reviewer_sensitivity/verify.py --archive-root /path/to/alex_eval
python3 paper/reviewer_sensitivity/verify.py --db /path/to/passages.db
```

The archived input identities are in counts.json. The database is opened read-only/immutable; use only a quiescent database with no pending WAL writes. Private ledgers and raw records are not included. The original local D1411_REVIEWER_DIAGNOSTICS_V1.json audit passed; the public script is a separately implemented reader of its archived inputs. Public numerical verification is not inference replay or factual validation.
