# Study design and scope

| Study | Population | Arms | Recorded generations |
|---|---|---|---:|
| EXT06 | Earlier Core-400 | Full, Archive-off, MQ-off | 3,600 |
| EXT07 | 200 PopQA + 200 EntityQuestions, prospectively selected unused within audited project history | Full, Archive-off, MQ-off | 3,600 |
| EXT08 | Same ordered EXT07 questions, already examined | Full rerun, standalone native-only | 2,400 |

Each study uses three generation replicates. EXT08 pairs arms within question and replicate; its generation source and seed schedule are documented in [replay](replay/README.md). The follow-up is not a factorial experiment or a fresh benchmark population. The 40 strata use PopQA property and EntityQuestions relation. Within each study the resampler retains complete question vectors, uses 10,000 stratified draws with seed 20261004 and sorted zero-based positions 250 and 9750. The ranges describe composition sensitivity, not population confidence intervals.

Containment is contiguous whole-token accepted-alias matching on footer-free answers. Token F1 is maximum normalized alias multiset overlap. J1 (Gemini 2.5 Flash) and J2 (GPT-4.1 mini) are existing automated reference-based assessors, not human factual validation. Only a resolved correct label counts positive in the all-scheduled denominator. Incorrect, ambiguous and unresolved labels count nonpositive, with unresolved tracked separately. EXT08 has 23 unresolved J1 and zero unresolved J2 labels; the authorized numerical supplement contains the detailed label matrices and sensitivity bounds. No new judging is needed to reproduce reported scores.

## Related historical controls and remaining limits

- EXT08 is runnable without auxiliary files inside the isolated deployment environment but realized search and reranker workloads are different. It is not a matched-budget standalone comparison.
- EXT07 selected previously unused questions in the audited history, but did not have a native-only arm. EXT08 reused that population after examination.
- Earlier [N5](../evaluation/manifests/1a_N5.json) is a Wikipedia-only baseline with different generation settings and retrieval controls; its [runner](../evaluation/run_kiwix_rag.py) loads the ordinary retriever. Earlier [auxiliary-off](../evaluation/manifests/abl_deeponly.json) disables candidate generators, not auxiliary provisioning.
- The [G2 mismatch control](../verify/verify_alexandria.py) contrasts the aligned embedding path with a historically mismatched quantized CLS path. This is not a controlled same-corpus re-embedding of both queries and passages holding other factors fixed. No completed matched pooling experiment was located in the scoped archival search (1,996 control text files, 71 archive inventories; not every archive member inspected).

No claim of matched budgets, isolated pooling effect, independent factual validation, or general external-system superiority follows from these studies. Resource observations are instrumented, cache state uncontrolled and process memory sampled. The [post-outcome diagnostics](diagnostics/README.md) characterize lexical exposure, not causal mediation.

## Prospective selection

EXT07 was locally frozen on 2026-10-07 at 19:24:02.804891 UTC, before new-population inference. The historical audit excluded source IDs, normalized questions, PopQA facts and specified EntityQuestions near-duplicates (same relation and normalized reference set, question similarity at least 0.97). Within-source duplicate rules were also applied. Eligibility normalization differs from the endpoint matcher. The audit covers preserved project artifacts and available persistent logs, not all external activity or model pretraining. PopQA: 14,267 local items, 10,418 eligible, 200 selected across 16 properties; EntityQuestions: 22,075 local test items, 20,678 eligible, 200 selected across 24 relations. Selection uses seed 20261008, derived stratum seeds and sampling without replacement; no retrieval-success or answerability screen was applied. EXT08 uses the identical ordered manifest, not a newly sampled population. See the generation-input identities in [files.json](replay/files.json).

## Automated reference assessment

The assessors saw the question, unchanged accepted aliases and complete footer-free answer with opaque shuffled IDs; configuration, retrieval evidence, seed, other scores and prior judgments were withheld. Equivalent assertions are permitted, incidental mentions are insufficient, incompatible assertions are incorrect, and abstention or unresolved alternatives are ambiguous. Possible reference incompleteness is flagged rather than used to repair labels. The four Boolean flags record material contradiction, competing answers, abstention and possible reference incompleteness; a short justification is required. Invalid responses or provider exceptions follow the frozen retry policy (up to four attempts, delays of 1, 2 and 4 seconds); the first valid response is retained. Requested identifiers are gemini-2.5-flash (J1, Vertex AI) and openai/gpt-4.1-mini (J2, documented gateway); provider identifiers do not authenticate backend weights. Temperature is zero, output cap 400 tokens; J1 disables thinking. There is no human calibration. See supplementary S4, S9.4 and S11.2 for complete historical rubric and audit details.

| Study | J1 resolved / scheduled | J2 resolved / scheduled |
|---|---:|---:|
| EXT06 | 3573 / 3600 | 3600 / 3600 |
| EXT07 | 3568 / 3600 | 3600 / 3600 |
| EXT08 | 2377 / 2400 | 2400 / 2400 |

If C is the number of valid correct labels and U the unresolved count, the Full-minus-comparator assignment bounds on a common scheduled denominator N are (C_F − C_B − U_B)/N and (C_F + U_F − C_B)/N. These bound missing-label assignments, not factual truth. In EXT08 J1 the counts are C_F=570, C_B=544, U_F=13, U_B=10, N=1200, giving +1.33 to +3.25 percentage points. The point difference is +2.17 pp. All reference-based measures remain separate.
