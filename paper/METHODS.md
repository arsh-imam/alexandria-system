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
