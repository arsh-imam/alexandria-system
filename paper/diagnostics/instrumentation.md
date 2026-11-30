# EXT08: stale retrieval diagnostics on empty-result returns

Post-outcome archival finding; not a new experiment or a patch to the evaluated source.

The evaluated [native retriever](../replay/harness/native_only_retriever_ext08_v2.py) (SHA-256 `5f3a9f484678ad56557783faf85c217d872898e9aa4355e467ea3f3d28c453f1`) returns before updating `last_diag` at lines 544–545 and 560–561; the assignment is at line 669. Its identity was confirmed against the authorized generation manifest. The observer recorded stale pool diagnostics for three native-only questions, each repeated in all three replicates. Every affected dictionary matched the preceding record; no archive windows, selected results or reranker calls were recorded, and the engine returned zero results in the unverified zone. The [engine](../replay/harness/native_only_model_engine_ext08_v2.py) requires nonempty results for grounded/tentative decisions (lines 600–635).

| Quantity | Full | Native-only |
|---|---:|---:|
| Original mean candidate-pool counter | 58.4575 | 23.6000 |
| Reconstructed mean candidate pool | 58.4575 | 23.3450 |
| Directly observed mean reranker pairs | 58.4575 | 23.3450 |

The stale values were 44, 28 and 30 per replicate, totaling 306. Reconstructing these nine empty pools as zero subtracts 306/1200 from the original native mean. Excluding the nine gives 23.521410579345087. The frozen resource ledger (SHA-256 `88cb6f90c863cc837eaabaa43dee0f64a199071954ff2e405ee01eca2cc10a8a`) remains unchanged; this is a separate derivative. The original candidate-stage lexical diagnostics keep these nine marked unavailable and report assignment bounds. Other fields copied from the stale dictionary (e.g. top logit and separation) should not be interpreted as current-query values for these observations.

The direct reranker-pair counts and stored answer outcomes are unchanged. This is not evidence of unobserved reranking or a change to the final answer. No rerun was made. Any future maintenance fix should refresh diagnostic state on every exit and be identified separately from the historical source. The numerical reproduction of Table IV uses observed reranker calls, not the stale pool counter.
