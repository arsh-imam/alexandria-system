# Authorized offline rescoring

The public repository contains the original [shared matcher](../../evaluation/common.py), which uses Unicode NFD, optional accent stripping (enabled for the reported scores), lowercase alphanumeric tokens excluding underscore, contiguous whole-token alias matching and the original footer-removal regex. F1 uses lowercase text, removal of the frozen punctuation set, English articles a/an/the, whitespace normalization and maximum multiset token F1 over accepted aliases.

```sh
python3 paper/rescoring/rescore.py --self-test
```

The synthetic tests require only Python. They exercise arithmetic and the original matcher; they do not validate the original generated answers. For actual rescoring the script extracts the normalization definition from the exact hash-pinned original analysis source, and verifies the question manifest, endpoint matrix and original record-set digest. The latter is SHA-256 over sorted relative record paths, NUL, each file's lowercase SHA-256 hex digest, newline. All source/input identities are in [counts.json](../diagnostics/counts.json). The separate arithmetic is not a different definition of correctness.

## Inputs held separately for authorized review

Paths below are relative to the original `alex_eval` workspace. Use the exact matching copies, not newly downloaded or regenerated questions.

| Study | Records directory | Endpoint matrix | Analysis source |
|---|---|---|---|
| EXT06 | core_replication_runs/EXT06-CORE-ROBUSTNESS-V1 | draft10_support/EXT06_COMPACT_OUTCOME_LEDGER.jsonl | run_core_replication_analysis.py |
| EXT07 | ext07_validation_runs/EXT07-UNUSED-EXTERNAL-VALIDATION-V1 | draft10_support/EXT07_SLIM_OUTCOME_MATRIX.jsonl | run_ext07_analysis.py |
| EXT08 | ext08_native_comparison_runs_v2b/EXT08-NATIVE-ONLY-DEPLOYMENT-V1 | ext08_analysis/EXT08-NATIVE-ONLY-ANALYSIS-V1/EXT08_OUTCOME_LEDGER.jsonl | run_ext08_analysis.py |

The ordered EXT07/08 question manifest is `ext_unused_validation_preflight/EXT07_UNUSED_400.jsonl`. The EXT06 manifest must match the recorded Core-400 SHA-256 in counts.json. The raw records, matrices and analysis sources used here are not supplied by this public extension.

Example from the public repository root (set A to the authorized workspace):

```sh
python3 paper/rescoring/rescore.py --study EXT08 --archive-root "$A" \
  --manifest "$A/ext_unused_validation_preflight/EXT07_UNUSED_400.jsonl" \
  --matrix "$A/ext08_analysis/EXT08-NATIVE-ONLY-ANALYSIS-V1/EXT08_OUTCOME_LEDGER.jsonl" \
  --scorer "$A/run_ext08_analysis.py"
```

The earlier private audit passed for EXT06 (3,600 answers), EXT07 (3,600) and EXT08 (2,400), totaling 19,200 deterministic values plus footer checks with zero mismatches. This public implementation is a separate portable reader of those original inputs. Its end-to-end check passed on the original Pi archives for all three studies at commit 0c5792cf611b6af3281b6fd78489aeef91dd1b00, with zero footer or score mismatches. Re-run it with authorized originals to verify independently. Neither rescoring nor the original automated judgments establishes factual accuracy. No credentials, raw answers, prompts or judgment traffic are exported by the command.
