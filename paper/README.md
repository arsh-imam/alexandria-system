# Reproduce the paired Raspberry Pi 5 study

**Paper:** *ALEXANDRIA: A Paired Comparison of Hybrid and Native-Only Retrieval for Offline Question Answering on a Raspberry Pi 5*, Syed Arsh Imam.

For all lightweight checks, run `python3 paper/verify_all.py` from the repository root. For the primary numerical results alone, on a laptop or Pi:

```sh
python3 paper/reproduce.py
```

The numerical check uses Python 3.8+ and its standard library, works offline, and reads only the small files in this directory. No archive download, model, API key, or Raspberry Pi is required. It prints the arm scores, paired differences, empirical composition ranges and device measurements. Success ends with `PASS: all 36 frozen composition ranges and their point estimates match.`

To inspect the code that generated the answers on the Pi, see the [original generation code and source checks](replay/README.md). The guide separates what can be checked from this checkout from what requires the original inputs and hardware.

To draw Figures 2 and 3, install Matplotlib in your plotting environment and run `python3 paper/reproduce.py --figures plots`. The output files are `plots/source_effects.pdf` and `plots/paired_latency.pdf`. Figure 1 is a schematic.

| Paper question | What the code compares | Where to look |
|---|---|---|
| RQ1: What changes with native archive access? | Hybrid versus archive search disabled | Table II; first row of Fig. 2 |
| RQ2: What changes with additional queries? | The same hybrid versus the base archive query alone | Table II; second row of Fig. 2 |
| RQ3: What changes when deploying native-only? | A fresh hybrid run versus a runnable native-only configuration on the same, now examined, questions | Tables III–IV; third row of Fig. 2; Fig. 3 |
| Earlier robustness check | The two ablations on a different question set | Earlier-set containment differences only |

The ablation study and the deployment follow-up each used 200 PopQA and 200 EntityQuestions questions, with three generations per question and arm. The follow-up reused the questions; it did not reuse the hybrid responses. The earlier sample is never pooled with either study. The three full-minus-comparator differences are separate comparisons. Neither judge independently established factual correctness.

## What is distributed

- **Benchmark comparisons:** `data/ablation.json` and `data/deployment.json` contain arm totals by benchmark and replicate (denominator, then sums in the order containment, token F1, J1, J2) and within-stratum vectors of paired differences, one vector per question after averaging its three replicates. They contain no question identifiers, prompts, aliases, response text or individual judge records. Group and vector order preserves the published resampling procedure. Arm rates, paired means and composition ranges are calculated from these inputs. F1 is on a 0–100 scale in the printed output; the other rates are percentages. Unresolved judge labels contribute zero to the numerator and remain in the denominator.
- **Resampling:** each study restarts the frozen pseudorandom stream; within that study the stream continues across scopes, contrasts and endpoints. The script redraws questions within strata 10,000 times. The reported range uses sorted positions 250 and 9,750 (zero-based). It describes sensitivity to the observed question mix. `expected_ranges.json` contains comparison targets only; the script calculates the numbers before checking them.
- **Device measurements:** `data/device.json` provides component byte inventories, per-run work/time totals and sampled PSS maxima, independently sorted arm latencies, and sorted **within-pair** time differences by replicate. The latter retain the paired distribution without question identifiers. Storage totals, work means, arm percentiles, paired quantiles and both latency curves and medians can be recalculated. Disk and sampled-memory inputs are recorded summaries. Timing reflects three instrumented runs with uncontrolled cache state.
- **Earlier results:** `data/earlier.json` contains containment-positive counts and denominators for the separately analyzed earlier sample. It is sufficient for the two earlier differences quoted in the main text.
- **Provenance:** `export_inputs.py` documents the exact reduction from the separate numerical review supplement to the public inputs. Reviewers with that supplement can run `python3 paper/export_inputs.py /path/to/extracted-kit /tmp/alexandria-paper-data` and compare the resulting four files with `paper/data/` (for example, `diff -r paper/data /tmp/alexandria-paper-data`). The public reproduction command does not need the supplement.

## Which level of reproduction do you need?

These files let anyone recompute the primary numerical results in Tables II–IV and Figures 2–3. The separate numerical supplement for authorized review also includes the finer-grained outcome matrices, missing-label and disagreement checks, and further analyses. Independent answer rescoring requires raw answer and reference records; lexical exposure reconstruction additionally requires the actual prompts and passages. The private archived rescoring audit checked 9,600 answers and 19,200 deterministic values without mismatches; see [authorized rescoring](rescoring/README.md). The raw records are not distributed here. The [generation code](replay/README.md) is public; running it requires separate generation inputs, the provisioned runtime and the device.

The [runtime installation](../README.md#install) and its verification gates test the shipped implementation and artifacts. Running the installer or the older [system evaluation](../evaluation/README.md) does not replay the paper's two study protocols. Neither a successful numerical check nor a runtime gate constitutes a new hardware measurement or a human evaluation.

## Checking source versions on an existing Pi

If you already have the original generation scripts on a Pi, `python3 paper/check_replay_sources.py` checks locally available Python files against the two generation manifests. Supply project directories as positional arguments to override its default search locations. No network, inference or disk writes are needed. Missing files are listed and produce a nonzero exit. With the optional `--collect` flag, the checker creates a local, private ZIP containing only exact matches. It uploads nothing. A complete match covers these 16 source versions only; it does not verify the model, environment, datasets, or execution of the experiment.

## Which collections supplied the selected passages?

Run `python3 paper/passage_sources/summarize.py` to reproduce supplementary Table S29c and its benchmark and discordance breakdowns. The [aggregate file](passage_sources/selected_sources.json) contains counts only. Counts refer to selected passage slots, including repeats across runs; they do not identify what evidence caused an answer or how a different index would perform. The archive search and the auxiliary index have separate denominators.

The script optionally accepts `--matrix /path/to/ext08/matrix.jsonl` from the separate numerical review kit. That check reconciles slot totals by retrieval method, native-source groups and availability; the matrix does not independently identify the collections behind auxiliary slots. The [original-record extraction script](audit_recorded_passages.py) checks the frozen ledger and generation-record digests before counting selected passages by recorded collection and retrieval method. With access to the original Pi records, run that script from the original `alex_eval` directory with `--output /path/to/new/selected_sources.json` to regenerate the aggregate. Neither step runs models or requires human judgments.

## Additional archived evidence

- [Study design and limits](METHODS.md): populations, endpoints, controls and scope.
- [Post-outcome deployment diagnostics](diagnostics/README.md): prompt exposure, paired disagreements, collection-specific exposure, missingness and repeatability.
- [Instrumentation correction](diagnostics/instrumentation.md): stale candidate-pool diagnostics in nine empty retrievals; original source and resource ledger retained.
- [Authorized rescoring](rescoring/README.md): exact input identities and offline score-checking command.

The public checks operate on aggregate exports. They do not rescore omitted raw answers or repeat hardware measurements. The new diagnostics are separately identified post-outcome analyses, not new generation runs. The existing version DOI refers to the earlier software release; cite the exact Git revision used for this paper-specific artifact.

## Composition sensitivity (supplement S12)

Run `python3 paper/sensitivity.py` to reproduce the 24 within-source eligible-composition estimates and five benchmark-mixture scenarios (four endpoints each). The allocation counts in [sensitivity.json](sensitivity.json) are transcribed from Table S33 of Draft 14.9; the script joins them to the existing public per-stratum paired differences. The private ordered allocation table is retained separately. This reproduces stratum aggregation, not the independent private inverse-probability arm calculation or the historical eligibility audit. The scenarios do not estimate a live workload.

## Evidence available for authorized review

The manuscript's separate V3 numerical review kit and the D14.9 final evaluation handoff are not public downloads from this repository. The latter is identified by SHA-256 `66e339637c1c29874d7f33c0ff3756c29a598571d96b75443b841bad0afb5d38`; its standalone verifier checks exported diagnostic rows and archived audit reports. The raw generation records, original reference manifests, scoring sources, and judge request/response records are separate restricted inputs. Ask the manuscript authors through the review channel for authorized access, subject to rights and privacy review. Public aggregate verification requires none of those files. See the [rescore instructions](rescoring/README.md) and [generation input map](replay/files.json) for exact required identities. Do not infer public availability of private inputs from a hash.

## Further post-outcome sensitivity

See [question-level statistics, cross-protocol comparisons, logical storage and archived timing associations](reviewer_sensitivity/README.md). These are secondary diagnostics, with explicit limitations and optional authorized-input reconstruction. The lightweight verifier includes the public checks.

## Popularity and timing diagnostics

The [post-outcome popularity and timing module](popularity_timing/README.md) provides absolute source-specific arm scores, retrospective popularity-quartile comparisons, storage accounting, stage-timing summaries and prompt/zone associations with the latency tail. Public verification checks aggregate consistency; the authorized report check verifies the exact archived summary. Neither is a controlled pooling or timing experiment.

## EXT09 controlled pooling and native title search

The completed [EXT09 campaign](ext09/README.md) adds full-corpus matched pooling retrieval diagnostics and a five-arm, 400-question paired generation study. The lightweight public verifier checks aggregate counts and sign tests; the original report comparison requires authorized local input. No new private rows are included.

## EXT09 final archival supplement

See [the post-outcome archival supplement](ext09_archival/README.md) for nearest-neighbor recall@15, relation/property-cluster sensitivity and the private audit boundary. Public checks verify headline arithmetic; authorized handoff comparison verifies the reported values against the original aggregate package.
