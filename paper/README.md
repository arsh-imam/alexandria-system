# Reproduce the paired Raspberry Pi 5 study

**Paper:** *ALEXANDRIA: A Paired Comparison of Hybrid and Native-Only Retrieval for Offline Question Answering on a Raspberry Pi 5*, Syed Arsh Imam.

From the repository root, on a laptop or Pi:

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

These files let anyone recompute the primary numerical results in Tables II–IV and Figures 2–3. The separate numerical supplement for authorized review also includes the finer-grained outcome matrices, missing-label and disagreement checks, and further analyses. Independent answer rescoring requires raw answer and reference records; attribution to retrieved evidence additionally requires the actual prompts and passages. The raw records are not distributed here. The [generation code](replay/README.md) is public; running it requires separate generation inputs, the provisioned runtime and the device.

The [runtime installation](../README.md#install) and its verification gates test the shipped implementation and artifacts. Running the installer or the older [system evaluation](../evaluation/README.md) does not replay the paper's two study protocols. Neither a successful numerical check nor a runtime gate constitutes a new hardware measurement or a human evaluation.

## Checking source versions on an existing Pi

If you already have the original generation scripts on a Pi, `python3 paper/check_replay_sources.py` checks locally available Python files against the two generation manifests. Supply project directories as positional arguments to override its default search locations. No network, inference or disk writes are needed. Missing files are listed and produce a nonzero exit. With the optional `--collect` flag, the checker creates a local, private ZIP containing only exact matches. It uploads nothing. A complete match covers these 16 source versions only; it does not verify the model, environment, datasets, or execution of the experiment.

## Optional checks using the original local records

[Recorded passage sources and answer audit preparation](audit_recorded_passages.py) is for the custodian of the original paired deployment records. From the original `alex_eval` directory run `python3 /path/to/audit_recorded_passages.py --output ~/selected_sources.json`. It verifies the frozen outcome ledger and generation record set, then counts selected passage slots by collection, retrieval method, benchmark and paired containment category. Missing and unrecognized labels are accounted for. Source selection alone cannot establish which passage supported an answer. The default export contains counts, no questions or answers.

Optionally add `--private-human-kit /path/to/new-private-directory` to prepare unscored, arm-blinded answers and a phased rubric (100 discordant pairs and 40 stratified concordant pairs). The private prompts, references and arm key are separate from the blinded answers. Preparing materials is not a human evaluation. The public numerical reproduction command does not require this script or the raw records.
