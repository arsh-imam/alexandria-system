# Source code for the Raspberry Pi experiments

To **recalculate the published results**, use the [numerical reviewer guide](../README.md). To **inspect how the answers were generated**, start here. The original Python files are preserved byte-for-byte, including their original names because the runners check their own hashes.

| Experiment | Start here | What to inspect |
|---|---|---|
| Prospective ablations (RQ1–RQ2) | [process order](harness/run_ext07_validation_plan.py) · [per-arm runner](harness/run_ext07_validation.py) | Three configurations on the newly selected questions; a fresh process for each replicate and configuration |
| Deployment follow-up (RQ3) | [process order](harness/run_ext08_generation_plan_v2e.py) · [per-arm runner](harness/run_ext08_native_comparison_v2e.py) | New hybrid and native-only runs on the same questions; instrumentation, run order and pairing |
| What “native-only” changes | [retriever](harness/native_only_retriever_ext08_v2.py) · [engine](harness/native_only_model_engine_ext08_v2.py) · [isolation](harness/native_only_namespace_ext08_v2b.py) | Lexical query and routing rules replace auxiliary lookups; the original Pi launcher masks auxiliary directories inside a private mount namespace |
| Shared controls | [seed controller](harness/seed_control_v3.py) · [retrieval observer](harness/replication_observer.py) | Per-question, replicate and completion-role seeds; recording retrieval and generation events |
| Original follow-up audit | [integrity checks](harness/audit_ext08_generation_integrity_v2e.py) | Checks archived execution records, including the single documented teardown exception after a cell completed |

From the repository root, run:

```sh
python3 paper/replay/prepare.py
```

This verifies all 16 distinct manifest-listed top-level Python sources against their recorded SHA-256 hashes, without importing the model code. Ten are stored in `harness/`; the other six use the existing copies in [src/](../../src/) and [evaluation/common.py](../../evaluation/common.py). [files.json](files.json) lists every path, hash, and study association. This command does not require the original Pi, its virtual environment, or the private review kit.

## For authorized hardware replayers

The full question manifest and other generation inputs are separate from the public source release. Use original inputs with the relative paths and hashes listed in `files.json`. From the repository root:

```sh
python3 paper/replay/prepare.py --study ablation --inputs /path/to/authorized-inputs
python3 paper/replay/prepare.py --study deployment --inputs /path/to/authorized-inputs
```

With authorized deployment inputs, this check also recalculates all 1,200 scheduled final-answer seeds (400 questions × 3 replicates) and checks question order. This verifies the schedule; evidence that the original sampler used those seeds comes from the execution audit.

To stage either study, add `--stage /path/to/new-project` to its check. Use a new path with an existing parent: the tool places the runtime at the project root, the original study scripts under `alex_eval/`, and only the required input files in their expected locations. It refuses an existing destination. Verifying or staging files does not launch a run.

A device replay separately requires the [provisioned runtime and artifacts](../../README.md#install), the frozen Python environment, and the Pi's original artifact paths. The ablation runner also checks the resolved path and digest of the installed `llama_cpp/llama.py`; the deployment runner checks its digest. Native-only isolation uses Linux user/mount namespaces and expects the host auxiliary files to exist before the launcher masks them. The published model/data footprint for a standalone native-only installation differs from the space required to **repeat this paired experiment**, which runs both arms. Start any new measurements in a fresh staged project; the launchers can resume existing outputs and the deployment launcher appends its host-isolation ledger next to the code.

Once those prerequisites are met, the entry points from the staged `alex_eval/` directory under the experiment interpreter are `python run_ext07_validation_plan.py` and `python run_ext08_generation_plan_v2e.py`, respectively. Each dispatches fresh processes for the original replicate order. These are **generation** commands; they do not rerun automated judging or establish factual correctness. The published follow-up runner is the final authorized version. The first hybrid cell had already completed under its predecessor before a teardown-only amendment; it was retained, not rerun. The historical audit explicitly expects one documented nonzero teardown from the original run; a fresh run without that exception should not be presented as having failed scientifically or made to reproduce the exception.

The source hashes were checked against the generation manifests. No fresh Pi generation or timing replication is asserted by this source release. The separately completed archived raw-score audit and authorized rescoring workflow are documented [here](../rescoring/README.md). The historical source is unchanged; see the [post-outcome instrumentation correction](../diagnostics/instrumentation.md).
