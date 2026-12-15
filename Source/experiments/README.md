# Experiment workflows

Model arguments and configuration keys such as `e01`, `E03` and `E06` follow the [experiment-ID table](../README.md#experiment-identifiers). These IDs identify models/studies; they do not mean that a project task remains pending.

Choose the workflow according to the task. To inspect or recompute the submitted final results, use the [evaluation commands in the project guide](../README.md#recompute-the-submitted-results); training is not required. To produce new training runs, follow the workflows below in a dedicated experiment workspace.

The published checkout includes results and selection locks, but omits large model.bin/model.vec and checkpoint.pt files and the raw PyTorch pilot/tuning run directories. It is not a complete training-resume workspace. Fresh training needs its own output directories, registry and selection locks, rather than reusing the published ones. Prepare the canonical data and official dependency in that workspace first. Preserve the submitted results. Binary identity and software version checks may reject reuse across build environments.

All commands below run from `Source/`, not from `Source/experiments/`. `--plan` checks inputs and lists jobs without training; `--run` executes jobs. `run_bucket_sweep` starts work immediately and has no `--plan` option.

```text
prepare_ag_news.py -> verify_project.py
                         |
       +-----------------+-------------------+
       |                                     |
  Baselines + official                    PyTorch
  tune_official                           run_grid (tuning)
       |                                     |
  validation selection_lock.json          select_pytorch_config
       |                                     |
  run_official_final                      run_grid (final)
       |                                     |
  official_final/                         pytorch_final/
                                             |
                                          summarize_final -> summary/

  Official validation lock -> run_bucket_sweep -> bucket_sweep/

  Final predictions + bucket results
       -> evaluation.compare -> evaluation.error_analysis
       -> evaluation.verify_results -> evaluation.verify_results --verify
```

## Baselines and official fastText

1. Tune on train_fit (108,000 samples) and validation (12,000 samples):

   ```bash
   python -m experiments.tune_official --plan
   python -m experiments.tune_official --run
   ```

   This orchestrator calls `run_baseline.py` and `run_official.py` as needed. It evaluates 14 candidates in total: two baselines with C=0.1/1/10, and official unigram/bigram with learning rate 0.05/0.1/0.25/0.5. The submitted four top-level `*_validation/` directories contain default-parameter candidates (C=1 or learning rate 0.1), reused alongside the other candidates under `outputs/runs/official_validation/`. These are parts of the same validation search. A fresh workspace without those default runs creates the candidates through the tuning runner.

   The runner writes `outputs/runs/official_validation/tuning_summary.json` and `selection_lock.json`. Test scores are not used for selection.

2. Refit the selected configurations on train_full (120,000 samples) and score test (7,600 samples):

   ```bash
   python -m experiments.run_official_final --plan
   python -m experiments.run_official_final --run
   ```

   Results go to `outputs/runs/official_final/`: one run for each baseline and three seeds (42/43/44) for each official fastText model. `final_summary.json` aggregates these eight runs.

3. After the official validation lock exists, run the optional bucket study:

   ```bash
   python -m experiments.run_bucket_sweep
   ```

   It uses train_fit/validation and seed 42, not the final test runs. Results go to `outputs/runs/bucket_sweep/`; the 10M bucket point reuses the selected official bigram validation run.

## Custom PyTorch fastText

1. Optionally check small pilot jobs and resource estimates first:

   ```bash
   python -m experiments.run_grid --config configs/pytorch_pilot.json --plan
   python -m experiments.run_grid --config configs/pytorch_pilot.json --run
   ```

   This uses generated subsets under `data/pilots/` and writes pilot runs under `outputs/runs/pytorch_pilot/`. Pilot execution is not a prerequisite for the tuning workflow.

2. Train the eight validation candidates and lock the selected configurations:

   ```bash
   python -m experiments.run_grid --config configs/pytorch_tuning.json --plan
   python -m experiments.run_grid --config configs/pytorch_tuning.json --run
   python -m experiments.select_pytorch_config --registry outputs/pytorch_runs.csv --grid configs/pytorch_tuning.json --out configs/pytorch_selection.json
   ```

   Runs go to `outputs/runs/pytorch_tuning/`, tracked by `outputs/pytorch_runs.csv`. Selection writes `configs/pytorch_selection.json` and `outputs/summary/pytorch_tuning_summary.csv/json`. It selects by validation correct count, then Macro-F1, then smaller learning rate.

3. Train the locked configurations on train_full, score test and summarize:

   ```bash
   python -m experiments.run_grid --config configs/pytorch_final.json --plan
   python -m experiments.run_grid --config configs/pytorch_final.json --run
   python -m experiments.summarize_final
   ```

   This produces six final runs: unigram and bigram, each with seeds 42/43/44. Artifacts go to `outputs/runs/pytorch_final/`; the summary goes to `outputs/summary/pytorch_final_summary.csv/json`. The summary command requires the training artifacts/checkpoints from that workspace; use `evaluation.compare` to recompute submitted final metrics from the included predictions instead.

## Script reference

`experiments/` stays flat so the module commands and imports remain stable. Each file has a distinct role:

| File | Role |
| --- | --- |
| `run_baseline.py` | Run one baseline per invocation: `e01` for Count + Logistic Regression, `e02` for TF-IDF + Logistic Regression. Both baselines are included in the complete experiment workflow. |
| `run_official.py` | Run one official fastText validation model per invocation: `e03` for unigram, `e04` for bigram. |
| `tune_official.py` | Orchestrate the baseline/official validation grid and lock the selected settings. |
| `run_official_final.py` | Refit locked baseline/official settings on train_full and evaluate test. |
| `run_grid.py` | Orchestrate PyTorch pilot, tuning or final jobs from a JSON config; call `minifasttext.train`, record runs and monitor resources. |
| `select_pytorch_config.py` | Validate PyTorch tuning evidence, select settings and write the selection lock. |
| `summarize_final.py` | Validate completed PyTorch final runs and write their aggregate summary. |
| `run_bucket_sweep.py` | Run the exploratory official bigram bucket/collision study. |
| `resource_monitor.py` | Support grid execution with subprocess timing, RAM monitoring and resource limits. |
| `subsets.py` | Build deterministic, stratified pilot subsets and verify parent membership. |
| `export_fasttext_oracle.py` | Build the pinned upstream version and export feature-reference probes; `--check` verifies the supplied reference without rewriting it. |
| `fasttext_oracle.cpp` | C++ helper used by the feature exporter to inspect upstream feature IDs. |
| `fasttext_bucket_collisions.cpp` | C++ helper used by the bucket study to count distinct training bigrams and occupied buckets. |
| `__init__.py` | Define the Python package so the `python -m experiments...` entrypoints can be used. |

For individual default-parameter validation runs, the commands are `python -m experiments.run_baseline e01`, `python -m experiments.run_baseline e02`, `python -m experiments.run_official e03` and `python -m experiments.run_official e04`. Each command runs one model. Their default output directories already exist in the published checkout; use the dedicated experiment workspace or a new `--output-dir` when running them yourself.


## Related guides

- [Project setup and data](../README.md)
- [Output map](../outputs/README.md)
- [Individual run evidence](../outputs/runs/README.md)
- [Summary tables and figures](../outputs/summary/README.md)
