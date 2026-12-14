# fastText AG News reproduction

Run experiment commands from Source/. This submission contains the implementation, training and tuning configurations, published experiment results, and tools to recompute the analysis.

## Installation and data

requirements.txt lists runtime dependencies. requirements-lock.txt records the tested Python 3.10 WSL2 CPU environment. Install dependencies in a virtual environment. Official C++ runs also require g++, CMake and Ninja. Build tools can be installed with python -m pip install cmake ninja.

Download AG News CSV using source_url in data/processed/data_manifest.json into data/raw/ag_news_csv.tar.gz. Verify raw_sha256 and run python prepare_ag_news.py. Compare processed split hashes with the supplied reference. Label IDs are World=0, Sports=1, Business=2, Sci/Tech=3. Train_fit has 108,000 samples, validation 12,000, train_full 120,000 and test 7,600.

From the repository root, initialize the official dependency with git submodule update --init --recursive. In a ZIP checkout, clone https://github.com/facebookresearch/fastText.git into Source/vendor/fastText and checkout v0.9.2. The build verifies commit 5b5943c118b0ec5fb9cd8d20587de2b2d3966dfe.

## Check the project

    python verify_project.py

This command verifies data hashes, serialization, labels and split membership, builds official fastText and checks a small end-to-end fixture. The fixtures under data/fixtures are inputs to this shared check and upstream feature verification. Development unit tests and QA reports are not included in the submission.

## Recompute the submitted results

    python -m evaluation.compare
    python -m evaluation.error_analysis
    python -m evaluation.verify_results
    python -m evaluation.verify_results --verify

The first two commands recompute metrics and error groups from the included predictions and canonical gold. The third writes a delivery checksum manifest and collision details. The last checks those inputs and outputs. Verify existing evidence before regenerating it if byte-level comparison with the submitted manifest is required. New analysis timestamps can change output hashes.

outputs/runs contains scientific predictions, metrics and run configuration/provenance for baselines, official models, PyTorch final runs and the bucket sweep. outputs/summary contains validation selection evidence, final tables and figures. outputs/error_analysis contains final groups, strata, examples and per-sample error data. Those files are experiment evidence, not development QA logs.

## Run the experiments

Choose the workflow according to the task. To inspect or recompute the submitted final results, use the evaluation commands above; training is not required. To produce new training runs, follow the workflows below in a dedicated experiment workspace.

The published checkout includes results and selection locks, but omits large model.bin/model.vec and checkpoint.pt files and the raw PyTorch pilot/tuning run directories. It is not a complete training-resume workspace. Fresh training needs its own output directories, registry and selection locks, rather than reusing the published ones. Prepare the canonical data and official dependency in that workspace first. Preserve the submitted results. Binary identity and software version checks may reject reuse across build environments.

All commands below run from Source/. `--plan` checks inputs and lists jobs without training; `--run` executes jobs. `run_bucket_sweep` starts work immediately and has no `--plan` option.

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
  official_final/                         summarize_final
                                             |
                                          pytorch_final/ + summary

  Official validation lock -> run_bucket_sweep -> bucket_sweep/

  Final predictions + bucket results
       -> evaluation.compare -> evaluation.error_analysis
       -> evaluation.verify_results -> evaluation.verify_results --verify
```

### Baselines and official fastText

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

### Custom PyTorch fastText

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

### Script reference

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

## Method and interpretation

The custom implementation uses word features, hashed word n-grams, EmbeddingBag mean and a bias-free linear classifier. Cross entropy consumes logits. Input embeddings use uniform initialization and output weights start at zero. Core files are minifasttext/model.py, features.py, hashing.py, train.py and predict.py. The evaluator validates sample IDs and gold labels.

Learning rates are selected on validation from 0.05, 0.1, 0.25 and 0.5. Final unigram/bigram models use lr 0.1/0.25, dimension 10, five epochs, one thread and seeds 42/43/44. Comparisons of those separately tuned configurations do not isolate only the n-gram effect.

Paper Table 1 reports 91.5% and 92.5%. The PyTorch means are 91.2632% and 91.6491%. Report signed differences in percentage points and relative accuracy, with sample standard deviation across seeds.

E09 is an exploratory validation study with seed 42, train_fit, buckets 100K/1M/5M/10M and lr 0.25. It reuses the matching 10M validation reference. Collision is 1-U/M over distinct adjacent training word pairs including EOS. One seed does not establish robustness. Official Windows CLI and PyTorch WSL subprocess timings have different boundaries. The manifest records normalized text overlap across original dataset splits, whose membership is preserved. Upstream v0.9.2 is a reference implementation and is not claimed to be the exact 2017 binary.


## Code organization

minifasttext/ implements the custom PyTorch model, feature extraction, training and inference. vendor/fastText/ contains the pinned official C++ implementation. experiments/ supplies the runnable experiment procedures that call these implementations with data, hyperparameters and seeds. evaluation/ recomputes metrics and analyzes predictions.

The main official entrypoints are run_official.py, tune_official.py and run_official_final.py. PyTorch uses run_grid.py with pytorch_tuning.json or pytorch_final.json and selects validation settings through select_pytorch_config.py. run_bucket_sweep.py performs the bucket experiment. Resource monitoring and subset creation are supporting functions, not additional models.

data/fixtures/classification_smoke contains the small end-to-end input used by verify_project.py. data/fixtures/official_features contains feature-reference probes used by the optional official feature exporter.

manifests/path_migration.json records the original file paths and pre-rename hashes. Historical training provenance fields and run IDs remain unchanged. Output directories use functional names: count_logreg/tfidf_logreg for baselines, unigram/bigram for fastText models, seedNN for repeated final runs, lr_VALUE or c_VALUE for validation candidates, and bucket_SIZE for the bucket sweep. The four default-parameter validation directories are retained because they are candidates in the validation grid. E01/E02 identify the two baselines, E03/E04 the official unigram/bigram models, E06/E07 the PyTorch unigram/bigram models, and E09 the bucket sweep. These stable experiment IDs and original run IDs identify historical evidence; they are not pending work or handoff stages. manifests/result_checksums.json verifies the current paths and bytes.
