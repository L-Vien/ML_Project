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

The two training paths are:

```text
Baselines/official: validation tuning -> selection lock -> final train_full/test runs
PyTorch:           optional pilot -> validation tuning -> selection lock -> final runs
Both:              final predictions -> comparison -> error analysis -> checksum
Bucket study:      official validation lock -> bucket sweep on validation
```

See [experiments/README.md](experiments/README.md) for the exact commands, prerequisites, script responsibilities and output locations. Training commands run from `Source/`. Recomputing the included final predictions does not require retraining.

Use a dedicated workspace for fresh training. Published results omit large weights and raw PyTorch pilot/tuning run artifacts, so they are not a complete training-resume workspace. Preserve the submitted outputs and selection records.

## Method and interpretation

The custom implementation uses word features, hashed word n-grams, EmbeddingBag mean and a bias-free linear classifier. Cross entropy consumes logits. Input embeddings use uniform initialization and output weights start at zero. Core files are minifasttext/model.py, features.py, hashing.py, train.py and predict.py. The evaluator validates sample IDs and gold labels.

Learning rates are selected on validation from 0.05, 0.1, 0.25 and 0.5. Final unigram/bigram models use lr 0.1/0.25, dimension 10, five epochs, one thread and seeds 42/43/44. Comparisons of those separately tuned configurations do not isolate only the n-gram effect.

Paper Table 1 reports 91.5% and 92.5%. The PyTorch means are 91.2632% and 91.6491%. Report signed differences in percentage points and relative accuracy, with sample standard deviation across seeds.

E09 is an exploratory validation study with seed 42, train_fit, buckets 100K/1M/5M/10M and lr 0.25. It reuses the matching 10M validation reference. Collision is 1-U/M over distinct adjacent training word pairs including EOS. One seed does not establish robustness. Official Windows CLI and PyTorch WSL subprocess timings have different boundaries. The manifest records normalized text overlap across original dataset splits, whose membership is preserved. Upstream v0.9.2 is a reference implementation and is not claimed to be the exact 2017 binary.


## Folder guide

| Path | Contents and purpose |
| --- | --- |
| `minifasttext/` | Custom PyTorch algorithm: features, hashing, vocabulary, model, training, prediction and checkpoint handling. |
| `vendor/fastText/` | Official C++ dependency, pinned as a Git submodule at v0.9.2; initialize it before building. |
| [experiments/](experiments/README.md) | Experiment entrypoints and supporting tools; full workflow and script reference. |
| `evaluation/` | Shared metric evaluator, quantitative comparison, paired error analysis and result checksum verification. |
| `configs/` | Baseline/official settings, tuning grids, PyTorch pilot/tuning/final settings and selected PyTorch configuration. |
| `data/` | Prepared split manifests and small shared fixtures. Full raw/prepared datasets are generated locally. |
| `manifests/` | Data/feature contracts, upstream reference, historical path mapping and current result checksums. |
| [outputs/](outputs/README.md) | Retained scientific evidence and a guide to reading the results. |
| `build/` | Generated upstream executables and helper builds; not included in the submitted source. |

The shared fixtures are `data/fixtures/classification_smoke/` for the end-to-end check and `data/fixtures/official_features/` for upstream feature probes.

Read the output guides according to the question:

- [runs/](outputs/runs/README.md): what was trained and evaluated in each directory?
- [summary/](outputs/summary/README.md): which tables and charts compare the models?
- [error_analysis/](outputs/error_analysis/README.md): which samples were misclassified, and how do errors vary?

`manifests/path_migration.json` records original paths and pre-rename hashes. Historical training hashes and run IDs are retained. `manifests/result_checksums.json` verifies the current delivery paths and bytes. Stable experiment IDs identify E01/E02 as the baselines, E03/E04 as official unigram/bigram, E06/E07 as PyTorch unigram/bigram and E09 as the bucket study.

## Experiment identifiers

The following IDs are retained consistently in configurations, tables, charts, registries and run metadata. They identify experiments, not unfinished tasks or a required execution order. Uppercase and lowercase forms refer to the same experiment.

| ID | Model or study | Functional directory names |
| --- | --- | --- |
| `E01` / `e01` | CountVectorizer + Logistic Regression baseline | `count_logreg`, `count_logreg_validation`, `count_logreg_c_*` |
| `E02` / `e02` | TF-IDF unigram/bigram + Logistic Regression baseline | `tfidf_logreg`, `tfidf_logreg_validation`, `tfidf_logreg_c_*` |
| `E03` / `e03` | Official C++ fastText unigram | `official_unigram_validation`, `official_final/unigram_seed*`, `official_validation/unigram_lr_*` |
| `E04` / `e04` | Official C++ fastText bigram | `official_bigram_validation`, `official_final/bigram_seed*`, `official_validation/bigram_lr_*` |
| `E06` / `e06` | Custom PyTorch fastText unigram | `pytorch_final/unigram_seed*`; tuning records use `unigram_lr*` paths |
| `E07` / `e07` | Custom PyTorch fastText bigram | `pytorch_final/bigram_seed*`; tuning records use `bigram_lr*` paths |
| `E09` / `e09` | Official bigram bucket/collision study | `bucket_sweep/bucket_*` |

The retained ID sequence is not consecutive; a gap does not imply a missing submitted result. In historical plot titles, `Official C++ (A)` and `PyTorch (B)` distinguish the two implementation tracks. They are not AG News class labels. AG News classes are World, Sports, Business and Sci/Tech.

Historical run IDs remain unchanged even when their containing directories have functional names. For example, `E06_seed42_44f336c2_a1_20261205T212459` identifies a PyTorch unigram run, seed 42, with a short run-identity hash, attempt 1 and an execution timestamp. `e03-final-seed42` identifies an official unigram final run with seed 42. `lr0p25` denotes learning rate 0.25, while `c0p1` denotes Logistic Regression C=0.1. `P01`-style entries in the PyTorch registry are historical pilot job IDs, distinct from the final model IDs above; their settings are defined in `configs/pytorch_pilot.json`.

Keep these identifiers intact when tracing a summary back to predictions and provenance. See the [summary guide](outputs/summary/README.md#reading-coded-labels) for the names of paired comparisons.
