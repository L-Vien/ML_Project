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

    python -m experiments.tune_official --plan
    python -m experiments.tune_official --run
    python -m experiments.run_official_final --plan
    python -m experiments.run_official_final --run
    python -m experiments.run_grid --config configs/pytorch_tuning.json --plan
    python -m experiments.run_grid --config configs/pytorch_tuning.json --run
    python -m experiments.select_pytorch_config --registry outputs/pytorch_runs.csv --grid configs/pytorch_tuning.json --out configs/pytorch_selection.json
    python -m experiments.run_grid --config configs/pytorch_final.json --plan
    python -m experiments.run_grid --config configs/pytorch_final.json --run
    python -m experiments.run_bucket_sweep

Official selection and final configuration are validated against the retained validation records. The four original official pilot folders also contribute default-parameter candidates to the tuning grid. They are retained for that scientific role. PyTorch final runs use the locked validation settings.

For full training, create a separate working copy or output area and prepare data/upstream there. Published results include predictions and metadata but not large weights. Some resume checks require model.bin/model.vec or checkpoint.pt, so restoring only prediction files is insufficient for resume. Fresh tuning/training generates those artifacts. Do not overwrite submitted results or selection records while experimenting. Binary identity and software version checks may reject reuse across different build environments.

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
