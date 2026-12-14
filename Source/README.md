# fastText AG News experiments

Run all experiment commands from Source/. The paper comparison uses AG News CSV, 120,000 original training samples and 7,600 test samples. Validation is a fixed stratified 12,000 subset of training. Final models use the full 120,000 training samples. Label IDs are 0 World, 1 Sports, 2 Business, 3 Sci/Tech.

## Environment and data

Install requirements.txt. requirements-lock.txt records the tested WSL2 Python 3.10 CPU environment. The data hashing helpers support Python 3.10 and newer. A C++ compiler, CMake and Ninja are needed for official runs. In the analysis environment, install build tools with python -m pip install cmake ninja; the verified build used CMake 4.5.1 and Ninja 1.13.2. g++ must be available on PATH.

Download ag_news_csv.tar.gz from the source_url in data/processed/data_manifest.json into data/raw/. Verify its raw_sha256 value, then run python prepare_ag_news.py using Python 3.12. Preserve the supplied manifest as reference when comparing generated data hashes. Do not select parameters using test.

## Run and analyze new experiments

This source package does not contain prediction snapshots or precomputed figures. Prepare data, then run the training commands below. After all final test and E09 runs finish, collect their outputs and reproduce the tables.

    python -m evaluation.collect_runs --runs-root outputs/runs
    python -m evaluation.final_results

Collect from a directory containing one completed run per experiment/seed and one completed E09 sweep. Duplicate attempts are rejected rather than silently selected. The collector accepts fourteen test runs and four E09 validation runs with exact experiment/seed sets, validates prediction IDs and configuration, and writes manifests/final_runs.json. Analysis recomputes metrics and paired errors from these newly collected predictions. Generated outputs and the manifest remain local.

For an optional historical reference manifest supplied separately, pass --manifest PATH to evaluation.final_results. Never rewrite a historical hash to make a different run appear identical.

To check the implementation, install requirements-dev.txt and run:

    python -m pytest

Tests use small fixtures, train/predict smoke cases, a new-output collector pipeline and data/oracle checks. Data/oracle integration tests require their documented canonical inputs. No saved QA report is needed.

## Train the final configurations

For official models, initialize the pinned submodule from the repository root with git submodule update --init --recursive. In a ZIP checkout, clone https://github.com/facebookresearch/fastText.git into vendor/fastText from Source/, checkout v0.9.2 and verify commit 5b5943c118b0ec5fb9cd8d20587de2b2d3966dfe. The build checks Git metadata and requires this exact upstream checkout.

    python -m experiments.run_day5 --plan
    python -m experiments.run_day5 --run
    python -m experiments.run_bucket_sweep --plan
    python -m experiments.run_bucket_sweep
    python -m experiments.run_grid --config configs/b_final.json --plan
    python -m experiments.run_grid --config configs/b_final.json --run

Official final training reads configs/final_models.json, independent of stored tuning runs. PyTorch final training reads configs/selection_lock.json. Fresh training outputs go under outputs/runs and remain separate from published predictions. The optional tuning scripts can reproduce validation selection and generate their own histories. Model weights and raw data are excluded from this compact submission.

## Protocol and interpretation

The core models use dimension 10, five epochs, softmax, no character subwords and one thread. Unigram and bigram were tuned separately on validation over lr 0.05, 0.1, 0.25 and 0.5. Both implementations selected 0.1 for unigram and 0.25 for bigram. Baselines select Logistic Regression C using validation. Paired contrasts compare the separately tuned configurations. Sample standard deviation uses ddof=1.

Paper Table 1 references are 91.5% unigram and 92.5% bigram. E06 mean is 91.2632%, E07 91.6491%. Their differences are -0.2368 and -0.8509 percentage points. These are reproduction results with disclosed differences, not required score thresholds.

E09 is exploratory on train_fit (108,000) and validation (12,000), seed 42, buckets 100K/1M/5M/10M. Collision is 1-U/M over distinct adjacent training word pairs including EOS. One seed does not establish robustness. Windows C++ and WSL PyTorch timing boundaries differ, so no matched speedup is claimed. The data manifest records normalized text overlaps across source splits. Original split membership is retained.

The model implements embedding lookup, bag mean and linear logits. CrossEntropyLoss consumes raw logits. See minifasttext/model.py, features.py and hashing.py for core implementation and tests/unit for mathematical and feature checks. The official implementation is pinned v0.9.2 and is not claimed to be the exact 2017 binary.
