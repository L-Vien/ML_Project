# fastText on AG News

The Day 1 package prepares the shared AG News dataset and verifies the upstream fastText CLI on a small synthetic fixture. The smoke result validates the integration pipeline.

## Prepare data

From the project root in PowerShell, using Python 3.12:

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data/raw | Out-Null
curl.exe --fail --location --output data/raw/ag_news_csv.tar.gz 'https://drive.usercontent.google.com/download?id=0Bz8a_Dbh9QhbUDNpeUdjb0wxRms&export=download&confirm=t'
Get-FileHash data/raw/ag_news_csv.tar.gz -Algorithm SHA256
python prepare_ag_news.py
```

Check the archive SHA-256 against `raw_sha256` in the committed [data manifest](data/processed/data_manifest.json) before preparing the data. The preparation script writes JSONL, fastText text and row IDs in the same order, and regenerates the manifest and [label map](data/processed/label_map.json).

| Split | Rows | Purpose |
|---|---:|---|
| `train_fit` | 108,000 | Fit configurations during tuning |
| `validation` | 12,000 | Choose hyperparameters |
| `train_full` | 120,000 | Refit with locked hyperparameters |
| `test` | 7,600 | Final evaluation, original membership and order |

## Day 2 — E01 and E02 validation pilots

From the repository root, with the Day 1 data prepared and the project Python dependencies installed, run one pilot per command:

```powershell
python -m experiments.run_baseline e01
python -m experiments.run_baseline e02
```

Use `--check-data` after either command to verify the configuration and inputs without training. The runner checks the JSONL checksums against the data manifest, validates split membership, label mapping and counts, and rejects shared sample IDs between `train_fit` and `validation`.

Both configurations use Logistic Regression with `C=1.0` and `solver=lbfgs`. E01 uses unigram counts. E02 uses word unigram and bigram TF-IDF with smoothed IDF, raw term counts, and L2 normalization. The vectorizer and classifier fit on the 108,000 `train_fit` rows. They then predict all 12,000 `validation` rows. The shared evaluator computes accuracy, macro-F1, per-class F1, and a confusion matrix.

Each run writes `predictions.csv`, `metrics.json`, and `run_metadata.json` under `outputs/runs/e01-pilot/` or `outputs/runs/e02-pilot/`. Metadata records the configuration, sklearn version, input hashes, timings, feature count, and convergence warnings. For a repeat run, provide a new output directory with `--output-dir`.

The console reports each stage as it starts and finishes. During vectorization and training, it prints elapsed time every 30 seconds while the stage is still running. The solver iteration count is available when fitting finishes.

## Build and verify fastText on Windows

The build was verified with MinGW GCC 15.2.0, CMake 4.1.2 and Ninja 1.13.1 on `PATH`. The flags below allow the upstream v0.9.2 source to build with those tool versions.

```powershell
git clone --branch v0.9.2 --depth 1 https://github.com/facebookresearch/fastText.git vendor/fastText
git -C vendor/fastText rev-parse HEAD
cmake -S vendor/fastText -B build/fasttext -G Ninja '-DCMAKE_BUILD_TYPE=Release' '-DCMAKE_POLICY_VERSION_MINIMUM=3.5' '-DCMAKE_CXX_COMPILER=g++' '-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -include cstdint'
cmake --build build/fasttext --target fasttext-bin --parallel 4
python verify_day1.py
```

The upstream commit is `5b5943c118b0ec5fb9cd8d20587de2b2d3966dfe`. Verification checks the data checksums, split membership and row alignment, then trains and reloads a model and predicts eight fixture samples. Logs and sample predictions are generated under `artifacts/day1/`.

## Day 3 — E03 and E04 official fastText pilots

From the repository root, run one pilot per command:

```powershell
python -m experiments.run_fasttext e03
python -m experiments.run_fasttext e04
```

Add `--check-data` to verify the AG News inputs and build the pinned fastText CLI without training. Results go to `outputs/runs/e03-pilot/` and `outputs/runs/e04-pilot/`. See [the Day 3 guide](docs/day3_fasttext.md) for the experiment settings, output files, measurement details, and the upstream C++ source map.

## Day 4 — Validation tuning for E01 through E04

Run `python -m experiments.tune_day4 --plan` to verify inputs, check reusable results, and list pending jobs without fitting. Run `python -m experiments.tune_day4 --run` to train pending candidates sequentially and write the tuning summary and configuration lock. See [the Day 4 guide](docs/day4_tuning.md) for the grid, individual commands, and selection rule.

## Day 5 — Final test evaluation for E01 through E04

Run `python -m experiments.run_day5 --plan` to verify the Day 4 lock, data, and eight planned runs. Run `python -m experiments.run_day5 --run` to refit on `train_full` and score `test`. See [the Day 5 guide](docs/day5_final.md) for seeds, artifacts, and result aggregation.

## Day 6 — E09 word bigram bucket sweep

The accepted E09 scope is an exploratory validation study with seed 42. See the [joint-plan scope decision](docs/e09_scope_decision.md) and [versioned protocol](docs/e09_scope_v2.json) for the approved change from the earlier five-bucket, full-training proposal.

```powershell
python -m experiments.run_bucket_sweep
```

E09 varies the E04 bucket size across 100K, 1M, 5M, and 10M. The runner uses the locked E04 settings from Day 4 and verifies that the 10M reference used the same data, binary, and configuration. It fits on `train_fit` and scores `validation`. Completed runs are revalidated and reused when available.

The runner records accuracy, Macro-F1, timing, observed peak memory, model size, and the accuracy difference from 10M in `outputs/runs/day6/bucket_sweep_summary.json`. It also counts distinct adjacent training words (including end-of-sentence bigrams) and the buckets they occupy by calling the official C++ dictionary. The reported collision fraction is `(distinct bigrams - occupied buckets) / distinct bigrams`. The Day 5 test results are reported separately.

Recorded results on the 12,000-example validation split with seed 42 and initial learning rate 0.25:

| Word bigram buckets | Accuracy | Macro-F1 | Collision fraction | Observed training peak (MiB) | Model (MiB) | `supervised` (s) |
|---|---:|---:|---:|---:|---:|---:|
| 100K | 91.6167% | 0.916041 | 92.48% | 142.7 | 12.3 | 13.14 |
| 1M | 91.9750% | 0.919615 | 44.69% | 176.8 | 46.6 | 15.28 |
| 5M | 92.0583% | 0.920433 | 12.18% | 329.4 | 199.2 | 13.74 |
| 10M (Day 4 reference) | 92.1000% | 0.920862 | 6.36% | 520.1 | 389.9 | 5.61 |

The training corpus contained 1,330,415 distinct bigrams. At 1M buckets, the run used 343.3 MiB less observed peak training memory and its validation accuracy was 0.125 percentage points below the reference. The training times are individual observations. The 10M time comes from the earlier Day 4 run.

## Reproduce the official C++ feature oracle

With the same upstream checkout and CMake/Ninja/GCC toolchain, run the following from the repository root. The exporter uses a separate ignored build directory, `build/fasttext-oracle/`.

```text
python -m experiments.export_fasttext_oracle
python -m experiments.export_fasttext_oracle --check
```

The first command trains a one-epoch fixture model to obtain the official dictionary, then exports the feature IDs returned by C++ `Dictionary::getLine` to [`manifests/a_oracle.jsonl`](manifests/a_oracle.jsonl). The second command regenerates the oracle and compares it byte-for-byte. The source fixtures live in `tests/fixtures/fasttext_oracle/`. The exporter checks the upstream tag and commit, and records the configuration and SHA-256 hashes of both fixtures and the exact text sent to C++.

Each row includes the full official `vocab_mapping`, `nwords`, the two token streams, unsigned C++ token hashes, and the ordered `feature_ids` with repetitions. For PyTorch parity, load this mapping directly and compare each feature list by `sample_id`. `tokens_kept` is the unigram stream. An out-of-vocabulary word can appear in `tokens_used_for_word_ngrams` even though it is absent from `tokens_kept`. `empty_line` exercises the newline-driven EOS path. `distinct_bigram_collision` checks that two different bigrams can contribute the same bucket ID twice. The oracle checks feature extraction on synthetic data.

---

## Part B: MiniFastText (PyTorch), Shared Evaluator & Automated QA

Part B implements the core fastText model in PyTorch (`minifasttext/`), the shared contract-enforcing evaluator (`evaluation/evaluate.py`), and automated QA suites (`qa/`).

### Environment & QA Verification (Linux / WSL2 Ubuntu 22.04)

```bash
python3 -m pip install -r requirements.txt
# Exact WSL2 locked versions used by Part B are recorded in docs/requirements_b_wsl2.lock.txt

python -m qa.doctor --out outputs/qa/doctor
python -m qa.run --profile quick --out-root outputs/qa
python -m qa.run --profile smoke --out-root outputs/qa
```

### Shared Evaluator CLI

Both Part A (Baselines, Official C++) and Part B (PyTorch) evaluate prediction CSVs through the same evaluator:

```bash
python -m evaluation.evaluate \
  --gold tests/fixtures/gold.jsonl \
  --pred tests/fixtures/pred_valid.csv \
  --out outputs/qa/evaluator_example
```

### Part B Pilot (B08), Tuning (B09), and QA Profiles

Run B08 pilots and B09 tuning sequentially in WSL2 (`/home/sihoang/.venvs/fasttext-b/bin/python`, `batch_size=1`, `threads=1`):

```bash
# B08 Pilot (5 jobs: P01-P05, ~35s total, <= 780 MB RSS)
python -m experiments.run_grid --config configs/b_pilot.json --plan
python -m experiments.run_grid --config configs/b_pilot.json --run

# B09 Tuning (8 jobs: E06 unigram & E07 bigram 10M x lr in {0.05, 0.1, 0.25, 0.5}, ~18.3 min total, <= 1.11 GB RSS)
python -m experiments.run_grid --config configs/b_tune.json --plan
python -m experiments.run_grid --config configs/b_tune.json --run
python -m experiments.lock_selection --registry outputs/run_registry_b.csv --grid configs/b_tune.json --out configs/selection_lock.json

# QA profiles
python -m qa.run --profile quick
python -m qa.run --profile smoke
python -m qa.run --profile data --manifest data/processed/data_manifest.json
python -m qa.run --profile oracle --oracle manifests/a_oracle.jsonl
python -m qa.run --profile b08
python -m qa.run --profile b09
```

### Repository Layout

```text
├── prepare_ag_news.py          # [Part A] Download/prepare AG News splits & manifest
├── verify_day1.py              # [Part A] Verify data checksums & run C++ smoke test
├── data/processed/             # Committed data_manifest.json & label_map.json
├── minifasttext/               # [Part B] vocab, hashing (v0.9.2 FNV-1a), features, model, train, predict, checkpoint, config
├── evaluation/                 # [Part B] Shared evaluator (join by sample_id, strict schema checks)
├── qa/                         # [Part B] Environment doctor & QA profile orchestrator (quick, smoke, data, oracle, release)
├── configs/                    # Training & QA configs
├── manifests/                  # Contract & official reference metadata
├── tests/                      # Unit tests (Q01-Q14), integration smoke, and Day 1 fixtures
└── docs/                       # Step tracking (b_status.json), decisions log, and WSL2 lockfile
```

## B10 results and B11 reproducible analysis

Six B10 final prediction sets are included under outputs/runs/b10. Checkpoints remain outside this delivery. These results used train_full, seeds 42/43/44, five epochs, one CPU thread and batch size one. Validation selected learning rates 0.1 for E06 and 0.25 for E07.

Prepare the data using the Python 3.12 PowerShell instructions above, keeping the original split hashes. Run analysis using the existing WSL2 B environment with dependencies pinned in docs/requirements_b_wsl2.lock.txt, or an equivalent Python environment installed from that lock. The WSL environment used for QA has Python 3.10.12. A bare Python 3.10 installation cannot execute the current prepare_ag_news.py because it uses hashlib.file_digest.

From the repository root in the analysis environment, run the following commands sequentially.

```bash
python -B -m evaluation.compare
python -B -m evaluation.error_analysis
python -B -m evaluation.b11_delivery
python -B -m evaluation.b11_delivery --verify
python -B -m qa.run --profile b11 --out-root outputs/qa
python -B -m qa.run --profile quick --out-root outputs/qa
```

Data preparation is needed once. Analysis uses predictions and canonical gold, without loading checkpoints or training. The delivery command additionally counts collision details from train_fit and writes manifests/b11_delivery.json, which lists all input and output hashes. Verify these hashes after retrieving files. Keep historical metadata unchanged when investigating LF/CRLF differences.

Comparison outputs are in outputs/summary, per-sample and stratified errors in outputs/error_analysis. See docs/b11_handoff.md for interpretation, deviations from the earlier protocol, limitations and responsibilities for the group report. B11 QA recreates outputs in a temporary folder so stale reports cannot satisfy the retrieval check. B12 is excluded.
