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
