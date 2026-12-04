# Day 3 — Official fastText E03/E04

Both pilots fit on 108,000 AG News `train_fit` rows and score 12,000 `validation` rows. The entry point is `python -m experiments.run_fasttext` with `e03` or `e04`. It checks the Day 1 manifest and JSONL checksums, then checks the checksum and row-by-row alignment of each `.fasttext.txt` file. Predictions are joined to JSONL sample IDs in that verified order and scored by the same evaluator as E01/E02.

The configuration in `configs/day3_fasttext.json` uses `dim=10`, `epoch=5`, initial `lr=0.1`, `loss=softmax`, `minCount=1`, `minn=maxn=0`, seed `42` and one training thread for both pilots. E03 uses `wordNgrams=1` and `bucket=0`. E04 uses `wordNgrams=2` and `bucket=10000000`. One thread keeps the pilot settings fixed and avoids concurrent updates to the same weights. Times should be read in that context.

The runner reuses the pinned checkout and incremental CMake build used by the feature oracle. It requires Git, CMake, Ninja, GCC and the Python dependencies in `requirements.txt`. If the upstream checkout is missing, clone it using the README command. The launcher verifies tag `v0.9.2` and commit `5b5943c118b0ec5fb9cd8d20587de2b2d3966dfe` before building the CLI.

## Reproduce the runs

```powershell
python -m experiments.run_fasttext e03 --check-data
python -m experiments.run_fasttext e04 --check-data
python -m experiments.run_fasttext e03
python -m experiments.run_fasttext e04
```

The first two commands stop at preflight. The last two fit and evaluate. Pass `--output-dir` with a new directory for a repeat run.

## Official C++ source map

The paths below are relative to `vendor/fastText/src/` and refer to the pinned checkout.

| Stage | C++ source | What it does |
| --- | --- | --- |
| Command dispatch and artifacts | `main.cc`, `main` and `train` | Routes `supervised` to training, then saves the model as `.bin` and exports word vectors as `.vec`. |
| Vocabulary and feature IDs | `dictionary.cc`, `readFromFile`, supervised `getLine`, `hash`, `addWordNgrams` | Builds a dictionary from the training file and applies the count threshold. `getLine` emits word IDs and separates label IDs. E04 appends IDs derived from adjacent word hashes and the bucket offset. Out-of-vocabulary tokens can contribute hashes to bigrams. Repeated and colliding IDs remain in the feature sequence. |
| Matrix initialization and loop | `fasttext.cc`, `FastText::train`, `createRandomMatrix`, `createTrainOutputMatrix`, `trainThread`, `supervised` | Allocates the input matrix with `nwords + bucket` rows and the output matrix with `nlabels` rows. Initializes input weights uniformly and output weights to zero. Reads feature IDs and labels, lowers the learning rate as token progress increases, and calls `Model::update`. |
| Document representation | `model.cc`, `Model::computeHidden` | Looks up and averages embedding rows for each feature occurrence. Unigram and bigram occurrences both contribute to the mean. |
| Class scores and learning | `loss.cc`, `SoftmaxLoss::computeOutput`, `SoftmaxLoss::forward`; `model.cc`, `Model::update` | Multiplies the output matrix by the average embedding to obtain class scores, applies softmax, computes negative log likelihood, and updates the output weights. The supervised update divides the accumulated hidden gradient by the number of feature occurrences and adds it back to the input rows. |
| Inference | `main.cc`, `predict`; `fasttext.cc`, `predictLine`; `model.cc`, `Model::predict` | Loads the saved model, extracts the same kind of features from each validation line, and returns the highest-scoring label with top-k set to 1. |

The Python entry point in `experiments/run_fasttext.py` handles configuration, subprocess execution, timing, memory observation, output alignment, and scoring. The feature extraction, forward pass, loss, and parameter updates run in the official C++ executable.

## Artifacts and measurements

Each completed pilot publishes its own directory under `outputs/runs/` with `model.bin`, `model.vec`, `train.log`, `predict.log`, raw fastText labels, the evaluator CSV, metrics, and run metadata. Timing for the `supervised` command includes dictionary construction and saving the model and vectors. Peak memory is measured for the child process. The runner polls every 0.05 seconds and uses the peak working set on Windows or sampled RSS on other platforms. Sampling may miss the peak of a short-lived process. The measurement is unavailable if the process exits before any successful sample. E04's table of ten million 10-dimensional float32 bucket rows requires approximately 400 MB before other allocations.
