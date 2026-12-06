# Day 5 — Locked configuration refit and test evaluation

Day 5 reads `outputs/runs/day4/selection_lock.json` and checks the selected rows against the complete validation tuning grid. The selected baseline settings, scikit-learn version, official fastText settings, and executable identity must agree with the selected Day 4 runs. The only fastText setting varied here is the seed.

| Experiment | Final runs |
| --- | --- |
| E01 | One CountVectorizer + Logistic Regression run with the locked C |
| E02 | One TF-IDF + Logistic Regression run with the locked C |
| E03 | Official fastText unigram with the locked initial lr and seeds 42, 43, and 44 |
| E04 | Official fastText unigram and bigram with the locked initial lr and seeds 42, 43, and 44 |

Every run trains from scratch on 120,000 `train_full` examples and scores exactly 7,600 `test` examples. E01/E02 refit the vectorizer, including the IDF statistics for E02, on `train_full`. The runner checks both JSONL inputs against the data manifest and verifies the fastText text files match JSONL row by row. Test scores are used for final reporting.

## Run from the repository root

```powershell
python -m experiments.run_day5 --plan
python -m experiments.run_day5 --run
```

The first command verifies inputs and lists all jobs before fitting. The second runs pending jobs sequentially. Repeating it resumes from verified outputs. An existing output with incompatible metadata or predictions requires inspection before reuse.

## Outputs

- `outputs/runs/day5/` contains one directory per run, each with `predictions.csv`, `metrics.json`, and `run_metadata.json`. The fastText directories also contain the C++ logs, model, and word vectors.
- `outputs/runs/day5/final_summary.json` contains the validated per-run scores, resource information, and experiment-level mean accuracy and Macro-F1. It records sample standard deviations for the three-seed fastText experiments. Single-run baselines have no standard deviation value.
- The Day 5 output directory is ignored by Git. The three bigram model binaries alone use about 1.2 GB of disk space at the locked bucket size.
