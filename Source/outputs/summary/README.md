# Summary tables and figures

[Output map](../README.md) | [Underlying runs](../runs/README.md)

This directory keeps 13 scientific result files in one stable location. The groups below explain their roles without moving files or changing script paths. This README is additional documentation, not a new experiment result.

## Reading coded labels

The IDs below mean **which model or experiment was run**. They are retained from the experiment plan so results can be matched to configurations and run records.

| ID | What runs? | Implementation | Retained evaluation |
| --- | --- | --- | --- |
| `E01` | CountVectorizer unigram + Logistic Regression baseline | scikit-learn | Select C on validation; one final test run. |
| `E02` | TF-IDF word unigram/bigram + Logistic Regression baseline | scikit-learn | Select C on validation; one final test run. |
| `E03` | fastText unigram, dimension 10, 5 epochs | Official C++ | Select learning rate on validation; final test seeds 42/43/44. |
| `E04` | fastText bigram, dimension 10, bucket 10M, 5 epochs | Official C++ | Select learning rate on validation; final test seeds 42/43/44. |
| `E06` | fastText unigram, dimension 10, 5 epochs | Custom PyTorch | Select learning rate on validation; final test seeds 42/43/44; compare with E03. |
| `E07` | fastText bigram, dimension 10, bucket 10M, 5 epochs | Custom PyTorch | Select learning rate on validation; final test seeds 42/43/44; compare with E04 and E06. |
| `E09` | Vary the bucket size of the official bigram model and analyze collisions | Official C++ | Exploratory validation study, seed 42, buckets 100K/1M/5M/10M; reuse the 10M validation reference. |

This table describes the experiments actually retained in the submission. In particular, E09 follows the documented final exploratory scope, which differs from the earlier plan's candidate bucket list. Optional study IDs in the original plan do not imply additional results exist here. Uppercase/lowercase forms identify the same experiment. The `(A)` and `(B)` in the accuracy-chart title mean official and PyTorch implementation tracks, respectively. See the [central ID guide](../../README.md#experiment-identifiers) for historical run-ID syntax.

### Where the comparison keys appear

The following are keys **inside result files**, not additional experiment IDs. Here, `minus` means subtraction (first model's score minus second model's score).

| Key | File / location | Meaning |
| --- | --- | --- |
| `E04_minus_E03` | `paired_deltas.json`; `comparison.json` -> `paired_contrasts` | Official bigram minus official unigram, paired by seed. |
| `E07_minus_E06` | `paired_deltas.json`; `comparison.json` -> `paired_contrasts` | PyTorch bigram minus PyTorch unigram, paired by seed. |
| `paired_e07_minus_e06` | `comparison.json`, top level | Detailed PyTorch bigram-minus-unigram accuracy differences. |
| `unigram_E06_vs_E03` | `comparison.json` -> `pytorch_vs_official` | PyTorch unigram minus official unigram. |
| `bigram_E07_vs_E04` | `comparison.json` -> `pytorch_vs_official` | PyTorch bigram minus official bigram. |
| `e09_bucket_sweep` | `comparison.json`, top level | Numerical results of the exploratory bucket study. |

For an accuracy difference, positive means the first model has higher accuracy; negative means lower accuracy. The report uses percentage points for this absolute difference. `experiment_id` names a model/study, `job_id` names a requested configuration/seed, and `run_id`/`run_ids` identify actual executions.

These annotations do not modify the scientific result files or their generating code.

## PyTorch selection and final-run summaries

| Files | Contents | Producer |
| --- | --- | --- |
| `pytorch_tuning_summary.csv`, `pytorch_tuning_summary.json` | Eight validation candidates, their settings/scores and selection evidence. The raw tuning checkpoints/runs are not included. | `experiments.select_pytorch_config` |
| `pytorch_final_summary.csv`, `pytorch_final_summary.json` | Six final PyTorch runs: unigram/bigram for seeds 42/43/44, evaluated on 7,600 test samples. | `experiments.summarize_final` |

The tuning summary supports parameter choice on validation. The final summary describes test performance after that choice. Re-running the producer scripts requires their original/full training artifacts in a dedicated workspace; final prediction-based scoring is available through `evaluation.compare`.

## Cross-model comparison

All seven files in this group are produced by `evaluation.compare`:

| File | What to read it for |
| --- | --- |
| `comparison_table.csv` | Six-model overview: baseline Count/TF-IDF, official unigram/bigram and PyTorch unigram/bigram; means, sample standard deviations and paper differences. |
| `comparison.json` | Full machine-readable comparison: per-run metrics, aggregates, paired contrasts, paper/official differences, bucket results and analysis provenance. |
| `comparison_report.txt` | Human-readable findings, observations, hypotheses and uncontrolled factors. Start here for interpretation. |
| `per_seed_metrics.csv` | Fourteen individual final runs: eight baseline/official and six PyTorch. The two baselines each have one run. |
| `paired_deltas.json` | Bigram-minus-unigram contrasts paired by seed, separately for official and PyTorch. |
| `accuracy_comparison.png` | Visual comparison of final model accuracy. |
| `per_class_f1.png` | Final F1 breakdown across World, Sports, Business and Sci/Tech. |

Accuracy differences use percentage points (pp); relative differences use percent of the reference accuracy. Standard deviation across repeated seeds uses ddof=1. One-run baselines have no across-seed standard deviation. Three seeds support descriptive comparisons, not a claim of statistical significance.

## Bucket and collision study

| File | Contents | Producer |
| --- | --- | --- |
| `bucket_sweep.png` | Validation performance and collision information for bucket sizes 100K/1M/5M/10M. | `evaluation.compare` |
| `collision_details.json` | Distinct bigram count, occupied buckets, number of buckets with multiple bigram types and deterministic collision examples. | `evaluation.verify_results` without `--verify` |

The study uses official bigram, seed 42, train_fit/validation and a reused 10M reference. Its numerical data are also recorded in `comparison.json` and `../runs/bucket_sweep/bucket_sweep_summary.json`. One seed does not establish robustness to random initialization.

## Regeneration and checksums

Follow the [project evaluation sequence](../../README.md#recompute-the-submitted-results), running commands from `Source/`. `evaluation.compare` recomputes final scores from predictions and gold; `evaluation.verify_results` rebuilds collision details and the delivery manifest. `--verify` checks existing files without regenerating them.

The checksum generator includes every file directly under this directory, including this README. If a document or result changes, update `manifests/result_checksums.json`. Additional pilot/tuning/final text reports may be generated in a fresh experiment workspace; they are not all included in the published 13-file result set.
