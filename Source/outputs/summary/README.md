# Summary tables and figures

[Output map](../README.md) | [Underlying runs](../runs/README.md)

This directory keeps 13 scientific result files in one stable location. The groups below explain their roles without moving files or changing script paths. This README is additional documentation, not a new experiment result.

## Reading coded labels

The result files and charts retain the original experiment IDs. Use the [central experiment-ID table](../../README.md#experiment-identifiers) to translate every model label. In particular, E01/E02 are the Count/TF-IDF Logistic Regression baselines, E03/E04 are official unigram/bigram, E06/E07 are PyTorch unigram/bigram, and E09 is the bucket study. The `(A)` and `(B)` in the accuracy-chart title denote official and PyTorch implementation tracks, respectively.

| Label or JSON key | Meaning |
| --- | --- |
| `E04_minus_E03` | Official bigram minus official unigram, paired by seed. |
| `E07_minus_E06`, `paired_e07_minus_e06` | PyTorch bigram minus PyTorch unigram, paired by seed. |
| `unigram_E06_vs_E03` | PyTorch unigram compared with official unigram; signed difference is PyTorch minus official. |
| `bigram_E07_vs_E04` | PyTorch bigram compared with official bigram; signed difference is PyTorch minus official. |
| `e09_bucket_sweep` | The exploratory bucket/collision study on validation. |
| `experiment_id` | Model/study ID from the central table. |
| `job_id` | A model configuration or seed requested by an experiment grid, such as `E06_lr0p1` or `E07_seed42`. |
| `run_id`, `run_ids` | Identifiers of actual executions, retained to match predictions, registry records and provenance. |

The accompanying documentation explains these labels without modifying the scientific result files or their generating code.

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
