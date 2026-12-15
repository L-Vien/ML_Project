# Paired prediction error analysis

[Output map](../README.md) | [Comparison results](../summary/README.md)

This directory is produced by `evaluation.error_analysis`. It explains which predictions differ between unigram and bigram models, beyond their aggregate accuracy. Comparisons match the same sample ID and seed on the 7,600-sample test set.

In column names such as `run_id_E06`, `run_id_E07`, `E06_unigram_pred` and `E07_bigram_pred`, E06 means PyTorch unigram and E07 means PyTorch bigram. Official comparisons use E03 for unigram and E04 for bigram. See the [central ID table](../../README.md#experiment-identifiers). The generic `a`/`b` error-group names below mean the first/second model in a comparison, not the historical coder or implementation-track labels A/B.

## File map

| File | Contents |
| --- | --- |
| `error_analysis.json` | Full structured analysis: PyTorch paired results for seeds 42/43/44, official paired results for seed 42, cross-implementation agreement, strata, examples and input provenance. |
| `error_report.txt` | Human-readable overview of error groups, OOV strata and official/PyTorch agreement. |
| `per_sample_errors.csv` | PyTorch outcomes for every test sample at every seed: 22,800 rows (7,600 x 3). It includes correct samples as well as errors. |
| `errors_by_class.csv` | Paired groups by World, Sports, Business and Sci/Tech, separately for each PyTorch seed. |
| `errors_by_length.csv` | Paired groups by token-length bucket, separately for each PyTorch seed. |
| `errors_by_oov.csv` | Paired groups by out-of-vocabulary token-rate bucket, separately for each PyTorch seed. |
| `error_examples.csv` | Fifteen examples from seed 42: five from each of the three error groups, selected by the fixed sample-ID ordering rule. |
| `error_breakdown.png` | Seed-42 PyTorch error-group counts, overall and by class. |

## How to interpret the groups

For the unigram/bigram comparisons, model `a` means unigram and model `b` means bigram:

| Field | Meaning |
| --- | --- |
| `a_wrong_b_right` | Unigram is wrong and bigram is correct: samples recovered by bigram. |
| `a_right_b_wrong` | Unigram is correct and bigram is wrong: samples lost by bigram. |
| `both_wrong` | Both models misclassify the sample, possibly into different classes. |
| `both_right` | Both models classify the sample correctly. |

All four groups together contain 7,600 samples per seed. The three error groups alone contain the union of the two models' errors; their sum is not expected to equal the full test size. The net accuracy gain in correct samples is `a_wrong_b_right - a_right_b_wrong`.

## Strata and example selection

Class strata use gold labels. Length and OOV strata use the bin definitions recorded in `error_analysis.json`. OOV is measured against lexical tokens in train_full, excluding EOS from that lexical vocabulary. Check group totals and denominators before comparing rates across bins of different sizes.

Examples follow a fixed ordering rule rather than hand-picking favorable cases. The included CSV uses seed 42; the full structured analysis contains examples for the other PyTorch seeds as well. Per-class and per-stratum CSV files cover all three PyTorch seeds.

Observed differences identify where models behave differently. Claims about why a prediction changed are hypotheses unless supported by an additional controlled experiment. The unigram and bigram configurations were tuned separately and use different learning rates.

## Regeneration

From `Source/`, after preparing canonical data and keeping the supplied predictions available:

```bash
python -m evaluation.error_analysis
```

Follow the [complete evaluation sequence](../../README.md#recompute-the-submitted-results) to regenerate comparison/collision results and update checksums afterward. The checksum generator includes this README along with the other files directly in this directory.
