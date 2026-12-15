# Published experiment results

For model codes in tables, charts and historical run IDs, see the [experiment-ID table](../README.md#experiment-identifiers). The [summary label guide](summary/README.md#reading-coded-labels) also explains paired-comparison keys.

This directory retains scientific evidence: predictions, scores, run settings and final analyses. Commands in these guides run from `Source/`, not from an output subdirectory.

## Where to start

1. Read [summary/comparison_report.txt](summary/comparison_report.txt) for the overall findings and limitations.
2. Open [summary/comparison_table.csv](summary/comparison_table.csv) for the six-model comparison, then [summary/per_seed_metrics.csv](summary/per_seed_metrics.csv) for individual final runs.
3. Read [error_analysis/error_report.txt](error_analysis/error_report.txt) and its examples to understand prediction differences.
4. Follow the run directories when checking the underlying predictions, configuration or provenance.

## Directory map

| Path | Purpose | Detailed guide |
| --- | --- | --- |
| `runs/` | Evidence for individual baseline/official validation candidates, final baseline/official/PyTorch runs and the bucket study. | [Run directories](runs/README.md) |
| `summary/` | PyTorch tuning/final summaries, cross-model comparisons, figures and bucket collision details. | [Summary file map](summary/README.md) |
| `error_analysis/` | Paired error groups, per-sample outcomes, examples and breakdowns by class, length and OOV rate. | [Error analysis file map](error_analysis/README.md) |
| `pytorch_runs.csv` | Historical registry of PyTorch pilot, tuning and final attempts, including status, run IDs, settings, resource measurements and paths. | See the artifact scope below. |

## How the evidence fits together

```text
Validation predictions -> choose configurations -> train final models -> test predictions
                                                                         |
                                               +-------------------------+---------+
                                               |                                   |
                                          summary/                          error_analysis/

Official validation configuration -> bucket study -> bucket chart/collision details
```

Validation results select settings; final test results estimate performance after selection. The bucket study is a separate one-seed validation experiment. Its scores should not be compared as though they were additional final test runs.

## Retained artifact scope

The registry records historical attempts even when their raw PyTorch pilot/tuning directories are omitted. Their validation summary and selected settings are retained. Large `checkpoint.pt`, `model.bin` and `model.vec` files are not included. Historical registry paths therefore do not all identify a shipped file.

Final predictions are included and can be scored again against the canonical gold data. Recreating pilot/tuning artifacts or loading model weights requires fresh training in a dedicated workspace. See [experiment workflows](../experiments/README.md).

The current results contain 31 prediction CSV files: four default validation candidates, ten additional baseline/official validation candidates, eight baseline/official final runs, six PyTorch final runs and three additional bucket points. The fourth bucket point reuses a retained validation run.

## Verify or regenerate

After preparing the canonical data as described in the [project guide](../README.md), check the shipped bytes first:

```bash
python -m evaluation.verify_results --verify
```

To regenerate analysis, follow the [project evaluation commands](../README.md#recompute-the-submitted-results). Regeneration can change analysis timestamps and checksums. Historical run provenance hashes describe the original training artifacts; they are not rewritten to pretend the old training happened with the refactored source.
