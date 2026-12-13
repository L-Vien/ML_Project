# E09 scope decision

The user accepted this scope adjustment on 14 December 2026. It is the active E09 section of the joint experimental plan. The earlier proposal remains recorded below. This decision applies to B11 handoff and supersedes the earlier E09 grid and training-pool commitments.

## Change to the joint plan

| Item | Earlier proposal | Accepted scope |
|---|---|---|
| Bucket grid | 1K, 10K, 100K, 1M, 10M | 100K, 1M, 5M, 10M |
| Training pool | train_full, 120,000 samples | train_fit, 108,000 samples |
| Evaluation | Earlier full-training proposal | validation, 12,000 samples |
| Repetitions | One seed permitted initially, more needed for stability claims | seed 42, exploratory conclusions |
| Reference | Matching E04 configuration | Day 4 e04-lr0p25 at 10M |
| Purpose | Supplementary collision analysis | Observed accuracy, collision and memory tradeoff |

The verified experiments already support a supplementary analysis within this narrower scope. Reusing the matching Day 4 reference allows comparisons on the same training and validation pools. The decision makes the plan consistent with the evidence available. It does not assert that the original five-value grid was completed. The data and predictions remain historical experiment outputs.

## Fixed protocol and responsibilities

A owns the existing official fastText runs and original collision evidence. B validates the received predictions, integrates the four points and prepares the analysis. No additional experiment from A is required for this accepted E09 scope.

Use official word bigram fastText, h=10, five epochs, initial learning rate 0.25, seed 42 and one thread. Hold preprocessing, data and remaining configuration fixed across bucket values. Count distinct adjacent word-pair types including EOS on train_fit. Report M, occupied buckets U and 1-U/M. The number of buckets containing at least two distinct types is an additional count with a different meaning.

The machine-readable plan is [e09_scope_v2.json](e09_scope_v2.json). Actual runner configuration remains [day6_bucket_sweep.json](../configs/day6_bucket_sweep.json). Existing source records are retained unchanged.

## Acceptance before integrating B11

Recompute accuracy and Macro-F1 from each prediction file against validation gold. Check that all four bucket values and the reused 10M reference have matching fixed settings. Check collision arithmetic and source counts. Label figures as validation with seed 42. Keep final test comparisons in their own table. A single-seed table has no seed standard deviation.

In the observed experiment, increasing bucket from 1M to 10M improves validation accuracy by 0.125 percentage points and increases model file size by about 343.32 MiB. This observation supports discussion of a quality and memory tradeoff within this setup. Variation across seeds and isolated causation remain untested. A monotonic accuracy trend is not an acceptance condition.

## Effect on completion

E09 is complete within this accepted exploratory scope once the above evidence checks pass. The earlier proposal is superseded for E09. Multiple-seed stability studies and the old bucket grid are optional future work. The E03/E04/E06/E07 final test protocol is unchanged. B12 remains excluded.
