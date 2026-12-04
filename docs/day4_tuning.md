# Day 4 — Baseline and official fastText tuning

All candidates train on `train_fit` and are scored on the same `validation` split. For E01/E02 only `C` varies. For E03/E04 only the initial learning rate varies. The fastText seed, thread count, embedding dimension, epochs and feature settings come from the Day 3 config. The test split is reserved for the final evaluation.

| Experiment | Parameter | All values | Pilot value |
| --- | --- | --- | --- |
| E01 | C | 0.1, 1, 10 | 1 |
| E02 | C | 0.1, 1, 10 | 1 |
| E03 | lr | 0.05, 0.1, 0.25, 0.5 | 0.1 |
| E04 | lr | 0.05, 0.1, 0.25, 0.5 | 0.1 |

## Run the full grid

From the repository root, preflight the data and list the commands:

```powershell
python -m experiments.tune_day4 --plan
```

To train every pending candidate and select the configurations:

```powershell
python -m experiments.tune_day4 --run
```

The runner checks pilot and completed run metadata, input hashes, software identity, and metrics recomputed from the saved predictions. With all four pilots reusable, it fits ten additional candidates. If a pilot is missing or incompatible, the runner also fits that value. To resume an interrupted batch, run the same command again. Verified completed outputs are reused. An existing tuning directory with invalid metadata or metrics requires inspection before it can be used.

## Run candidates individually

The following ten commands assume the four pilot results passed preflight. The plan prints any additional commands needed when a pilot cannot be reused.

```powershell
python -m experiments.run_baseline e01 --c 0.1 --output-dir outputs/runs/day4/e01-c0p1
python -m experiments.run_baseline e01 --c 10 --output-dir outputs/runs/day4/e01-c10
python -m experiments.run_baseline e02 --c 0.1 --output-dir outputs/runs/day4/e02-c0p1
python -m experiments.run_baseline e02 --c 10 --output-dir outputs/runs/day4/e02-c10
python -m experiments.run_fasttext e03 --lr 0.05 --output-dir outputs/runs/day4/e03-lr0p05
python -m experiments.run_fasttext e03 --lr 0.25 --output-dir outputs/runs/day4/e03-lr0p25
python -m experiments.run_fasttext e03 --lr 0.5 --output-dir outputs/runs/day4/e03-lr0p5
python -m experiments.run_fasttext e04 --lr 0.05 --output-dir outputs/runs/day4/e04-lr0p05
python -m experiments.run_fasttext e04 --lr 0.25 --output-dir outputs/runs/day4/e04-lr0p25
python -m experiments.run_fasttext e04 --lr 0.5 --output-dir outputs/runs/day4/e04-lr0p5
```

After running candidates individually, `python -m experiments.tune_day4 --run` validates the saved runs and writes the result files. It trains any candidates still pending.

## Outputs and selection

- `outputs/runs/day4/tuning_summary.json` contains the validation metrics, resolved configuration, and path for every candidate, including reused pilots.
- `outputs/runs/day4/selection_lock.json` contains one selected configuration per experiment.
- Selection excludes Logistic Regression candidates with a convergence warning. Among eligible candidates, rank first by the exact number of correct predictions, then macro-F1, then the smaller parameter value if still tied.
