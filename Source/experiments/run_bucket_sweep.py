"""Run E09 with the locked E04 settings and vary only the word n-gram bucket."""

from experiments.export_fasttext_oracle import BUILD, VENDOR, build_fasttext, run
from experiments.run_baseline import DATA, ROOT, RUNS, load_pilot_data, log, read_json, sha256, write_json
from experiments.run_official_final import load_locked_selection
from experiments.run_official import check_fasttext_inputs, run_pilot
from experiments.tune_official import candidate_result


CONFIG = ROOT / "configs/bucket_sweep.json"
OUT = RUNS / "bucket_sweep"


def measure_collisions(binary, buckets):
    tool = BUILD / f"fasttext_bucket_collisions{binary.suffix}"
    run("g++", "-std=c++11", "-O2", "-pthread", "-include", "cstdint",
        "-I", VENDOR / "src", ROOT / "experiments/fasttext_bucket_collisions.cpp",
        BUILD / "libfasttext.a", "-o", tool)
    log("Counting distinct training bigrams and occupied buckets with the official dictionary...")
    lines = run(tool, DATA / "train_fit.fasttext.txt", *buckets, capture=True).decode().splitlines()
    distinct = int(lines[0])
    occupied = dict(tuple(map(int, line.split())) for line in lines[1:])
    if distinct <= 0 or set(occupied) != set(buckets) or any(
        not 0 < used <= min(bucket, distinct) for bucket, used in occupied.items()
    ):
        raise ValueError("Invalid bucket counts from the official dictionary")
    return distinct, occupied


def main():
    config = read_json(CONFIG)
    selection = load_locked_selection(ROOT / config["selection_lock"])["E04"]
    options = selection["configuration"]["options"]
    baseline = options["bucket"]
    buckets = config["buckets"]
    if baseline not in buckets or len(set(buckets)) != len(buckets) or any(
        type(bucket) is not int or bucket <= 0 for bucket in buckets
    ):
        raise ValueError("The sweep must contain distinct positive bucket sizes and the locked E04 bucket")
    if any(options[key] != value for key, value in {
        "wordNgrams": 2, "minCount": 1, "minn": 0, "maxn": 0,
    }.items()):
        raise ValueError("Collision counting requires word bigrams, minCount=1 and no character n-grams")

    data, jsonl_hashes = load_pilot_data()
    fasttext_hashes = check_fasttext_inputs(data, read_json(DATA / "data_manifest.json"))
    reference = read_json(ROOT / "manifests/official_reference.json")
    binary = build_fasttext(reference)
    common = {
        "rows": {split: len(records) for split, records in data.items()},
        "fasttext_tag": reference["tag"],
        "fasttext_commit": reference["commit"],
        "fasttext_binary_sha256": sha256(binary),
        "input_sha256": {"jsonl": jsonl_hashes, "fasttext": fasttext_hashes},
    }
    baseline_path = ROOT / selection["run_dir"]
    reference_result = candidate_result(
        baseline_path, {**common, "experiment": "E04", "options": options},
        "bucket", baseline, "validation_locked_e04",
    )
    if any(reference_result[key] != selection[key] for key in ("run_id", "accuracy", "macro_f1")):
        raise ValueError("The E04 reference results differ from the validation selection lock")
    log(f"Reused verified validation run {reference_result['run_id']} for bucket={baseline:,}.")

    results = []
    for bucket in buckets:
        if bucket == baseline:
            results.append(reference_result)
            continue
        out = OUT / f"bucket_{bucket}"
        resolved = {**options, "bucket": bucket}
        metadata = {**common, "experiment": "E09", "reference_run_id": reference_result["run_id"]}
        if not out.exists():
            log(f"Training E09 with bucket={bucket:,}...")
            run_pilot(binary, resolved, DATA / "train_fit.fasttext.txt", DATA / "validation.fasttext.txt",
                      DATA / "validation.jsonl", data["validation"], out, metadata)
        else:
            log(f"Checking existing result for bucket={bucket:,}...")
        results.append(candidate_result(out, {**metadata, "options": resolved},
                                        "bucket", bucket, "bucket_sweep"))

    distinct, occupied = measure_collisions(binary, buckets)
    for row in results:
        used = occupied[row["value"]]
        row["occupied_buckets"] = used
        row["collision_fraction"] = (distinct - used) / distinct
        row["accuracy_delta_pp"] = (row["correct"] - reference_result["correct"]) * 100 / row["n_samples"]
        row["bucket_embedding_bytes"] = row["value"] * options["dim"] * 4
        log(f"bucket={row['value']:,} | accuracy={row['accuracy']:.4%} | "
            f"delta={row['accuracy_delta_pp']:+.4f} pp | collision fraction={row['collision_fraction']:.2%}")

    summary = OUT / "bucket_sweep_summary.json"
    write_json(summary, {
        "experiment": "E09",
        "fit_split": "train_fit",
        "score_split": "validation",
        "seed": options["seed"],
        "reference_run_id": reference_result["run_id"],
        "reference_bucket": baseline,
        "distinct_training_bigrams": distinct,
        "collision_definition": "(distinct training bigrams - occupied buckets) / distinct training bigrams",
        "results": results,
    })
    log(f"E09 summary: {summary}")


if __name__ == "__main__":
    main()
