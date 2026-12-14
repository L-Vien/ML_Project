"""Run E09 with the locked E04 settings and vary only the word n-gram bucket."""

from experiments.export_fasttext_oracle import BUILD, VENDOR, build_fasttext, run
from experiments.run_baseline import DATA, ROOT, RUNS, load_pilot_data, log, read_json, sha256, write_json
from experiments.run_day5 import load_locked_selection
from experiments.run_fasttext import check_fasttext_inputs, run_pilot
from experiments.tune_day4 import candidate_result


CONFIG = ROOT / "configs/day6_bucket_sweep.json"
OUT = RUNS / "day6"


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
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Validate inputs and list the four configurations without training")
    args = parser.parse_args()
    config = read_json(CONFIG)
    spec = read_json(ROOT / "configs/e09.json")
    options = spec["options"]
    buckets = spec["buckets"]
    baseline = 10000000
    data, jsonl_hashes = load_pilot_data()
    fasttext_hashes = check_fasttext_inputs(data, read_json(DATA / "data_manifest.json"))
    reference = read_json(ROOT / "manifests/official_reference.json")
    binary = build_fasttext(reference)
    common = {"rows": {k:len(v) for k,v in data.items()}, "fasttext_tag":reference["tag"],
        "fasttext_commit":reference["commit"], "fasttext_binary_sha256":sha256(binary),
        "input_sha256":{"jsonl":jsonl_hashes,"fasttext":fasttext_hashes}}
    if args.plan:
        for bucket in buckets:
            log(f"Pending E09 bucket={bucket}, seed={options['seed']}, train_fit -> validation")
        return
    results = []
    for bucket in buckets:
        out = OUT / f"e09-bucket{bucket}"
        resolved = {**options, "bucket":bucket}
        metadata = {**common, "experiment":"E09"}
        if not out.exists():
            run_pilot(binary, resolved, DATA / "train_fit.fasttext.txt", DATA / "validation.fasttext.txt",
                DATA / "validation.jsonl", data["validation"], out, metadata)
        results.append(candidate_result(out, {**metadata, "options":resolved}, "bucket", bucket, "fresh_sweep"))
    reference_result = next(r for r in results if r["value"] == baseline)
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
