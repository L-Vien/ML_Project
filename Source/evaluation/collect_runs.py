"""Collect completed final runs into a reproducible analysis manifest."""
import argparse
import hashlib
import json
from pathlib import Path

from evaluation.error_analysis import _load_jsonl_by_id, _load_preds_by_id
from evaluation.final_results import load_manifest
from evaluation.evaluate import evaluate_files

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def collect(root=Path("outputs/runs"), out=Path("manifests/final_runs.json")):
    runs = []
    sweep_paths = list(root.rglob("bucket_sweep_summary.json"))
    if len(sweep_paths) != 1:
        raise ValueError("Expected exactly one completed E09 summary")
    sweep = read(sweep_paths[0])
    if sweep["fit_split"] != "train_fit" or sweep["score_split"] != "validation" or sweep["seed"] != 42:
        raise ValueError("Invalid E09 protocol")
    for prediction in sorted(root.rglob("predictions.csv")):
        folder = prediction.parent
        prov = folder / "provenance.json"
        meta_path = prov if prov.exists() else folder / "run_metadata.json"
        if not meta_path.is_file():
            continue
        meta = read(meta_path)
        exp = meta.get("experiment_id", meta.get("experiment"))
        options = meta.get("options", {})
        if exp == "E09":
            bucket = options["bucket"]
            matches = [r for r in sweep["results"] if r["run_id"] == folder.name and r["value"] == bucket]
            if len(matches) != 1:
                raise ValueError(f"E09 run absent or duplicate in summary {folder}")
            split, seed = "validation", options["seed"]
            details = matches[0]
            if any(options.get(k) != v for k,v in {"dim":10,"epoch":5,"lr":.25,"wordNgrams":2,"thread":1,"seed":42}.items()):
                raise ValueError(f"E09 config mismatch {folder}")
        elif exp in ("E06", "E07") and meta.get("stage") == "final":
            cfg = read(folder / "resolved_config.json")
            expected = {"experiment_id":exp,"stage":"final","train_split":"train_full","eval_split":"test",
                "word_ngrams":1 if exp=="E06" else 2,"bucket":0 if exp=="E06" else 10000000,
                "dim":10,"epochs":5,"lr":.1 if exp=="E06" else .25}
            if any(cfg.get(k) != v for k,v in expected.items()):
                raise ValueError(f"Final config mismatch {folder}")
            if meta["seed"] != cfg["seed"]:
                raise ValueError(f"Seed mismatch {folder}")
            split, seed, bucket, details = "test", cfg["seed"], None, meta
        elif exp in ("E01", "E02", "E03", "E04") and meta.get("fit_split") == "train_full" and meta.get("score_split") == "test":
            if exp in ("E03", "E04"):
                expected = {"dim":10,"epoch":5,"lr":.1 if exp=="E03" else .25,
                    "wordNgrams":1 if exp=="E03" else 2,"bucket":0 if exp=="E03" else 10000000,"thread":1}
                if any(options.get(k) != v for k,v in expected.items()):
                    raise ValueError(f"Official final config mismatch {folder}")
            else:
                if meta.get("classifier", {}).get("C") != (.1 if exp=="E01" else 10):
                    raise ValueError(f"Baseline final config mismatch {folder}")
            split = "test"
            seed = options["seed"] if exp in ("E03","E04") else None
            bucket, details = None, meta
        else:
            continue
        if meta["run_id"] != folder.name:
            raise ValueError(f"Run ID mismatch {folder}")
        gold = _load_jsonl_by_id(Path("data/processed") / (split+".jsonl"))
        _load_preds_by_id(prediction, gold, expected_run_id=meta["run_id"])
        scores = evaluate_files(Path("data/processed")/(split+".jsonl"), prediction)
        if (folder/"metrics.json").is_file():
            saved = read(folder/"metrics.json")
            if any(abs(saved[k]-scores[k])>1e-12 for k in ("accuracy","macro_f1")):
                raise ValueError(f"Saved metric mismatch {folder}")
        if "n_samples" in details and details["n_samples"] != scores["n_samples"]:
            raise ValueError(f"Summary count mismatch {folder}")
        row = dict(experiment=exp,seed=seed,split=split,run_id=meta["run_id"],
            prediction=prediction.resolve().as_posix(),
            sha256=hashlib.sha256(prediction.read_bytes()).hexdigest(),metadata=details)
        if bucket is not None:
            row["bucket"] = bucket
        runs.append(row)
    manifest = dict(schema_version=1,runs=runs,e09={k:v for k,v in sweep.items() if k!="results"},
        data_sha256={split:hashlib.sha256((Path("data/processed")/(split+".jsonl")).read_bytes()).hexdigest()
                     for split in ("test","validation","train_full","train_fit")})
    # Validate exact seed and bucket sets before replacing any existing manifest.
    out.parent.mkdir(parents=True,exist_ok=True)
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        trial = Path(directory)/"manifest.json"
        trial.write_text(json.dumps(manifest),encoding="utf8")
        load_manifest(trial)
    for row in runs:
        p = Path(row["prediction"])
        try:
            row["prediction"] = p.relative_to(Path.cwd()).as_posix()
        except ValueError:
            pass
    out.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    return manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root",type=Path,default=Path("outputs/runs"))
    parser.add_argument("--out",type=Path,default=Path("manifests/final_runs.json"))
    args=parser.parse_args()
    result=collect(args.runs_root,args.out)
    print(f"Collected {len(result['runs'])} final runs into {args.out}")

if __name__=="__main__":
    main()
