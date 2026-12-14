"""Reproduce submission results from the published final predictions."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from evaluation.evaluate import evaluate_files
from evaluation.error_analysis import compare_pair_by_sample_id, _build_train_vocab, _load_jsonl_by_id, _load_preds_by_id

def load_manifest(path=Path("manifests/final_runs.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    for split, expected_hash in data["data_sha256"].items():
        p = Path("data/processed") / (split + ".jsonl")
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Canonical data checksum mismatch {p}")
    runs = data["runs"]
    test = [r for r in runs if r["split"] == "test"]
    expected = {("E01", None), ("E02", None)} | {(e,s) for e in ("E03","E04","E06","E07") for s in (42,43,44)}
    if len(test) != 14 or {(r["experiment"],r["seed"]) for r in test} != expected:
        raise ValueError("Incomplete or duplicate final test runs")
    sweep = [r for r in runs if r["experiment"] == "E09"]
    if len(sweep) != 4 or {r["bucket"] for r in sweep} != {100000,1000000,5000000,10000000} or any(r["split"] != "validation" or r["seed"] != 42 for r in sweep):
        raise ValueError("Invalid E09 final manifest")
    for run in runs:
        p = Path(run["prediction"])
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != run["sha256"]:
            raise ValueError(f"Prediction checksum mismatch {p}")
    return data

def reproduce(out=Path("outputs/final"), manifest=Path("manifests/final_runs.json")):
    data = load_manifest(manifest)
    rows = []
    predictions = {}
    gold = _load_jsonl_by_id(Path("data/processed/test.jsonl"))
    vocab = _build_train_vocab(Path("data/processed/train_full.jsonl"))
    for r in data["runs"]:
        gold_path = Path("data/processed") / (r["split"] + ".jsonl")
        # Also validates run ID, gold labels and exact membership.
        g = gold if r["split"] == "test" else _load_jsonl_by_id(gold_path)
        pred = _load_preds_by_id(Path(r["prediction"]), g, expected_run_id=r["run_id"])
        m = evaluate_files(gold_path, Path(r["prediction"]))
        paper = 91.5 if r["experiment"] in ("E03","E06") else 92.5 if r["experiment"] in ("E04","E07") else None
        row = dict(experiment=r["experiment"], seed=r["seed"], split=r["split"], bucket=r.get("bucket"),
            run_id=r["run_id"], n=m["n_samples"], accuracy_pct=m["accuracy"]*100, macro_f1=m["macro_f1"],
            diff_pp=m["accuracy"]*100-paper if paper else None,
            relative_pct=100*(m["accuracy"]*100-paper)/paper if paper else None)
        rows.append(row)
        predictions[r["experiment"],r["seed"],r.get("bucket")] = pred
    aggregates = {}
    for exp in ("E01","E02","E03","E04","E06","E07"):
        group = [r for r in rows if r["experiment"]==exp]
        aggregates[exp] = {"n":len(group)}
        for key in ("accuracy_pct","macro_f1"):
            values = [r[key] for r in group]
            aggregates[exp][key] = {"mean":statistics.mean(values),"std_ddof1":statistics.stdev(values) if len(values)>1 else None}
    paired = {}
    errors = {}
    examples = []
    for uni,bi in (("E03","E04"),("E06","E07")):
        diffs = []
        for seed in (42,43,44):
            u = next(r for r in rows if r["experiment"]==uni and r["seed"]==seed)
            b = next(r for r in rows if r["experiment"]==bi and r["seed"]==seed)
            diffs.append(dict(seed=seed,delta_pp=b["accuracy_pct"]-u["accuracy_pct"],delta_macro_f1=b["macro_f1"]-u["macro_f1"]))
            if uni=="E06":
                e = compare_pair_by_sample_id(gold,predictions[uni,seed,None],predictions[bi,seed,None],vocab)
                samples = e.pop("examples_first_5_sorted")
                errors[str(seed)] = e
                if seed==42:
                    for group in samples.values():
                        for item in group:
                            examples.append(dict(seed=seed,**item))
        paired[bi+"-"+uni] = dict(per_seed=diffs, **{k:dict(mean=statistics.mean(r[k] for r in diffs),std_ddof1=statistics.stdev(r[k] for r in diffs)) for k in ("delta_pp","delta_macro_f1")})
    e09 = []
    for run in data["runs"]:
        if run["experiment"]=="E09":
            meta = run["metadata"]
            rate = 1-meta["occupied_buckets"]/data["e09"]["distinct_training_bigrams"]
            if abs(rate-meta["collision_fraction"])>1e-12:
                raise ValueError("Collision arithmetic mismatch")
            row = next(r for r in rows if r["run_id"]==run["run_id"] and r["experiment"]=="E09")
            e09.append(dict(bucket=run["bucket"],accuracy_pct=row["accuracy_pct"],collision_fraction=rate,model_mib=meta["artifact_sizes_bytes"]["model.bin"]/2**20))
    out.mkdir(parents=True,exist_ok=True)
    def write(name,obj):
        (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    write("comparison.json",dict(aggregates=aggregates,paired=paired,e09=e09,limits=["Three seeds describe run variation.","Unigram and bigram learning rates were tuned separately.","E09 uses validation with seed 42.","Compare runtime measurements only with matched hardware, OS and timing boundaries."]))
    write("error_analysis.json",errors)
    for name,rr in (("metrics.csv",rows),("error_examples.csv",examples)):
        with (out/name).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]) if rr else ["seed","group","sample_id","true_label","true_class","unigram_pred","bigram_pred","n_tokens","n_oov_tokens","oov_rate","oov_sample","text_truncated","text_snippet","full_text"]);w.writeheader();w.writerows(rr)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4))
    labels=list(aggregates)
    ax.bar(labels,[aggregates[e]["accuracy_pct"]["mean"] for e in labels],
        yerr=[aggregates[e]["accuracy_pct"]["std_ddof1"] or 0 for e in labels])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Final AG News results; sample standard deviation across seeds")
    fig.tight_layout();fig.savefig(out/"accuracy_comparison.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    e09.sort(key=lambda r:r["bucket"])
    axes[0].plot([r["bucket"] for r in e09],[r["accuracy_pct"] for r in e09],marker="o")
    axes[0].set_xscale("log");axes[0].set_ylabel("Validation accuracy (%)")
    axes[1].plot([r["bucket"] for r in e09],[r["collision_fraction"]*100 for r in e09],marker="o")
    axes[1].set_xscale("log");axes[1].set_ylabel("Distinct-type collision (%)")
    for ax in axes:ax.set_xlabel("Bucket size")
    fig.suptitle("Exploratory bucket sweep, seed 42")
    fig.tight_layout();fig.savefig(out/"bucket_sweep.png",dpi=150);plt.close(fig)
    return dict(rows=rows,aggregates=aggregates,paired=paired,errors=errors)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,default=Path("manifests/final_runs.json"))
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--out",type=Path,default=Path("outputs/final"))
    args=parser.parse_args()
    if args.verify:
        load_manifest(args.manifest)
        print("Final prediction checksums and manifest verified")
    else:
        result=reproduce(args.out,args.manifest)
        print(json.dumps(result["aggregates"],indent=2))

if __name__=="__main__":
    main()
