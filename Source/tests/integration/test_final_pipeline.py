import csv
import json
from pathlib import Path

import pytest

from evaluation.collect_runs import collect
from evaluation.final_results import reproduce
from evaluation.error_analysis import compare_pair_by_sample_id, _length_bucket, _oov_rate_bucket

def make_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data=Path("data/processed")
    data.mkdir(parents=True)
    records=[dict(sample_id=str(i),label=i,text="known token",split="test") for i in range(4)]
    for split in ("test","train_fit","train_full","validation"):
        (data/(split+".jsonl")).write_text("\n".join(json.dumps(dict(r,split=split)) for r in records))
    root=Path("outputs/runs")
    def run(exp,seed=None,bucket=None):
        name=exp+"_"+str(seed)+"_"+str(bucket)
        folder=root/name
        folder.mkdir(parents=True)
        with (folder/"predictions.csv").open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["run_id","sample_id","y_true","y_pred"])
            writer.writerows([name,r["sample_id"],r["label"],r["label"]] for r in records)
        if exp in ("E06","E07"):
            meta=dict(run_id=name,experiment_id=exp,seed=seed,stage="final")
            cfg=dict(stage="final",experiment_id=exp,seed=seed,train_split="train_full",eval_split="test",
                dim=10,epochs=5,lr=.1 if exp=="E06" else .25,word_ngrams=1 if exp=="E06" else 2,bucket=0 if exp=="E06" else 10000000)
            (folder/"resolved_config.json").write_text(json.dumps(cfg))
            file="provenance.json"
        else:
            meta=dict(run_id=name,experiment=exp,fit_split="train_full",score_split="test",
                classifier={"C":.1 if exp=="E01" else 10},
                options=dict(seed=seed,dim=10,epoch=5,lr=.1 if exp=="E03" else .25,wordNgrams=1 if exp=="E03" else 2,thread=1,bucket=(0 if exp=="E03" else 10000000) if bucket is None else bucket))
            file="run_metadata.json"
        (folder/file).write_text(json.dumps(meta))
        return name
    for exp in ("E01","E02"):
        run(exp)
    for exp in ("E03","E04","E06","E07"):
        for seed in (42,43,44): run(exp,seed)
    rows=[]
    for bucket in (100000,1000000,5000000,10000000):
        rows.append(dict(run_id=run("E09",42,bucket),value=bucket,occupied_buckets=1,collision_fraction=.5,artifact_sizes_bytes={"model.bin":1048576}))
    (root/"bucket_sweep_summary.json").write_text(json.dumps(dict(fit_split="train_fit",score_split="validation",
        seed=42,distinct_training_bigrams=2,results=rows)))
    return root

def test_new_outputs_collect_and_reproduce_without_snapshot(tmp_path,monkeypatch):
    root=make_runs(tmp_path,monkeypatch)
    assert not Path("manifests/final_runs.json").exists()
    manifest=collect(root)
    assert len(manifest["runs"])==18
    result=reproduce()
    assert all(r["accuracy_pct"]==100 for r in result["rows"])
    assert result["paired"]["E07-E06"]["delta_pp"]["mean"]==0
    assert result["errors"]["42"]["counts"]["both_right"]==4
    assert len(list(Path("outputs/final").iterdir()))==6

def test_invalid_new_run_preserves_existing_manifest(tmp_path,monkeypatch):
    root=make_runs(tmp_path,monkeypatch)
    collect(root)
    before=Path("manifests/final_runs.json").read_bytes()
    f=next(root.glob("E06_42*/resolved_config.json"))
    cfg=json.loads(f.read_text());cfg["lr"]=.5;f.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match="config"):
        collect(root)
    assert Path("manifests/final_runs.json").read_bytes()==before

def test_error_groups_and_bins():
    gold={str(i):dict(label=i,text="known") for i in range(4)}
    result=compare_pair_by_sample_id(gold,dict(zip(gold,[0,0,0,3])),dict(zip(gold,[0,1,1,0])),{"known"})
    assert list(result["counts"].values())==[1,1,1,1]
    assert [_length_bucket(i) for i in (0,20,21,40,41,80,81)]==["EMPTY","1-20","21-40","21-40","41-80","41-80",">80"]
    assert [_oov_rate_bucket(x) for x in (None,0,.05,.2,1)]==["EMPTY","ZERO","LOW","MID","HIGH"]


def test_duplicate_final_run_rejected(tmp_path,monkeypatch):
    import shutil
    root=make_runs(tmp_path,monkeypatch)
    folder=next(root.glob("E06_42*"))
    duplicate=root/"duplicate"
    shutil.copytree(folder,duplicate)
    with pytest.raises(ValueError,match="Run ID"):
        collect(root)
