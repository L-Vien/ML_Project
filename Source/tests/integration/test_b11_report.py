from pathlib import Path
import csv
import pytest
from evaluation.final_results import reproduce, load_manifest

def test_submission_reproduces_final_results(tmp_path):
    result=reproduce(tmp_path)
    assert len(result["rows"])==18
    assert abs(result["aggregates"]["E06"]["accuracy_pct"]["mean"]-91.26315789473684)<1e-10
    assert abs(result["paired"]["E07-E06"]["delta_pp"]["mean"]-.3859649122807018)<1e-10
    expected=[(142,113,525,6820),(147,108,522,6823),(133,113,523,6831)]
    for seed,counts in zip(("42","43","44"),expected):
        e=result["errors"][seed]
        assert tuple(e["counts"][k] for k in ("a_wrong_b_right","a_right_b_wrong","both_wrong","both_right"))==counts
        assert sum(e["counts"].values())==7600
    assert len(list(csv.DictReader((tmp_path/"error_examples.csv").open())))==15

def test_manifest_rejects_changed_prediction(tmp_path,monkeypatch):
    import json
    original=json.loads(Path("manifests/final_runs.json").read_text())
    original["runs"][0]["sha256"]="0"*64
    manifest=tmp_path/"bad.json"
    manifest.write_text(json.dumps(original))
    with pytest.raises(ValueError,match="checksum"):
        load_manifest(manifest)
