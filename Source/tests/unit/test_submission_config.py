from pathlib import Path
import json
from experiments.run_day5 import load_locked_selection

def test_final_selection_does_not_need_tuning_folders():
    selected=load_locked_selection(Path("configs/final_models.json"))
    assert set(selected)=={"E01","E02","E03","E04"}
    assert selected["E03"]["value"]==.1
    assert selected["E04"]["value"]==.25
    assert all("run_dir" not in entry and entry["source_metadata"] for entry in selected.values())

def test_e09_uses_standalone_fixed_protocol():
    spec=json.loads(Path("configs/e09.json").read_text())
    assert spec["buckets"]==[100000,1000000,5000000,10000000]
    assert spec["options"]["lr"]==.25 and spec["options"]["seed"]==42
    assert spec["train_split"]=="train_fit" and spec["evaluation_split"]=="validation"
    assert "selection_lock" not in spec
