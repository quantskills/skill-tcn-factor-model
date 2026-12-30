import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.make_smoke import generate
from src.common_pipeline import load_config, load_frame


def cli(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True,
                   env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))


def test_release_and_fresh_process_reload(tmp_path):
    generate(tmp_path)
    config = tmp_path / "smoke.yaml"
    cli("scripts/run_experiment.py", "--config", config)
    root = tmp_path / "outputs/tcn"
    raw_path = tmp_path / "panel.parquet"
    cli("scripts/predict_bundle.py", "--models", root / "models", "--panel", raw_path,
        "--output", tmp_path / "reloaded.parquet")
    keys = ["date", "ticker"]
    reloaded = pd.read_parquet(tmp_path / "reloaded.parquet").set_index(keys)
    oos = pd.read_parquet(root / "signals/oos_3seed_ensemble.parquet").set_index(keys)
    np.testing.assert_allclose(reloaded.loc[oos.index].prediction, oos.prediction, atol=1e-6)
    record = json.loads((root / "model_artifact.json").read_text())["payload"]["records"][0]
    assert (root / record["artifact_ref"]).is_file()
    assert record["feature_ids"] == ["factor_a", "factor_b", "factor_c"]
    raw = pd.read_parquet(raw_path)
    changed = raw.date == raw.date.max()
    raw.loc[changed, "factor_a"] += 50
    raw.to_parquet(tmp_path / "future.parquet")
    cli("scripts/predict_bundle.py", "--models", root / "models", "--panel", tmp_path / "future.parquet",
        "--output", tmp_path / "future_scores.parquet")
    future = pd.read_parquet(tmp_path / "future_scores.parquet").set_index(keys)
    past = reloaded.index.get_level_values("date") < reloaded.index.get_level_values("date").max()
    np.testing.assert_array_equal(reloaded[past].prediction, future.loc[reloaded[past].index].prediction)


def test_input_boundaries(tmp_path):
    generate(tmp_path)
    cfg = load_config(tmp_path / "smoke.yaml")
    panel = pd.read_parquet(cfg["data"]["path"])
    cfg["data"]["label_end_column"] = "end"
    panel.assign(end=panel.date.max()).to_parquet(cfg["data"]["path"])
    with pytest.raises(ValueError, match="Label horizon"):
        load_frame(cfg)
    del cfg["data"]["label_end_column"]
    pd.concat([panel, panel.iloc[[0]]]).to_parquet(cfg["data"]["path"])
    with pytest.raises(ValueError, match="unique"):
        load_frame(cfg)
    cfg["split"]["valid_start"] = cfg["split"]["development_end"]
    bad = tmp_path / "overlap.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="disjoint"):
        load_config(bad)
