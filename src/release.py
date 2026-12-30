"""Portable run bundle and QuantSkills model-artifact envelope."""
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .model_factory import create_model
from .common_pipeline import normalize_date, write_json
from .history import HistoryWindowDataset

def digest(path):
    with Path(path).open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def save_release(root, name, config, factors, prep, seeds):
    env = dict(python=platform.python_version(), **{k: version(k) for k in
               ("numpy", "pandas", "scikit-learn", "torch", "pyarrow")})
    manifest = dict(model=name, model_config=config["model"], data=config["data"],
                    split=config["split"], features=list(factors), seeds=seeds, environment=env,
                    medians=prep.imputer.statistics_.tolist(),
                    means=prep.scaler.mean_.tolist() if prep.scaler is not None else None,
                    scales=prep.scaler.scale_.tolist() if prep.scaler is not None else None)
    bundle = root / "models" / "bundle.json"
    write_json(bundle, manifest)
    reference = Path(config["data"]["path"])
    provenance = dict(provider="user-panel", dataset=reference.stem, raw_ref=reference.name,
                      raw_sha256=digest(reference))
    cutoff = pd.Timestamp(config["split"]["valid_end"], tz="UTC").isoformat()
    record = dict(model_id=name, training_cutoff=cutoff, feature_ids=list(factors),
                  artifact_ref="models/bundle.json", environment_hash="sha256:" +
                  hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest(),
                  lineage=dict(sources=[dict(profile="factor-panel", version="1.0.0",
                               artifact_ref=reference.name, sha256=provenance["raw_sha256"])],
                               evidence_refs=["run_complete.json"]))
    field_types = {"model_id": "string", "training_cutoff": "string", "feature_ids": "array",
                   "artifact_ref": "string", "environment_hash": "string", "lineage": "object"}
    fields = {key: {"type": kind, "nullable": False} for key, kind in field_types.items()}
    fields["training_cutoff"]["format"] = "date-time"
    write_json(root / "model_artifact.json", {
        "$contract": dict(envelope="quantskills-envelope", envelope_version="1.0.0",
                          profile="model-artifact", profile_version="1.0.0"),
        "meta": dict(dataset_id=name+"-ensemble", producer="skill-"+name+"-factor-model",
                     generated_at=datetime.now(timezone.utc).isoformat(), provenance=[provenance]),
        "schema": dict(primary_key=["model_id","training_cutoff"], fields=fields),
        "payload": dict(native=dict(raw_ref="models/bundle.json"), records=[record]),
        "quality": dict(status="pass", checks=["ordered-splits", "unique-panel-keys"], warnings=[])})


def predict_bundle(directory, frame):
    directory = Path(directory)
    m = json.loads((directory / "bundle.json").read_text())
    date, ticker = m["data"]["date_column"], m["data"]["ticker_column"]
    frame = frame.copy()
    frame[date] = normalize_date(frame[date])
    if frame.duplicated([date, ticker]).any() or frame[[date,ticker]].isna().any().any():
        raise ValueError("Invalid prediction keys")
    values = frame[m["features"]].to_numpy(dtype="float32", copy=True)
    values = np.where(np.isnan(values), np.asarray(m["medians"], dtype="float32"), values)
    if m["means"] is not None:
        values -= np.asarray(m["means"])
        values /= np.asarray(m["scales"])
    values = HistoryWindowDataset(frame, values, ticker, date, m["model_config"].get("history_window", 60))
    predictions = []
    for seed in m["seeds"]:
        model = create_model(m["model"], len(m["features"]), {"model": m["model_config"]}, seed)
        state = torch.load(directory / f"{m['model']}_seed{seed}.pt", map_location=model.device, weights_only=True)
        model.network.load_state_dict(state)
        predictions.append(model.predict(values))
    return frame[[date, ticker]].assign(prediction=np.mean(predictions, axis=0))
