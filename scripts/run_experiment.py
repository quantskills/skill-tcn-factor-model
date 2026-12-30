from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SKILL_ROOT = Path(__file__).resolve().parents[1]
if str(SKILL_ROOT) not in sys.path:
    sys.path.insert(0, str(SKILL_ROOT))

from src.common_pipeline import (  # noqa: E402
    Preprocessor,
    load_config,
    load_frame,
    mask_between,
    seed_everything,
    topn_report,
    write_json,
)
from src.release import save_release
from src.model_factory import create_model  # noqa: E402


def signal_frame(frame: pd.DataFrame, date_col: str, ticker_col: str, values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            date_col: frame[date_col].to_numpy(),
            ticker_col: frame[ticker_col].to_numpy(),
            "prediction": np.asarray(values, dtype="float32"),
        }
    )


from src.history import HistoryWindowDataset


def build_history_tensor(
    frame: pd.DataFrame,
    values: np.ndarray,
    ticker_col: str,
    date_col: str,
    window: int,
) -> np.ndarray:
    """Create a causal per-ticker rolling history ending on each row."""
    if window < 1:
        raise ValueError("model.history_window must be at least 1")

    ordered = (
        frame[[ticker_col, date_col]]
        .assign(_row=np.arange(len(frame)))
        .sort_values([ticker_col, date_col], kind="stable")
    )
    output = np.zeros(
        (len(frame), window, values.shape[1]),
        dtype=np.float32,
    )
    for _, group in ordered.groupby(ticker_col, sort=False):
        positions = group["_row"].to_numpy(dtype=np.int64)
        for end, row_position in enumerate(positions):
            start = max(0, end - window + 1)
            history = values[positions[start : end + 1]]
            output[row_position, -len(history) :] = history
    return output


def save_model(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "network"):
        import torch

        torch.save(model.network.state_dict(), path.with_suffix(".pt"))
    elif hasattr(model, "model"):
        with path.with_suffix(".pkl").open("wb") as handle:
            pickle.dump(model.model, handle)


def average_signals(paths: list[Path], date_col: str, ticker_col: str, output: Path) -> pd.DataFrame:
    merged = None
    for path in paths:
        part = pd.read_parquet(path).rename(columns={"prediction": f"prediction_{len(paths)}"})
        # The temporary name is replaced below so that the merge remains independent
        # of the number of configured seeds.
        part = part.rename(columns={f"prediction_{len(paths)}": f"prediction_{len(paths)}_{path.stem}"})
        merged = part if merged is None else merged.merge(
            part, on=[date_col, ticker_col], how="inner", validate="one_to_one"
        )
    prediction_columns = [column for column in merged.columns if column.startswith("prediction_")]
    merged["prediction"] = merged[prediction_columns].mean(axis=1)
    result = merged[[date_col, ticker_col, "prediction"]].sort_values(
        [date_col, ticker_col], kind="stable"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False, compression="zstd")
    return result


def run_native_backtests(
    config: dict,
    signal_path: Path,
    output_root: Path,
) -> None:
    backtest = config["backtest"]
    if not backtest.get("enabled", False):
        write_json(
            output_root / "backtest_skipped.json",
            {"status": "skipped", "reason": "backtest.enabled is false"},
        )
        return
    template = backtest.get("native_command", [])
    if not template:
        write_json(
            output_root / "backtest_skipped.json",
            {"status": "skipped", "reason": "backtest.native_command is empty"},
        )
        return
    for value in backtest.get("topn", [50, 200, 500]):
        topn = int(value)
        destination = output_root / f"top{topn}"
        destination.mkdir(parents=True, exist_ok=True)
        command = [
            str(token).format(signal=str(signal_path), output=str(destination), topn=topn)
            for token in template
        ]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        (destination / "stdout.log").write_text(completed.stdout, encoding="utf-8")
        (destination / "stderr.log").write_text(completed.stderr, encoding="utf-8")
        if completed.returncode:
            raise RuntimeError(
                f"Native backtest failed for Top{topn} with exit code "
                f"{completed.returncode}: {completed.stderr[-2000:]}"
            )


def run(model_name: str, config_path: Path) -> Path:
    config = load_config(config_path)
    frame, factors = load_frame(config)
    data_cfg = config["data"]
    date_col = data_cfg["date_column"]
    ticker_col = data_cfg["ticker_column"]
    label_col = data_cfg["label_column"]
    x_raw = frame[factors].to_numpy(dtype="float32")
    y = frame[label_col].to_numpy(dtype="float32")

    development = mask_between(
        frame, date_col, config["split"]["development_start"], config["split"]["development_end"]
    )
    validation = mask_between(
        frame, date_col, config["split"]["valid_start"], config["split"]["valid_end"]
    )
    oos = mask_between(frame, date_col, config["split"]["oos_start"], config["split"]["oos_end"])
    if not development.any() or not validation.any() or not oos.any():
        raise ValueError("One or more configured date ranges contain no rows.")

    preprocessor = Preprocessor(bool(data_cfg.get("standardize", True)))
    preprocessor.fit(x_raw[development])
    if not np.isfinite(preprocessor.imputer.statistics_).all():
        raise ValueError("A development feature has no finite observations")
    if not np.isfinite(y[development | validation | oos]).all():
        raise ValueError("Evaluation splits require finite labels")
    x = preprocessor.transform(x_raw)
    x = HistoryWindowDataset(
        frame,
        x,
        ticker_col,
        date_col,
        int(config["model"].get("history_window", 60)),
    )

    output_root = Path(config["project"]["output_root"])
    if not output_root.is_absolute():
        output_root = config_path.parent / output_root
    root = output_root / model_name
    model_root = root / "models"
    signal_root = root / "signals"
    report_root = root / "reports"
    backtest_root = root / "backtests" / "oos"
    for directory in (model_root, signal_root, report_root, backtest_root):
        directory.mkdir(parents=True, exist_ok=True)

    seeds = [int(seed) for seed in config["model"].get("seeds", [42, 2026, 20260730])]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify a nonempty list of distinct model seeds")
    valid_paths: list[Path] = []
    oos_paths: list[Path] = []
    for seed in seeds:
        seed_everything(seed)
        model = create_model(model_name, len(factors), config, seed)
        model.fit(x[development], y[development], epochs=int(config["model"].get("epochs", 80)))

        dev_signal = signal_frame(frame.loc[development], date_col, ticker_col, model.predict(x[development]))
        valid_signal = signal_frame(frame.loc[validation], date_col, ticker_col, model.predict(x[validation]))
        dev_signal.to_parquet(signal_root / f"development_seed{seed}.parquet", index=False)
        valid_path = signal_root / f"valid_seed{seed}.parquet"
        valid_signal.to_parquet(valid_path, index=False)
        valid_paths.append(valid_path)

        refit = create_model(model_name, len(factors), config, seed)
        refit.fit(
            x[development | validation],
            y[development | validation],
            epochs=int(config["model"].get("refit_epochs", config["model"].get("epochs", 80))),
        )
        oos_path = signal_root / f"oos_seed{seed}.parquet"
        oos_signal = signal_frame(frame.loc[oos], date_col, ticker_col, refit.predict(x[oos]))
        oos_signal.to_parquet(oos_path, index=False, compression="zstd")
        oos_paths.append(oos_path)
        save_model(refit, model_root / f"{model_name}_seed{seed}")
        write_json(
            model_root / f"{model_name}_seed{seed}.json",
            {
                "model": model_name,
                "seed": seed,
                "factor_count": len(factors),
                "development_rows": int(development.sum()),
                "validation_rows": int(validation.sum()),
                "oos_rows": int(oos.sum()),
            },
        )

    valid_ensemble = average_signals(
        valid_paths, date_col, ticker_col, signal_root / "valid_3seed_ensemble.parquet"
    )
    oos_ensemble = average_signals(
        oos_paths, date_col, ticker_col, signal_root / "oos_3seed_ensemble.parquet"
    )
    topn_report(valid_ensemble, frame.loc[validation], config, report_root / "valid_topn.csv")
    topn_report(oos_ensemble, frame.loc[oos], config, report_root / "oos_topn.csv")
    run_native_backtests(config, signal_root / "oos_3seed_ensemble.parquet", backtest_root)
    write_json(
        root / "run_complete.json",
        {
            "status": "completed",
            "model": model_name,
            "seeds": seeds,
            "factor_count": len(factors),
            "oos_signal": str(signal_root / "oos_3seed_ensemble.parquet"),
        },
    )
    save_release(root, model_name, config, factors, preprocessor, seeds)
    return root


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the tcn factor model experiment.")
    parser.add_argument(
        "--model",
        required=False,
        default="tcn",
        choices=["tcn"],
    )
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    output = run(args.model, args.config)
    print(json.dumps({"status": "completed", "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
