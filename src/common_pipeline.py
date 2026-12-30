from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    split = config["split"]
    times = [pd.Timestamp(split[key]) for key in ("development_start", "development_end",
             "valid_start", "valid_end", "oos_start", "oos_end")]
    if not (times[0] <= times[1] < times[2] <= times[3] < times[4] <= times[5]):
        raise ValueError("Development, validation and OOS intervals must be ordered and disjoint")
    return config


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:
        pass


def normalize_date(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        return values.astype("int64")
    return pd.to_datetime(values).dt.strftime("%Y%m%d").astype("int64")


def load_frame(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    data_cfg = config["data"]
    path = Path(data_cfg["path"])
    if not path.is_file():
        raise FileNotFoundError(
            f"Input data was not found: {path}. "
            "Set data.path in configs/default.yaml."
        )
    frame = pd.read_parquet(path)
    date_col = data_cfg["date_column"]
    ticker_col = data_cfg["ticker_column"]
    label_col = data_cfg["label_column"]
    for column in (date_col, ticker_col, label_col):
        if column not in frame.columns:
            raise ValueError(f"Missing required column: {column}")

    explicit = data_cfg.get("factor_columns")
    if explicit:
        factors = list(explicit)
    else:
        prefix = data_cfg.get("factor_prefix", "factor_")
        factors = [column for column in frame.columns if column.startswith(prefix)]
    expected = int(data_cfg.get("feature_count", len(factors)))
    if len(factors) != expected:
        raise ValueError(
            f"Expected {expected} factor columns, found {len(factors)}: {factors[:5]}"
        )

    if len(set(factors)) != len(factors) or set(factors) & {date_col, ticker_col, label_col, data_cfg.get("label_end_column")}:
        raise ValueError("Features must be unique and separate from keys and labels")
    end_col = data_cfg.get("label_end_column")
    if end_col:
        ends = normalize_date(frame[end_col])
        observed = normalize_date(frame[date_col])
        for split_name in ("development", "valid", "oos"):
            split = config["split"]
            first, last = (int(pd.Timestamp(split[split_name + suffix]).strftime("%Y%m%d"))
                           for suffix in ("_start", "_end"))
            rows = observed.between(first, last)
            if ((ends.isna() | (ends < observed) | (ends > last)) & rows).any():
                raise ValueError(f"Label horizon crosses {split_name} boundary or is invalid")
    frame = frame[[date_col, ticker_col, label_col, *factors]].copy()
    frame[date_col] = normalize_date(frame[date_col])
    if frame[[date_col, ticker_col]].isna().any().any() or frame.duplicated([date_col, ticker_col]).any():
        raise ValueError("Panel must have unique nonmissing date/ticker keys")
    frame = frame.sort_values([date_col, ticker_col], kind="stable").reset_index(drop=True)
    return frame, factors


class Preprocessor:
    def __init__(self, standardize: bool = True):
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler() if standardize else None

    def fit(self, values: np.ndarray) -> "Preprocessor":
        transformed = self.imputer.fit_transform(values)
        if self.scaler is not None:
            self.scaler.fit(transformed)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        transformed = self.imputer.transform(values).astype("float32")
        if self.scaler is not None:
            transformed = self.scaler.transform(transformed).astype("float32")
        return transformed


def mask_between(
    frame: pd.DataFrame,
    date_column: str,
    start: str,
    end: str,
) -> np.ndarray:
    start_key = int(pd.Timestamp(start).strftime("%Y%m%d"))
    end_key = int(pd.Timestamp(end).strftime("%Y%m%d"))
    dates = frame[date_column].to_numpy()
    return (dates >= start_key) & (dates <= end_key)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def max_drawdown(daily_returns: pd.Series) -> float:
    curve = (1.0 + daily_returns.fillna(0.0)).cumprod()
    drawdown = curve / curve.cummax() - 1.0
    return float(-drawdown.min()) if len(drawdown) else 0.0


def topn_report(
    signal: pd.DataFrame,
    frame: pd.DataFrame,
    config: dict[str, Any],
    output: Path,
) -> None:
    data_cfg = config["data"]
    date_col = data_cfg["date_column"]
    ticker_col = data_cfg["ticker_column"]
    label_col = data_cfg["label_column"]
    joined = signal.merge(
        frame[[date_col, ticker_col, label_col]],
        on=[date_col, ticker_col],
        how="left",
        validate="one_to_one",
    )
    rows: list[dict[str, Any]] = []
    for topn in config["backtest"]["topn"]:
        selected = (
            joined.sort_values([date_col, "prediction"], ascending=[True, False])
            .groupby(date_col, sort=True, group_keys=False)
            .head(int(topn))
        )
        daily = selected.groupby(date_col)[label_col].mean().dropna()
        total = float((1.0 + daily).prod() - 1.0) if len(daily) else float("nan")
        annualized = (
            float((1.0 + total) ** (252.0 / len(daily)) - 1.0)
            if len(daily) and 1.0 + total > 0
            else float("nan")
        )
        volatility = float(daily.std(ddof=1) * np.sqrt(252)) if len(daily) > 1 else float("nan")
        sharpe = (
            float(daily.mean() / daily.std(ddof=1) * np.sqrt(252))
            if len(daily) > 1 and daily.std(ddof=1) > 0
            else float("nan")
        )
        rows.append(
            {
                "topn": int(topn),
                "days": int(len(daily)),
                "total_return": total,
                "annualized_return": annualized,
                "annualized_volatility": volatility,
                "sharpe": sharpe,
                "max_drawdown": max_drawdown(daily),
            }
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
