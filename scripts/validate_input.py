from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common_pipeline import load_config, load_frame  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the factor-panel input contract.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    frame, factors = load_frame(config)
    date_col = config["data"]["date_column"]
    ticker_col = config["data"]["ticker_column"]
    label_col = config["data"]["label_column"]

    if frame[[date_col, ticker_col]].duplicated().any():
        raise ValueError(f"Duplicate {date_col}/{ticker_col} rows were found.")
    if frame[factors].isna().all(axis=1).any():
        raise ValueError("At least one row has all factor values missing.")
    if frame[label_col].isna().all():
        raise ValueError("The label column contains no usable values.")
    if not pd.api.types.is_numeric_dtype(frame[label_col]):
        raise ValueError("The label column must be numeric.")

    print(
        f"valid: rows={len(frame)}, dates={frame[date_col].nunique()}, "
        f"tickers={frame[ticker_col].nunique()}, factors={len(factors)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
