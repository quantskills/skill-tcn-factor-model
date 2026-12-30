"""Reload a saved ensemble and score a raw Parquet panel."""
import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.release import predict_bundle

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    predict_bundle(args.models, pd.read_parquet(args.panel)).to_parquet(args.output, index=False)
