"""Generate an independent CPU example with an absolute panel reference."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml


def generate(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    dates = pd.bdate_range("2024-01-02", periods=30)
    rng = np.random.default_rng(7)
    rows = []
    for day in dates:
        for ticker in ("A", "B", "C", "D", "E", "F"):
            a, b, c = rng.normal(size=3)
            rows.append((day, ticker, a, b, c, 0.01 * (a*a - b + c/2)))
    panel = pd.DataFrame(rows, columns=["date","ticker","factor_a","factor_b","factor_c","label"])
    panel.to_parquet(directory / "panel.parquet", index=False)
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/default.yaml").read_text())
    cfg["data"].update(path=str(directory / "panel.parquet"), feature_count=3)
    for split, start, end in (("development",0,15), ("valid",16,21), ("oos",22,29)):
        cfg["split"][split+"_start"] = str(dates[start].date())
        cfg["split"][split+"_end"] = str(dates[end].date())
    cfg["model"].update(device="cpu", seeds=[42, 2026, 20260730], epochs=1, refit_epochs=1,
                        sample_batch_size=32, history_window=5, tcn_channels=4, tcn_dilations=[1,2], hidden_dims=[4])
    cfg["backtest"].update(topn=[2], enabled=False)
    (directory / "smoke.yaml").write_text(yaml.safe_dump(cfg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    generate(parser.parse_args().output_dir)
