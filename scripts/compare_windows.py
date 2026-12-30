"""Compare two causal TCN windows on exactly the same OOS rows (Linux)."""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New comparison directory")
    parser.add_argument("--window", default=60, type=int)
    args = parser.parse_args()
    if args.window <= 1:
        parser.error("--window must exceed 1")
    config = yaml.safe_load(args.config.read_text())
    config["data"]["path"] = str(Path(config["data"]["path"]).resolve())
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    config["backtest"]["enabled"] = False
    data = config["data"]
    date, ticker, label = (data[k] for k in ("date_column", "ticker_column", "label_column"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.common_pipeline import load_frame, mask_between
    frame, _ = load_frame(config)
    oos = mask_between(frame, date, config["split"]["oos_start"], config["split"]["oos_end"])
    labels = frame.loc[oos].set_index([date, ticker])[label].sort_index()
    records = []
    for window in (1, args.window):
        directory = root / f"w{window}"
        directory.mkdir()
        config["project"]["output_root"] = str(directory)
        config["model"]["history_window"] = window
        path = directory / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        # Each process has its own Linux high-water mark, including training and scoring.
        snippet = ("from run_experiment import run; import sys,resource; from pathlib import Path; "
                   "root=run('tcn',Path(sys.argv[1])); "
                   "(root/'peak_kib.txt').write_text(str(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))")
        subprocess.run([sys.executable, "-c", snippet, str(path)], check=True,
                       cwd=Path(__file__).resolve().parent)
        out = directory / "tcn"
        scores = pd.read_parquet(out / "signals/oos_3seed_ensemble.parquet").set_index([date, ticker]).sort_index()
        if not scores.index.equals(labels.index):
            raise ValueError("Prediction keys differ from OOS panel")
        pairs = scores.assign(label=labels)
        daily = []
        for day, rows in pairs.groupby(level=date):
            valid = rows.replace([np.inf,-np.inf],np.nan).dropna()
            ic = valid.prediction.rank().corr(valid.label.rank()) if valid.nunique().min() > 1 else np.nan
            daily.append((day, ic, len(valid), len(rows)))
        daily = pd.DataFrame(daily, columns=["date","rank_ic","scored","eligible"])
        daily.to_csv(directory / "daily.csv", index=False)
        peak = int((out / "peak_kib.txt").read_text()) / 1024
        for period, group in [("all",daily), *daily.groupby(daily.date.astype(str).str[:6])]:
            records.append(dict(window=window, period=period, mean_rank_ic=group.rank_ic.mean(),
                                defined_days=group.rank_ic.count(), coverage=group.scored.sum()/group.eligible.sum(),
                                peak_rss_mib=peak))
    pd.DataFrame(records).to_csv(root / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
