# Experiment protocol

## Data

The input Parquet must contain `date`, `ticker`, one label column, and exactly the configured factor columns. Rows are sorted by date and ticker before processing.

## Leakage controls

- The label is the regression target. Exclude it from the ordered feature list.
- Preprocessing statistics are fit on development rows only.
- Experimental panels contain labels for evaluation. Fit each validation model on development, then fit each OOS model on development plus validation. The saved inference bundle accepts panels containing only keys and features.
- Configure data.label_end_column for forward returns to enforce label availability by each split end. Without this column, verify maturity upstream.
- Model selection must use development or validation artifacts only.
- OOS is reserved for the final report.

## Seeds

The default ensemble uses `42`, `2026`, and `20260730`. Each seed trains an independent model. Predictions are averaged after inference using the same `date` and `ticker` keys.

## Backtest

TopN values are `50`, `200`, and `500`. The native command is configured separately because its data location and command-line contract are environment-specific.

If native market data does not cover the validation interval, save the validation signal and skip validation replay. Do not fabricate validation market data.
