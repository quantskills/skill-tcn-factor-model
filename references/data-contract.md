# Data contract

The input file is a Parquet factor panel. It must contain:

```text
date, ticker, label, factor_000, ..., factor_159
```

`date` may be an ISO date, a pandas datetime, or an integer in `YYYYMMDD`
format. `ticker` identifies one instrument within a date. The combination of
`date` and `ticker` must be unique. The label must be numeric.

The factor prefix and expected count are configurable. The default is
`factor_` and 160 columns. No private data or market data is distributed with
this project.
