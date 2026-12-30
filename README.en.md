# TCN Factor Model

skill-tcn-factor-model is a standalone QuantSkills Skill for reproducible cross-sectional factor experiments using **tcn**.

## CPU quick start

```bash
python -m pip install -r requirements.txt
python examples/make_smoke.py --output-dir outputs/demo
python scripts/validate_input.py --config outputs/demo/smoke.yaml
python scripts/run_experiment.py --config outputs/demo/smoke.yaml
python scripts/predict_bundle.py --models outputs/demo/outputs/tcn/models --panel outputs/demo/panel.parquet --output outputs/demo/reloaded.parquet
```

Windows are formed on demand. Include previous ticker observations in the scoring panel to reproduce OOS windows. The model-artifact envelope references the ensemble bundle. Save the bundle and all seed checkpoints together.

## Research disclosure

- Data source: use authorized point-in-time panels and record their provenance.
- Assumptions: features are available at the scoring date. Supply label_end_column for forward labels to check maturity.
- Parameters: preserve feature order, split bounds, model settings, seeds and preprocessing statistics.
- Limitations: TopN label returns omit execution constraints and costs. Synthetic tests verify behavior only.
- Risk boundary: quantitative research and education only; no investment advice or return guarantee.

## Fixed protocol

- 160 factor columns;
- development-only preprocessing fit;
- development, validation, and OOS date splits;
- seeds 42, 2026, and 20260730;
- three-seed prediction averaging;
- Top50, Top200, and Top500 reports;
- optional native backtest command.

## Window comparison on matched OOS keys

```bash
OMP_NUM_THREADS=1 python scripts/compare_windows.py --config outputs/demo/smoke.yaml --window 60 --output outputs/window-comparison
```

On Linux each window runs in its own process. comparison.csv includes daily-mean Rank IC by month and overall, defined days, row coverage and peak process RSS (MiB). Synthetic results exercise the workflow.

## Model

causal temporal convolution over a 60-row per-ticker history of the 160 factors.
Each residual block uses a dilated convolution and the final time step produces
one prediction per `(date, ticker)` row.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/validate_input.py --config configs/default.yaml
python scripts/run_experiment.py --config configs/default.yaml
```

With the default YAML, outputs are relative to the config directory and written under configs/outputs/tcn/ and remain outside Git.

## Risk boundary

This is research software. Validate point-in-time data, preprocessing, execution assumptions, turnover, costs, and risk before using results.
