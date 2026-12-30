# Validation checklist

Before publishing a result:

1. Run `scripts/validate_input.py`.
2. Confirm that factor columns and labels use the intended point-in-time
   convention.
3. Confirm that preprocessing statistics are fit on development rows only.
4. Confirm that validation and OOS predictions do not affect model selection.
5. Confirm that the native backtest uses the intended execution calendar,
   prices, costs, and tradability masks.
6. Record the data source, configuration, package versions, and random seeds.

The generic report is a research diagnostic. It does not replace an audited
execution backtest.
