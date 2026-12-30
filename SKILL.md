---
name: skill-tcn-factor-model
description: Use when running reproducible cross-sectional factor experiments with a tcn model, fixed preprocessing, seed ensembles, OOS evaluation, and TopN backtests.
quantSkills:
  schema_version: 2.0.0
  organization: quantskills
  organization_url: https://github.com/quantskills
  repository: skill-tcn-factor-model
  repository_url: https://github.com/quantskills/skill-tcn-factor-model
  project_type: skill
  license: GPL-3.0-only
  maintainer: community
  collection: research-models
  catalog:
    category: '06'
    subcategory: 06.statistical-ml-models
  workflow:
    primary_stage: modeling
    workflow_stages: [modeling, backtesting, evaluation]
  tags: [tcn, deep-learning, factor-model, oos-backtest]
  summary_en: Run reproducible cross-sectional factor experiments with a tcn model, seed ensembles, OOS evaluation, and TopN backtests.
  summary_zh: 按股票因果组窗，用扩张卷积预测截面得分并验证历史信息增益。
  status: active
  platforms: [cursor, claude-code, codex, hermes, openclaw]
  maintainer_type: community
  requires: []
  interface:
    mode: hybrid
    envelope: {name: quantskills-envelope, version: 1.0.0}
    inputs: []
    outputs: [{profile: model-artifact, version: 1.0.0}]
    adapters: []
  validation_level: runnable
---

# tcn Factor Model

Use this Skill for reproducible cross-sectional factor-model research using **tcn**.

Use the native Parquet input and YAML configuration. Export `model_artifact.json` (model-artifact 1.0.0) and reload `models/bundle.json` with its seed checkpoints. Build windows per ticker on demand, using preceding rows across split boundaries.

## Research disclosure

- Data source: use authorized point-in-time panels and record their provenance.
- Assumptions: features are available at the scoring date. Supply label_end_column for forward labels to check maturity.
- Parameters: preserve feature order, split bounds, model settings, seeds and preprocessing statistics.
- Limitations: TopN label returns omit execution constraints and costs. Synthetic tests verify behavior only.
- Risk boundary: quantitative research and education only; not investment advice or a return guarantee.

## Workflow

1. Validate configs/default.yaml.
2. Run scripts/validate_input.py.
3. Fit imputation and standardization on development rows only.
4. Train seeds 42, 2026, and 20260730.
5. Refit on development plus validation labels before OOS prediction.
6. Average seed predictions by date and ticker.
7. Write Top50, Top200, and Top500 reports.
8. Run the configured native backtest when enabled.

Read `references/data-contract.md`, `references/validation.md`, and
`references/risk-disclosure.md` before changing the protocol.
