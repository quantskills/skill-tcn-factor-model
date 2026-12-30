# TCN Factor Model

skill-tcn-factor-model is a standalone QuantSkills Skill for reproducible cross-sectional factor experiments using **tcn**.

## 方法与可复现实验

按股票因果组窗，用扩张卷积预测截面得分并验证历史信息增益。 同一股票的最近 W 条观测组成输入，历史不足时左补零。扩张残差卷积裁掉未来位置，每行只取最后时点的输出。所有目标行共享二维面板和行索引，仅在取 batch 时组装窗口；W 按观测行计数。

```bash
python -m pip install -r requirements.txt
python examples/make_smoke.py --output-dir outputs/demo
python scripts/validate_input.py --config outputs/demo/smoke.yaml
python scripts/run_experiment.py --config outputs/demo/smoke.yaml
python scripts/predict_bundle.py --models outputs/demo/outputs/tcn/models --panel outputs/demo/panel.parquet --output outputs/demo/reloaded.parquet
```

数据为 Parquet 长表，主键为 date、ticker。按开发期拟合插补与缩放，在验证和 OOS 上复用。三个时间段必须顺序互斥。前瞻收益应提供 data.label_end_column 供成熟日期核验；没有该列时需在上游对齐。重载使用保存的有序特征、统计量、配置和各随机种子权重。预测面板应包含目标日期之前同一股票的完整历史。

标准输出为 model_artifact.json，信号位于 signals/。可在同一训练/验证/OOS 样本上比较单期输入与多期窗口，按月检查 Rank IC、覆盖率及内存。

## 研究披露

- 数据来源：合成样例或用户提供且有权使用的时点数据。
- 假设：特征在形成信号时可见，前瞻标签须在各自区间内成熟。
- 参数：记录日期边界、预处理、超参数、种子和特征顺序。
- 限制：TopN 报告是标签统计，实际表现受交易成本、流动性和样本区间影响。
- 风险边界：仅供量化研究与教育使用，不构成投资建议或收益保证。

## 默认实验设置

- 160 factor columns;
- development-only preprocessing fit;
- development, validation, and OOS date splits;
- seeds 42, 2026, and 20260730;
- three-seed prediction averaging;
- Top50, Top200, and Top500 reports;
- optional native backtest command.

## 同样本历史窗口对照

```bash
OMP_NUM_THREADS=1 python scripts/compare_windows.py --config outputs/demo/smoke.yaml --window 60 --output outputs/window-comparison
```

Linux 下在独立进程中运行窗口 1 和 60，保持种子、区间、超参数及 OOS 主键一致。comparison.csv 给出全期和分月的日均 Rank IC、有效天数、样本覆盖率及各进程峰值 RSS（MiB）。合成数据用于验证流程。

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
