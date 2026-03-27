# futures_v1

这是一个面向国内期货日内交易的工程骨架，核心策略是“日内开高低 + VWAP + Elder-Ray/BBP 动能”组合。工程同时提供了 4 类能力：

- `TqSdk` 实盘执行，使用 `TargetPosTask` 对接快期/天勤接口。
- 离线向量化回测，适合快速参数搜索和批量评估。
- WFA 滚动窗口回测，自动输出每个训练/样本外窗口的参数和表现。
- AI 式自优化学习，基于历史 WFA 结果学习市场状态与参数映射；如果服务器没装 `scikit-learn`，自动退化为启发式排序。

## 目录

- `src/futures_v1/strategy/elder_vwap.py`：主策略逻辑。
- `src/futures_v1/execution/live.py`：TqSdk 实盘运行。
- `src/futures_v1/execution/tq_backtest.py`：TqSdk 单次回放回测。
- `src/futures_v1/optimization/backtest.py`：离线向量化回测引擎。
- `src/futures_v1/optimization/walk_forward.py`：WFA。
- `src/futures_v1/optimization/ai_optimizer.py`：自学习参数优化器。
- `config/strategy.example.yaml`：示例配置。
- `deploy/tencentcloud/`：腾讯云 Ubuntu 部署脚本。

## 历史数据格式

离线回测/WFA 读取本地 `csv/parquet`，至少包含以下列：

- `datetime`
- `open`
- `high`
- `low`
- `close`
- `volume`

`datetime` 支持字符串时间或纳秒时间戳。夜盘 `21:00+` 会自动归入下一个交易日。

## 本地使用

```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
python scripts/run_backtest.py --config config/strategy.example.yaml --label smoke
python scripts/run_wfa.py --config config/strategy.example.yaml
python scripts/update_ai_model.py --config config/strategy.example.yaml
```

如果要走 TqSdk 回放回测：

```bash
python scripts/run_tq_backtest.py --config config/strategy.example.yaml
```

如果要跑实盘：

```bash
python scripts/run_live.py --config config/strategy.example.yaml
```

## 腾讯云 Ubuntu 部署

1. 上传或拉取项目到服务器，例如 `/opt/futures_v1`。
2. 修改 `config/strategy.yaml`，填入合约、滑点、手续费和本地历史数据路径。
3. 复制 `.env.example` 为 `.env`，填入 `TQ_USERNAME` 和 `TQ_PASSWORD`。
4. 执行：

```bash
bash deploy/tencentcloud/bootstrap.sh /opt/futures_v1
bash deploy/tencentcloud/run_research_cycle.sh /opt/futures_v1
bash deploy/tencentcloud/install_service.sh /opt/futures_v1 futures-v1
```

服务启动后可查看：

```bash
journalctl -u futures-v1 -f
```

## 运行建议

- 离线回测和 WFA 适合高频迭代，建议优先用本地历史 K 线跑批量窗口。
- `scripts/run_tq_backtest.py` 适合做单段时窗的接口级复核。
- `AI` 优化器本质上是“样本外结果驱动的参数学习器”，不是无约束黑箱模型。上线前仍建议人工审核参数范围。
- 实盘前请先校准 `contract_multiplier`、`price_tick`、手续费和强平时刻，不同品种夜盘收市时间不同。
