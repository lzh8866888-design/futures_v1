from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from futures_v1.config import AppConfig
from futures_v1.strategy.elder_vwap import ElderVwapStrategy


@dataclass(slots=True)
class TradeRecord:
    entry_time: str
    exit_time: str
    side: str
    entry_price: float
    exit_price: float
    pnl: float
    reason_in: str
    reason_out: str
    hold_bars: int


def load_bar_data(path: str | Path) -> pd.DataFrame:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Historical bar file not found: {data_path}")

    suffix = data_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(data_path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(data_path)
    raise ValueError(f"Unsupported data file format: {suffix}")


def build_strategy_config(app_config: AppConfig, overrides: dict[str, Any] | None = None):
    if not overrides:
        return app_config.strategy
    return replace(app_config.strategy, **overrides)


def score_metrics(metrics: dict[str, float], objective: str) -> float:
    sharpe = metrics.get("sharpe", 0.0)
    total_return = metrics.get("total_return", 0.0)
    max_drawdown = abs(metrics.get("max_drawdown", 0.0))
    win_rate = metrics.get("win_rate", 0.0)
    if objective == "return":
        return total_return - max_drawdown * 0.5
    if objective == "calmar":
        return total_return / max(max_drawdown, 1e-9)
    return sharpe + total_return * 2.0 + win_rate - max_drawdown * 3.0


def _max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min()) if len(drawdown) else 0.0


def _annualization_factor(equity_curve: pd.DataFrame) -> float:
    if equity_curve.empty:
        return 1.0
    bars_per_day = equity_curve.groupby("trade_day").size().median()
    return math.sqrt(max(float(bars_per_day), 1.0) * 252.0)


def run_vector_backtest(
    raw_bars: pd.DataFrame,
    app_config: AppConfig,
    strategy_overrides: dict[str, Any] | None = None,
    label: str = "backtest",
    save_artifacts: bool = False,
) -> dict[str, Any]:
    strategy_config = build_strategy_config(app_config, strategy_overrides)
    strategy = ElderVwapStrategy(strategy_config, price_tick=app_config.instrument.price_tick)
    frame = strategy.prepare_frame(raw_bars)
    if len(frame) < 5:
        raise ValueError("Not enough bar data to run backtest")

    lot_size = strategy_config.position_size
    multiplier = app_config.instrument.contract_multiplier
    tick = app_config.instrument.price_tick
    slippage = app_config.risk.slippage_ticks * tick
    commission = app_config.risk.commission_per_lot * lot_size
    initial_capital = app_config.risk.initial_capital

    realized = 0.0
    position = 0
    entry_price = 0.0
    entry_time = None
    entry_bar_index = 0
    entry_reason = ""
    equity_rows: list[dict[str, Any]] = []
    trades: list[TradeRecord] = []

    for i in range(2, len(frame)):
        signal_frame = frame.iloc[:i].copy()
        last_closed = signal_frame.iloc[-1]
        decision = strategy.decide(signal_frame, current_target=position, latest_price=float(last_closed["close"]))
        execution_bar = frame.iloc[i]

        if decision.target != position:
            if position != 0 and entry_time is not None:
                exit_price = float(execution_bar["open"] - position * slippage)
                pnl = position * (exit_price - entry_price) * multiplier * lot_size - commission
                realized += pnl
                trades.append(
                    TradeRecord(
                        entry_time=str(entry_time),
                        exit_time=str(execution_bar["bar_time"]),
                        side="long" if position > 0 else "short",
                        entry_price=float(entry_price),
                        exit_price=exit_price,
                        pnl=float(pnl),
                        reason_in=entry_reason,
                        reason_out=decision.reason,
                        hold_bars=i - entry_bar_index,
                    )
                )

            if decision.target != 0:
                entry_price = float(execution_bar["open"] + decision.target * slippage)
                entry_time = execution_bar["bar_time"]
                entry_bar_index = i
                entry_reason = decision.reason
                realized -= commission
            else:
                entry_price = 0.0
                entry_time = None
                entry_bar_index = i
                entry_reason = ""
            position = decision.target

        mark_price = float(execution_bar["close"])
        unrealized = position * (mark_price - entry_price) * multiplier * lot_size if position != 0 else 0.0
        equity_rows.append(
            {
                "bar_time": execution_bar["bar_time"],
                "trade_day": str(execution_bar["trade_day"]),
                "equity": initial_capital + realized + unrealized,
                "position": position,
            }
        )

    if position != 0 and entry_time is not None:
        final_bar = frame.iloc[-1]
        exit_price = float(final_bar["close"] - position * slippage)
        pnl = position * (exit_price - entry_price) * multiplier * lot_size - commission
        realized += pnl
        trades.append(
            TradeRecord(
                entry_time=str(entry_time),
                exit_time=str(final_bar["bar_time"]),
                side="long" if position > 0 else "short",
                entry_price=float(entry_price),
                exit_price=exit_price,
                pnl=float(pnl),
                reason_in=entry_reason,
                reason_out="final_close",
                hold_bars=len(frame) - entry_bar_index,
            )
        )
        equity_rows.append(
            {
                "bar_time": final_bar["bar_time"],
                "trade_day": str(final_bar["trade_day"]),
                "equity": initial_capital + realized,
                "position": 0,
            }
        )

    equity_curve = pd.DataFrame(equity_rows)
    equity_curve["returns"] = equity_curve["equity"].pct_change().fillna(0.0)
    ann_factor = _annualization_factor(equity_curve)

    gross_profit = sum(max(trade.pnl, 0.0) for trade in trades)
    gross_loss = abs(sum(min(trade.pnl, 0.0) for trade in trades))
    win_rate = (sum(1 for trade in trades if trade.pnl > 0) / len(trades)) if trades else 0.0
    sharpe = 0.0
    if equity_curve["returns"].std(ddof=0) > 0:
        sharpe = float(equity_curve["returns"].mean() / equity_curve["returns"].std(ddof=0) * ann_factor)

    final_equity = float(equity_curve["equity"].iloc[-1]) if not equity_curve.empty else initial_capital
    metrics = {
        "label": label,
        "final_equity": final_equity,
        "total_return": final_equity / initial_capital - 1.0,
        "max_drawdown": _max_drawdown(equity_curve["equity"]) if not equity_curve.empty else 0.0,
        "sharpe": sharpe,
        "trades": len(trades),
        "win_rate": win_rate,
        "profit_factor": float(gross_profit / gross_loss) if gross_loss > 0 else float(gross_profit > 0),
        "avg_trade_pnl": float(np.mean([trade.pnl for trade in trades])) if trades else 0.0,
    }
    metrics["score"] = score_metrics(metrics, app_config.backtest.objective)

    result = {
        "strategy": asdict(strategy_config),
        "metrics": metrics,
        "trades": [asdict(trade) for trade in trades],
        "equity_curve": equity_curve,
    }

    if save_artifacts:
        save_backtest_artifacts(result, app_config.output.base_dir, label)

    return result


def save_backtest_artifacts(result: dict[str, Any], output_dir: str | Path, label: str) -> None:
    base_dir = Path(output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = base_dir / f"{label}_metrics.json"
    trades_path = base_dir / f"{label}_trades.csv"
    equity_path = base_dir / f"{label}_equity.csv"

    serializable = result["metrics"] | {"strategy": result["strategy"]}
    metrics_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(result["trades"]).to_csv(trades_path, index=False, encoding="utf-8-sig")
    result["equity_curve"].to_csv(equity_path, index=False, encoding="utf-8-sig")


def run_backtest_from_config(app_config: AppConfig, strategy_overrides: dict[str, Any] | None = None, label: str = "backtest") -> dict[str, Any]:
    raw_bars = load_bar_data(app_config.backtest.data_path)
    return run_vector_backtest(raw_bars, app_config, strategy_overrides=strategy_overrides, label=label, save_artifacts=True)
