from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

from futures_v1.config import AppConfig
from futures_v1.engine.indicators import build_intraday_features, compute_regime_features
from futures_v1.optimization.ai_optimizer import AIParameterOptimizer
from futures_v1.optimization.backtest import load_bar_data, run_vector_backtest, score_metrics


def expand_param_grid(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    if not param_grid:
        return [{}]
    keys = list(param_grid.keys())
    values = [param_grid[key] for key in keys]
    return [dict(zip(keys, combo)) for combo in product(*values)]


def _serialize_params(params: dict[str, Any]) -> dict[str, Any]:
    return {f"param_{key}": value for key, value in params.items()}


def run_walk_forward(app_config: AppConfig) -> dict[str, Any]:
    raw_bars = load_bar_data(app_config.backtest.data_path)
    prepared = build_intraday_features(raw_bars, ema_period=app_config.strategy.ema_period)
    unique_days = list(pd.Series(prepared["trade_day"]).drop_duplicates())

    required_days = app_config.backtest.train_days + app_config.backtest.test_days
    if len(unique_days) < required_days:
        raise ValueError("Not enough trade days for configured WFA windows")

    candidates = expand_param_grid(app_config.backtest.param_grid)
    ai_optimizer = AIParameterOptimizer(app_config.ai)
    window_results = []

    for window_id, start_index in enumerate(
        range(0, len(unique_days) - required_days + 1, app_config.backtest.step_days),
        start=1,
    ):
        train_days = unique_days[start_index : start_index + app_config.backtest.train_days]
        test_days = unique_days[
            start_index + app_config.backtest.train_days : start_index + app_config.backtest.train_days + app_config.backtest.test_days
        ]
        if len(test_days) < app_config.backtest.test_days:
            break

        train_raw = prepared[prepared["trade_day"].isin(train_days)].copy()
        test_raw = prepared[prepared["trade_day"].isin(test_days)].copy()
        regime_features = compute_regime_features(train_raw)
        ranked_candidates = ai_optimizer.recommend(candidates, regime_features)
        ranked_candidates = ranked_candidates[: max(1, app_config.ai.top_k_candidates)]

        best_candidate = None
        best_train_result = None
        best_train_score = float("-inf")

        for candidate in ranked_candidates:
            train_result = run_vector_backtest(
                train_raw,
                app_config,
                strategy_overrides=candidate,
                label=f"wfa_train_{window_id}",
                save_artifacts=False,
            )
            train_score = score_metrics(train_result["metrics"], app_config.backtest.objective)
            if train_score > best_train_score:
                best_train_score = train_score
                best_candidate = candidate
                best_train_result = train_result

        if best_candidate is None or best_train_result is None:
            continue

        test_result = run_vector_backtest(
            test_raw,
            app_config,
            strategy_overrides=best_candidate,
            label=f"wfa_test_{window_id}",
            save_artifacts=False,
        )
        oos_score = score_metrics(test_result["metrics"], app_config.backtest.objective)

        record = {
            "window_id": window_id,
            "train_start": str(train_days[0]),
            "train_end": str(train_days[-1]),
            "test_start": str(test_days[0]),
            "test_end": str(test_days[-1]),
            "train_score": best_train_score,
            "oos_score": oos_score,
            **regime_features,
            **_serialize_params(best_candidate),
            **{f"train_{key}": value for key, value in best_train_result["metrics"].items() if key != "label"},
            **{f"test_{key}": value for key, value in test_result["metrics"].items() if key != "label"},
        }
        ai_optimizer.append_record(record)
        ai_optimizer.fit()
        window_results.append(record)

    summary = pd.DataFrame(window_results)
    output_dir = Path(app_config.output.base_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "wfa_summary.csv"
    if not summary.empty:
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    return {
        "windows": window_results,
        "summary_path": str(summary_path),
        "avg_oos_score": float(summary["oos_score"].mean()) if not summary.empty else 0.0,
        "avg_test_return": float(summary["test_total_return"].mean()) if not summary.empty else 0.0,
    }
