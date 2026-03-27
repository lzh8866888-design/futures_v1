from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


ENV_VAR_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return ENV_VAR_PATTERN.sub(lambda match: os.getenv(match.group(1), ""), value)
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(val) for key, val in value.items()}
    return value


def _merge_dataclass(defaults: Any, payload: dict[str, Any]) -> Any:
    values = {field_info.name: getattr(defaults, field_info.name) for field_info in fields(defaults)}
    for key, val in payload.items():
        if key not in values:
            continue
        current = values[key]
        if hasattr(current, "__dataclass_fields__") and isinstance(val, dict):
            values[key] = _merge_dataclass(current, val)
        else:
            values[key] = val
    return defaults.__class__(**values)


@dataclass(slots=True)
class AuthConfig:
    username: str = ""
    password: str = ""


@dataclass(slots=True)
class InstrumentConfig:
    symbol: str = "SHFE.rb2601"
    bar_seconds: int = 300
    data_length: int = 800
    contract_multiplier: float = 10.0
    price_tick: float = 1.0
    exchange_timezone: str = "Asia/Shanghai"


@dataclass(slots=True)
class StrategyConfig:
    ema_period: int = 13
    price_tick_tolerance: int = 5
    stop_loss_ticks: int = 3
    position_size: int = 1
    bbp_flip_buffer: float = 0.0
    enable_reversal_signals: bool = True
    flatten_times: list[str] = field(default_factory=lambda: ["14:55", "22:55", "23:25"])


@dataclass(slots=True)
class RiskConfig:
    initial_capital: float = 500_000.0
    commission_per_lot: float = 5.0
    slippage_ticks: int = 1
    max_daily_loss: float = -0.03


@dataclass(slots=True)
class BacktestConfig:
    data_path: str = "artifacts/sample_bars.csv"
    start_date: str = "2025-01-01"
    end_date: str = "2025-12-31"
    train_days: int = 60
    test_days: int = 20
    step_days: int = 20
    objective: str = "sharpe"
    param_grid: dict[str, list[Any]] = field(
        default_factory=lambda: {
            "ema_period": [8, 13, 21],
            "price_tick_tolerance": [3, 5, 8],
            "stop_loss_ticks": [2, 3, 5],
            "bbp_flip_buffer": [0.0],
            "enable_reversal_signals": [True],
        }
    )


@dataclass(slots=True)
class AIConfig:
    enabled: bool = True
    min_samples: int = 20
    exploration_ratio: float = 0.15
    history_path: str = "artifacts/wfa_history.csv"
    model_path: str = "artifacts/ai_optimizer.pkl"
    top_k_candidates: int = 12


@dataclass(slots=True)
class OutputConfig:
    base_dir: str = "artifacts"
    log_dir: str = "artifacts/logs"


@dataclass(slots=True)
class AppConfig:
    auth: AuthConfig = field(default_factory=AuthConfig)
    instrument: InstrumentConfig = field(default_factory=InstrumentConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def load_config(path: str | Path) -> AppConfig:
    if yaml is None:
        raise ModuleNotFoundError("PyYAML is required to load strategy config files. Please install requirements.txt first.")

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    payload = _expand_env(payload)
    return _merge_dataclass(AppConfig(), payload)
