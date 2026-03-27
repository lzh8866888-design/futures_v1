from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


BAR_COLUMNS = ["datetime", "open", "high", "low", "close", "volume"]


def _to_beijing_datetime(raw: pd.Series | Iterable) -> pd.Series:
    series = pd.Series(raw)
    if pd.api.types.is_numeric_dtype(series):
        dt = pd.to_datetime(series, unit="ns", utc=True, errors="coerce")
        return dt.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    dt = pd.to_datetime(series, errors="coerce")
    if getattr(dt.dt, "tz", None) is not None:
        return dt.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return dt


def normalize_klines(df: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in BAR_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in kline data: {missing}")

    result = df.copy()
    result["bar_time"] = _to_beijing_datetime(result["datetime"])
    result = result.dropna(subset=["bar_time"]).reset_index(drop=True)
    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    result = result.dropna(subset=numeric_cols).reset_index(drop=True)
    return result


def assign_trade_day(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["trade_day"] = result["bar_time"].dt.date

    night_mask = result["bar_time"].dt.hour >= 21
    result.loc[night_mask, "trade_day"] = result.loc[night_mask, "bar_time"].dt.date + pd.Timedelta(days=1)
    result["trade_day"] = pd.to_datetime(result["trade_day"]).dt.date
    return result


def build_intraday_features(df: pd.DataFrame, ema_period: int) -> pd.DataFrame:
    result = assign_trade_day(normalize_klines(df))
    result["daily_open"] = result.groupby("trade_day")["open"].transform("first")
    result["daily_high"] = result.groupby("trade_day")["high"].cummax()
    result["daily_low"] = result.groupby("trade_day")["low"].cummin()
    result["prev_daily_high"] = result.groupby("trade_day")["daily_high"].shift(1)
    result["prev_daily_low"] = result.groupby("trade_day")["daily_low"].shift(1)

    result["pv"] = result["close"] * result["volume"]
    result["cum_pv"] = result.groupby("trade_day")["pv"].cumsum()
    result["cum_volume"] = result.groupby("trade_day")["volume"].cumsum()
    result["vwap"] = result["cum_pv"] / result["cum_volume"].replace(0, np.nan)
    result["vwap"] = result["vwap"].ffill()

    result["ema"] = result["close"].ewm(span=ema_period, adjust=False).mean()
    result["bull_power"] = result["high"] - result["ema"]
    result["bear_power"] = result["low"] - result["ema"]
    result["bbp"] = result["bull_power"] + result["bear_power"]
    result["bbp_slope"] = result["bbp"].diff()
    result["session_return"] = result.groupby("trade_day")["close"].pct_change().fillna(0.0)
    result["intraday_range"] = result["daily_high"] - result["daily_low"]
    return result


def compute_regime_features(df: pd.DataFrame) -> dict[str, float]:
    if len(df) < 20:
        return {
            "regime_volatility": 0.0,
            "regime_trend_strength": 0.0,
            "regime_vwap_bias": 0.0,
            "regime_bbp_mean": 0.0,
            "regime_range_ratio": 0.0,
        }

    close = df["close"]
    vwap = df["vwap"]
    returns = close.pct_change().fillna(0.0)
    trend_strength = abs(close.iloc[-1] / close.iloc[0] - 1.0)
    range_ratio = (df["high"].max() - df["low"].min()) / max(close.mean(), 1e-9)

    return {
        "regime_volatility": float(returns.std(ddof=0) * np.sqrt(len(df))),
        "regime_trend_strength": float(trend_strength),
        "regime_vwap_bias": float(((close - vwap) / vwap.replace(0, np.nan)).fillna(0.0).mean()),
        "regime_bbp_mean": float(df["bbp"].tail(30).mean()),
        "regime_range_ratio": float(range_ratio),
    }
