from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from futures_v1.config import StrategyConfig
from futures_v1.engine.indicators import build_intraday_features


@dataclass(slots=True)
class Decision:
    target: int
    reason: str = "hold"


class ElderVwapStrategy:
    def __init__(self, config: StrategyConfig, price_tick: float) -> None:
        self.config = config
        self.price_tick = max(price_tick, 1e-9)

    def prepare_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        return build_intraday_features(df, ema_period=self.config.ema_period)

    def intrabar_risk_check(self, frame: pd.DataFrame, current_target: int, latest_price: float) -> Decision:
        if len(frame) < 2 or current_target == 0:
            return Decision(target=current_target)

        last = frame.iloc[-1]
        stop_distance = self.config.stop_loss_ticks * self.price_tick
        if current_target > 0 and latest_price < last["vwap"] - stop_distance:
            return Decision(target=0, reason="long_stop_loss")
        if current_target < 0 and latest_price > last["vwap"] + stop_distance:
            return Decision(target=0, reason="short_stop_loss")
        return Decision(target=current_target)

    def decide(self, frame: pd.DataFrame, current_target: int, latest_price: float | None = None) -> Decision:
        if len(frame) < 3:
            return Decision(target=current_target)

        last = frame.iloc[-1]
        prev = frame.iloc[-2]
        time_label = last["bar_time"].strftime("%H:%M")

        if time_label in self.config.flatten_times and current_target != 0:
            return Decision(target=0, reason=f"session_flatten_{time_label}")

        if latest_price is not None:
            stop_check = self.intrabar_risk_check(frame, current_target, latest_price)
            if stop_check.target == 0 and stop_check.reason != "hold":
                return stop_check

        if current_target > 0 and self._should_exit_long(last, prev):
            return Decision(target=0, reason="long_exit")
        if current_target < 0 and self._should_exit_short(last, prev):
            return Decision(target=0, reason="short_exit")

        if current_target == 0:
            if self._long_trend_signal(last, prev):
                return Decision(target=1, reason="long_pullback_resume")
            if self._short_trend_signal(last, prev):
                return Decision(target=-1, reason="short_rebound_fail")
            if self.config.enable_reversal_signals and self._long_reversal_signal(last, prev):
                return Decision(target=1, reason="long_false_breakdown")
            if self.config.enable_reversal_signals and self._short_reversal_signal(last, prev):
                return Decision(target=-1, reason="short_false_breakout")

        return Decision(target=current_target)

    def _near_vwap(self, row: pd.Series) -> bool:
        tolerance = self.config.price_tick_tolerance * self.price_tick
        return abs(row["close"] - row["vwap"]) <= tolerance

    def _long_trend_signal(self, last: pd.Series, prev: pd.Series) -> bool:
        bull_structure = last["close"] > last["vwap"] > last["daily_open"]
        bbp_turn = prev["bbp"] <= self.config.bbp_flip_buffer < last["bbp"] and last["bbp"] > prev["bbp"]
        bear_fade = last["bear_power"] > prev["bear_power"]
        return bull_structure and self._near_vwap(last) and bbp_turn and bear_fade

    def _short_trend_signal(self, last: pd.Series, prev: pd.Series) -> bool:
        bear_structure = last["close"] < last["vwap"] < last["daily_open"]
        bbp_turn = prev["bbp"] >= -self.config.bbp_flip_buffer > last["bbp"] and last["bbp"] < prev["bbp"]
        bull_fade = last["bull_power"] < prev["bull_power"]
        return bear_structure and self._near_vwap(last) and bbp_turn and bull_fade

    def _long_reversal_signal(self, last: pd.Series, prev: pd.Series) -> bool:
        if pd.isna(last["prev_daily_low"]):
            return False
        false_break = last["low"] < last["prev_daily_low"] and last["close"] > last["prev_daily_low"]
        divergence = last["bear_power"] > prev["bear_power"] and last["bbp"] > prev["bbp"]
        return false_break and divergence

    def _short_reversal_signal(self, last: pd.Series, prev: pd.Series) -> bool:
        if pd.isna(last["prev_daily_high"]):
            return False
        false_break = last["high"] > last["prev_daily_high"] and last["close"] < last["prev_daily_high"]
        divergence = last["bull_power"] < prev["bull_power"] and last["bbp"] < prev["bbp"]
        return false_break and divergence

    def _should_exit_long(self, last: pd.Series, prev: pd.Series) -> bool:
        lost_vwap = last["close"] < last["vwap"] and last["bbp"] < prev["bbp"]
        lost_open = last["close"] < last["daily_open"] and last["bbp"] < 0
        return lost_vwap or lost_open

    def _should_exit_short(self, last: pd.Series, prev: pd.Series) -> bool:
        broke_vwap = last["close"] > last["vwap"] and last["bbp"] > prev["bbp"]
        reclaimed_open = last["close"] > last["daily_open"] and last["bbp"] > 0
        return broke_vwap or reclaimed_open
