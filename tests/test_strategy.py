import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd

from futures_v1.config import StrategyConfig
from futures_v1.engine.indicators import assign_trade_day
from futures_v1.strategy.elder_vwap import ElderVwapStrategy


class IndicatorTests(unittest.TestCase):
    def test_night_session_rolls_to_next_trade_day(self) -> None:
        frame = pd.DataFrame({"bar_time": pd.to_datetime(["2025-01-01 20:55", "2025-01-01 21:00"])})
        result = assign_trade_day(frame)
        self.assertEqual(str(result.loc[0, "trade_day"]), "2025-01-01")
        self.assertEqual(str(result.loc[1, "trade_day"]), "2025-01-02")


class StrategyTests(unittest.TestCase):
    def test_long_trend_signal(self) -> None:
        strategy = ElderVwapStrategy(StrategyConfig(), price_tick=1.0)
        frame = pd.DataFrame(
            [
                {
                    "bar_time": pd.Timestamp("2025-01-02 09:00"),
                    "close": 100.0,
                    "vwap": 99.0,
                    "daily_open": 98.0,
                    "bbp": -0.4,
                    "bear_power": -1.2,
                    "bull_power": 1.0,
                    "prev_daily_low": 97.0,
                    "prev_daily_high": 101.0,
                    "low": 99.0,
                    "high": 100.2,
                },
                {
                    "bar_time": pd.Timestamp("2025-01-02 09:05"),
                    "close": 100.3,
                    "vwap": 99.4,
                    "daily_open": 98.0,
                    "bbp": -0.1,
                    "bear_power": -1.0,
                    "bull_power": 1.1,
                    "prev_daily_low": 97.0,
                    "prev_daily_high": 101.0,
                    "low": 99.7,
                    "high": 100.5,
                },
                {
                    "bar_time": pd.Timestamp("2025-01-02 09:10"),
                    "close": 100.4,
                    "vwap": 99.8,
                    "daily_open": 98.0,
                    "bbp": 0.5,
                    "bear_power": -0.3,
                    "bull_power": 1.4,
                    "prev_daily_low": 97.0,
                    "prev_daily_high": 101.0,
                    "low": 100.0,
                    "high": 100.8,
                },
            ]
        )
        decision = strategy.decide(frame, current_target=0, latest_price=100.4)
        self.assertEqual(decision.target, 1)


if __name__ == "__main__":
    unittest.main()
