from __future__ import annotations

from datetime import datetime

from tqsdk import TargetPosTask, TqApi, TqAuth, TqBacktest, TqSim

from futures_v1.config import AppConfig
from futures_v1.strategy.elder_vwap import ElderVwapStrategy
from futures_v1.utils.logging_utils import get_logger


def run_tqsdk_backtest(config: AppConfig) -> dict[str, float | str]:
    logger = get_logger("tq_backtest", config.output.log_dir)
    auth = TqAuth(config.auth.username, config.auth.password) if config.auth.username else None
    account = TqSim(init_balance=config.risk.initial_capital)
    api = TqApi(
        account=account,
        backtest=TqBacktest(
            start_dt=datetime.fromisoformat(config.backtest.start_date),
            end_dt=datetime.fromisoformat(config.backtest.end_date),
        ),
        auth=auth,
    )

    quote = api.get_quote(config.instrument.symbol)
    klines = api.get_kline_serial(
        config.instrument.symbol,
        config.instrument.bar_seconds,
        data_length=config.instrument.data_length,
    )
    target_pos = TargetPosTask(api, config.instrument.symbol)
    strategy = ElderVwapStrategy(config.strategy, price_tick=config.instrument.price_tick)
    desired_position = 0
    latest_closed_frame = None

    try:
        while api.wait_update():
            if getattr(quote, "price_tick", None):
                strategy.price_tick = quote.price_tick

            if api.is_changing(klines.iloc[-1], "datetime"):
                raw_df = klines.to_dataframe()
                closed_df = raw_df.iloc[:-1].copy()
                if len(closed_df) < 3:
                    continue
                latest_closed_frame = strategy.prepare_frame(closed_df)
                decision = strategy.decide(
                    latest_closed_frame,
                    current_target=desired_position,
                    latest_price=float(latest_closed_frame.iloc[-1]["close"]),
                )
                if decision.target != desired_position:
                    desired_position = decision.target
                    target_pos.set_target_volume(decision.target * config.strategy.position_size)
                    logger.info("Backtest signal=%s target=%s", decision.reason, desired_position)

            if latest_closed_frame is not None and api.is_changing(quote, "last_price"):
                risk_decision = strategy.intrabar_risk_check(
                    latest_closed_frame,
                    current_target=desired_position,
                    latest_price=float(quote.last_price or 0.0),
                )
                if risk_decision.target != desired_position:
                    desired_position = risk_decision.target
                    target_pos.set_target_volume(0)
                    logger.info("Backtest risk exit=%s", risk_decision.reason)
    finally:
        account_info = api.get_account()
        result = {
            "balance": float(getattr(account_info, "balance", 0.0)),
            "available": float(getattr(account_info, "available", 0.0)),
            "risk_ratio": float(getattr(account_info, "risk_ratio", 0.0)),
            "symbol": config.instrument.symbol,
        }
        api.close()

    return result
