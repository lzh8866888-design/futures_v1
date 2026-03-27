from __future__ import annotations

from pathlib import Path

from tqsdk import TargetPosTask, TqApi, TqAuth

from futures_v1.config import AppConfig
from futures_v1.strategy.elder_vwap import ElderVwapStrategy
from futures_v1.utils.logging_utils import get_logger


def run_live(config: AppConfig) -> None:
    logger = get_logger("live", config.output.log_dir)
    Path(config.output.base_dir).mkdir(parents=True, exist_ok=True)

    auth = TqAuth(config.auth.username, config.auth.password) if config.auth.username else None
    api = TqApi(auth=auth)
    quote = api.get_quote(config.instrument.symbol)
    klines = api.get_kline_serial(
        config.instrument.symbol,
        config.instrument.bar_seconds,
        data_length=config.instrument.data_length,
    )
    target_pos = TargetPosTask(api, config.instrument.symbol)

    price_tick = config.instrument.price_tick
    if getattr(quote, "price_tick", None):
        price_tick = quote.price_tick

    strategy = ElderVwapStrategy(config.strategy, price_tick=price_tick)
    desired_position = 0
    latest_closed_frame = None

    logger.info("Live strategy started for %s", config.instrument.symbol)

    try:
        while True:
            api.wait_update()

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
                target_volume = decision.target * config.strategy.position_size
                if decision.target != desired_position:
                    desired_position = decision.target
                    target_pos.set_target_volume(target_volume)
                    logger.info(
                        "Signal=%s target=%s close=%.2f vwap=%.2f bbp=%.4f",
                        decision.reason,
                        target_volume,
                        latest_closed_frame.iloc[-1]["close"],
                        latest_closed_frame.iloc[-1]["vwap"],
                        latest_closed_frame.iloc[-1]["bbp"],
                    )

            if latest_closed_frame is not None and api.is_changing(quote, "last_price"):
                risk_decision = strategy.intrabar_risk_check(
                    latest_closed_frame,
                    current_target=desired_position,
                    latest_price=float(quote.last_price or 0.0),
                )
                if risk_decision.target != desired_position:
                    desired_position = risk_decision.target
                    target_pos.set_target_volume(0)
                    logger.info("Risk exit=%s last_price=%.2f", risk_decision.reason, float(quote.last_price))
    finally:
        api.close()
