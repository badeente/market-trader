"""Phase-1 numeric EMA input (contract F5): causal, separate numeric channels.

The EMA vector is a dense head input fused with the CNN embedding; it is never
an image channel. Only history completed at ``decision_at`` is consumed
(``close_time <= decision_at``), so the lead may exceed the visible candle
window without look-ahead. Pure stdlib; Decimal arithmetic throughout.
"""
from datetime import datetime
from decimal import Decimal, localcontext

from market_trader.domain import Candle

_ALPHA_PRECISION = 60


def _usable_candles(candles, decision_at: datetime) -> list[Candle]:
    """Chronological candles completed no later than ``decision_at``."""
    if not isinstance(candles, (tuple, list)):
        raise ValueError("candles: expected a tuple or list")
    if not isinstance(decision_at, datetime):
        raise ValueError("decision_at: expected a datetime")
    for candle in candles:
        if not isinstance(candle, Candle):
            raise ValueError("candles: expected market_trader.domain.Candle entries")
    usable = [c for c in candles if c.close_time <= decision_at]
    # Stable chronological order keeps the feature vector independent of how
    # equally-valid input happens to be ordered.
    usable.sort(key=lambda c: (c.open_time, c.close_time))
    return usable


def _ema_series(closes: list[Decimal], period: int) -> list:
    """SMA-seeded EMA over closes; None before the seed, values after it."""
    two = Decimal(2)
    denom = Decimal(period + 1)
    with localcontext() as ctx:
        ctx.prec = _ALPHA_PRECISION
        alpha = two / denom
        one_minus_alpha = Decimal(1) - alpha
        seed = sum(closes[:period], Decimal(0)) / Decimal(period)
        out: list = [None] * (period - 1)
        ema = seed
        out.append(ema)
        for price in closes[period:]:
            ema = alpha * price + one_minus_alpha * ema
            out.append(ema)
    return out


def ema_features(candles, periods, decision_at: datetime) -> dict:
    """Per-period EMA vectors (Decimal), one entry per usable candle.

    Uses only candles with ``close_time <= decision_at``. Each period needs at
    least ``period`` usable candles (ValueError otherwise — never fabricated
    values). Values before an EMA's SMA seed are None placeholders so the
    returned lists align one-to-one with the usable candles. Returns {period:
    values}; identical inputs always yield identical structures.
    """
    if not isinstance(periods, (tuple, list)):
        raise ValueError("periods: expected a tuple or list of ints")
    for period in periods:
        if isinstance(period, bool) or not isinstance(period, int) or period < 1:
            raise ValueError(f"periods: expected positive ints, got {period!r}")
    usable = _usable_candles(candles, decision_at)
    closes = [c.close for c in usable]
    features: dict = {}
    for period in periods:
        if len(usable) < period:
            raise ValueError(
                f"not enough causal history for EMA period {period}: "
                f"{len(usable)} usable candles <= {decision_at.isoformat()}"
            )
        features[period] = _ema_series(closes, period)
    return features
