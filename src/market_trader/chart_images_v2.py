"""Phase-1 v2 candle-only RGB8 PNG renderer; stdlib-only, variable width.

Same encoding family as ``market_trader.chart_images`` (v1): manual
IHDR/IDAT/IEND chunks with CRC32, stored-block deflate, exact-rational
price scaling, nearest-int pixel mapping with ties toward +infinity.
Differences vs v1:

* geometry follows the derived architecture (contract F1 / cnn_v2): height
  fixed at 192, width = ``min(512, 24 * n_candles)`` instead of frozen 256x192;
* causal windowing: only candles with ``close_time <= decision_at`` may be
  drawn, and the LAST ``spec['n_candles']`` of them are used (all visible if
  fewer exist). There is no fixed eight-candle requirement, so v1 stays
  byte-identical and untouched;
* deterministic: identical (candles, spec, decision_at) -> byte-identical PNG
  (explicit stored blocks, no timestamps, no randomness).

Candle-only output: no volume, EMA, axes, text, antialiasing or metadata.
"""
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import struct
import zlib

from market_trader.chart_images import _chunk, _nearest, validate_chart_price
from market_trader.domain import Candle
from market_trader.image_spec import validate_spec

_HEIGHT = 192           # contract F1: height is fixed
_WIDTH_CAP = 512        # contract F1 / cnn_v2._WIDTH_CAP
_WIDTH_PER_CANDLE = 24  # contract F1 / cnn_v2._WIDTH_PER_CANDLE
_MARGIN = 12
_BODY_MAX = 12

_BACKGROUND = (17, 24, 39)
_UP, _DOWN, _DOJI = (46, 204, 113), (239, 83, 80), (200, 200, 200)


def image_dimensions(spec: dict) -> tuple[int, int]:
    """Return (width, height): width scales with N capped, height fixed."""
    spec = validate_spec(spec)
    return min(_WIDTH_CAP, _WIDTH_PER_CANDLE * spec["n_candles"]), _HEIGHT


def _utc(value: object, field: str) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
        raise ValueError(f"{field}: expected a timezone-aware UTC datetime")
    return value.astimezone(timezone.utc)


def _png(raw: bytes, width: int, height: int) -> bytes:
    """RGB8 PNG writer mirroring v1's explicit stored-block zlib encoding."""
    stream = bytearray(b"\x78\x01")
    for offset in range(0, len(raw), 65535):
        block = raw[offset:offset + 65535]
        stream.append(int(offset + len(block) == len(raw)))
        stream.extend(struct.pack("<HH", len(block), len(block) ^ 65535))
        stream.extend(block)
    stream.extend(struct.pack(">I", zlib.adler32(raw)))
    return (b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + _chunk(b"IDAT", bytes(stream)) + _chunk(b"IEND", b""))


def _consumed(candles, decision_at: datetime) -> list[Candle]:
    """Validate inputs and keep only candles consumable at decision time."""
    decision = _utc(decision_at, "decision_at")
    if not isinstance(candles, (tuple, list)):
        raise ValueError("expected a tuple/list of candles")
    previous = None
    kept = []
    for candle in candles:
        if not isinstance(candle, Candle):
            raise ValueError("expected a Candle")
        opened = _utc(candle.open_time, "open_time")
        closed = _utc(candle.close_time, "close_time")
        available = _utc(candle.available_at, "available_at")
        if (not isinstance(candle.interval, timedelta)
                or candle.interval.total_seconds() <= 0):
            raise ValueError("interval must be a positive timedelta")
        if not candle.low <= min(candle.open, candle.close) \
                <= max(candle.open, candle.close) <= candle.high:
            raise ValueError("invalid OHLC ordering")
        for field in ("open", "high", "low", "close"):
            validate_chart_price(getattr(candle, field))
        if previous is not None and opened < previous:
            raise ValueError("candles must be ordered by time")
        previous = closed
        # Causal gate: never draw a candle not completed (and made available)
        # by the decision moment. Non-compliant trailing rows are invisible.
        if closed <= decision and closed <= available <= decision:
            kept.append(candle)
    return kept


def render_candles(candles, *, spec: dict, decision_at: datetime) -> bytes:
    """Render the causal, variable-N candle-only window as an RGB8 PNG."""
    spec = validate_spec(spec)
    width, height = image_dimensions(spec)
    window = _consumed(candles, decision_at)[-spec["n_candles"]:]
    if not window:
        raise ValueError("no candle completed by decision_at")

    low = min(Fraction(c.low) for c in window)
    high = max(Fraction(c.high) for c in window)
    padding = (high - low) / 20 if high != low else Fraction(1, 1000)
    lower, upper = low - padding, high + padding
    span = upper - lower

    plot_top = _MARGIN
    plot_height = height - 2 * _MARGIN
    plot_width = width - 2 * _MARGIN
    body_half = max(1, min(_BODY_MAX, plot_width // (2 * len(window)) // 2))

    def y(price):
        row = plot_top + _nearest((upper - Fraction(price)) * plot_height / span)
        return min(max(row, plot_top), height - 1 - _MARGIN)

    rows = [bytearray(bytes(_BACKGROUND) * width) for _ in range(height)]
    for index, candle in enumerate(window):
        centre = _MARGIN + (2 * index + 1) * plot_width // (2 * len(window))
        colour = bytes(_UP if candle.close > candle.open else
                       _DOWN if candle.close < candle.open else _DOJI)
        for row in range(y(candle.high), y(candle.low) + 1):
            rows[row][centre * 3:centre * 3 + 3] = colour
        top, bottom = sorted((y(candle.open), y(candle.close)))
        left = max(_MARGIN, centre - body_half) * 3
        right = min(width - _MARGIN, centre + body_half) * 3 + 3
        for row in range(top, bottom + 1):
            rows[row][left:right] = colour * ((right - left) // 3)
    return _png(b"".join(b"\x00" + row for row in rows), width, height)
