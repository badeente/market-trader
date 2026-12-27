"""Phase-1 v2 image-pipeline acceptance tests (contract F1 layout, F8 #5).

RED by design: target the NEW v2 renderer/reduction modules
(`market_trader.chart_images_v2`, `market_trader.image_pixels_v2`) which do not
exist yet. They must render VARIABLE-N candle-only images (stdlib PNG, like v1)
whose geometry follows the derived architecture, and reduce to the fixed tensor
shape — deterministically, causally, and without touching v1.

Geometry contract (F1 / cnn_v2): width = min(512, 24 * n_candles), height = 192,
candle-only RGB (3 channels; volume is a separate optional channel, off in
Serie 1). The preview PNG and the consumed tensor must reconcile.
"""
import struct
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from market_trader.cnn_v2 import derive_architecture
from market_trader.domain import Candle

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _spec(**over):
    base = dict(n_candles=8, horizon_bars=2, ema_periods=(), volume=False,
                ema_init="sma", normalization="train-only-zscore",
                price_scale="window-low-high-exact-rational",
                renderer_version="v2", reduction_version="v2")
    base.update(over)
    return base


def _mk_candles(n, start=Decimal("100"), mode="normal"):
    """mode: 'normal' | 'doji' (open==close) | 'wide' (large high-low range)."""
    epoch = datetime(2021, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        ot = epoch + timedelta(minutes=15 * i)
        ct = ot + timedelta(minutes=15)
        close = start + Decimal(i)
        if mode == "doji":
            o, h, l = close, close + Decimal("1"), close - Decimal("1")
        elif mode == "wide":
            o, h, l = close - Decimal("10"), close + Decimal("10"), close - Decimal("12")
        else:
            o, h, l = close - Decimal("0.5"), close + Decimal("0.5"), close - Decimal("1")
        out.append(Candle(instrument="deuidxeur", interval=timedelta(minutes=15),
                          open_time=ot, close_time=ct, available_at=ct,
                          open=o, high=h, low=l, close=close, volume=Decimal("1")))
    return tuple(out)


def _png_size(png: bytes):
    """Parse (width, height) from the PNG IHDR chunk."""
    assert png[:8] == _PNG_MAGIC, "not a PNG"
    width, height = struct.unpack(">II", png[16:24])
    return width, height


# --- geometry / validity (RED until chart_images_v2 exists) ---

def test_render_returns_valid_png():
    from market_trader.chart_images_v2 import render_candles
    candles = _mk_candles(8)
    png = render_candles(candles, spec=_spec(n_candles=8),
                         decision_at=candles[-1].close_time)
    assert png.startswith(_PNG_MAGIC)
    _png_size(png)  # must be parseable


def test_render_geometry_matches_the_png_header():
    from market_trader.chart_images_v2 import render_candles, image_dimensions
    spec = _spec(n_candles=16)
    candles = _mk_candles(16)
    assert image_dimensions(spec) == (min(512, 24 * 16), 192)
    png = render_candles(candles, spec=spec, decision_at=candles[-1].close_time)
    assert _png_size(png) == image_dimensions(spec)  # header agrees with spec


def test_render_width_scales_with_n_height_is_fixed():
    from market_trader.chart_images_v2 import image_dimensions
    w8, h8 = image_dimensions(_spec(n_candles=8))
    w32, h32 = image_dimensions(_spec(n_candles=32))
    assert w32 > w8
    assert h8 == h32 == 192


def test_render_is_deterministic():
    from market_trader.chart_images_v2 import render_candles
    a = render_candles(_mk_candles(8), spec=_spec(n_candles=8),
                       decision_at=_mk_candles(8)[-1].close_time)
    b = render_candles(_mk_candles(8), spec=_spec(n_candles=8),
                       decision_at=_mk_candles(8)[-1].close_time)
    assert a == b


def test_render_is_causal_future_candles_do_not_change_image():
    from market_trader.chart_images_v2 import render_candles
    candles = _mk_candles(20)
    # Decision point just after candle 11 completes: candles 0..11 are visible,
    # 12..19 are in the future and must not influence the image.
    decision_at = candles[11].close_time + timedelta(minutes=1)
    spec = _spec(n_candles=8)
    prefix = render_candles(candles[:12], spec=spec, decision_at=decision_at)
    full = render_candles(candles, spec=spec, decision_at=decision_at)
    assert prefix == full  # future candles excluded by decision_at


def test_render_handles_extreme_candles():
    from market_trader.chart_images_v2 import render_candles
    for mode in ("doji", "wide"):
        candles = _mk_candles(8, mode=mode)
        png = render_candles(candles, spec=_spec(n_candles=8),
                             decision_at=candles[-1].close_time)
        assert png.startswith(_PNG_MAGIC)


# --- tensor reduction reconciles with the derived architecture (RED) ---

def test_tensor_shape_matches_derived_architecture():
    from market_trader.chart_images_v2 import render_candles
    from market_trader.image_pixels_v2 import tensor_shape, tensor_values
    spec = _spec(n_candles=8)
    candles = _mk_candles(8)
    png = render_candles(candles, spec=spec, decision_at=candles[-1].close_time)
    arch = derive_architecture(spec)
    assert tensor_shape(spec) == tuple(arch["input_shape"])
    vals = tensor_values(png, spec=spec)
    assert len(vals) == arch["flatten_size"]


def test_v1_recipe_is_not_modified_by_v2_rendering():
    from market_trader import chart_images as v1
    from market_trader.chart_images_v2 import render_candles  # noqa: F401
    assert v1.chart_recipe()["geometry"]["count"] == 8
