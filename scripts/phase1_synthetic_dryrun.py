"""Phase-1 synthetic technical dry-run (contract F9).

Exercises the full current v2 contract API end-to-end on SYNTHETIC candles —
no real data, no Fits, no training. Proves the pieces compose:

    spec -> input_signature -> derive_architecture -> ema_features
         -> comparison-cohort validation (Serie-1 arms)

Prints a human-readable report. Exit code 0 = the wiring holds.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from market_trader.comparison_cohort import validate_comparison
from market_trader.cnn_v2 import derive_architecture
from market_trader.domain import Candle
from market_trader.image_spec import input_signature, validate_spec
from market_trader.numeric_input import ema_features


def synth_candles(n: int, start: Decimal = Decimal("100")) -> tuple[Candle, ...]:
    epoch = datetime(2021, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        ot = epoch + timedelta(minutes=15 * i)
        ct = ot + timedelta(minutes=15)
        close = start + Decimal(i)
        out.append(Candle(instrument="deuidxeur", interval=timedelta(minutes=15),
                          open_time=ot, close_time=ct, available_at=ct,
                          open=close - Decimal("0.5"), high=close + Decimal("0.5"),
                          low=close - Decimal("1"), close=close, volume=Decimal("1")))
    return tuple(out)


def main() -> int:
    print("=== Phase-1 synthetic dry-run (contract F9) ===")
    candles = synth_candles(60)
    decision_at = candles[-1].close_time
    print(f"synthetic candles: {len(candles)} (decision_at={decision_at.isoformat()})")

    # Serie-1 arms: candles-only vs candles + EMA(50). Fixed: N=8, horizon=2.
    arm_a = dict(n_candles=8, horizon_bars=2, ema_periods=(), volume=False,
                 ema_init="sma", normalization="train-only-zscore",
                 price_scale="window-low-high-exact-rational",
                 renderer_version="v2", reduction_version="v2")
    arm_b = dict(arm_a, ema_periods=(50,))

    sig_a, sig_b = input_signature(arm_a), input_signature(arm_b)
    print(f"\n[spec]  arm A (kerzen)      signature={sig_a[:23]}...")
    print(f"[spec]  arm B (kerzen+EMA)  signature={sig_b[:23]}...")
    assert sig_a != sig_b, "arms must have distinct input signatures"

    arch_a, arch_b = derive_architecture(arm_a), derive_architecture(arm_b)
    print(f"\n[arch]  A: shape={arch_a['input_shape']} numeric_dim={arch_a['numeric_input_dim']} params={arch_a['parameter_count']}")
    print(f"[arch]  B: shape={arch_b['input_shape']} numeric_dim={arch_b['numeric_input_dim']} params={arch_b['parameter_count']}")
    assert arch_a != arch_b, "arms must derive distinct architectures"
    assert arch_a["numeric_input_dim"] == 0 and arch_b["numeric_input_dim"] == 1

    feats = ema_features(candles, (50,), decision_at)
    series = feats[50]
    real = [v for v in series if v is not None]
    print(f"\n[ema]   period 50: {len(series)} entries, {len(real)} computed (pre-seed=None), last={real[-1]}")
    assert real, "EMA(50) must produce values with 60 causal candles"

    cohort = dict(allowed_axes=("ema_periods",), fixed=dict(n_candles=8, horizon_bars=2))
    ok = validate_comparison(cohort, [arm_a, arm_b])
    print(f"\n[cohort] Serie-1 comparison admissible (only ema axis varies): {ok}")
    assert ok is True

    print("\n=== DRY-RUN OK: spec -> signature -> architecture -> EMA -> cohort compose ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
