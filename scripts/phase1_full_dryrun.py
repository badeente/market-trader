"""Phase-1 FULL synthetic dry-run (contract F9).

Extends the contract-layer dry-run to the complete v2 chain on SYNTHETIC
candles — no real data, no Fits, no training recipe. Proves the whole pipeline
composes and a reload reproduces predictions:

    candles -> spec -> render_candles (v2 PNG)
            -> tensor_values (v2 CHW) -> CnnV2Model.forward -> prediction
            -> numeric EMA path (F5) -> state_dict reload parity

Runs in the ap3 Torch venv (the model needs torch):
  PYTHONPATH=src /home/hermes/workspace/.venvs/market-trader-ap3/bin/python \
      scripts/phase1_full_dryrun.py

Exit 0 = the full synthetic chain runs end to end.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import torch

from market_trader.chart_images_v2 import render_candles
from market_trader.cnn_v2 import derive_architecture
from market_trader.cnn_v2_model import CnnV2Model
from market_trader.domain import Candle
from market_trader.image_pixels_v2 import tensor_values
from market_trader.image_spec import input_signature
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
    torch.set_grad_enabled(False)
    print("=== Phase-1 FULL synthetic dry-run (render->tensor->model->predict) ===")
    candles = synth_candles(60)
    decision_at = candles[-1].close_time
    spec = dict(n_candles=8, horizon_bars=2, ema_periods=(50,), volume=False,
                ema_init="sma", normalization="train-only-zscore",
                price_scale="window-low-high-exact-rational",
                renderer_version="v2", reduction_version="v2")
    arch = derive_architecture(spec)
    c, h, w = arch["input_shape"]
    print(f"spec signature={input_signature(spec)[:23]}...  arch shape={[c, h, w]} "
          f"numeric_dim={arch['numeric_input_dim']}")

    # 1. render the causal variable-N window
    png = render_candles(candles, spec=spec, decision_at=decision_at)
    print(f"[render] PNG {len(png)} bytes (candle-only, variable N)")

    # 2. reduce to the CHW tensor and reconcile with the architecture
    flat = tensor_values(png, spec=spec)
    assert len(flat) == arch["flatten_size"], "tensor length must match flatten_size"
    image = torch.tensor(flat, dtype=torch.float32).reshape(c, h, w).unsqueeze(0)
    print(f"[tensor] CHW {tuple(image.shape)} values={len(flat)} (== flatten_size)")

    # 3. numeric EMA input (F5): the EMA value at the decision candle
    feats = ema_features(candles, (50,), decision_at)
    last_ema = next(v for v in reversed(feats[50]) if v is not None)
    numeric = torch.tensor([[float(last_ema)]], dtype=torch.float32)
    print(f"[ema]    period 50 at decision -> numeric {tuple(numeric.shape)} = {float(last_ema):.4f}")

    # 4. forward through the spec-driven model
    model = CnnV2Model(spec, seed=0)
    model.eval()
    pred = model(image, numeric)
    print(f"[model]  prediction shape={tuple(pred.shape)} value={pred.item():.6f}")

    # 5. reload parity: a fresh model + state_dict reproduces the prediction
    reloaded = CnnV2Model(spec, seed=0)
    reloaded.load_state_dict(model.state_dict())
    reloaded.eval()
    pred2 = reloaded(image, numeric)
    assert torch.allclose(pred, pred2), "reload must reproduce the prediction"
    print(f"[reload] prediction reproduced after state_dict reload: {pred2.item():.6f}")

    print("\n=== FULL DRY-RUN OK: render -> tensor -> model -> predict -> reload ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
