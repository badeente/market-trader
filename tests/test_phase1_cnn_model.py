"""Phase-1 CNN_v2 model acceptance tests (contract F4/F5, F8 #3/#7).

RED by design: target the NEW spec-driven Torch model
(`market_trader.cnn_v2_model`) which does not exist yet. Gated with the repo's
standard `requires_torch` skip-if pattern (see tests/test_neural.py) so the
non-Torch review venv skips these cleanly while the ap3 Torch venv runs them.

The v2 model must: derive its architecture deterministically from the image
spec, fuse a separate numeric EMA input (present iff the spec has EMA periods),
be reproducible after reload, and leave the frozen v1 model (image_neural)
byte-identical.
"""
import importlib.util

import pytest

requires_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="CNN_v2 model requires optional Torch",
)


def _spec(**over):
    base = dict(n_candles=8, horizon_bars=2, ema_periods=(), volume=False,
                ema_init="sma", normalization="train-only-zscore",
                price_scale="window-low-high-exact-rational",
                renderer_version="v2", reduction_version="v2")
    base.update(over)
    return base


def _image_batch(spec, b=2):
    import torch
    from market_trader.cnn_v2 import derive_architecture
    c, h, w = derive_architecture(spec)["input_shape"]
    g = torch.Generator().manual_seed(123)
    return torch.rand(b, c, h, w, generator=g, dtype=torch.float32)


def _numeric_batch(spec, b=2):
    import torch
    from market_trader.cnn_v2 import derive_architecture
    d = derive_architecture(spec)["numeric_input_dim"]
    if d == 0:
        return None
    g = torch.Generator().manual_seed(7)
    return torch.rand(b, d, generator=g, dtype=torch.float32)


@requires_torch
def test_model_builds_from_spec_with_params():
    from market_trader.cnn_v2_model import CnnV2Model
    model = CnnV2Model(_spec(n_candles=8), seed=0)
    n = sum(p.numel() for p in model.parameters())
    assert n > 0


@requires_torch
def test_model_is_deterministic_for_same_spec_and_seed():
    from market_trader.cnn_v2_model import CnnV2Model
    a = CnnV2Model(_spec(n_candles=8), seed=0)
    b = CnnV2Model(_spec(n_candles=8), seed=0)
    assert {k: v.tolist() for k, v in a.state_dict().items()} == \
           {k: v.tolist() for k, v in b.state_dict().items()}


@requires_torch
def test_forward_output_shape_is_one_prediction_per_row():
    from market_trader.cnn_v2_model import CnnV2Model
    spec = _spec(n_candles=8, ema_periods=(50,))
    model = CnnV2Model(spec, seed=0)
    out = model(_image_batch(spec, b=3), _numeric_batch(spec, b=3))
    assert out.shape == (3,) or out.shape == (3, 1)


@requires_torch
def test_numeric_input_fuses_for_ema_spec():
    from market_trader.cnn_v2_model import CnnV2Model
    spec = _spec(n_candles=8, ema_periods=(50,))  # numeric_input_dim == 1
    model = CnnV2Model(spec, seed=0)
    image = _image_batch(spec, b=2)
    import torch
    n1 = torch.zeros(2, 1)
    n2 = torch.ones(2, 1)
    o1 = model(image, n1)
    o2 = model(image, n2)
    # a real numeric head must change the prediction when EMA is present
    assert not torch.allclose(o1, o2)


@requires_torch
def test_candles_only_spec_has_no_numeric_head():
    from market_trader.cnn_v2_model import CnnV2Model
    spec = _spec(n_candles=8, ema_periods=())  # numeric_input_dim == 0
    model = CnnV2Model(spec, seed=0)
    image = _image_batch(spec, b=2)
    o_none = model(image, None)
    # with no numeric input the model must still produce a prediction
    assert o_none.shape == (2,) or o_none.shape == (2, 1)


@requires_torch
def test_architecture_reflects_the_spec():
    from market_trader.cnn_v2_model import CnnV2Model
    m8 = CnnV2Model(_spec(n_candles=8), seed=0)
    m16 = CnnV2Model(_spec(n_candles=16), seed=0)
    p8 = sum(p.numel() for p in m8.parameters())
    p16 = sum(p.numel() for p in m16.parameters())
    assert p8 != p16  # a different window must not silently reuse the architecture


@requires_torch
def test_reload_reproduces_predictions():
    from market_trader.cnn_v2_model import CnnV2Model
    import torch
    spec = _spec(n_candles=8, ema_periods=(50,))
    model = CnnV2Model(spec, seed=0)
    image = _image_batch(spec, b=2)
    numeric = _numeric_batch(spec, b=2)
    before = model(image, numeric)
    reloaded = CnnV2Model(spec, seed=0)
    reloaded.load_state_dict(model.state_dict())
    reloaded.eval()
    model.eval()
    after = reloaded(image, numeric)
    assert torch.allclose(before, after)


@requires_torch
def test_v1_model_is_untouched_by_v2():
    # the frozen AP7 CNN must remain importable and unchanged
    from market_trader.image_neural import CNNModel
    assert hasattr(CNNModel, "predict_sums")
