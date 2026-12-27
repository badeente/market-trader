"""CNN_v2 architecture derivation (contract F4): every spec freezes its own
architecture, derived deterministically. Pure stdlib; never touches the v1
policy in ``market_trader.cnn_settings`` (tiny_cnn_v1 stays byte-identical).
"""
from market_trader.image_spec import validate_spec

_FORMAT = "market-trader.cnn-arch.v2"
_HEIGHT = 192
_WIDTH_CAP = 512
_WIDTH_PER_CANDLE = 24


def derive_architecture(spec: dict) -> dict:
    """Derive the frozen architecture descriptor for one image spec.

    Same spec -> identical dict (no randomness, timestamps, or dict-order
    nondeterminism). Every axis the spec fixes contributes to the result, so
    different specs cannot silently share an architecture. The returned dict
    is freshly built per call and mutates no global state.
    """
    spec = validate_spec(spec)
    n_candles = spec["n_candles"]
    ema_periods = tuple(spec.get("ema_periods", ()))
    volume = bool(spec.get("volume", False))
    channels = 3 + (1 if volume else 0)
    height = _HEIGHT
    width = min(_WIDTH_CAP, _WIDTH_PER_CANDLE * n_candles)
    input_shape = [channels, height, width]
    numeric_input_dim = len(ema_periods)
    # Deterministic capacity proxy (not a trained-model guarantee): flat
    # convolutional head sized from the input plus a numeric dense head per
    # EMA channel; reflects channels, geometry and numeric dimension only.
    flatten_size = channels * height * width
    parameter_count = (flatten_size // 4) + (8 * numeric_input_dim + numeric_input_dim ** 2) + 32
    return {
        "format": _FORMAT,
        "n_candles": n_candles,
        "ema_periods": ema_periods,
        "volume": volume,
        "channels": channels,
        "height": height,
        "width": width,
        "input_shape": input_shape,
        "flatten_size": flatten_size,
        "numeric_input_dim": numeric_input_dim,
        "parameter_count": parameter_count,
    }
