"""Phase-1 Input-Spec v2 (contract F3): validate and hash the frozen spec.

Pure stdlib. The spec identifies exactly the representation/features (N, EMA
rules, volume treatment, scale/layout/renderer versions); the signature is the
canonical sha256 over the versioned spec bytes.
"""
import hashlib
import json


def _positive_int(value, field):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field}: expected an int")
    if value < 1:
        raise ValueError(f"{field}: expected a positive int")
    return value


def validate_spec(spec: dict) -> dict:
    """Validate the frozen Phase-1 spec shape; return the spec unchanged.

    Required: ``n_candles`` an int in [8, 100]. Light extra checks keep the
    spec honest without over-rejecting: ``ema_periods`` must be a tuple/list
    of positive ints (empty is the 'EMA off' condition of Serie 1) and
    ``volume`` must be a bool. Unknown keys are carried through untouched.
    """
    if not isinstance(spec, dict):
        raise ValueError("spec: expected a dict")
    if "n_candles" not in spec:
        raise ValueError("n_candles: required")
    n = spec["n_candles"]
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError("n_candles: expected an int")
    if not 8 <= n <= 100:
        raise ValueError("n_candles: must be within 8..100")
    if "ema_periods" in spec:
        periods = spec["ema_periods"]
        if not isinstance(periods, (tuple, list)):
            raise ValueError("ema_periods: expected a tuple or list")
        for i, period in enumerate(periods):
            _positive_int(period, f"ema_periods[{i}]")
    if "volume" in spec and not isinstance(spec["volume"], bool):
        raise ValueError("volume: expected a bool")
    return spec


def input_signature(spec: dict) -> str:
    """Canonical input signature: 'sha256:' + hex digest of sorted compact JSON."""
    validate_spec(spec)
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"),
                           allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()
