"""Phase-1 v2 training-recipe integration tests (contract F2/F8, B8 metric).

RED by design: target the NEW `market_trader.cnn_v2_training` module, which
binds the v2 spec-driven model to the cohort/target/split infrastructure so a
Serie-1 ablation run can be produced. Gated with the repo's `requires_torch`
skip-if pattern (training fits need Torch; the ap3 venv runs them).

These tests use a SYNTHETIC in-memory cohort — no real dataset, no real Fit.
They prove the recipe composes: v2 inputs (render+tensor+EMA) -> bounded fit ->
validation-MSE evaluation (primary metric, B8) -> sealed report binding the
spec signature. The frozen v1 path and the 2025 test holdout stay untouched.
"""
import importlib.util
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

requires_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="v2 training recipe requires optional Torch",
)

_V2_FORMAT = "market-trader.cnn-v2-validation.v1"


def _spec(**over):
    base = dict(n_candles=8, horizon_bars=2, ema_periods=(50,), volume=False,
                ema_init="sma", normalization="train-only-zscore",
                price_scale="window-low-high-exact-rational",
                renderer_version="v2", reduction_version="v2")
    base.update(over)
    return base


def _candles(n=80, start=Decimal("100")):
    from market_trader.domain import Candle
    epoch = datetime(2021, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        ot = epoch + timedelta(minutes=15 * i)
        ct = ot + timedelta(minutes=15)
        close = start + Decimal(i % 7)  # wiggle so targets are non-constant
        out.append(Candle(
            instrument="deuidxeur", interval=timedelta(minutes=15),
            open_time=ot, close_time=ct, available_at=ct,
            open=close - Decimal("0.5"), high=close + Decimal("0.5"),
            low=close - Decimal("1"), close=close, volume=Decimal("1")))
    return tuple(out)


class _Row:
    def __init__(self, decision_at, target_return):
        self.decision_at = decision_at
        self.target_return = target_return


class _Split:
    def __init__(self, train, validation):
        self.train = list(train)
        self.validation = list(validation)


class _Cohort:
    """Minimal duck-typed cohort: .data.candles + .training.train/.validation."""
    def __init__(self, candles, train, validation):
        self.data = type("D", (), {"candles": candles})()
        self.training = _Split(train, validation)


def _synthetic_cohort(n_train=10, n_val=6):
    candles = _candles(80)
    rows = []
    for i in range(n_train + n_val):
        decision_at = candles[20 + i].close_time
        # deterministic non-constant synthetic target (forward-return proxy)
        target = float((i % 5) - 2) * 0.001
        rows.append(_Row(decision_at, target))
    return _Cohort(candles, rows[:n_train], rows[n_train:])


# --- v2 input building (stdlib; render + tensor + EMA reconcile) ---

@requires_torch
def test_v2_row_input_shapes_reconcile_with_architecture():
    from market_trader.cnn_v2 import derive_architecture
    from market_trader.cnn_v2_training import v2_row_input
    spec = _spec(n_candles=8)
    arch = derive_architecture(spec)
    candles = _candles(80)
    row = _Row(candles[-1].close_time, 0.002)
    image_flat, numeric, target = v2_row_input(row, candles, spec)
    assert len(image_flat) == arch["flatten_size"]
    assert len(numeric) == arch["numeric_input_dim"]
    assert target == pytest.approx(0.002)


@requires_torch
def test_build_v2_cache_split_dimensions():
    from market_trader.cnn_v2_training import build_v2_cache
    cohort = _synthetic_cohort(n_train=10, n_val=6)
    cache = build_v2_cache(cohort, _spec(n_candles=8))
    assert cache.row_count == 16
    assert cache.train_count == 10
    image_flat, numeric, target = cache.row(0)
    assert len(image_flat) > 0 and isinstance(target, float)


# --- bounded fit: deterministic, runs, produces training info ---

@requires_torch
def test_fit_v2_model_is_deterministic_for_a_seed():
    from market_trader.cnn_v2_training import build_v2_cache, fit_v2_model
    cohort = _synthetic_cohort(n_train=10, n_val=6)
    cache = build_v2_cache(cohort, _spec(n_candles=8))
    spec = _spec(n_candles=8)
    m1, info1 = fit_v2_model(cache, cohort.training.train, cohort.training.validation,
                             spec, seed=0, epochs=2)
    m2, info2 = fit_v2_model(cache, cohort.training.train, cohort.training.validation,
                             spec, seed=0, epochs=2)
    assert {k: v.tolist() for k, v in m1.state_dict().items()} == \
           {k: v.tolist() for k, v in m2.state_dict().items()}
    assert info1["epochs_run"] >= 1


@requires_torch
def test_fit_v2_model_rejects_unbounded_or_empty_input():
    from market_trader.cnn_v2_training import build_v2_cache, fit_v2_model
    cohort = _synthetic_cohort(n_train=10, n_val=6)
    cache = build_v2_cache(cohort, _spec(n_candles=8))
    with pytest.raises(ValueError):
        fit_v2_model(cache, [], cohort.training.validation, _spec(n_candles=8),
                     seed=0, epochs=1)  # empty train split


# --- validation evaluation: MSE is the primary metric (B8) ---

@requires_torch
def test_v2_metrics_reports_validation_mse_as_primary():
    from market_trader.cnn_v2_training import v2_metrics
    points = [dict(predicted=0.01, actual=0.02), dict(predicted=-0.01, actual=0.0),
              dict(predicted=0.0, actual=0.01)]
    m = v2_metrics(points)
    assert m["row_count"] == 3
    assert "validation_mse" in m  # primary selection metric (B8)
    # diagnostics are reported separately, not folded into the primary metric
    assert "zero_return_mse" in m


# --- sealed report binds the spec signature + survives reload validation ---

@requires_torch
def test_v2_report_binds_spec_signature_and_roundtrips():
    from market_trader.cnn_v2_training import build_v2_cnn_report
    from market_trader.image_spec import input_signature
    cohort = _synthetic_cohort(n_train=10, n_val=6)
    spec = _spec(n_candles=8)
    report = build_v2_cnn_report(cohort, spec, seed=0, epochs=2)
    assert report["format"] == _V2_FORMAT
    assert report["spec_signature"] == input_signature(spec)
    assert "validation_mse" in report["validation"]
    assert report["model"]["architecture"]  # architecture recorded


@requires_torch
def test_v1_training_path_is_untouched():
    # the frozen v1 report/fit entrypoints must remain importable + unchanged
    from market_trader.image_neural import cnn_report  # noqa: F401
    from market_trader.image_neural_seeded import seeded_cnn_report  # noqa: F401
    assert True
