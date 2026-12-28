"""Phase-1 v2 training-recipe integration tests (contract F2/F5/F8, B8 metric).

GREEN against `market_trader.cnn_v2_training`. Gated with the repo's
`requires_torch` skip-if pattern (training fits need Torch; ap3 venv runs them).

Eligibility (Andreas decision A): a cohort row is usable only if it has at
least `min_history` causal candles. For a fair comparison BOTH arms are built
with the SHARED threshold (max ema_periods), so they consume the exact same
eligible rows and no arm sees a degraded/warm-up EMA. The recipe is strict
(no fallback EMA): an ineligible row that slips through raises.

These tests use a SYNTHETIC in-memory cohort — no real dataset, no real Fit.
"""
import importlib.util
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

requires_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="v2 training recipe requires optional Torch",
)

# Optional-GPU gate: the v2 recipe takes an OPTIONAL ``device`` (default
# 'cpu'). This test RUNS where a CUDA/ROCm GPU exists (the Nobara PC's RX
# 7900 XTX shows up as cuda:0 under torch+rocm) and SKIPS cleanly elsewhere.
try:  # guarded so collection never crashes where Torch is absent
    import torch as _torch

    _HAS_CUDA = bool(_torch.cuda.is_available())
except ImportError:
    _torch = None
    _HAS_CUDA = False

requires_cuda = pytest.mark.skipif(
    not _HAS_CUDA, reason="needs a CUDA/ROCm GPU")

_V2_FORMAT = "market-trader.cnn-v2-validation.v1"


def _spec(**over):
    base = dict(n_candles=8, horizon_bars=2, ema_periods=(50,), volume=False,
                ema_init="sma", normalization="train-only-zscore",
                price_scale="window-low-high-exact-rational",
                renderer_version="v2", reduction_version="v2")
    base.update(over)
    return base


def _candles(n=100, start=Decimal("100")):
    from market_trader.domain import Candle
    epoch = datetime(2021, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        ot = epoch + timedelta(minutes=15 * i)
        ct = ot + timedelta(minutes=15)
        close = start + Decimal(i % 7)  # wiggle so targets are non-constant
        out.append(Candle(instrument="deuidxeur", interval=timedelta(minutes=15),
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


def _row_at(candles, i):
    return _Row(candles[i].close_time, float((i % 5) - 2) * 0.001)


def _cohort_from(candles, train_idx, val_idx):
    return _Cohort(candles, [_row_at(candles, i) for i in train_idx],
                   [_row_at(candles, i) for i in val_idx])


# Indices into _candles(100): history at candles[i] == i+1 causal candles.
# >=50 => eligible under min_history=50 ; <50 => excluded.
_ELIGIBLE_TRAIN = list(range(60, 70))   # history 61..70
_ELIGIBLE_VAL = list(range(70, 76))     # history 71..76
_INELIGIBLE_IDX = 20                    # history 21 (< 50)


# --- v2 input building (strict; render + tensor + EMA reconcile) ---

@requires_torch
def test_v2_row_input_shapes_reconcile_with_architecture():
    from market_trader.cnn_v2 import derive_architecture
    from market_trader.cnn_v2_training import v2_row_input
    spec = _spec(n_candles=8)
    arch = derive_architecture(spec)
    candles = _candles(100)
    row = _row_at(candles, 70)  # eligible (history 71 >= 50)
    image_flat, numeric, target = v2_row_input(row, candles, spec)
    assert len(image_flat) == arch["flatten_size"]
    assert len(numeric) == arch["numeric_input_dim"]
    assert target == pytest.approx(row.target_return)


@requires_torch
def test_v2_row_input_is_strict_no_fallback_for_insufficient_history():
    from market_trader.cnn_v2_training import v2_row_input
    spec = _spec(n_candles=8, ema_periods=(50,))
    candles = _candles(100)
    row = _row_at(candles, _INELIGIBLE_IDX)  # history 21 < 50
    # strict ema_features must raise rather than fabricate a degraded EMA
    with pytest.raises(ValueError):
        v2_row_input(row, candles, spec)


# --- eligibility (Andreas decision A) ---

@requires_torch
def test_build_v2_cache_split_dimensions_when_all_eligible():
    from market_trader.cnn_v2_training import build_v2_cache
    candles = _candles(100)
    cohort = _cohort_from(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    cache = build_v2_cache(cohort, _spec(n_candles=8), min_history=50)
    assert cache.row_count == 16
    assert cache.train_count == 10
    assert cache.excluded_count == 0


@requires_torch
def test_build_v2_cache_excludes_insufficient_history_rows():
    from market_trader.cnn_v2_training import build_v2_cache
    candles = _candles(100)
    train_idx = [_INELIGIBLE_IDX] + _ELIGIBLE_TRAIN   # one row has history 21
    cohort = _cohort_from(candles, train_idx, _ELIGIBLE_VAL)
    cache = build_v2_cache(cohort, _spec(n_candles=8), min_history=50)
    assert cache.excluded_count == 1
    assert cache.row_count == 16          # 17 rows - 1 excluded
    assert cache.train_count == 10        # 11 train - 1 excluded


@requires_torch
def test_both_arms_share_the_same_eligible_rows():
    from market_trader.cnn_v2_training import build_v2_cache
    candles = _candles(100)
    cohort = _cohort_from(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    # shared threshold (max ema_periods across arms = 50) for BOTH arms
    arm_candles = build_v2_cache(cohort, _spec(n_candles=8, ema_periods=()),
                                 min_history=50)
    arm_ema = build_v2_cache(cohort, _spec(n_candles=8, ema_periods=(50,)),
                             min_history=50)
    assert arm_candles.row_count == arm_ema.row_count == 16
    # the EMA-free arm carries no numeric input; the EMA arm carries one value
    assert len(arm_candles.row(0)[1]) == 0
    assert len(arm_ema.row(0)[1]) == 1


# --- bounded fit: deterministic, runs, produces training info ---

@requires_torch
def test_fit_v2_model_is_deterministic_for_a_seed():
    from market_trader.cnn_v2_training import build_v2_cache, fit_v2_model
    candles = _candles(100)
    cohort = _cohort_from(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    cache = build_v2_cache(cohort, _spec(n_candles=8), min_history=50)
    spec = _spec(n_candles=8)
    m1, info1 = fit_v2_model(cache, cohort.training.train, cohort.training.validation,
                             spec, seed=0, epochs=2)
    m2, info2 = fit_v2_model(cache, cohort.training.train, cohort.training.validation,
                             spec, seed=0, epochs=2)
    assert {k: v.tolist() for k, v in m1.state_dict().items()} == \
           {k: v.tolist() for k, v in m2.state_dict().items()}
    assert info1["epochs_run"] >= 1


@requires_torch
def test_fit_v2_model_rejects_empty_train_split():
    from market_trader.cnn_v2_training import build_v2_cache, fit_v2_model
    candles = _candles(100)
    cohort = _cohort_from(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    cache = build_v2_cache(cohort, _spec(n_candles=8), min_history=50)
    with pytest.raises(ValueError):
        fit_v2_model(cache, [], cohort.training.validation, _spec(n_candles=8),
                     seed=0, epochs=1)


# --- validation evaluation: MSE is the primary metric (B8) ---

@requires_torch
def test_v2_metrics_reports_validation_mse_as_primary():
    from market_trader.cnn_v2_training import v2_metrics
    points = [dict(predicted=0.01, actual=0.02), dict(predicted=-0.01, actual=0.0),
              dict(predicted=0.0, actual=0.01)]
    m = v2_metrics(points)
    assert m["row_count"] == 3
    assert "validation_mse" in m  # primary selection metric (B8)
    assert "zero_return_mse" in m  # separate diagnostic, never folded in


# --- sealed report binds the spec signature ---

@requires_torch
def test_v2_report_binds_spec_signature_and_records_architecture():
    from market_trader.cnn_v2_training import build_v2_cnn_report
    from market_trader.image_spec import input_signature
    candles = _candles(100)
    cohort = _cohort_from(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    spec = _spec(n_candles=8)
    report = build_v2_cnn_report(cohort, spec, seed=0, epochs=2)
    assert report["format"] == _V2_FORMAT
    assert report["spec_signature"] == input_signature(spec)
    assert "validation_mse" in report["validation"]
    assert report["model"]["architecture"]


@requires_torch
def test_v1_training_path_is_untouched():
    from market_trader.image_neural import cnn_report  # noqa: F401
    from market_trader.image_neural_seeded import seeded_cnn_report  # noqa: F401
    assert True
# --- memory-bounded behaviour: lazy cache, mini-batch fit, batched eval ---

@requires_torch
def test_build_v2_cache_is_lazy_no_eager_rendering(monkeypatch):
    """Counts must be known WITHOUT rendering: build_v2_cache must not
    eagerly render/materialize the cohort."""
    import market_trader.cnn_v2_training as mod
    candles = _candles(100)
    cohort = _cohort_from(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    renders = {"count": 0}
    real_render = mod.render_candles

    def spy(*args, **kwargs):
        renders["count"] += 1
        return real_render(*args, **kwargs)

    monkeypatch.setattr(mod, "render_candles", spy)
    cache = mod.build_v2_cache(cohort, _spec(n_candles=8), min_history=50)
    # eligibility filtering + counts happen with ZERO renders
    assert renders["count"] == 0
    assert cache.row_count == 16
    assert cache.train_count == 10
    assert cache.excluded_count == 0
    # row(i) renders exactly ONE row on demand
    image_flat, numeric, target = cache.row(0)
    assert renders["count"] == 1
    assert len(image_flat) > 0 and len(numeric) == 1
    # repeated access re-renders (no unbounded retention); still one at a time
    cache.row(1)
    assert renders["count"] == 2


@requires_torch
def test_fit_v2_model_minibatch_determinism_with_explicit_batch_size():
    from market_trader.cnn_v2_training import build_v2_cache, fit_v2_model
    candles = _candles(100)
    cohort = _cohort_from(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    cache = build_v2_cache(cohort, _spec(n_candles=8), min_history=50)
    spec = _spec(n_candles=8)
    kw = dict(seed=7, epochs=3, batch_size=4)
    m1, info1 = fit_v2_model(cache, cohort.training.train,
                             cohort.training.validation, spec, **kw)
    m2, info2 = fit_v2_model(cache, cohort.training.train,
                             cohort.training.validation, spec, **kw)
    assert {k: v.tolist() for k, v in m1.state_dict().items()} == \
           {k: v.tolist() for k, v in m2.state_dict().items()}
    assert info1 == info2
    assert info1["batch_size"] == 4
    assert info1["batches_per_epoch"] == 3  # ceil(10 / 4)
    assert info1["epochs_run"] >= 1


@requires_torch
def test_fit_v2_model_accepts_batch_sizes_and_rejects_invalid():
    from market_trader.cnn_v2_training import build_v2_cache, fit_v2_model, \
        v2_evaluate
    candles = _candles(100)
    cohort = _cohort_from(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    cache = build_v2_cache(cohort, _spec(n_candles=8), min_history=50)
    spec = _spec(n_candles=8)
    for bs in (4, 16):
        model, info = fit_v2_model(cache, cohort.training.train,
                                   cohort.training.validation, spec,
                                   seed=0, epochs=1, batch_size=bs)
        assert info["batch_size"] == bs
        points = v2_evaluate(model, cache, cohort.training.validation, spec,
                             batch_size=bs)
        assert len(points) == 6
        assert [p["actual"] for p in points] == \
            [float(r.target_return) for r in cohort.training.validation]
    for bad in (0, -1, 2.5, "8"):
        with pytest.raises(ValueError):
            fit_v2_model(cache, cohort.training.train,
                         cohort.training.validation, spec,
                         seed=0, epochs=1, batch_size=bad)
        with pytest.raises(ValueError):
            model, _ = fit_v2_model(cache, cohort.training.train,
                                    cohort.training.validation, spec,
                                    seed=0, epochs=1)
            v2_evaluate(model, cache, cohort.training.validation, spec,
                        batch_size=bad)


@requires_torch
def test_build_v2_cnn_report_forwards_batch_size_and_reuses_cache():
    from market_trader.cnn_v2_training import build_v2_cache, \
        build_v2_cnn_report
    candles = _candles(100)
    cohort = _cohort_from(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    spec = _spec(n_candles=8)
    cache = build_v2_cache(cohort, spec, min_history=50)
    report = build_v2_cnn_report(cohort, spec, seed=0, epochs=2,
                                 batch_size=4, cache=cache)
    assert report["training"]["batch_size"] == 4
    assert report["validation"]["row_count"] == 6
    # cache reuse across seeds: same cached object, different seed -> report
    report2 = build_v2_cnn_report(cohort, spec, seed=1, epochs=2,
                                  batch_size=4, cache=cache)
    assert report["report_id"] != report2["report_id"]
    with pytest.raises(ValueError):
        build_v2_cnn_report(cohort, spec, seed=0, epochs=1, batch_size=0)


@requires_torch
def test_report_fits_on_eligible_rows_when_some_are_ineligible():
    """Regression (real-cohort bug): build_v2_cnn_report must fit on the
    ELIGIBLE cache rows, not the full cohort. Eligibility (decision A) drops
    ineligible rows; passing the full cohort.training.train used to mismatch
    the cache's eligibility-filtered counts and crash on a real cohort."""
    from market_trader.cnn_v2_training import build_v2_cnn_report
    candles = _candles(100)
    train_idx = [_INELIGIBLE_IDX] + _ELIGIBLE_TRAIN   # 11 train, 1 ineligible
    cohort = _cohort_from(candles, train_idx, _ELIGIBLE_VAL)  # 6 val eligible
    spec = _spec(n_candles=8)
    report = build_v2_cnn_report(cohort, spec, seed=0, epochs=2, min_history=50)
    # the ineligible train row is excluded; the fit used the eligible cache
    assert report["cohort"]["excluded"] == 1
    assert report["cohort"]["train"] == 10
    assert report["cohort"]["validation"] == 6
    assert report["validation"]["row_count"] == 6
    assert "validation_mse" in report["validation"]


# --- optional GPU/device support (skips cleanly on CPU-only machines) ---

@requires_cuda
def test_fit_v2_model_on_cuda_is_device_and_deterministic():
    """The recipe's OPTIONAL ``device`` moves model + batch tensors onto a
    CUDA/ROCm device; same seed stays deterministic there too."""
    from market_trader.cnn_v2_training import build_v2_cache, fit_v2_model
    candles = _candles(100)
    cohort = _cohort_from(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    cache = build_v2_cache(cohort, _spec(n_candles=8), min_history=50)
    spec = _spec(n_candles=8)
    m1, info1 = fit_v2_model(cache, cohort.training.train,
                             cohort.training.validation, spec, seed=3, epochs=2,
                             batch_size=4, device="cuda")
    # the fitted model itself lives on the GPU
    assert next(m1.parameters()).device.type == "cuda"
    # determinism: same device+seed+epochs+batch_size -> identical params
    m2, info2 = fit_v2_model(cache, cohort.training.train,
                             cohort.training.validation, spec, seed=3, epochs=2,
                             batch_size=4, device="cuda")
    assert {k: v.tolist() for k, v in m1.state_dict().items()} == \
           {k: v.tolist() for k, v in m2.state_dict().items()}
    assert info1 == info2
    assert info1["epochs_run"] >= 1
