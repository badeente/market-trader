"""Semantic-package tests: train-only z-score of the v2 EMA numeric input.

RED-by-design coverage for the semantic correction that makes the v2 EMA
numeric dense input ACTUALLY train-only z-scored, matching the input-spec
field ``normalization="train-only-zscore"`` (declared in every v2 arm spec
since Phase 1, previously carried through but NEVER APPLIED — the numeric
input fed the model raw price-scale EMA values).

Invariants proven here (small SYNTHETIC fixtures only; no real dataset,
no real research fit, no big cache builds):

* Z-score correctness: over the TRAIN eligible rows, every period's
  normalized numeric column has mean ~= 0 and (population) std ~= 1.
* No leakage: the stats are a pure function of the eligible TRAIN rows —
  differing VALIDATION rows yield BIT-IDENTICAL fitted stats and identical
  normalized train numerics.
* Deterministic: identical (candles, train rows, spec) => identical stats
  => bit-identical normalized values across independent caches/calls.
* Fail-closed: a constant EMA feature (train std == 0) RAISES ValueError —
  never a silent division by zero, never fabricated values. An empty train
  row set raises as well.
* The EMA-free arm (numeric_input_dim == 0) is UNAFFECTED: no numeric, no
  normalization, no error — even on degenerate constant candles.
* Multi-period: each EMA period is normalized INDEPENDENTLY (its own
  mean/std; the columns differ from each other).
* Frozen protection: the frozen v1 modules and the completed Serie-1
  result artifacts stay byte-identical.
* Downstream intact: fit/eval remain deterministic on the normalized
  inputs; the compact array cache normalizes identically to the legacy
  V2Cache path (bit-parity preserved) and records the stats in its
  manifest provenance.

Layering pinned here: ``numeric_input.ema_features`` and
``cnn_v2_training.v2_row_input``/``_ema_vector`` remain the RAW producers;
normalization is applied where the numeric input is packaged for the
model (``V2Cache.row`` / array-cache rebuild), per spec.

Gated with the repo's ``requires_torch`` / ``requires_cuda`` skip patterns.
"""
import hashlib
import importlib
import importlib.util
import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

requires_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="v2 training recipe requires optional Torch",
)

try:  # guarded so collection never crashes where Torch is absent
    import torch as _torch

    _HAS_CUDA = bool(_torch.cuda.is_available())
except ImportError:
    _torch = None
    _HAS_CUDA = False

requires_cuda = pytest.mark.skipif(
    not _HAS_CUDA, reason="needs a CUDA/ROCm GPU (skipped is NOT GPU proof)")


def _spec(**over):
    base = dict(n_candles=8, horizon_bars=2, ema_periods=(50,), volume=False,
                ema_init="sma", normalization="train-only-zscore",
                price_scale="window-low-high-exact-rational",
                renderer_version="v2", reduction_version="v2")
    base.update(over)
    return base


def _candles(n=100, start=Decimal("100")):
    """Synthetic wiggling closes (period-7 cycle) so EMA features vary."""
    from market_trader.domain import Candle
    epoch = datetime(2021, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        ot = epoch + timedelta(minutes=15 * i)
        ct = ot + timedelta(minutes=15)
        close = start + Decimal(i % 7)
        out.append(Candle(instrument="deuidxeur", interval=timedelta(minutes=15),
                          open_time=ot, close_time=ct, available_at=ct,
                          open=close - Decimal("0.5"), high=close + Decimal("0.5"),
                          low=close - Decimal("1"), close=close, volume=Decimal("1")))
    return tuple(out)


def _constant_candles(n=100, price=Decimal("100")):
    """Degenerate fixture: IDENTICAL closes everywhere => every EMA period
    is constant over any row set (train std == 0)."""
    from market_trader.domain import Candle
    epoch = datetime(2021, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        ot = epoch + timedelta(minutes=15 * i)
        ct = ot + timedelta(minutes=15)
        out.append(Candle(instrument="deuidxeur", interval=timedelta(minutes=15),
                          open_time=ot, close_time=ct, available_at=ct,
                          open=price - Decimal("0.5"), high=price + Decimal("0.5"),
                          low=price - Decimal("1"), close=price, volume=Decimal("1")))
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


def _cohort(candles, train_idx, val_idx):
    return _Cohort(candles, [_row_at(candles, i) for i in train_idx],
                   [_row_at(candles, i) for i in val_idx])


# Indices into _candles(100): history at candles[i] == i+1 causal candles.
# >=50 => eligible under min_history=50 (decision A shared threshold).
_ELIGIBLE_TRAIN = list(range(60, 70))   # history 61..70
_ELIGIBLE_VAL = list(range(70, 76))     # history 71..76
_ALT_VAL = list(range(76, 82))          # DIFFERENT validation rows (history 77..82)


def _mean_std(values):
    """Population mean/std (matches the normalization convention)."""
    n = len(values)
    mean = math.fsum(values) / n
    var = math.fsum((v - mean) ** 2 for v in values) / n
    return mean, math.sqrt(var)


def _numeric_columns(cache, rows_range):
    """Collect the normalized numeric vector of each requested row index."""
    return [cache.row(i)[1] for i in rows_range]


# --------------------------------------------------------------------------
# 1. Z-score correctness over the TRAIN rows
# --------------------------------------------------------------------------

@requires_torch
def test_train_numeric_is_zscored_mean_zero_std_one():
    from market_trader.cnn_v2_training import build_v2_cache
    candles = _candles(100)
    cache = build_v2_cache(_cohort(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL),
                           _spec(ema_periods=(50,)), min_history=50)
    columns = [vec[0] for vec in _numeric_columns(cache, range(cache.train_count))]
    mean, std = _mean_std(columns)
    assert mean == pytest.approx(0.0, abs=1e-9)
    assert std == pytest.approx(1.0, abs=1e-9)
    # sanity: the RAW EMA values were price-scale (NOT already ~N(0,1))
    from market_trader.cnn_v2_training import _ema_vector
    raw = [v[0] for v in (_ema_vector(candles, (50,),
                                      _row_at(candles, i).decision_at)
                          for i in _ELIGIBLE_TRAIN)]
    raw_mean, raw_std = _mean_std(raw)
    # fixture closes live near 100..107 => raw EMAs sit at PRICE SCALE and
    # their spread is a tiny fraction of the mean (nothing like N(0,1))
    assert raw_mean > 10.0
    assert raw_std < raw_mean * 0.01


@requires_torch
def test_multi_period_columns_normalized_independently():
    from market_trader.cnn_v2_training import build_v2_cache
    candles = _candles(100)
    cache = build_v2_cache(_cohort(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL),
                           _spec(ema_periods=(20, 50)), min_history=50)
    vectors = _numeric_columns(cache, range(cache.train_count))
    col20 = [v[0] for v in vectors]
    col50 = [v[1] for v in vectors]
    m20, s20 = _mean_std(col20)
    m50, s50 = _mean_std(col50)
    assert (m20, s20) == (pytest.approx(0.0, abs=1e-9),
                          pytest.approx(1.0, abs=1e-9))
    assert (m50, s50) == (pytest.approx(0.0, abs=1e-9),
                          pytest.approx(1.0, abs=1e-9))
    # independent periods => the normalized columns are NOT the same series
    assert col20 != col50
    stats = cache.numeric_zscore_stats()
    assert stats.periods == (20, 50)
    assert len(stats.means) == 2 and len(stats.stds) == 2


# --------------------------------------------------------------------------
# 2. No validation leakage
# --------------------------------------------------------------------------

@requires_torch
def test_validation_rows_do_not_leak_into_the_stats():
    from market_trader.cnn_v2_training import build_v2_cache
    candles = _candles(100)
    spec = _spec(ema_periods=(50,))
    cache_a = build_v2_cache(_cohort(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL),
                             spec, min_history=50)
    cache_b = build_v2_cache(_cohort(candles, _ELIGIBLE_TRAIN, _ALT_VAL),
                             spec, min_history=50)
    stats_a = cache_a.numeric_zscore_stats()
    stats_b = cache_b.numeric_zscore_stats()
    # DIFFERENT validation rows => BIT-IDENTICAL fitted train stats
    assert [m.hex() for m in stats_a.means] == [m.hex() for m in stats_b.means]
    assert [s.hex() for s in stats_a.stds] == [s.hex() for s in stats_b.stds]
    # ...and identical normalized TRAIN numerics across both caches
    for i in range(cache_a.train_count):
        va = cache_a.row(i)[1]
        vb = cache_b.row(i)[1]
        assert [x.hex() for x in va] == [x.hex() for x in vb]
    # sanity: the validation rows themselves DO differ (fixtures really differ)
    ja = cache_a.row(cache_a.train_count)[1]
    jb = cache_b.row(cache_b.train_count)[1]
    assert [x.hex() for x in ja] != [x.hex() for x in jb]


# --------------------------------------------------------------------------
# 3. Determinism: pure function of (candles, train rows, spec)
# --------------------------------------------------------------------------

@requires_torch
def test_normalization_is_deterministic_bit_identical():
    from market_trader.cnn_v2_training import build_v2_cache, fit_numeric_zscore
    candles = _candles(100)
    spec = _spec(ema_periods=(50,))
    cohort = _cohort(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL)
    cache1 = build_v2_cache(cohort, spec, min_history=50)
    cache2 = build_v2_cache(cohort, spec, min_history=50)
    rows1 = _numeric_columns(cache1, range(cache1.row_count))
    rows2 = _numeric_columns(cache2, range(cache2.row_count))
    assert [[x.hex() for x in v] for v in rows1] == \
           [[x.hex() for x in v] for v in rows2]
    # the fitter itself is deterministic across independent calls
    train_rows = cohort.training.train
    s1 = fit_numeric_zscore(candles, train_rows, (50,))
    s2 = fit_numeric_zscore(candles, train_rows, (50,))
    assert [m.hex() for m in s1.means] == [m.hex() for m in s2.means]
    assert [s.hex() for s in s1.stds] == [s.hex() for s in s2.stds]


# --------------------------------------------------------------------------
# 4. Fail-closed: degenerate features raise (never divide by zero)
# --------------------------------------------------------------------------

@requires_torch
def test_constant_ema_feature_raises_instead_of_dividing_by_zero():
    from market_trader.cnn_v2_training import build_v2_cache, fit_numeric_zscore
    candles = _constant_candles(100)
    # direct fitter: constant closes => train std == 0 => ValueError
    train_rows = [_row_at(candles, i) for i in _ELIGIBLE_TRAIN]
    with pytest.raises(ValueError, match="std"):
        fit_numeric_zscore(candles, train_rows, (50,))
    # and the cache path fails closed too (repeatedly, never silently raw)
    cache = build_v2_cache(_cohort(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL),
                           _spec(ema_periods=(50,)), min_history=50)
    with pytest.raises(ValueError, match="std"):
        cache.row(0)
    with pytest.raises(ValueError, match="std"):
        cache.row(0)


@requires_torch
def test_empty_train_rows_raise():
    from market_trader.cnn_v2_training import fit_numeric_zscore
    candles = _candles(100)
    with pytest.raises(ValueError):
        fit_numeric_zscore(candles, [], (50,))
    # EMA-free arm: no periods => nothing to fit => None (never an error)
    assert fit_numeric_zscore(candles, [], ()) is None


# --------------------------------------------------------------------------
# 5. EMA-free arm is unaffected
# --------------------------------------------------------------------------

@requires_torch
def test_ema_free_arm_has_no_numeric_and_no_normalization():
    from market_trader.cnn_v2 import derive_architecture
    from market_trader.cnn_v2_training import build_v2_cache
    spec = _spec(ema_periods=())
    assert derive_architecture(spec)["numeric_input_dim"] == 0
    # degenerate CONSTANT candles would break a z-score fit — the EMA-free
    # arm must never attempt one and must come through cleanly.
    cache = build_v2_cache(_cohort(_constant_candles(100), _ELIGIBLE_TRAIN,
                                   _ELIGIBLE_VAL),
                           spec, min_history=50)
    assert cache.numeric_zscore_stats() is None
    for i in range(cache.row_count):
        image_flat, numeric, target = cache.row(i)
        assert numeric == ()
        assert len(image_flat) > 0


@requires_torch
def test_unsupported_normalization_mode_is_rejected():
    from market_trader.cnn_v2_training import build_v2_cache
    candles = _candles(100)
    spec = _spec(ema_periods=(50,), normalization="leaky-all-rows-zscore")
    cache = build_v2_cache(_cohort(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL),
                           spec, min_history=50)
    with pytest.raises(ValueError, match="normalization"):
        cache.row(0)


# --------------------------------------------------------------------------
# 6. Layering: the raw producers stay raw (normalization is cache-level)
# --------------------------------------------------------------------------

@requires_torch
def test_v2_row_input_and_ema_vector_remain_raw_producers():
    from market_trader.cnn_v2_training import _ema_vector, v2_row_input
    candles = _candles(100)
    row = _row_at(candles, 70)
    _, numeric, _ = v2_row_input(row, candles, _spec(ema_periods=(50,)))
    assert list(numeric) == list(_ema_vector(candles, (50,), row.decision_at))
    # raw price-scale EMA (~fixture price level), NOT z-scored at the source
    assert numeric[0] > 10.0


# --------------------------------------------------------------------------
# 7. Downstream intact: deterministic fit/eval on the normalized inputs
# --------------------------------------------------------------------------

@requires_torch
def test_fit_and_eval_remain_deterministic_on_normalized_inputs():
    from market_trader.cnn_v2_training import (build_v2_cache, fit_v2_model,
                                              v2_evaluate)
    candles = _candles(100)
    spec = _spec(ema_periods=(50,))
    cache = build_v2_cache(_cohort(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL),
                           spec, min_history=50)
    kw = dict(seed=0, epochs=2, batch_size=4)
    m1, info1 = fit_v2_model(cache, cache.train_rows(),
                             cache.validation_rows(), spec, **kw)
    m2, info2 = fit_v2_model(cache, cache.train_rows(),
                             cache.validation_rows(), spec, **kw)
    assert {k: v.tolist() for k, v in m1.state_dict().items()} == \
           {k: v.tolist() for k, v in m2.state_dict().items()}
    assert info1 == info2
    p1 = v2_evaluate(m1, cache, cache.validation_rows(), spec, batch_size=4)
    p2 = v2_evaluate(m2, cache, cache.validation_rows(), spec, batch_size=4)
    assert p1 == p2


@requires_torch
def test_array_cache_payload_normalized_with_legacy_bit_parity(tmp_path):
    mod = importlib.import_module("market_trader.v2_array_cache")
    from market_trader.cnn_v2_training import (V2Cache, _cohort_fingerprint,
                                              fit_numeric_zscore)
    candles = _candles(100)
    spec = _spec(ema_periods=(50,))
    train = [_row_at(candles, i) for i in _ELIGIBLE_TRAIN]
    validation = [_row_at(candles, i) for i in _ELIGIBLE_VAL]
    out = tmp_path / "arr"
    result = mod.build_array_cache(_Cohort(candles, train, validation), spec,
                                   str(out), None)
    cache = mod.open_array_cache(str(out), result["identity"])
    images, numeric, targets = cache.read_batch(list(range(16)))
    assert numeric is not None and numeric.dtype == _torch.float64
    col = [float(numeric[i][0]) for i in range(cache.row_count)]
    # TRAIN slice of the payload is z-scored ...
    mean, std = _mean_std(col[:10])
    assert mean == pytest.approx(0.0, abs=1e-9)
    assert std == pytest.approx(1.0, abs=1e-9)
    # ... and the VALIDATION slice uses the SAME train stats (no re-fit):
    vmean, vstd = _mean_std(col[10:])
    assert vstd < 5.0  # not renormalized to 1 on its own rows
    # legacy V2Cache rows are BIT-identical to the array payload
    legacy = V2Cache(train + validation, candles, spec, train_count=len(train),
                     cache_key=_cohort_fingerprint(candles))
    for i in range(16):
        _, num_vec, _ = legacy.row(i)
        assert num_vec[0].hex() == float(numeric[i][0]).hex()
    # the manifest records the fitted stats (provenance / Nachweise)
    prov = result["manifest"]["provenance"]["numeric_normalization"]
    assert prov["mode"] == "train-only-zscore"
    stats = fit_numeric_zscore(candles, train, (50,))
    assert prov["stats"][0]["mean_hex"] == stats.means[0].hex()
    assert prov["stats"][0]["std_hex"] == stats.stds[0].hex()


# --------------------------------------------------------------------------
# 8. Frozen boundary: v1 modules + Serie-1 result artifacts byte-identical
# --------------------------------------------------------------------------
# Baseline captured BEFORE the semantic change (2026-12-29) in
# tests/fixtures/frozen_boundary_sha256.json. These files/artifacts are
# FROZEN and must stay byte-identical.

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "frozen_boundary_sha256.json"


def _load_baseline():
    import json
    return json.loads(_FIXTURE.read_text(encoding="utf-8"))


def test_frozen_v1_modules_are_byte_identical():
    root = Path(__file__).resolve().parents[1]
    baseline = _load_baseline()["frozen_modules"]
    assert baseline, "baseline fixture is empty"
    for name, digest in baseline.items():
        path = root / "src" / "market_trader" / name
        assert path.is_file(), f"frozen module missing: {path}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == digest, f"frozen module changed: {name}"


def test_serie1_result_artifacts_are_byte_identical():
    workspace = Path("/home/hermes/workspace")
    baseline = _load_baseline()["serie1_artifacts"]
    checked = 0
    for rel_path, digest in baseline.items():
        path = workspace / rel_path
        if not path.is_file():
            continue  # host-conditional artifact tree
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == digest, f"Serie-1 artifact changed: {rel_path}"
        checked += 1
    if checked == 0:
        pytest.skip("Serie-1 artifact tree not present on this host")


# --------------------------------------------------------------------------
# 9. Optional-GPU path (skips cleanly where no CUDA/ROCm GPU exists)
# --------------------------------------------------------------------------

@requires_cuda
def test_normalized_fit_on_cuda_is_deterministic():
    from market_trader.cnn_v2_training import build_v2_cache, fit_v2_model
    candles = _candles(100)
    spec = _spec(ema_periods=(50,))
    cache = build_v2_cache(_cohort(candles, _ELIGIBLE_TRAIN, _ELIGIBLE_VAL),
                           spec, min_history=50)
    kw = dict(seed=3, epochs=1, batch_size=4, device="cuda")
    m1, info1 = fit_v2_model(cache, cache.train_rows(),
                             cache.validation_rows(), spec, **kw)
    m2, info2 = fit_v2_model(cache, cache.train_rows(),
                             cache.validation_rows(), spec, **kw)
    assert next(m1.parameters()).device.type == "cuda"
    assert {k: v.tolist() for k, v in m1.state_dict().items()} == \
           {k: v.tolist() for k, v in m2.state_dict().items()}
    assert info1 == info2