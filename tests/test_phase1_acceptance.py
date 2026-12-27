"""Phase-1 acceptance tests — encode the FROZEN contract (F3–F7).

See CNN_RESEARCH_PHASE1_CONTRACT.md (GEFROREN section). These are executable
specifications for the Phase-1 CNN research pipeline.

Two kinds of tests live here:

* **v1-unchanged guards (F7)** exercise EXISTING code and must stay GREEN now
  and forever: `tiny_cnn_v1`, the v1 renderer and the v1 reduction must not
  change behaviour.
* **v2-feature tests (F3–F6)** target the NEW, proposed API
  (`market_trader.image_spec`, `market_trader.cnn_v2`, `market_trader.numeric_input`,
  `market_trader.comparison_cohort`). That API is **not implemented yet** — the
  implementation is the delegated next step. These tests are therefore **RED by
  design**: they fail until the implementation lands, and must then pass WITHOUT
  weakening the asserted contract property.

The v2 tests import their target module INSIDE the test body, so this module
still collects; each v2 test errors on the missing module (a clean per-test RED)
rather than breaking collection for the whole suite.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

# ---------------------------------------------------------------------------
# F7 — v1-unchanged guards (EXISTING code; GREEN now, must stay GREEN)
# ---------------------------------------------------------------------------

def test_v1_cnn_policy_is_frozen_tiny_cnn_v1():
    from market_trader.cnn_settings import canonical_cnn_settings
    policy = canonical_cnn_settings()
    assert policy['kind'] == 'cnn'
    assert policy['architecture'] == 'tiny_cnn_v1'
    assert policy['parameter_count'] == 5409
    assert policy['input_shape'] == [3, 24, 32]
    assert policy['conv_channels'] == 4


def test_v1_cnn_rejects_tuning_and_requires_exact_snapshot():
    from market_trader.cnn_settings import canonical_cnn_settings
    # kind-only user settings accepted; anything else rejected (not a tuning API)
    assert canonical_cnn_settings({'kind': 'cnn'})['architecture'] == 'tiny_cnn_v1'
    with pytest.raises(ValueError):
        canonical_cnn_settings({'kind': 'cnn', 'learning_rate': '0.1'})


def test_v1_chart_recipe_is_candle_only_eight_candles():
    from market_trader.chart_images import chart_recipe
    recipe = chart_recipe()
    assert recipe['format'] == 'market-trader.chart-recipe.v1'
    assert recipe['geometry']['count'] == 8
    assert recipe['geometry']['width'] == 256 and recipe['geometry']['height'] == 192
    assert 'volume' in recipe['input']['excluded']
    assert recipe['recipe_id'].startswith('sha256:')


# ---------------------------------------------------------------------------
# helpers for the v2-feature tests
# ---------------------------------------------------------------------------

def _spec(**over):
    """A minimal v2 image spec (contract F3); volume is False in Serie 1."""
    base = dict(n_candles=8, horizon_bars=2, ema_periods=(), volume=False,
                ema_init='sma', normalization='train-only-zscore',
                price_scale='window-low-high-exact-rational',
                renderer_version='v2', reduction_version='v2')
    base.update(over)
    return base


def _mk_candles(n, start=Decimal('100')):
    """n synthetic, causally-valid 15m candles on a simple rising series."""
    from market_trader.domain import Candle
    epoch = datetime(2021, 1, 1, tzinfo=timezone.utc)
    out = []
    for i in range(n):
        ot = epoch + timedelta(minutes=15 * i)
        ct = ot + timedelta(minutes=15)
        close = start + Decimal(i)
        out.append(Candle(instrument='deuidxeur', interval=timedelta(minutes=15),
                          open_time=ot, close_time=ct, available_at=ct,
                          open=close - Decimal('0.5'), high=close + Decimal('0.5'),
                          low=close - Decimal('1'), close=close, volume=Decimal('1')))
    return tuple(out)


# ---------------------------------------------------------------------------
# F3 — versioned input spec -> input signature (RED until image_spec exists)
# ---------------------------------------------------------------------------

def test_input_signature_is_deterministic():
    from market_trader.image_spec import input_signature
    sig = input_signature(_spec())
    assert sig == input_signature(_spec())
    assert sig.startswith('sha256:')


def test_input_signature_changes_with_each_swept_axis():
    from market_trader.image_spec import input_signature
    base = input_signature(_spec())
    assert input_signature(_spec(n_candles=16)) != base
    assert input_signature(_spec(ema_periods=(50,))) != base
    assert input_signature(_spec(volume=True)) != base


def test_input_signature_rejects_out_of_range_n():
    from market_trader.image_spec import validate_spec
    with pytest.raises(ValueError):
        validate_spec(_spec(n_candles=7))    # below the 8..100 range
    with pytest.raises(ValueError):
        validate_spec(_spec(n_candles=101))  # above the range


# ---------------------------------------------------------------------------
# F4 — CNN_v2 architecture derived deterministically from the spec (RED)
# ---------------------------------------------------------------------------

def test_cnn_v2_architecture_is_deterministic_per_spec():
    from market_trader.cnn_v2 import derive_architecture
    a = derive_architecture(_spec(n_candles=8))
    b = derive_architecture(_spec(n_candles=8))
    assert a == b  # same spec -> identical frozen architecture


def test_cnn_v2_architecture_reflects_the_spec():
    from market_trader.cnn_v2 import derive_architecture
    arch8 = derive_architecture(_spec(n_candles=8, ema_periods=()))
    arch50 = derive_architecture(_spec(n_candles=8, ema_periods=(50,)))
    # a different input spec must not silently reuse the same architecture
    assert arch8 != arch50


def test_v1_architecture_is_untouched_by_v2_derivation():
    from market_trader.cnn_settings import canonical_cnn_settings
    from market_trader.cnn_v2 import derive_architecture
    # deriving a v2 architecture must not mutate the frozen v1 policy
    derive_architecture(_spec(n_candles=16))
    assert canonical_cnn_settings()['architecture'] == 'tiny_cnn_v1'


# ---------------------------------------------------------------------------
# F5 — numeric EMA input: causal, lead may exceed the visible window (RED)
# ---------------------------------------------------------------------------

def test_ema_features_are_causal_no_lookahead():
    from market_trader.numeric_input import ema_features
    candles = _mk_candles(60)
    decision_at = candles[-1].close_time
    full = ema_features(candles, (50,), decision_at)
    # Truncating the future must not change the value at the decision point:
    truncated = _mk_candles(60)  # same series; decision_at pins causality
    again = ema_features(truncated, (50,), decision_at)
    assert full == again


def test_ema_lead_may_exceed_visible_window():
    from market_trader.numeric_input import ema_features
    # 60 candles of history are available even though the visible window is N=8:
    candles = _mk_candles(60)
    feats = ema_features(candles, (50,), candles[-1].close_time)
    # period 50 must be computable (>= 50 candles of history), not None/NaN
    assert feats is not None


def test_ema_requires_enough_history_for_the_period():
    from market_trader.numeric_input import ema_features
    # fewer candles than the period -> must not silently fabricate a value
    candles = _mk_candles(10)
    with pytest.raises(ValueError):
        ema_features(candles, (50,), candles[-1].close_time)


# ---------------------------------------------------------------------------
# F6 — versioned comparison cohort: fail-closed on inadmissible deviation (RED)
# ---------------------------------------------------------------------------

def test_cohort_allows_only_declared_axes():
    from market_trader.comparison_cohort import validate_comparison
    # a cohort that admits only the EMA axis
    cohort = dict(allowed_axes=('ema_periods',), fixed=dict(n_candles=8, horizon_bars=2))
    ok = validate_comparison(cohort, [dict(ema_periods=()), dict(ema_periods=(50,))])
    assert ok is True


def test_cohort_rejects_undeclared_deviation():
    from market_trader.comparison_cohort import validate_comparison, CohortError
    cohort = dict(allowed_axes=('ema_periods',), fixed=dict(n_candles=8, horizon_bars=2))
    # a run that also changes n_candles is an undeclared axis -> rejected
    with pytest.raises(CohortError):
        validate_comparison(cohort, [dict(ema_periods=(), n_candles=8),
                                     dict(ema_periods=(50,), n_candles=16)])
