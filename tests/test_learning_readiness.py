"""LEARN-1 learning-readiness harness tests (CNN_LEARNING_READINESS_PLAN.md).

SYNTHETIC, CPU-ONLY fixtures throughout: tiny hand-built candle series and
rows, throwaway models, SMALL own step limits. NOTHING here is a real fit,
epoch, GPU measurement, RAM measurement or learning proof — those stages are
separately commissioned later. Tests are labelled accordingly and a passing
test never claims more than the synthetic behaviour it exercised.

Coverage map (LEARN-1D):
* raw/tensor provenance + bit-parity with the existing batch path
* expected image invariance (common price transform) vs a REAL geometry change
* the two separate artificial branch probes + zero-grad quantification
* stale/wrong-source cache rejection; missing checkpoint -> honestly UNTRAINED
* no changed targets / validation leaks via perturbation
* reproducible selection; contradictory duplicates; inconclusive paths
* zero-variance / non-finite baselines; one-step update equivalence
* real parameter change vs a frozen optimizer; 200-update stop cap
* both synthetic positive-control signal paths + known-weights algebraic control
* curve machinery: same-checkpoint train/val, explicit best-restore,
  constant baseline TRAIN-only, observer default None behavior-neutral,
  callback error propagation, no curves invented from historical finals
* CLI/supervisor: required args, no implicit 'all', missing source, wrong
  cache, caps, own-child lifecycle + partial report on kill, output budget,
  no auto-retries, technical error/cap-abort -> nonzero + partial evidence
* report separation: execution_status / learning_readiness_passed /
  inconclusive; a measured negative finding may exit 0 but NEVER auto-unlocks
  the EMA ablation; missing evidence is not 'passed'.
"""
import importlib
import importlib.util
import json
import math
import subprocess
import sys
import zlib
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "serie1_learning_readiness.py"

requires_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="learning-readiness harness requires optional Torch",
)

try:  # guarded so collection never crashes where Torch is absent
    import torch as _torch_cuda_probe

    _HAS_CUDA = bool(_torch_cuda_probe.cuda.is_available())
except ImportError:
    _HAS_CUDA = False

requires_cuda = pytest.mark.skipif(
    not _HAS_CUDA, reason="needs a CUDA GPU (skipped is NOT GPU proof)")



def _lr():
    return importlib.import_module("market_trader.learning_readiness")


def _script_module():
    spec = importlib.util.spec_from_file_location(
        "serie1_learning_readiness_under_test", str(SCRIPT_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_cli(*args, expect_fail=True):
    cmd = [sys.executable, str(SCRIPT_PATH), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                          cwd=str(REPO_ROOT),
                          env={"PYTHONPATH": str(REPO_ROOT / "src"),
                               "PATH": "/usr/bin:/bin"})
    return proc


# --------------------------------------------------------------------------
# Tiny synthetic fixtures (mirrored from the existing v2 test style)
# --------------------------------------------------------------------------

SPEC_BASE = dict(n_candles=8, horizon_bars=2, volume=False,
                 ema_init="sma", normalization="train-only-zscore",
                 price_scale="window-low-high-exact-rational",
                 renderer_version="v2", reduction_version="v2")
SPEC_EMA50 = {**SPEC_BASE, "ema_periods": (50,)}


def _utc(minutes):
    return datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)


def _candles(n=90, start=Decimal("100")):
    from market_trader.domain import Candle
    out = []
    for i in range(n):
        ot = _utc(15 * i)
        ct = ot + timedelta(minutes=15)
        close = start + Decimal(i % 7)
        out.append(Candle(instrument="deuidxeur", interval=timedelta(minutes=15),
                          open_time=ot, close_time=ct, available_at=ct,
                          open=close - Decimal("0.5"), high=close + Decimal("0.5"),
                          low=close - Decimal("1"), close=close,
                          volume=Decimal("1")))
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


class _Bundle:
    """Minimal duck-typed source bundle (performance_probe.SourceBundle shape)."""

    def __init__(self, candles, train, validation):
        self.candles = candles
        self.train = train
        self.validation = validation


def _rows_at(candles, indices, target_fn=None):
    fn = target_fn or (lambda i: float((i % 5) - 2) * 0.001)
    return [_Row(candles[i].close_time, fn(i)) for i in indices]


def _v2_cache(candles, train_rows, val_rows, spec=None):
    from market_trader.cnn_v2_training import V2Cache
    spec = spec or SPEC_EMA50
    return V2Cache(list(train_rows) + list(val_rows), candles, spec,
                   train_count=len(train_rows))


def _build_array_cache(tmp_path, candles, train_rows, val_rows, name="cache",
                       spec=None):
    from market_trader.v2_array_cache import build_array_cache
    spec = spec or SPEC_EMA50
    src = _Cohort(candles, train_rows, val_rows)
    return build_array_cache(src, spec, str(tmp_path / name), None,
                             min_history=50)


# --------------------------------------------------------------------------
# 1. Selection + provenance (LEARN-1A)
# --------------------------------------------------------------------------

@requires_torch
def test_selection_ids_bind_decision_time_and_target_bits():
    lr = _lr()
    candles = _candles()
    r1 = _Row(candles[60].close_time, 0.001)
    r2 = _Row(candles[60].close_time, -0.002)   # same moment, other target
    id1 = lr.selection_id(r1.decision_at, r1.target_return)
    id2 = lr.selection_id(r2.decision_at, r2.target_return)
    assert id1 != id2
    assert id1 == lr.selection_id(r1.decision_at, 0.001)  # reproducible


@requires_torch
def test_trace_selection_is_reproducible_and_excludes_ineligible_rows():
    lr = _lr()
    candles = _candles(90)
    # rows at index 20 are INELIGIBLE (21 causal candles < 50) — boundary case
    train = _rows_at(candles, list(range(20, 21)) + list(range(49, 76)))
    val = _rows_at(candles, range(76, 80))
    spec = SPEC_EMA50
    m1 = lr.select_trace_samples(candles, train, count=16, min_history=50,
                                 spec=spec)
    m2 = lr.select_trace_samples(candles, train, count=16, min_history=50,
                                 spec=spec)
    assert m1 == m2                                   # reproducible
    assert len(m1["samples"]) == 16
    assert m1["excluded_ineligible"] == 1             # boundary row dropped
    assert m1["min_history"] == 50
    ids = [s["source_id"] for s in m1["samples"]]
    assert len(set(ids)) == 16                        # stable per-row ids
    for s in m1["samples"]:
        assert s["split"] == "train"                  # never validation rows


@requires_torch
def test_trace_example_records_raw_tensor_and_model_provenance():
    lr = _lr()
    candles = _candles(90)
    train = _rows_at(candles, range(49, 76))
    row = train[0]
    stats = lr.fit_reference_stats(candles, train, SPEC_EMA50)
    model, model_record = lr.resolve_model_state(None, SPEC_EMA50, seed=0)
    trace = lr.trace_example(row, candles, SPEC_EMA50, stats, model,
                             device="cpu")
    # raw provenance: rendered image values, raw EMA, TRAIN stats manifest
    assert len(trace["image_flat_raw"]) == 3 * 192 * 192
    assert all(isinstance(v, int) and 0 <= v <= 255 for v in trace["image_flat_raw"])
    assert trace["raw_ema"] == pytest.approx((float(trace["raw_ema"][0]),))
    assert trace["normalization"]["stats"][0]["period"] == 50
    # tensor provenance: bit-parity with the EXISTING batch path (tolerance 0.0)
    import torch
    from market_trader.cnn_v2_training import _batch_tensors
    cache = _v2_cache(candles, train, _rows_at(candles, range(76, 80)))
    idx = cache._rows.index(row)
    x_ref, n_ref, y_ref, _ = _batch_tensors(cache, [idx], SPEC_EMA50,
                                            device="cpu")
    assert torch.equal(trace["tensor_image"], x_ref)
    assert torch.equal(trace["tensor_numeric"], n_ref)
    assert torch.equal(trace["tensor_target"], y_ref)
    # fixed-model prediction + honest model state marking
    assert math.isfinite(trace["prediction"])
    assert model_record["trained"] is False
    assert model_record["state"] == "untrained_seed0_init"
    assert trace["model_state"]["state"] == "untrained_seed0_init"
    # reproducible: same inputs -> identical trace payloads
    trace2 = lr.trace_example(row, candles, SPEC_EMA50, stats, model,
                              device="cpu")
    assert trace2["image_flat_raw"] == trace["image_flat_raw"]
    assert trace2["prediction"] == trace["prediction"]


# --------------------------------------------------------------------------
# 2. Invariance vs real change + branch probes (LEARN-1A)
# --------------------------------------------------------------------------

@requires_torch
def test_common_price_transform_leaves_window_relative_image_unchanged():
    lr = _lr()
    candles = _candles(90)
    train = _rows_at(candles, range(49, 76))
    row = train[3]
    stats = lr.fit_reference_stats(candles, train, SPEC_EMA50)
    base = lr.preprocess_row(row, candles, SPEC_EMA50, stats)
    scaled = tuple(_scale_candle(c, Decimal(2)) for c in candles)
    inv = lr.invariance_control(row, candles, scaled, SPEC_EMA50, stats)
    assert inv["image_identical"] is True
    assert inv["image_max_abs_diff"] == 0.0
    # the numeric input is NOT assumed invariant: fixed global TRAIN stats
    # mean the z-scored EMA still changes under the transform.
    assert inv["numeric_changed"] is True
    assert inv["quantization_note"]
    assert "whole-model" in inv["note"]


def _scale_candle(candle, factor):
    from market_trader.domain import Candle
    return Candle(instrument=candle.instrument, interval=candle.interval,
                  open_time=candle.open_time, close_time=candle.close_time,
                  available_at=candle.available_at,
                  open=candle.open * factor, high=candle.high * factor,
                  low=candle.low * factor, close=candle.close * factor,
                  volume=candle.volume)


@requires_torch
def test_ohlc_change_in_window_actually_changes_image_geometry_via_real_path():
    lr = _lr()
    candles = _candles(90)
    train = _rows_at(candles, range(49, 76))
    row = train[5]
    stats = lr.fit_reference_stats(candles, train, SPEC_EMA50)
    base = lr.preprocess_row(row, candles, SPEC_EMA50, stats)
    changed_series, changed_index = lr.perturb_visible_window(row, candles,
                                                              delta=Decimal("0.25"))
    modified = lr.preprocess_row(row, changed_series, SPEC_EMA50, stats)
    cmp = lr.compare_preprocessed(base, modified)
    assert cmp["image_tensor_changed"] is True
    assert cmp["image_max_abs_diff"] > 0.0
    assert cmp["changed_image_elements"] > 0
    # native EMA recompute is reported SEPARATELY, never sold as an isolated
    # image intervention; the image change is geometrically proven above.
    assert cmp["native_ema_recompute_reported_separately"] is True
    assert cmp["raw_ema_changed"] is True
    # physically valid OHLC at the changed candle
    c = changed_series[changed_index]
    assert c.low <= min(c.open, c.close) <= max(c.open, c.close) <= c.high


@requires_torch
def test_perturbation_uses_isolated_copy_without_mutating_source_or_targets():
    lr = _lr()
    candles = _candles(90)
    train = _rows_at(candles, range(49, 76))
    row = train[5]
    before_target = row.target_return
    changed_series, changed_index = lr.perturb_visible_window(
        row, candles, delta=Decimal("0.25"))
    assert changed_series is not candles
    assert candles == _candles(90)                    # original untouched
    diffs = [i for i in range(len(candles))
             if changed_series[i] != candles[i]]
    assert len(diffs) == 1                            # exactly one candle differs
    assert diffs[0] == changed_index
    assert row.target_return == before_target         # targets never changed
    # no future data: the changed candle is completed by decision_at
    changed_candle = changed_series[changed_index]
    assert changed_candle.close_time <= row.decision_at
    # the change is inside the VISIBLE window (last n_candles before decision)
    from market_trader.chart_images_v2 import _consumed
    window = _consumed(candles, row.decision_at)[-8:]
    assert any(c.open_time == changed_candle.open_time for c in window)


@requires_torch
def test_branch_probes_are_isolated_and_marked_artificial():
    lr = _lr()
    import torch
    candles = _candles(90)
    train = _rows_at(candles, range(49, 76))
    row = train[5]
    stats = lr.fit_reference_stats(candles, train, SPEC_EMA50)
    model, _ = lr.resolve_model_state(None, SPEC_EMA50, seed=0)
    base = lr.preprocess_row(row, candles, SPEC_EMA50, stats)
    changed_series, _ = lr.perturb_visible_window(row, candles,
                                                  delta=Decimal("0.25"))
    modified = lr.preprocess_row(row, changed_series, SPEC_EMA50, stats)
    probes = lr.branch_probes(model, base, modified, device="cpu")
    assert probes["numeric_probe"]["kind"] == "artificial_branch_probe"
    assert probes["image_probe"]["kind"] == "artificial_branch_probe"
    # image fixed / EMA-numeric changed:
    np_ = probes["numeric_probe"]
    assert np_["image_tensor_identical"] is True
    assert np_["numeric_tensor_changed"] is True
    assert math.isfinite(np_["prediction_delta"])
    assert np_["gradient_l2"] is not None
    # numeric fixed / image changed:
    ip = probes["image_probe"]
    assert ip["numeric_tensor_identical"] is True
    assert ip["image_tensor_changed"] is True
    assert math.isfinite(ip["prediction_delta"])
    assert ip["gradient_l2"] is not None
    assert probes["not_market_examples"] is True


@requires_torch
def test_zero_grads_are_quantified_without_a_verdict():
    lr = _lr()
    import torch
    from market_trader.cnn_v2_model import CnnV2Model
    candles = _candles(90)
    train = _rows_at(candles, range(49, 76))
    row = train[5]
    stats = lr.fit_reference_stats(candles, train, SPEC_EMA50)
    # known weights: numeric path FORCED active (bias +10 => relu alive for
    # any plausible z-score), image path deliberately silenced
    model = CnnV2Model(SPEC_EMA50, seed=0)
    with torch.no_grad():
        for p in model.backbone.parameters():
            p.zero_()
        model.cnn_head.weight.zero_()
        model.cnn_head.bias.zero_()
        model.numeric_head.weight.fill_(1.0)
        model.numeric_head.bias.fill_(10.0)
        model.output_head.weight.zero_()
        model.output_head.weight[:, 32:36].fill_(0.01)
        model.output_head.bias.zero_()
    base = lr.preprocess_row(row, candles, SPEC_EMA50, stats)
    changed_series, _ = lr.perturb_visible_window(row, candles,
                                                  delta=Decimal("0.25"))
    modified = lr.preprocess_row(row, changed_series, SPEC_EMA50, stats)
    probes = lr.branch_probes(model, base, modified, device="cpu")
    rep = probes["gradient_report"]
    assert rep["finite"] is True
    assert rep["numeric_branch"]["grad_l2"] > 0.0     # signal passes
    # image branch is provably silent HERE (zeroed weights) — reported
    # quantitatively, with the inactive-path note, but never as a verdict.
    assert rep["image_branch"]["grad_l2"] == 0.0
    assert rep["image_branch"]["zero_grad_elements"] > 0
    assert "relu" in rep["inactive_path_note"].lower()
    assert "verdict" in rep["note"].lower()


# --------------------------------------------------------------------------
# 3. Model state honesty (LEARN-1A)
# --------------------------------------------------------------------------

@requires_torch
def test_missing_checkpoint_is_marked_untrained_seed0():
    lr = _lr()
    from market_trader.cnn_v2_model import CnnV2Model
    model, record = lr.resolve_model_state("/nonexistent/model.pt", SPEC_EMA50,
                                           seed=0)
    assert record["trained"] is False
    assert record["state"] == "untrained_seed0_init"
    assert record["seed"] == 0
    ref = CnnV2Model(SPEC_EMA50, seed=0)
    assert lr.model_state_checksum(model) == lr.model_state_checksum(ref)
    assert "historical" in record["note"].lower()      # no forged reactions


@requires_torch
def test_checkpoint_with_matching_identity_loads_and_mismatch_rejects(tmp_path):
    lr = _lr()
    model, _ = lr.resolve_model_state(None, SPEC_EMA50, seed=0)
    ckpt = tmp_path / "diag-model.pt"
    lr.save_model_checkpoint(model, str(ckpt), SPEC_EMA50, seed=0)
    loaded, record = lr.resolve_model_state(str(ckpt), SPEC_EMA50, seed=0)
    assert record["trained"] is True
    assert lr.model_state_checksum(loaded) == lr.model_state_checksum(model)
    # wrong spec identity in the sidecar -> rejected (verified identity only)
    sidecar = tmp_path / "diag-model.json"
    body = json.loads(sidecar.read_text())
    body["spec_signature"] = "sha256:" + "0" * 64
    sidecar.write_text(json.dumps(body))
    with pytest.raises(lr.LearningReadinessError):
        lr.resolve_model_state(str(ckpt), SPEC_EMA50, seed=0)


# --------------------------------------------------------------------------
# 4. Tiny-set selection (LEARN-1B)
# --------------------------------------------------------------------------

@requires_torch
def test_tiny_set_selects_first_distinct_inputs_within_window_read_only(tmp_path):
    lr = _lr()
    candles = _candles(140)
    train = _rows_at(candles, range(49, 119))       # 70 eligible train rows
    val = _rows_at(candles, range(119, 125))
    built = _build_array_cache(tmp_path, candles, train, val)
    from market_trader.v2_array_cache import open_array_cache
    cache = open_array_cache(str(tmp_path / "cache"), built["identity"])
    before = sorted(p.name for p in (tmp_path / "cache").iterdir())
    sel = lr.select_tiny_set(cache, count=8, window=16)
    after = sorted(p.name for p in (tmp_path / "cache").iterdir())
    assert before == after                           # strictly read-only
    assert sel["status"] == "ok"
    assert sel["selected_indices"] == list(range(8))  # first distinct, in order
    assert len(set(sel["input_hashes"])) == 8
    assert sel["scanned"] == 16                      # bounded window, no endless search
    assert sel["contradictory_target_pairs"] == 0
    assert sel["contradictory_pairs_detail"] == []


@requires_torch
def test_contradictory_duplicate_inputs_are_surfaced(tmp_path):
    lr = _lr()
    candles = _candles(140)
    # two rows at the SAME decision moment (identical prepared inputs) with
    # CONTRADICTORY targets, then a few distinct rows.
    dup = _Row(candles[60].close_time, 0.001)
    contra = _Row(candles[60].close_time, -0.002)
    train = [dup, contra] + _rows_at(candles, range(61, 68))
    val = _rows_at(candles, range(68, 72))
    built = _build_array_cache(tmp_path, candles, train, val)
    from market_trader.v2_array_cache import open_array_cache
    cache = open_array_cache(str(tmp_path / "cache"), built["identity"])
    sel = lr.select_tiny_set(cache, count=6, window=64)
    assert len(sel["duplicate_groups"]) >= 1
    assert sel["contradictory_target_pairs"] >= 1
    pair = sel["contradictory_pairs_detail"][0]
    assert pair["target_a"] != pair["target_b"]


@requires_torch
def test_too_few_distinct_inputs_is_inconclusive(tmp_path):
    lr = _lr()
    candles = _candles(140)
    same = _Row(candles[60].close_time, 0.001)
    train = [same] * 3 + _rows_at(candles, range(61, 66))
    val = _rows_at(candles, range(66, 70))
    built = _build_array_cache(tmp_path, candles, train, val, name="cache2")
    from market_trader.v2_array_cache import open_array_cache
    cache = open_array_cache(str(tmp_path / "cache2"), built["identity"])
    sel = lr.select_tiny_set(cache, count=64, window=8)   # only 2 distinct here
    assert sel["status"] == "inconclusive"
    assert "distinct" in sel["reason"]


@requires_torch
def test_constant_target_is_inconclusive(tmp_path):
    lr = _lr()
    candles = _candles(140)
    train = _rows_at(candles, range(49, 60),
                     target_fn=lambda i: 0.004)       # distinct inputs, constant target
    val = _rows_at(candles, range(60, 64))
    built = _build_array_cache(tmp_path, candles, train, val, name="cache3")
    from market_trader.v2_array_cache import open_array_cache
    cache = open_array_cache(str(tmp_path / "cache3"), built["identity"])
    sel = lr.select_tiny_set(cache, count=6, window=16)
    assert sel["status"] == "inconclusive"
    assert "constant" in sel["reason"].lower()


@requires_torch
def test_tiny_set_never_reads_validation_rows(tmp_path):
    lr = _lr()
    candles = _candles(140)
    train = _rows_at(candles, range(49, 61))          # 12 train rows
    val = _rows_at(candles, range(61, 68))
    built = _build_array_cache(tmp_path, candles, train, val, name="cache4")
    from market_trader.v2_array_cache import open_array_cache
    cache = open_array_cache(str(tmp_path / "cache4"), built["identity"])
    sel = lr.select_tiny_set(cache, count=8, window=512)
    assert sel["status"] == "ok"
    assert all(i < cache.train_count for i in sel["selected_indices"])
    assert sel["split_scope"] == "train-only"


# --------------------------------------------------------------------------
# 5. Baselines, criterion, fit-loop mechanics (LEARN-1B)
# --------------------------------------------------------------------------

@requires_torch
def test_constant_baseline_requires_positive_finite_value():
    lr = _lr()
    degenerate = lr.constant_baseline_mse([1.0] * 5)
    assert degenerate["positive_finite"] is False
    normal = lr.constant_baseline_mse([0.0, 0.2, -0.2, 0.1, -0.1])
    assert normal["positive_finite"] is True
    assert normal["mse_of_mean_prediction"] == pytest.approx(
        sum((t - 0.0) ** 2 for t in [0.0, 0.2, -0.2, 0.1, -0.1]) / 5)
    with pytest.raises(lr.LearningReadinessError):
        lr.constant_baseline_mse([float("nan"), 0.1])
    with pytest.raises(lr.LearningReadinessError):
        lr.constant_baseline_mse([float("inf")])


@requires_torch
def test_nonfinite_losses_raise_technical_error():
    lr = _lr()
    import torch
    from market_trader.cnn_v2_model import CnnV2Model
    model = CnnV2Model(SPEC_EMA50, seed=0)
    x = torch.zeros(4, 3, 192, 192)
    n = torch.zeros(4, 1)
    y_nan = torch.tensor([0.0, float("nan"), 0.0, 0.0])
    with pytest.raises(lr.TechnicalFitError):
        lr.run_tiny_fit(model, [(x, n, y_nan)], max_updates=3)


@requires_torch
def test_one_step_equivalence_with_existing_fit_routine():
    lr = _lr()
    import torch
    from market_trader.cnn_v2_model import CnnV2Model
    from market_trader.cnn_v2_training import _batch_tensors, fit_v2_model
    candles = _candles(90)
    train = _rows_at(candles, range(49, 53))          # 4 train rows
    val = _rows_at(candles, range(53, 55))
    cache = _v2_cache(candles, train, val)
    ref_model, info = fit_v2_model(cache, cache.train_rows(),
                                   cache.validation_rows(), SPEC_EMA50,
                                   seed=0, epochs=1, batch_size=4,
                                   device="cpu", backend="legacy")
    assert info["epochs_run"] == 1
    # the diagnostic loop with the SAME batch does the identical Adam/MSE step
    batches = [_batch_tensors(cache, list(range(4)), SPEC_EMA50, device="cpu")]
    diag_model = CnnV2Model(SPEC_EMA50, seed=0)
    record = lr.run_tiny_fit(diag_model, batches, max_updates=1)
    assert record["updates"] == 1
    for pr, pd in zip(ref_model.parameters(), diag_model.parameters()):
        assert torch.equal(pr, pd)                    # exact one-step equivalence


@requires_torch
def test_real_parameter_change_vs_frozen_optimizer():
    lr = _lr()
    import torch
    from market_trader.cnn_v2_model import CnnV2Model
    model = CnnV2Model(SPEC_EMA50, seed=0)
    init_checksum = lr.model_state_checksum(model)

    class _FrozenOptimizer:
        def __init__(self, params, lr=0.01):
            self.calls_zero = 0
            self.calls_step = 0

        def zero_grad(self, set_to_none=True):
            self.calls_zero += 1

        def step(self):
            self.calls_step += 1

    x = torch.full((2, 3, 192, 192), 0.5)
    n = torch.zeros(2, 1)
    y = torch.tensor([0.01, -0.01])
    record = lr.run_tiny_fit(model, [(x, n, y)], max_updates=3,
                             optimizer_factory=lambda params: _FrozenOptimizer(params))
    assert record["updates"] == 3
    assert lr.model_state_checksum(model) == init_checksum  # frozen: no change
    assert record["parameter_delta_l2"] == 0.0

    # the real optimizer DOES change parameters
    model2 = CnnV2Model(SPEC_EMA50, seed=0)
    record2 = lr.run_tiny_fit(model2, [(x, n, y)], max_updates=3)
    assert record2["parameter_delta_l2"] > 0.0
    assert lr.model_state_checksum(model2) != init_checksum


@requires_torch
def test_update_limit_stop_and_contract_constants_and_fit_budget():
    lr = _lr()
    import torch
    from market_trader.cnn_v2_model import CnnV2Model
    assert lr.MAX_TINY_UPDATES == 200          # contract cap, no auto-extension
    assert lr.MAX_TINY_FITS == 3               # real tiny set + two controls
    model = CnnV2Model(SPEC_EMA50, seed=0)
    x = torch.zeros(2, 3, 192, 192)
    n = torch.zeros(2, 1)
    y = torch.tensor([0.01, -0.01])
    # unit tests use SMALLER own step limits, not the real budget
    record = lr.run_tiny_fit(model, [(x, n, y)], max_updates=7)
    assert record["updates"] == 7
    assert record["stopped_reason"] == "update_limit_reached"
    budget = lr.FitBudget(lr.MAX_TINY_FITS)
    budget.acquire("real-tiny")
    budget.acquire("control-numeric")
    budget.acquire("control-image")
    with pytest.raises(lr.LearningReadinessError):
        budget.acquire("fourth-fit-must-fail")


@requires_torch
def test_criterion_reports_first_reach_then_stops():
    lr = _lr()
    import torch

    class _LinearOnNumeric(torch.nn.Module):
        """A DIFFERENTIABLE readout that CAN fit an input-proportional
        target (a constant predictor could never beat 0.1*var)."""

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(()))

        def forward(self, image, numeric=None):
            return self.w * numeric.reshape(-1)

    model = _LinearOnNumeric()
    numerics = [-2.0, -1.0, 0.0, 1.0, 2.0, -2.0, -1.0, 1.0]
    targets = [0.5 * v for v in numerics]   # target proportional to input
    batches = [(torch.zeros(8, 3, 192, 192),
                torch.tensor(numerics).reshape(8, 1),
                torch.tensor(targets))]
    record = lr.run_tiny_fit(model, batches, max_updates=150)
    assert record["criterion"]["baseline_positive_finite"] is True
    assert record["stopped_reason"] == "criterion_reached"
    assert 0 < record["first_reach_update"] < 150
    assert record["updates"] == record["first_reach_update"]
    assert record["loss_log"][0]["updates"] == 0
    assert any(entry["updates"] == record["first_reach_update"]
               for entry in record["loss_log"])
    # the fitted weight approaches the constructed proportionality 0.5
    assert abs(float(model.w.detach()) - 0.5) < 0.2


# --------------------------------------------------------------------------
# 6. Synthetic positive controls (LEARN-1B)
# --------------------------------------------------------------------------

@requires_torch
def test_numeric_control_task_has_fixed_generator_spec_and_scale():
    lr = _lr()
    task_a = lr.synthesize_numeric_control_task(seed=0, count=64)
    task_b = lr.synthesize_numeric_control_task(seed=0, count=64)
    assert task_a["generator_spec"] == task_b["generator_spec"]
    assert task_a["generator_spec"]["target_scale"] == 0.01
    assert len(task_a["examples"]) == 64
    # image CONSTANT across examples; numeric deterministically varying;
    # target proportional to the normalized EMA input
    first_image = task_a["examples"][0]["image_uint8_chw"]
    assert all(ex["image_uint8_chw"] == first_image for ex in task_a["examples"])
    for ex in task_a["examples"]:
        assert ex["target"] == pytest.approx(0.01 * ex["numeric"][0])
    numerics = [ex["numeric"][0] for ex in task_a["examples"]]
    assert len(set(numerics)) > 1                 # varying
    assert task_a["generator_spec"]["image_mode"] == "constant"


@requires_torch
def test_image_control_task_has_fixed_generator_spec_and_scale():
    lr = _lr()
    task_a = lr.synthesize_image_control_task(seed=0, count=64)
    task_b = lr.synthesize_image_control_task(seed=0, count=64)
    assert task_a["generator_spec"] == task_b["generator_spec"]
    assert task_a["generator_spec"]["target_scale"] == 0.01
    assert len(task_a["examples"]) == 64
    for ex in task_a["examples"]:
        img = ex["image_uint8_chw"]
        mean01 = sum(img) / len(img) / 255.0
        assert ex["target"] == pytest.approx(0.01 * mean01)
    # numeric CONSTANT; image intensity pattern varying
    assert len({ex["numeric"][0] for ex in task_a["examples"]}) == 1
    assert len({tuple(ex["image_uint8_chw"][:4]) for ex in task_a["examples"]}) > 1


@requires_torch
def test_known_weights_pass_constructed_signal_path():
    lr = _lr()
    import torch
    from market_trader.cnn_v2_model import CnnV2Model
    model = CnnV2Model(SPEC_EMA50, seed=0)
    with torch.no_grad():
        for p in model.backbone.parameters():
            p.zero_()
        model.cnn_head.weight.zero_()
        model.cnn_head.bias.zero_()
        model.numeric_head.weight.fill_(1.0)
        model.numeric_head.bias.zero_()
        model.output_head.weight.zero_()
        model.output_head.weight[:, 32:36].fill_(0.01)
        model.output_head.bias.zero_()
    x = torch.zeros(2, 3, 192, 192)
    n_pos = torch.tensor([[2.0], [-1.0]])
    preds = model(x, n_pos)
    # numeric embedding = relu(n) replicated over 8 units; output = 0.01 * 4 units
    assert preds[0].item() == pytest.approx(0.01 * 4 * 2.0, abs=1e-6)
    assert preds[1].item() == pytest.approx(0.0, abs=1e-6)  # relu dead, documented


@requires_torch
def test_synthetic_controls_reduce_loss_on_the_signal_path():
    lr = _lr()
    import torch
    from market_trader.cnn_v2_model import CnnV2Model
    for builder in (lr.synthesize_numeric_control_task,
                    lr.synthesize_image_control_task):
        task = builder(seed=0, count=32)   # SMALL own example count (test-only)
        batches = lr.synthetic_batches(task, batch_size=32, device="cpu")
        model = CnnV2Model(SPEC_EMA50, seed=0)
        record = lr.run_tiny_fit(model, batches, max_updates=80)
        assert record["updates"] <= 80
        assert math.isfinite(record["initial_full_train_mse"])
        assert math.isfinite(record["final_full_train_mse"])
        assert math.isfinite(record["zero_return_mse"])
        # positive control (SMALL step limit, CPU-labelled): the constructed
        # signal path demonstrably carries the signal — loss decreases and
        # parameters actually moved. The EXACT pass-through proof is the
        # deterministic known-weights control above; criterion-reach on the
        # real 200-update budget is a separately approved real-run concern.
        assert record["final_full_train_mse"] < record["initial_full_train_mse"]
        assert record["parameter_delta_l2"] > 0.0
        assert record["branch_gradients"]["finite"] is True
        assert record["loss_log"][0]["updates"] == 0
        assert record["loss_log"][-1]["updates"] == record["updates"]


# --------------------------------------------------------------------------
# 7. Learning-curve machinery (LEARN-1C)
# --------------------------------------------------------------------------

@requires_torch
def test_curve_observer_initial_call_precedes_first_update():
    lr = _lr()
    candles = _candles(90)
    train = _rows_at(candles, range(49, 57))
    val = _rows_at(candles, range(57, 61))
    cache = _v2_cache(candles, train, val)
    events = []

    def learner(model, epoch_index, validation_mse):
        events.append(("learner", epoch_index, validation_mse))

    def phase(phase_name, event, epoch_index):
        events.append(("phase", phase_name, event, epoch_index))

    from market_trader.cnn_v2_training import fit_v2_model
    model, info = fit_v2_model(cache, cache.train_rows(), cache.validation_rows(),
                               SPEC_EMA50, seed=0, epochs=2, batch_size=8,
                               device="cpu", backend="legacy",
                               phase_observer=phase, learning_observer=learner)
    assert info["epochs_run"] == 2
    assert events[0] == ("learner", -1, None)     # ONE call before first update
    # every learner epoch call follows that epoch's validation
    learner_epochs = [e[1] for e in events if e[0] == "learner" and e[1] >= 0]
    assert learner_epochs == [0, 1]
    val_events = [e for e in events if e[0] == "phase"
                  and e[1] == "validation_epoch" and e[2] == "end"]
    assert len(val_events) == 2


@requires_torch
def test_observer_default_none_is_behavior_neutral():
    lr = _lr()
    candles = _candles(90)
    train = _rows_at(candles, range(49, 57))
    val = _rows_at(candles, range(57, 61))
    from market_trader.cnn_v2_training import fit_v2_model
    cache = _v2_cache(candles, train, val)
    model_a, info_a = fit_v2_model(cache, cache.train_rows(),
                                   cache.validation_rows(), SPEC_EMA50,
                                   seed=0, epochs=2, batch_size=8,
                                   device="cpu", backend="legacy")
    cache2 = _v2_cache(candles, train, val)
    calls = []
    model_b, info_b = fit_v2_model(cache2, cache2.train_rows(),
                                   cache2.validation_rows(), SPEC_EMA50,
                                   seed=0, epochs=2, batch_size=8,
                                   device="cpu", backend="legacy",
                                   learning_observer=lambda *a: calls.append(a))
    assert lr.model_state_checksum(model_a) == lr.model_state_checksum(model_b)
    assert info_a == info_b                       # identical returns incl. info
    # the passive observer was called exactly (initial + per epoch) times and
    # changed nothing semantically
    assert len(calls) == 3
    assert calls[0][1:] == (-1, None)


@requires_torch
def test_callback_error_propagates_and_aborts_fit():
    lr = _lr()
    candles = _candles(90)
    train = _rows_at(candles, range(49, 57))
    val = _rows_at(candles, range(57, 61))
    cache = _v2_cache(candles, train, val)
    from market_trader.cnn_v2_training import fit_v2_model

    def boom(model, epoch_index, validation_mse):
        raise RuntimeError("observer failure must propagate")

    with pytest.raises(RuntimeError):
        fit_v2_model(cache, cache.train_rows(), cache.validation_rows(),
                     SPEC_EMA50, seed=0, epochs=2, batch_size=8,
                     device="cpu", backend="legacy", learning_observer=boom)


@requires_torch
def test_observer_does_not_consume_rng_or_change_model_mode():
    lr = _lr()
    import torch
    candles = _candles(90)
    train = _rows_at(candles, range(49, 57))
    val = _rows_at(candles, range(57, 61))
    from market_trader.cnn_v2_training import fit_v2_model
    # baseline: identical fit WITHOUT any observer
    cache0 = _v2_cache(candles, train, val)
    model0, _ = fit_v2_model(cache0, cache0.train_rows(),
                             cache0.validation_rows(), SPEC_EMA50,
                             seed=0, epochs=2, batch_size=8,
                             device="cpu", backend="legacy")
    rng_after_plain = torch.get_rng_state().clone()
    checksum0 = lr.model_state_checksum(model0)
    # same fit WITH a passive mode-recording observer
    cache1 = _v2_cache(candles, train, val)
    modes = []

    def passive(model, epoch_index, validation_mse):
        modes.append(model.training)

    model1, _ = fit_v2_model(cache1, cache1.train_rows(),
                             cache1.validation_rows(), SPEC_EMA50,
                             seed=0, epochs=2, batch_size=8,
                             device="cpu", backend="legacy",
                             learning_observer=passive)
    # the observer consumed NO extra RNG and changed NO semantics
    assert torch.equal(torch.get_rng_state(), rng_after_plain)
    assert lr.model_state_checksum(model1) == checksum0
    assert all(m is True for m in modes)     # model mode untouched
    assert model1.training is True


@requires_torch
def test_curves_machinery_records_same_checkpoint_train_val_and_baselines(tmp_path):
    lr = _lr()
    candles = _candles(90)
    # validation targets deliberately EXTREME so any leakage into the constant
    # baseline would be obvious
    train = _rows_at(candles, range(49, 57), target_fn=lambda i: 0.001 * (i % 3))
    val = _rows_at(candles, range(57, 61), target_fn=lambda i: 100.0)
    cache = _v2_cache(candles, train, val)
    jsonl = tmp_path / "learning_curves.jsonl"
    report = lr.run_curves_machinery(cache, SPEC_EMA50, seed=0, epochs=3,
                                     batch_size=8, device="cpu",
                                     backend="legacy", jsonl_path=str(jsonl))
    records = report["curves"]
    assert records[0]["epoch"] == -1                       # initial, actual model
    assert [r["epoch"] for r in records] == [-1, 0, 1, 2]
    for rec in records:
        assert rec["model_identity_before"] == rec["model_identity_after"]
        assert math.isfinite(rec["train_mse"]) and math.isfinite(rec["validation_mse"])
        assert rec["consumed_updates"] >= 0
    # explicit best-restore evaluated on the RETURNED model (wrapper job)
    assert report["post_restore"]["validation_mse"] == \
        report["training"]["final_validation_mse"]
    # constant baseline uses TRAIN targets ONLY
    train_mean = sum(r.target_return for r in train) / len(train)
    assert report["baselines"]["constant_prediction"] == pytest.approx(train_mean)
    assert report["baselines"]["null_return_mse"]["validation"] == pytest.approx(
        sum(100.0 ** 2 for _ in val) / len(val))
    assert report["baselines"]["constant_mse"]["validation"] == pytest.approx(
        sum((100.0 - train_mean) ** 2 for _ in val) / len(val))
    # extra eval cost measured SEPARATELY from the fit
    assert report["extra_eval_cost_seconds"] > 0.0
    assert report["fit_seconds"] > 0.0
    # incremental persistence during the run
    lines = jsonl.read_text().strip().splitlines()
    assert len(lines) == 4
    assert json.loads(lines[0])["epoch"] == -1


@requires_torch
def test_no_curves_invented_when_observer_records_missing():
    lr = _lr()
    section = lr.curves_section([], baseline_present=False)
    assert section["points"] == []
    assert section["observer_records_missing"] is True
    assert section["invented_from_historical_finals"] is False


@requires_torch
def test_curves_stage_refuses_without_prior_evidence_and_never_runs_unapproved():
    lr = _lr()
    candles = _candles(90)
    train = _rows_at(candles, range(49, 57))
    val = _rows_at(candles, range(57, 61))
    # no prior tiny-fit/input evidence anywhere -> gate refusal BEFORE any fit
    report = lr.run_curves_stage(source_run="/nonexistent/source-run",
                                 array_cache_dir="/nonexistent/cache",
                                 output_dir="/nonexistent/out",
                                 device="cpu", seed=0,
                                 prior_evidence_search_paths=[])
    assert report["execution_status"] in ("aborted", "failed")
    assert report["learning_readiness_passed"] is not True
    assert "gate" in json.dumps(report).lower()


# --------------------------------------------------------------------------
# 8. Cache rejection (stale / wrong source) — LEARN-1A/1B guard
# --------------------------------------------------------------------------

@requires_torch
def test_stale_or_wrong_source_cache_rejected_before_any_fit(tmp_path):
    lr = _lr()
    from market_trader.v2_array_cache import (ArrayCacheError,
                                              build_array_cache,
                                              open_array_cache,
                                              verify_cache_trust)
    candles_a = _candles(90)
    train_a = _rows_at(candles_a, range(49, 57))
    val_a = _rows_at(candles_a, range(57, 61))
    built = build_array_cache(_Cohort(candles_a, train_a, val_a), SPEC_EMA50,
                              str(tmp_path / "cache"), None, min_history=50)
    cache_dir = tmp_path / "cache"
    # wrong expected identity -> rejected
    with pytest.raises(ArrayCacheError):
        open_array_cache(str(cache_dir), "sha256:" + "1" * 64)
    # tampered payload -> rejected
    images = cache_dir / "images.bin"
    data = bytearray(images.read_bytes())
    data[0] ^= 0xFF
    images.write_bytes(bytes(data))
    with pytest.raises(ArrayCacheError):
        open_array_cache(str(cache_dir), built["identity"])
    # stale source: a DIFFERENT cohort whose change reaches the cached rows'
    # causal history (a close INSIDE a train row's visible window feeds both
    # the rendered image and the EMA/z-score re-fit) fails the non-circular
    # trust verification against the PRISTINE cache built from cohort A.
    pristine = build_array_cache(_Cohort(candles_a, train_a, val_a), SPEC_EMA50,
                                 str(tmp_path / "pristine"), None,
                                 min_history=50)
    opened = open_array_cache(str(tmp_path / "pristine"), pristine["identity"])
    candles_b = list(candles_a)
    from market_trader.domain import Candle
    c = candles_b[55]   # inside the visible windows of the eligible rows
    candles_b[55] = Candle(instrument=c.instrument, interval=c.interval,
                           open_time=c.open_time, close_time=c.close_time,
                           available_at=c.available_at, open=c.open,
                           high=c.high, low=c.low,
                           close=c.close + Decimal("3"), volume=c.volume)
    cohort_b = _Cohort(tuple(candles_b), train_a, val_a)
    with pytest.raises(ArrayCacheError):
        verify_cache_trust(opened, cohort_b, SPEC_EMA50, min_history=50)


# --------------------------------------------------------------------------
# 8b. Cache-trust SOURCE GRANULARITY (LEARN-1 harness fix): the array cache
# is built from the ELIGIBLE set (scripts/serie1_array_cache_build.py drops
# min_history-ineligible rows BEFORE building, so its manifest records
# splits.excluded=0). The harness must therefore present the source at that
# SAME eligible granularity to verify_cache_trust — presenting the RAW
# cohort recomputes excluded>0 against the manifest's 0 and falsely rejects
# a CORRECT cache. The trust check stays NON-CIRCULAR: it still re-derives
# rows/order/splits/z-score stats from the SOURCE CANDLES, so a genuinely
# wrong cache is still rejected.
# --------------------------------------------------------------------------

def _build_eligible_granularity_cache(tmp_path, candles, raw_train, raw_val,
                                      name="cache"):
    """Mirror scripts/serie1_array_cache_build.py: drop min_history-ineligible
    rows, sort each split by decision_at, build from the eligible set ->
    manifest splits.excluded == 0 (nothing eligible was dropped)."""
    from market_trader.cnn_v2_training import V2Cache, _causal_history_count
    from market_trader.v2_array_cache import build_array_cache

    def eligible(rows):
        return sorted([r for r in rows
                       if _causal_history_count(candles, r.decision_at) >= 50],
                      key=lambda r: r.decision_at)

    elig_train = eligible(raw_train)
    elig_val = eligible(raw_val)
    src = V2Cache(elig_train + elig_val, candles, SPEC_EMA50,
                  train_count=len(elig_train))
    built = build_array_cache(src, SPEC_EMA50, str(tmp_path / name), None,
                              min_history=50)
    return built, elig_train, elig_val


@requires_torch
def test_eligible_granularity_cache_trust_passes_on_correct_cache(tmp_path):
    lr = _lr()
    from market_trader.v2_array_cache import MANIFEST_FILE
    candles = _candles(120)
    # RAW train straddles the eligibility boundary: indices 30..48 carry
    # < 50 causal candles (INELIGIBLE), 49..79 eligible; validation 80..83.
    raw_train = _rows_at(candles, range(30, 80))
    raw_val = _rows_at(candles, range(80, 84))
    built, elig_train, elig_val = _build_eligible_granularity_cache(
        tmp_path, candles, raw_train, raw_val)
    manifest = json.loads((tmp_path / "cache" / MANIFEST_FILE).read_text())
    assert manifest["splits"]["excluded"] == 0        # built from ELIGIBLE set
    assert manifest["splits"]["train"] == len(elig_train) == 31
    assert manifest["splits"]["total"] == 35

    # Presenting the RAW bundle (still carrying the 19 ineligible rows) must
    # now TRUST this correct cache: the harness resolves the source at the
    # eligible granularity the build used.
    opened = lr._open_verified_cache(
        str(tmp_path / "cache"),
        _Bundle(candles, raw_train, raw_val), SPEC_EMA50)
    assert opened.row_count == 35
    assert opened.train_count == 31
    # decision_at ordering is mirrored too: a REVERSED raw bundle still
    # resolves to the build's sorted eligible order and is trusted.
    opened_rev = lr._open_verified_cache(
        str(tmp_path / "cache"),
        _Bundle(candles, list(reversed(raw_train)), raw_val), SPEC_EMA50)
    assert opened_rev.row_count == 35


@requires_torch
def test_genuinely_wrong_cache_still_rejected_under_eligible_presentation(tmp_path):
    lr = _lr()
    from market_trader.domain import Candle
    candles = _candles(120)
    raw_train = _rows_at(candles, range(30, 80))
    raw_val = _rows_at(candles, range(80, 84))
    bundle = _Bundle(candles, raw_train, raw_val)

    # (1) tampered payload byte -> checksum rejection (eligible presentation
    #     is otherwise correct, so this isolates payload integrity).
    _build_eligible_granularity_cache(tmp_path, candles, raw_train, raw_val,
                                      name="c-tamper")
    images = tmp_path / "c-tamper" / "images.bin"
    data = bytearray(images.read_bytes())
    data[0] ^= 0xFF
    images.write_bytes(bytes(data))
    with pytest.raises(lr.LearningReadinessError):
        lr._open_verified_cache(str(tmp_path / "c-tamper"), bundle, SPEC_EMA50)

    # (2) stale source: an INNER candle inside the eligible rows' causal
    #     history changed -> the independent z-score re-fit disagrees with
    #     the sealed stats -> rejected (NOT merely a granularity artifact).
    _build_eligible_granularity_cache(tmp_path, candles, raw_train, raw_val,
                                      name="c-stale")
    stale = list(candles)
    c = stale[60]
    stale[60] = Candle(instrument=c.instrument, interval=c.interval,
                       open_time=c.open_time, close_time=c.close_time,
                       available_at=c.available_at, open=c.open, high=c.high,
                       low=c.low, close=c.close + Decimal("3"), volume=c.volume)
    with pytest.raises(lr.LearningReadinessError):
        lr._open_verified_cache(
            str(tmp_path / "c-stale"),
            _Bundle(tuple(stale), raw_train, raw_val), SPEC_EMA50)

    # (3) wrong eligible row count: present a source with ONE EXTRA eligible
    #     train row -> split totals disagree with the manifest -> rejected.
    _build_eligible_granularity_cache(tmp_path, candles, raw_train, raw_val,
                                      name="c-count")
    extra = _rows_at(candles, [84])                   # index 84 is eligible
    with pytest.raises(lr.LearningReadinessError):
        lr._open_verified_cache(
            str(tmp_path / "c-count"),
            _Bundle(candles, raw_train + extra, raw_val), SPEC_EMA50)


@requires_torch
def test_input_stage_completes_with_eligible_cache_and_raw_source_bundle(tmp_path):
    lr = _lr()
    candles = _candles(120)
    raw_train = _rows_at(candles, range(30, 80))      # straddles eligibility
    raw_val = _rows_at(candles, range(80, 84))
    _build_eligible_granularity_cache(tmp_path, candles, raw_train, raw_val,
                                      name="c-stage")
    report = lr.run_input_stage(
        source_provider=lambda: _Bundle(candles, raw_train, raw_val),
        array_cache_dir=str(tmp_path / "c-stage"),
        output_dir=str(tmp_path / "out-stage"), device="cpu", seed=0)
    assert report["execution_status"] == "completed"
    assert report["measurements"]["array_cache_identity"]   # trust passed


# --------------------------------------------------------------------------
# 9. Report separation + sealing rules (LEARN-1D)
# --------------------------------------------------------------------------

def test_seal_refuses_success_without_evidence():
    lr = _lr()
    report = lr.init_report("tiny-fit", arm="candles+ema50",
                            spec_signature="sha256:x", seed=0, device="cpu",
                            caps={"max_wall_seconds": 1.0})
    sealed = lr.seal_report(report, execution_status="completed", exit_code=0,
                            learning_readiness_passed=True,
                            evidence_complete=False)
    assert sealed["learning_readiness_passed"] is not True
    assert sealed["reason"] and "evidence" in sealed["reason"].lower()
    assert sealed["ema_ablation_auto_unlock"] is False


def test_negative_finding_may_exit_zero_but_never_unlocks_ema():
    lr = _lr()
    report = lr.init_report("tiny-fit", arm="candles+ema50",
                            spec_signature="sha256:x", seed=0, device="cpu",
                            caps={})
    sealed = lr.seal_report(
        report, execution_status="completed", exit_code=0,
        learning_readiness_passed=False, inconclusive=False,
        reason="criterion not met on the fully-measured tiny set (negative "
               "finding; investigation required, STOP before LEARN-1C)",
        evidence_complete=True,
        ema_ablation_auto_unlock=True)   # attempt to sneak an unlock in
    assert sealed["ema_ablation_auto_unlock"] is False
    assert lr.report_exit_code(sealed) == 0        # measured negative MAY exit 0
    assert "STOP" in sealed["reason"] or "investigation" in sealed["reason"]


def test_report_separates_execution_status_passed_and_inconclusive():
    lr = _lr()
    report = lr.init_report("input", arm="candles+ema50",
                            spec_signature="sha256:x", seed=0, device="cpu",
                            caps={})
    sealed = lr.seal_report(report, execution_status="completed", exit_code=0,
                            learning_readiness_passed=None, inconclusive=True,
                            reason="too few distinct prepared inputs",
                            evidence_complete=False)
    assert sealed["execution_status"] == "completed"
    assert sealed["learning_readiness_passed"] is None   # missing evidence != passed
    assert sealed["inconclusive"] is True
    assert sealed["reason"]
    assert lr.report_exit_code(sealed) == 0              # inconclusive may exit 0


def test_seal_maps_failure_statuses_to_nonzero_exit():
    lr = _lr()
    for status, code in (("aborted", 3), ("failed", 2)):
        report = lr.init_report("input", arm="candles+ema50",
                                spec_signature="sha256:x", seed=0,
                                device="cpu", caps={})
        sealed = lr.seal_report(report, execution_status=status, exit_code=0,
                                learning_readiness_passed=True,
                                evidence_complete=True, reason="cap/killed")
        assert sealed["execution_status"] == status
        assert lr.report_exit_code(sealed) == code
        assert sealed["learning_readiness_passed"] is not True


# --------------------------------------------------------------------------
# 10. Stage orchestration smoke (synthetic providers; CPU-labelled)
# --------------------------------------------------------------------------

@requires_torch
def test_input_stage_smoke_with_synthetic_source(tmp_path):
    lr = _lr()
    candles = _candles(90)
    train = _rows_at(candles, range(49, 76))
    val = _rows_at(candles, range(76, 80))
    built = _build_array_cache(tmp_path, candles, train, val)
    out = tmp_path / "out"
    reports = []

    def persist(report):
        reports.append(json.loads(json.dumps(report, default=str)))

    report = lr.run_input_stage(
        source_provider=lambda: _Bundle(candles, train, val),
        array_cache_dir=str(tmp_path / "cache"),
        output_dir=str(out), device="cpu", seed=0, persist=persist)
    assert report["execution_status"] == "completed"
    assert report["stage"] == "input"
    traces = report["measurements"]["traces"]
    assert len(traces) == 16
    assert all(t["provenance_complete"] for t in traces)
    assert report["measurements"]["model_state"]["trained"] is False
    assert report["measurements"]["invariance_controls"] >= 1
    assert report["ema_ablation_auto_unlock"] is False
    assert len(reports) >= 1                      # bounded persistence during run


@requires_torch
def test_tiny_fit_stage_smoke_three_fits_strictly_separated(tmp_path):
    lr = _lr()
    candles = _candles(140)
    train = _rows_at(candles, range(49, 119))     # 70 eligible rows -> 64 distinct
    val = _rows_at(candles, range(119, 125))
    built = _build_array_cache(tmp_path, candles, train, val)
    report = lr.run_tiny_fit_stage(
        source_provider=lambda: _Bundle(candles, train, val),
        array_cache_dir=str(tmp_path / "cache"),
        output_dir=str(tmp_path / "out2"), device="cpu", seed=0,
        max_updates=6)                            # SMALL own step limit (test-only)
    assert report["execution_status"] == "completed"
    fits = report["measurements"]["fits"]
    assert len(fits) == 3                         # real tiny + TWO controls
    kinds = [f["kind"] for f in fits]
    assert kinds == ["real_tiny_set", "synthetic_control_numeric",
                     "synthetic_control_image"]
    assert all(f["synthetic"] == (k != "real_tiny_set") for k, f in
               zip(kinds, fits))
    assert all(f["updates"] <= 6 for f in fits)
    assert report["measurements"]["fit_budget"]["limit"] == 3
    assert report["measurements"]["fit_budget"]["used"] == 3
    # a measured negative finding stays a FINDING: no EMA verdict, no unlock
    if report["learning_readiness_passed"] is False:
        assert "EMA" in report["measurements"]["finding_note"] or \
            "ema" in report["measurements"]["finding_note"].lower()
    assert report["ema_ablation_auto_unlock"] is False


@requires_torch
def test_curves_stage_cli_gate_refusal_is_nonzero_with_partial_evidence(tmp_path):
    # machinery-level gate already covered above; here the STAGE entry point
    # must fail closed with a partial report when prior evidence is missing.
    lr = _lr()
    out = tmp_path / "gate-out"
    with pytest.raises(lr.LearningReadinessError) as excinfo:
        lr.run_curves_stage(source_run=str(tmp_path / "no-source"),
                            array_cache_dir=str(tmp_path / "no-cache"),
                            output_dir=str(out), device="cpu", seed=0,
                            prior_evidence_search_paths=[],
                            on_gate="raise")
    assert "gate" in str(excinfo.value).lower() or \
        "evidence" in str(excinfo.value).lower()
    partial = out / "learning_readiness.partial.json"
    assert partial.is_file()
    body = json.loads(partial.read_text())
    assert body["execution_status"] in ("aborted", "failed")
    assert body["learning_readiness_passed"] is not True


# --------------------------------------------------------------------------
# 11. CLI / supervisor contract (LEARN-1D)
# --------------------------------------------------------------------------

def test_cli_requires_stage_and_rejects_implicit_all():
    proc = _run_cli("--source-run", "/nonexistent", "--array-cache-dir",
                    "/nonexistent", "--output-dir", "/nonexistent-out",
                    "--device", "cpu", "--seed", "0",
                    "--max-wall-seconds", "10", "--max-rss-mib", "512",
                    "--max-vram-mib", "512", "--max-output-bytes", "1048576")
    assert proc.returncode != 0
    assert "--stage" in (proc.stderr + proc.stdout)
    proc2 = _run_cli("--stage", "all", "--source-run", "/nonexistent",
                     "--array-cache-dir", "/nonexistent",
                     "--output-dir", "/nonexistent-out", "--device", "cpu",
                     "--seed", "0", "--max-wall-seconds", "10",
                     "--max-rss-mib", "512", "--max-vram-mib", "512",
                     "--max-output-bytes", "1048576")
    assert proc2.returncode != 0
    joined = proc2.stderr + proc2.stdout
    assert "all" in joined.lower()


BASE_ARGS = ["--source-run", "/nonexistent-source", "--array-cache-dir",
             "/nonexistent-cache", "--device", "cpu", "--seed", "0",
             "--max-wall-seconds", "10", "--max-rss-mib", "512",
             "--max-vram-mib", "512", "--max-output-bytes", "1048576"]


def _cli(*overrides, stage="input"):
    """Build a CLI invocation: explicit --stage + BASE_ARGS pairs with
    key/value overrides applied."""
    args = ["--stage", stage]
    keys = list(BASE_ARGS)
    for i in range(0, len(keys) - 1, 2):
        args.extend([keys[i], keys[i + 1]])
    for key, value in overrides:
        if key in args:
            pos = args.index(key)
            args[pos + 1] = value
        else:
            args.append(key)
            if value is not None:
                args.append(str(value))
    return args


def test_cli_missing_source_run_fails_before_fit_without_output_dir(tmp_path):
    out = tmp_path / "never-created"
    proc = _run_cli(*_cli(("--output-dir", str(out))))
    assert proc.returncode != 0
    assert not out.exists()          # fails BEFORE any fit/work begins
    assert "source" in (proc.stderr + proc.stdout).lower()


@requires_torch
def test_cli_cuda_without_gpu_fails_before_fit_no_silent_fallback(tmp_path):
    import torch
    if torch.cuda.is_available():
        pytest.skip("host has a GPU; refusal path not exercisable here")
    out = tmp_path / "cuda-out"
    proc = _run_cli(*_cli(("--output-dir", str(out)), ("--device", "cuda")))
    assert proc.returncode != 0
    joined = (proc.stderr + proc.stdout).lower()
    assert "cuda" in joined
    assert "fallback" in joined or "unavailable" in joined
    assert not out.exists()          # no fit, no output, no silent CPU fallback


def test_cli_validates_caps_and_seed_contract():
    proc = _run_cli(*_cli(("--output-dir", "/nonexistent-out"),
                          ("--max-wall-seconds", "0")))
    assert proc.returncode != 0
    proc2 = _run_cli(*_cli(("--output-dir", "/nonexistent-out"),
                           ("--seed", "3")))
    assert proc2.returncode != 0     # contract pins seed 0
    assert "seed" in (proc2.stderr + proc2.stdout).lower()


def test_public_mode_child_command_includes_internal_worker(tmp_path):
    """REGRESSION LOCK for the supervised-spawn bug: the child command built
    by the public-mode dispatch MUST include ``--_internal-worker`` so the
    spawned child takes the worker path instead of re-entering public mode
    (which would hit mkdir(exist_ok=False) on the parent's already-created
    output dir -> FileExistsError -> fast exit 1 before any stage work,
    with no child report sealed)."""
    mod = _script_module()
    source = tmp_path / "source"
    source.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "manifest.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "out"
    captured = {}

    def fake_supervise(command, **kwargs):
        captured["command"] = [str(c) for c in command]
        return {"execution_status": "completed"}, 0

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(mod, "supervise_stage_command", fake_supervise)
        exit_code = mod.main([
            "--stage", "input",
            "--source-run", str(source),
            "--array-cache-dir", str(cache),
            "--output-dir", str(out),
            "--device", "cpu", "--seed", "0",
            "--max-wall-seconds", "10",
            "--max-rss-mib", "512",
            "--max-vram-mib", "512",
            "--max-output-bytes", "1048576",
            "--prior-evidence-dir", str(tmp_path / "evidence-a"),
        ])
    finally:
        mp.undo()
    assert exit_code == 0
    cmd = captured["command"]
    assert "--_internal-worker" in cmd
    # prior-evidence entries are still forwarded unchanged BEFORE the flag
    assert "--prior-evidence-dir" in cmd
    last_evidence = max(i for i, c in enumerate(cmd) if c == "--prior-evidence-dir")
    assert cmd.index("--_internal-worker") > last_evidence



@requires_torch
def test_supervisor_kills_own_child_keeps_partial_report_and_no_retry(tmp_path):
    mod = _script_module()
    out = tmp_path / "sup-out"
    out.mkdir()
    counter = tmp_path / "runs.txt"
    child_code = (
        "import sys, time, pathlib;"
        " out = pathlib.Path(sys.argv[1]); counter = pathlib.Path(sys.argv[2]);"
        " counter.write_text((counter.read_text() if counter.exists() else '') + 'x');"
        " (out / 'learning_readiness.partial.json').write_text"
        " ('{\"execution_status\": \"pending\", \"marker\": 1}');"
        " time.sleep(30)")
    command = [sys.executable, "-c", child_code, str(out), str(counter)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=1.0,
        max_rss_mib=1024.0, max_output_bytes=10 * 1024 * 1024)
    assert exit_code != 0
    assert sealed["execution_status"] == "aborted"
    assert sealed["supervision"]["child_killed"] is True
    assert sealed["learning_readiness_passed"] is not True
    assert sealed["ema_ablation_auto_unlock"] is False
    # partial evidence survived the kill
    partial = json.loads((out / "learning_readiness.partial.json").read_text())
    assert partial["marker"] == 1
    # the child ran EXACTLY ONCE — no auto-retries
    assert counter.read_text() == "x"
    # no success seal on a cap abort
    assert sealed["status"] != "completed"


@requires_torch
def test_output_budget_abort_yields_nonzero_and_partial_evidence(tmp_path):
    mod = _script_module()
    out = tmp_path / "budget-out"
    out.mkdir()
    child_code = (
        "import sys, time, pathlib;"
        " out = pathlib.Path(sys.argv[1]);"
        " (out / 'big.bin').write_bytes(b'x' * 4096); time.sleep(0.3)")
    command = [sys.executable, "-c", child_code, str(out)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=30.0,
        max_rss_mib=1024.0, max_output_bytes=64)   # absurdly small budget
    assert exit_code != 0
    assert sealed["execution_status"] in ("aborted", "failed")
    assert "budget" in json.dumps(sealed).lower() or \
        "output" in json.dumps(sealed).lower()
    # partial evidence remains on disk (never destroyed by the abort)
    assert (out / "big.bin").is_file()
    assert sealed["learning_readiness_passed"] is not True


# --------------------------------------------------------------------------
# 11. Device-placement invariant (LEARN-1A): model + inputs share ONE device
# --------------------------------------------------------------------------

@requires_torch
def test_input_stage_places_model_on_resolved_device_with_inputs(tmp_path,
                                                                 monkeypatch):
    """REGRESSION LOCK for the cuda device-mismatch crash: the LEARN-1A stage
    must place the CnnV2Model on the RESOLVED device so the model's parameters
    AND every traced/perturbed input tensor fed to a forward reside on the
    SAME device. Runnable on CPU: a spy records every ``.to()`` placement and
    every forward's tensor devices — dropping ``model.to(device)`` anywhere in
    the LEARN-1A path empties the placement record and fails this test."""
    lr = _lr()
    import torch
    candles = _candles(90)
    train = _rows_at(candles, range(49, 76))
    val = _rows_at(candles, range(76, 80))
    _build_array_cache(tmp_path, candles, train, val)

    real_cls = lr.CnnV2Model
    placements = []          # every .to() target seen on a stage-built model
    forwards = []            # (image_device, numeric_device, param_device)
    built = []

    class _SpyModel(real_cls):
        def to(self, *args, **kwargs):
            target = args[0] if args else kwargs.get("device")
            placements.append(target)
            return super().to(*args, **kwargs)

        def forward(self, image, numeric=None):
            forwards.append((image.device,
                             None if numeric is None else numeric.device,
                             next(self.parameters()).device))
            return super().forward(image, numeric)

    def _factory(spec, seed=0):
        model = _SpyModel(spec, seed=seed)
        built.append(model)
        return model

    monkeypatch.setattr(lr, "CnnV2Model", _factory)
    report = lr.run_input_stage(
        source_provider=lambda: _Bundle(candles, train, val),
        array_cache_dir=str(tmp_path / "cache"),
        output_dir=str(tmp_path / "out-dev"), device="cpu", seed=0)
    assert report["execution_status"] == "completed"
    resolved = torch.device(str(report["device"]))
    # The stage PLACED the model on the resolved device (never skipped).
    assert placements, "LEARN-1A never placed the model on the resolved device"
    assert all(torch.device(str(p)) == resolved for p in placements)
    assert built and all(p.device == resolved
                         for m in built for p in m.parameters())
    # Every forward/probe saw inputs and weights on the SAME resolved device.
    assert forwards, "LEARN-1A ran no forward at all"
    for image_device, numeric_device, param_device in forwards:
        assert image_device == resolved
        assert param_device == resolved
        assert numeric_device is None or numeric_device == resolved


@requires_torch
def test_trace_and_branch_probe_helpers_place_model_on_requested_device():
    """Unit-level lock: ``_trace_from_base`` and ``branch_probes`` defensively
    place a freshly built (unplaced) model on the requested device BEFORE any
    forward/backward — the exact cuda mismatch site."""
    lr = _lr()
    import torch
    candles = _candles(90)
    row = _Row(candles[60].close_time, 0.001)
    base = lr.preprocess_row(row, candles, SPEC_EMA50, None)
    changed, _index = lr.perturb_visible_window(row, candles)
    modified = lr.preprocess_row(row, changed, SPEC_EMA50, None)

    model = lr.CnnV2Model(SPEC_EMA50, seed=0)   # constructed, NOT placed
    calls = []
    original_to = model.to

    def _spy_to(*args, **kwargs):
        target = args[0] if args else kwargs.get("device")
        calls.append(target)
        return original_to(*args, **kwargs)

    model.to = _spy_to                          # instance-level shadow
    trace = lr._trace_from_base(base, model, "cpu")
    assert calls, "helper forwarded without placing the model on the device"
    assert all(torch.device(str(c)) == torch.device("cpu") for c in calls)
    assert trace["prediction_finite"]
    assert all(p.device.type == "cpu" for p in model.parameters())
    probes = lr.branch_probes(model, base, modified, device="cpu")
    assert probes["gradient_report"]["finite"]
    assert all(torch.device(str(c)) == torch.device("cpu") for c in calls)


@requires_torch
@requires_cuda
def test_learn1a_cuda_forward_and_branch_probe_have_no_device_mismatch():
    """GPU smoke (SKIPS cleanly where no CUDA device exists): a CPU-built
    model survives the LEARN-1A trace + branch-probe path on cuda without the
    'Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor)'
    mismatch, and ends up with its weights on cuda."""
    lr = _lr()
    import torch
    candles = _candles(90)
    train = _rows_at(candles, range(49, 76))
    row = train[10]
    stats = lr.fit_reference_stats(candles, train, SPEC_EMA50)
    model = lr.CnnV2Model(SPEC_EMA50, seed=0)   # constructed on CPU
    assert next(model.parameters()).device.type == "cpu"
    base = lr.preprocess_row(row, candles, SPEC_EMA50, stats)
    changed, _index = lr.perturb_visible_window(row, candles)
    modified = lr.preprocess_row(row, changed, SPEC_EMA50, stats)
    trace = lr._trace_from_base(base, model, torch.device("cuda"))
    assert trace["prediction_finite"]
    assert all(p.device.type == "cuda" for p in model.parameters())
    probes = lr.branch_probes(model, base, modified, device="cuda")
    assert probes["gradient_report"]["finite"]
    assert probes["numeric_probe"]["finite"]
    assert probes["image_probe"]["finite"]


@requires_torch
def test_module_import_has_no_side_effects(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-c", "import market_trader.learning_readiness"],
        capture_output=True, text=True, timeout=120, cwd=str(tmp_path),
        env={"PYTHONPATH": str(REPO_ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr
    assert list(tmp_path.iterdir()) == []          # nothing written on import
