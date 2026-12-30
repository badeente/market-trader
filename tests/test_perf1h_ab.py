"""PERF-1H whole-epoch Legacy-vs-Array A/B harness — synthetic RED/GREEN tests.

Contract: PERF1H_EXECUTION_PLAN.md (§2 H1 runner, §3 H2 calibration+budget
gate, §4 H3 report+acceptance, §5 H4 test mandate). EVERY fixture here is
tiny and synthetic: NO real model fit on real data, NO real epochs over the
commissioned cohort, NO cache builds outside tmp_path, NO GPU calls. The
cuda-behaviour tests skip cleanly on this CUDA-less host and a skipped run
is NEVER GPU proof. CPU/mock outcomes are never emitted as GPU acceptance.
"""
import importlib
import importlib.util
import inspect
import json
import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
SCRIPT = REPO_ROOT / "scripts" / "serie1_perf1h_ab.py"

_HAS_CUDA = bool(torch.cuda.is_available())
requires_no_cuda = pytest.mark.skipif(
    _HAS_CUDA, reason="CUDA-less-host behavior only meaningful without GPU")


# ---------------------------------------------------------------------------
# Tiny synthetic fixtures (same universe family as the PERF-1C/1F/1G tests)
# ---------------------------------------------------------------------------

def _spec():
    from market_trader import performance_probe as probe
    return probe.ARMS["candles+ema50"]


SPEC = _spec()


def _utc(minutes):
    return datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)


def _candles(n=70, start=Decimal("100")):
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
    def __init__(self, candles, train, validation):
        self.data = type("D", (), {"candles": candles})()
        self.training = _Split(train, validation)


def _row_at(candles, i):
    return _Row(candles[i].close_time, float((i % 5) - 2) * 0.001)


def _bundle(candles, train_idx, val_idx, tag):
    from market_trader.image_spec import input_signature
    from market_trader.performance_probe import SourceBundle
    train = [_row_at(candles, i) for i in train_idx]
    validation = [_row_at(candles, i) for i in val_idx]
    return SourceBundle(
        candles=candles, train=train, validation=validation,
        spec_signature=input_signature(SPEC),
        header_counts={"train": len(train), "validation": len(validation)},
        identities={"synthetic": tag})


def _small_bundle():
    """8 eligible train rows (49..56) + 6 validation rows (57..62)."""
    candles = _candles(70)
    return _bundle(candles, range(49, 57), range(57, 63), "h-small")


def _big_bundle():
    """128 eligible train rows (49..176) + 34 validation rows (177..210)
    over 220 candles: at the FIXED batch size 32 that yields EXACTLY 4 FULL
    train batches and validation chunks [32, 2] => an explicit PARTIAL last
    validation batch, mirroring the commissioned cohort shape (578/194,
    last 16 rows)."""
    candles = _candles(220)
    return _bundle(candles, range(49, 177), range(177, 211), "h-big")


def _request_kwargs(tmp_path, **over):
    kwargs = dict(
        source_run="/tmp/synthetic-source-not-loaded",
        legacy_render_cache=str(tmp_path / "rc"),
        array_cache_dir=str(tmp_path / "array"),
        output_dir=str(tmp_path / "out"),
        mode="calibrate-only",
        device="cpu",
        arm="candles+ema50", seed=0, batch_size=32, epochs=1,
        min_history=50,
        expected_train_rows=128, expected_validation_rows=34,
        max_wall_seconds=900.0, max_rss_mib=4096.0,
        max_vram_mib=4096.0, max_output_bytes=8 * 1024 * 1024,
    )
    kwargs.update(over)
    return kwargs


def _h():
    return importlib.import_module("market_trader.perf1h_ab")


def _script_module():
    spec = importlib.util.spec_from_file_location(
        "serie1_perf1h_ab_under_test", str(SCRIPT))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_render_cache(bundle, out_dir, *, name="render-cache"):
    """Populate a SMALL synthetic PRE-BUILT legacy render cache (RAW pickle
    entries) over the given bundle. Test fixture only."""
    from market_trader.cnn_v2_training import V2Cache, _cohort_fingerprint
    from market_trader import perf1g_probe as g
    tr, va = g._eligible_rows(bundle, 50)
    rows = tr + va
    out = Path(out_dir) / name
    view = V2Cache(rows, bundle.candles, SPEC, train_count=len(tr),
                   cache_dir=str(out), cache_key=_cohort_fingerprint(
                       bundle.candles))
    for i in range(view.row_count):
        view.row(i)  # renders + stores RAW entries (fixture preparation)
    return out, view, rows


def _build_array_cache(bundle, out_dir):
    mod = importlib.import_module("market_trader.v2_array_cache")
    out = Path(out_dir)
    built = mod.build_array_cache(
        _Cohort(bundle.candles, bundle.train, bundle.validation),
        SPEC, str(out), None, min_history=50)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    opened = mod.open_array_cache(str(out), manifest["identity"])
    return opened, out


@pytest.fixture(scope="module")
def big_world(tmp_path_factory):
    """ONE shared synthetic big world (module-scoped: the render/array cache
    builds are the expensive part; every consumer treats them READ-ONLY)."""
    root = tmp_path_factory.mktemp("h-big-world")
    bundle = _big_bundle()
    rc_dir, view, rows = _build_render_cache(bundle, root)
    array_cache, array_dir = _build_array_cache(bundle, root / "array")
    return {
        "root": root, "bundle": bundle, "rows": rows,
        "rc_dir": rc_dir, "view": view,
        "array_cache": array_cache, "array_dir": array_dir,
        "source_provider": lambda: bundle,
        "array_provider": lambda: array_cache,
    }


def _dir_snapshot(root):
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in Path(root).rglob("*") if p.is_file()}


# ---------------------------------------------------------------------------
# 1. Module boundaries: no side effects on import; fixed recipe constants
# ---------------------------------------------------------------------------

def test_module_and_script_import_are_side_effect_free(tmp_path):
    """Importing perf1h_ab / the script must NOT auto-start, auto-build or
    measure anything (contract §2: '--mode ist Pflicht, kein automatischer
    Start durch Import')."""
    before_cwd = _dir_snapshot(tmp_path)
    h = _h()
    module = _script_module()
    assert callable(h.run_ab) and callable(h.validate_ab_request)
    assert callable(getattr(module, "main", None))
    assert _dir_snapshot(tmp_path) == before_cwd
    # The script's module object exposes no execution side effects:
    assert not hasattr(module, "_auto_ran")


def test_default_parity_tolerance_is_exactly_zero():
    h = _h()
    assert h.PARITY_TOLERANCE_DEFAULT == 0.0
    assert isinstance(h.PARITY_TOLERANCE_DEFAULT, float)
    assert h.PARITY_TOLERANCE == 0.0
    # A non-zero tolerance is REFUSED (no loosening knob exists for H).
    kwargs = _request_kwargs(Path("/tmp/x-unused"), parity_tolerance=1e-5)
    with pytest.raises(Exception):
        h.validate_ab_request(**kwargs)


def test_modes_are_exactly_the_two_commissioned_modes():
    h = _h()
    assert h.MODES == ("calibrate-only", "paired-epoch")


# ---------------------------------------------------------------------------
# 2. Request validation (fail-closed; fixed recipe enforced)
# ---------------------------------------------------------------------------

def test_validate_request_requires_mode_and_fixed_recipe(tmp_path):
    h = _h()
    req = h.validate_ab_request(**_request_kwargs(tmp_path))
    assert req.mode == "calibrate-only"
    assert req.batch_size == 32 and req.seed == 0 and req.epochs == 1
    assert req.arm == "candles+ema50"

    for field, value in (
            ("mode", None), ("mode", "full"), ("mode", ""),
            ("device", "tpu"), ("arm", "candles"), ("seed", 1),
            ("batch_size", 16), ("epochs", 2),
            ("max_wall_seconds", 0.0), ("max_wall_seconds", float("nan")),
            ("max_rss_mib", -5.0), ("max_vram_mib", float("inf")),
            ("max_output_bytes", 0),
            ("source_run", "  "), ("legacy_render_cache", ""),
            ("array_cache_dir", ""), ("output_dir", ""),
            ("expected_train_rows", 0), ("expected_validation_rows", -1),
    ):
        kwargs = _request_kwargs(tmp_path)
        if value is None:
            kwargs.pop(field)
        else:
            kwargs[field] = value
        with pytest.raises(Exception):
            h.validate_ab_request(**kwargs)
    kwargs = _request_kwargs(tmp_path)
    kwargs.pop("device")
    with pytest.raises(Exception, match="missing required"):
        h.validate_ab_request(**kwargs)
    kwargs = _request_kwargs(tmp_path)
    kwargs["unknown_knob"] = 1
    with pytest.raises(Exception, match="unknown arguments"):
        h.validate_ab_request(**kwargs)


def test_known_cohort_constants_match_the_contract():
    h = _h()
    assert h.KNOWN_COHORT_TRAIN_ROWS == 18496
    assert h.KNOWN_COHORT_VALIDATION_ROWS == 6192
    assert h.FIXED_BATCH_SIZE == 32
    assert h.FIXED_EPOCHS == 1
    assert h.FIXED_SEED == 0
    assert h.FIXED_ARM == "candles+ema50"
    assert h.BACKEND_ORDER == ("legacy", "array")
    # Calibration shape fixed by contract §3: 1 warmup + 4 measured train
    # steps + 2 measured validation batches (first full + last partial).
    assert h.CALIB_WARMUP_STEPS == 1
    assert h.CALIB_TRAIN_STEPS == 4
    assert h.CALIB_VAL_BATCHES == 2
    # Budget policy fixed by contract §3: 50% reserve + 60 s finalization.
    assert h.RESERVE_FRACTION == 0.5
    assert h.FINALIZATION_SECONDS == 60.0
    assert h.VALIDATION_PASSES_PER_BACKEND == 3


# ---------------------------------------------------------------------------
# 3. Cohort confirmation + calibration selection (pure functions)
# ---------------------------------------------------------------------------

def test_cohort_confirmation_confirms_or_stops():
    h = _h()
    proof = h.confirm_cohort_counts(
        eligible_train=[object()] * 97, eligible_val=[object()] * 34,
        expected_train_rows=97, expected_validation_rows=34,
        batch_size=32)
    assert proof["confirmed"] is True
    assert proof["train_batches"] == 4
    assert proof["validation_chunks"] == 2
    assert proof["last_validation_chunk_rows"] == 2
    with pytest.raises(Exception, match="DEVIATES"):
        h.confirm_cohort_counts(
            eligible_train=[object()] * 96, eligible_val=[object()] * 34,
            expected_train_rows=97, expected_validation_rows=34,
            batch_size=32)


def test_calibration_selection_is_deterministic_with_endpoints():
    h = _h()
    sel = h.select_calibration_selection(train_count=97,
                                         validation_count=34,
                                         batch_size=32)
    assert sel["train_batch_positions"] == [0, 1, 2, 3]
    assert len(sel["train_batch_row_indices"]) == 4
    assert sel["train_batch_row_indices"][0][:3] == [0, 1, 2]
    assert sel["validation_first_chunk_rows"] == 32
    assert sel["validation_last_chunk_rows"] == 2
    assert sel["last_chunk_partial"] is True
    # Row/batch IDs are concrete and reproducible (saved BEFORE execution).
    sel2 = h.select_calibration_selection(train_count=97,
                                          validation_count=34,
                                          batch_size=32)
    assert sel == sel2
    # Endpoints included on a longer canonical batch list, integer floor.
    sel3 = h.select_calibration_selection(train_count=578 * 32,
                                          validation_count=194 * 32 - 16,
                                          batch_size=32)
    assert sel3["train_batch_positions"][0] == 0
    assert sel3["train_batch_positions"][-1] == 577
    assert len(set(sel3["train_batch_positions"])) == 4
    # Too-small cohorts fail closed (no silent adaptation).
    with pytest.raises(Exception):
        h.select_calibration_selection(train_count=8, validation_count=6,
                                       batch_size=32)
    with pytest.raises(Exception):
        h.select_calibration_selection(train_count=97, validation_count=3,
                                       batch_size=32)


# ---------------------------------------------------------------------------
# 4. Phase observer in the EXISTING trainer (additive; absent => unchanged)
# ---------------------------------------------------------------------------

def _tiny_caches(tmp_path):
    bundle = _small_bundle()
    from market_trader.cnn_v2_training import V2Cache
    tr, va = bundle.train, bundle.validation
    legacy = V2Cache(tr + va, bundle.candles, SPEC, train_count=len(tr))
    array_cache, _ = _build_array_cache(bundle, tmp_path / "array-tiny")
    return legacy, array_cache, bundle


def test_phase_observer_signature_defaults_to_none():
    from market_trader.cnn_v2_training import fit_v2_model
    sig = inspect.signature(fit_v2_model)
    assert "phase_observer" in sig.parameters
    assert sig.parameters["phase_observer"].default is None
    assert sig.parameters["phase_observer"].kind == inspect.Parameter.KEYWORD_ONLY


def test_phase_observer_absent_leaves_path_behaviourally_identical(tmp_path):
    """With phase_observer=None the existing path is unchanged: two runs
    without an observer are bit-identical, AND a no-op observer produces
    bit-identical weights/info (the observer only measures)."""
    from market_trader.cnn_v2_training import fit_v2_model
    legacy, _, bundle = _tiny_caches(tmp_path)
    kwargs = dict(seed=0, epochs=1, batch_size=4, device="cpu")
    m1, i1 = fit_v2_model(legacy, bundle.train, bundle.validation, SPEC,
                          **kwargs)
    m2, i2 = fit_v2_model(legacy, bundle.train, bundle.validation, SPEC,
                          **kwargs)
    w1 = {k: v.tolist() for k, v in m1.state_dict().items()}
    w2 = {k: v.tolist() for k, v in m2.state_dict().items()}
    assert w1 == w2 and i1 == i2

    events = []

    def noop(phase, event, epoch_index):
        events.append((phase, event, epoch_index))

    m3, i3 = fit_v2_model(legacy, bundle.train, bundle.validation, SPEC,
                          phase_observer=noop, **kwargs)
    w3 = {k: v.tolist() for k, v in m3.state_dict().items()}
    assert w3 == w1 and i3 == i1
    assert events  # the observer really saw the phases


def test_phase_observer_event_sequence_separates_validation_passes(tmp_path):
    from market_trader.cnn_v2_training import fit_v2_model
    legacy, _, bundle = _tiny_caches(tmp_path)
    events = []

    def rec(phase, event, epoch_index):
        events.append((phase, event, epoch_index))

    fit_v2_model(legacy, bundle.train, bundle.validation, SPEC,
                 seed=0, epochs=1, batch_size=4, device="cpu",
                 phase_observer=rec)
    train_starts = [e for e in events if e == ("train_epoch", "start", 0)]
    train_ends = [e for e in events if e == ("train_epoch", "end", 0)]
    val_events = [e for e in events if e[0] == "validation_epoch"]
    final_events = [e for e in events if e[0] == "final_validation"]
    restore_events = [e for e in events if e[0] == "checkpoint_restore"]
    assert train_starts and train_ends
    # Exactly ONE epochal validation (epoch 0) — separated from the trainer's
    # EXTRA final validation pass (epoch_index None, exactly once).
    assert val_events == [("validation_epoch", "start", 0),
                          ("validation_epoch", "end", 0)]
    assert final_events == [("final_validation", "start", None),
                            ("final_validation", "end", None)]
    assert restore_events == [("checkpoint_restore", "start", None),
                              ("checkpoint_restore", "end", None)]
    # 0-based epoch indices; multi-epoch runs walk 0..n-1.
    events.clear()
    fit_v2_model(legacy, bundle.train, bundle.validation, SPEC,
                 seed=0, epochs=2, batch_size=4, device="cpu",
                 phase_observer=rec)
    idx_seen = sorted({e[2] for e in events
                       if e[0] in ("train_epoch", "validation_epoch")})
    assert idx_seen == [0, 1]


def test_phase_observer_errors_abort_the_fit(tmp_path):
    from market_trader.cnn_v2_training import fit_v2_model
    legacy, _, bundle = _tiny_caches(tmp_path)

    def boom(phase, event, epoch_index):
        raise RuntimeError("observer failure")

    with pytest.raises(RuntimeError, match="observer failure"):
        fit_v2_model(legacy, bundle.train, bundle.validation, SPEC,
                     seed=0, epochs=1, batch_size=4, device="cpu",
                     phase_observer=boom)


def test_phase_recorder_monotone_gpu_synchronised_walltime(tmp_path,
                                                           monkeypatch):
    """The harness phase recorder proves MONOTONE wall time with device
    synchronization at phase boundaries (GPU sync counted; on CUDA the event
    spans are reported SEPARATELY, never summed into the CPU span)."""
    h = _h()
    syncs = {"n": 0}
    real_sync = h.sync_device

    def counting_sync(device):
        syncs["n"] += 1
        return real_sync(device)

    monkeypatch.setattr(h, "sync_device", counting_sync)
    rec = h.PhaseRecorder(torch.device("cpu"))
    for phase, idx in (("train_epoch", 0), ("validation_epoch", 0),
                       ("checkpoint_restore", None),
                       ("final_validation", None)):
        time.sleep(0.001)
        rec(phase, "start", idx)
        time.sleep(0.001)
        rec(phase, "end", idx)
    assert syncs["n"] >= 8  # sync at every phase boundary
    spans = rec.span_records()
    assert len(spans) == 4
    ends = [s["end_t"] for s in spans]
    assert ends == sorted(ends)  # monotone
    assert all(s["seconds"] >= 0.0 for s in spans)
    assert all(s["gpu_event_seconds"] is None for s in spans)  # cpu: no events
    assert "monotonic" in spans[0]["timing_method"]
    # Malformed sequences are refused (the observer contract fails closed).
    with pytest.raises(Exception):
        rec("train_epoch", "end", 0)
    rec("train_epoch", "start", 0)
    with pytest.raises(Exception):
        rec("bogus_phase", "start", 0)


# ---------------------------------------------------------------------------
# 5. BOTH backends REALLY trained through the existing trainer (one epoch)
# ---------------------------------------------------------------------------

def test_both_backends_really_trained_one_epoch_each(tmp_path):
    h = _h()
    legacy, array_cache, bundle = _tiny_caches(tmp_path)
    recs = {}
    for backend, cache in ((h.INPUT_BACKEND_LEGACY, legacy),
                           (h.INPUT_BACKEND_ARRAY, array_cache)):
        rec = h.run_backend_epoch(cache, backend, SPEC, torch.device("cpu"),
                                  seed=0, batch_size=4, epochs=1,
                                  validation_rows=bundle.validation)
        recs[backend] = rec
        assert rec["training_info"]["epochs_run"] == 1
        assert rec["training_info"]["input_backend"] == backend
        # Training REALLY happened: the final state differs from the initial
        # state (a projected/skipped run can never produce this).
        assert rec["final_state_checksum"] != rec["initial_state_checksum"]
        assert rec["primary_epoch_wall_seconds"] is not None
        assert len(rec["predictions"]) == len(bundle.validation)
    # Identical seeded initial state across backends; exact parity holds.
    assert (recs["legacy"]["initial_state_checksum"]
            == recs["array"]["initial_state_checksum"])
    parity = h.compare_epoch_parity(recs["legacy"], recs["array"])
    assert parity["passed"] is True
    assert parity["tolerance"] == 0.0
    # The array run is MEASURED independently — never derived as
    # legacy-minus-input-plus-array (contract §2/H1).
    assert recs["array"]["measurement_kind"] == "real_fit_v2_model"
    assert "derived" not in json.dumps(
        {k: v for k, v in recs["array"].items() if not k.startswith("_")}
    ).lower() or recs["array"]["measurement_kind"] == "real_fit_v2_model"


# ---------------------------------------------------------------------------
# 6. Warm contract: fail-closed on miss/wrong-source/double-normalization
# ---------------------------------------------------------------------------

def test_warm_open_fails_on_missing_entry_without_write_fallback(tmp_path):
    h = _h()
    bundle = _small_bundle()
    rc_dir, view, rows = _build_render_cache(bundle, tmp_path / "rc-home")
    from market_trader import perf1g_probe as g
    el_tr, el_va = g._eligible_rows(bundle, 50)
    # Remove ONE commissioned entry, then snapshot the tree.
    Path(view._disk_path(3)).unlink()
    before = _dir_snapshot(rc_dir)
    with pytest.raises(Exception):
        h.open_warm_legacy_for_h(render_cache_dir=rc_dir, source=bundle,
                                 rows=el_tr + el_va,
                                 train_count=len(el_tr), spec=SPEC)
    after = _dir_snapshot(rc_dir)
    # NO write fallback / re-render / auto-build: the tree gained NOTHING
    # and lost NOTHING beyond the entry removed above.
    assert set(after) <= set(before)
    assert len(after) == len(before)


def test_warm_audit_detects_wrong_source_and_double_normalization(tmp_path):
    h = _h()
    from market_trader import perf1g_probe as g
    from market_trader.performance_probe import ReadOnlyRenderCache
    bundle = _small_bundle()
    rc_dir, view, rows = _build_render_cache(bundle, tmp_path / "rc-audit")
    el_tr, el_va = g._eligible_rows(bundle, 50)
    all_rows = el_tr + el_va
    # (a) TAMPER one entry (wrong-source/pre-normalized semantics).
    path = Path(view._disk_path(2))
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    image_flat, numeric, target = data["input"]
    numeric = tuple((v + 1.0 if j == 0 else v) for j, v in enumerate(numeric))
    with open(path, "wb") as fh:
        pickle.dump({"input": (image_flat, numeric, target)}, fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    inner = view
    zscore = g.fit_legacy_train_stats(bundle, all_rows, len(el_tr), SPEC)
    reader = ReadOnlyRenderCache(inner)
    adapter = g.WarmLegacyRenderCache(inner, reader=reader, zscore=zscore)
    audit = g.audit_legacy_numerics_single_pass(
        adapter, source=bundle, rows=all_rows, spec=SPEC,
        indices=[2])
    assert audit["passed"] is False
    assert audit["problems"]
    # Restore the entry; (b) DOUBLE-NORMALIZATION detector: an adapter that
    # applies the stats TWICE at egress must be flagged.
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    image_flat, numeric_t, target = data["input"]
    numeric = tuple(v - 1.0 if j == 0 else v for j, v in enumerate(numeric_t))
    with open(path, "wb") as fh:
        pickle.dump({"input": (image_flat, numeric, target)}, fh,
                    protocol=pickle.HIGHEST_PROTOCOL)

    class DoubleNormAdapter(g.WarmLegacyRenderCache):
        def row(self, i):
            image_flat, numeric, target = super().row(i)
            return image_flat, self._zscore.apply(numeric), target

    reader2 = ReadOnlyRenderCache(inner)
    dbl = DoubleNormAdapter(inner, reader=reader2, zscore=zscore)
    audit2 = g.audit_legacy_numerics_single_pass(
        dbl, source=bundle, rows=all_rows, spec=SPEC, indices=[5])
    assert audit2["passed"] is False
    assert any("DOUBLE" in p or "double" in p for p in audit2["problems"])


def test_import_creates_no_full_cache(tmp_path, monkeypatch):
    """No cache build happens implicitly anywhere in the H package import
    or request validation (the ONLY cache creation is the explicit, separate
    commission step)."""
    before = _dir_snapshot(tmp_path)
    h = _h()
    h.validate_ab_request(**_request_kwargs(tmp_path))
    assert _dir_snapshot(tmp_path) == before


# ---------------------------------------------------------------------------
# 7. Budget gate (pure function; contract §3 arithmetic)
# ---------------------------------------------------------------------------

def _bases(train_s=1.0, val_s=0.5):
    return {b: {"max_train_step_seconds": train_s,
                "max_validation_batch_seconds": val_s}
            for b in ("legacy", "array")}


def test_budget_gate_setup_once_backends_summed_reserve_finalization():
    h = _h()
    gate = h.evaluate_paired_epoch_budget(
        elapsed_wall_seconds=100.0, wall_limit_seconds=1000.0,
        per_backend_bases=_bases(train_s=2.0, val_s=1.0),
        train_batches_per_backend=4, validation_chunk_count=2,
        backends=("legacy", "array"))
    # Per backend: 4 train steps * 2s + 2 val chunks * 3 passes * 1s = 14s;
    # BOTH backends summed = 28s; +50% reserve = 14s; +60s finalization.
    assert gate["per_backend_projection_seconds"]["legacy"] == pytest.approx(14.0)
    assert gate["projected_remaining_work_seconds"] == pytest.approx(28.0)
    assert gate["reserve_seconds"] == pytest.approx(14.0)
    assert gate["finalization_seconds"] == pytest.approx(60.0)
    assert gate["required_seconds"] == pytest.approx(102.0)
    # Elapsed (INCLUDING setup+calibration) subtracted exactly ONCE.
    assert gate["remaining_budget_seconds"] == pytest.approx(900.0)
    assert gate["fits_remaining_budget"] is True


def test_budget_gate_counts_extra_evaluations_explicitly():
    h = _h()
    base = dict(elapsed_wall_seconds=0.0, wall_limit_seconds=100000.0,
                per_backend_bases=_bases(train_s=1.0, val_s=1.0),
                train_batches_per_backend=4, validation_chunk_count=2,
                backends=("legacy", "array"))
    g3 = h.evaluate_paired_epoch_budget(**base)
    assert h.VALIDATION_PASSES_PER_BACKEND == 3  # epochal + final + prognose
    g5 = h.evaluate_paired_epoch_budget(**{**base,
                                           "validation_passes_per_backend": 5})
    # More evaluations on the actual path => MORE budgeted work, counted.
    assert g5["projected_remaining_work_seconds"] > \
        g3["projected_remaining_work_seconds"]
    delta = g5["projected_remaining_work_seconds"] - \
        g3["projected_remaining_work_seconds"]
    assert delta == pytest.approx(2 * 2 * 2 * 1.0)  # 2 extra passes*chunks*bases... conservative


def test_budget_gate_refuses_when_remaining_insufficient_or_basis_missing():
    h = _h()
    gate = h.evaluate_paired_epoch_budget(
        elapsed_wall_seconds=990.0, wall_limit_seconds=1000.0,
        per_backend_bases=_bases(train_s=10.0, val_s=5.0),
        train_batches_per_backend=4, validation_chunk_count=2,
        backends=("legacy", "array"))
    assert gate["fits_remaining_budget"] is False
    assert gate["problems"]
    # Missing / non-finite / zero bases are NEVER substituted as zero cost.
    for bad in (None, float("nan"), 0.0, -1.0):
        bases = _bases()
        bases["legacy"]["max_train_step_seconds"] = bad
        gate2 = h.evaluate_paired_epoch_budget(
            elapsed_wall_seconds=0.0, wall_limit_seconds=100000.0,
            per_backend_bases=bases, train_batches_per_backend=4,
            validation_chunk_count=2, backends=("legacy", "array"))
        assert gate2["fits_remaining_budget"] is False
        assert gate2["problems"]
    # Negative or missing elapsed is never a go.
    for bad_elapsed in (-5.0, None, float("nan")):
        gate3 = h.evaluate_paired_epoch_budget(
            elapsed_wall_seconds=bad_elapsed, wall_limit_seconds=100000.0,
            per_backend_bases=_bases(), train_batches_per_backend=4,
            validation_chunk_count=2, backends=("legacy", "array"))
        assert gate3["fits_remaining_budget"] is False


def test_budget_gate_second_backend_scope_budgets_only_the_remainder():
    h = _h()
    gate = h.evaluate_paired_epoch_budget(
        elapsed_wall_seconds=200.0, wall_limit_seconds=1000.0,
        per_backend_bases=_bases(train_s=1.0, val_s=1.0),
        train_batches_per_backend=4, validation_chunk_count=2,
        backends=("array",))  # re-check before the SECOND backend only
    assert gate["per_backend_projection_seconds"].keys() == {"array"}
    # One backend: 4*1 + 2*3*1 = 10s; +50% = 5s; +60s.
    assert gate["projected_remaining_work_seconds"] == pytest.approx(10.0)
    assert gate["required_seconds"] == pytest.approx(75.0)
    assert gate["remaining_budget_seconds"] == pytest.approx(800.0)
    assert gate["fits_remaining_budget"] is True


# ---------------------------------------------------------------------------
# 8. Fixed parity contract trips (tolerance stays 0.0)
# ---------------------------------------------------------------------------

def _parity_pair(tmp_path, perturb=None):
    h = _h()
    legacy, array_cache, bundle = _tiny_caches(tmp_path)
    device = torch.device("cpu")
    rec_l = h.run_backend_epoch(legacy, "legacy", SPEC, device, seed=0,
                                batch_size=4, epochs=1,
                                validation_rows=bundle.validation)
    rec_a = h.run_backend_epoch(array_cache, "array", SPEC, device, seed=0,
                                batch_size=4, epochs=1,
                                validation_rows=bundle.validation)
    if perturb == "weights":
        state = {k: v.clone() for k, v in rec_a["_final_state"].items()}
        key = sorted(state)[0]
        state[key] = state[key] + 1e-6
        rec_a = dict(rec_a)
        rec_a["_final_state"] = state
        rec_a["final_state_checksum"] = h._tensor_map_checksum(state)
    elif perturb == "prediction":
        rec_a = dict(rec_a)
        preds = [dict(p) for p in rec_a["predictions"]]
        preds[1]["predicted"] = preds[1]["predicted"] + 1e-9
        preds[1]["predicted_hex"] = float(preds[1]["predicted"]).hex()
        rec_a["predictions"] = preds
    elif perturb == "order":
        rec_a = dict(rec_a)
        preds = [dict(p) for p in rec_a["predictions"]]
        preds[0], preds[1] = preds[1], preds[0]
        rec_a["predictions"] = preds
    elif perturb == "target":
        rec_a = dict(rec_a)
        preds = [dict(p) for p in rec_a["predictions"]]
        preds[0]["actual"] = preds[0]["actual"] + 1e-12
        preds[0]["actual_hex"] = float(preds[0]["actual"]).hex()
        rec_a["predictions"] = preds
    return rec_l, rec_a


def test_parity_passes_on_untouched_pair(tmp_path):
    rec_l, rec_a = _parity_pair(tmp_path)
    parity = _h().compare_epoch_parity(rec_l, rec_a)
    assert parity["passed"] is True
    assert parity["tolerance"] == 0.0
    assert parity["initial_state_checksums_equal"] is True


@pytest.mark.parametrize("perturb", ["weights", "prediction", "order",
                                     "target"])
def test_parity_contract_trips_on_deliberate_divergence(tmp_path, perturb):
    rec_l, rec_a = _parity_pair(tmp_path, perturb=perturb)
    parity = _h().compare_epoch_parity(rec_l, rec_a)
    assert parity["passed"] is False
    assert parity["problems"]
    # Maximalfehler je Parameter/Prognose/Metrik + betroffene IDs bleiben
    # auch beim Fehler erhalten (contract §4).
    assert parity["final_weight_max_abs_error"] > 0.0 or \
        parity["problems"]
    if perturb == "weights":
        assert any(v > 0.0 for v in
                   parity["final_weight_max_abs_error_by_parameter"].values())
    if perturb == "order":
        assert parity["predictions_chronologically_ordered_equal"] is False


def test_parity_mse_definitions_are_never_conflated(tmp_path):
    """Selection-MSE (v2_metrics definition over raw python-float points) and
    the trainer's tensor-reduced final_validation_mse are DIFFERENT
    definitions; each is compared backend-crosswise EXACTLY, and a divergence
    in EITHER trips the contract."""
    rec_l, rec_a = _parity_pair(tmp_path)
    parity = _h().compare_epoch_parity(rec_l, rec_a)
    assert "selection_mse" in parity
    assert "final_validation_mse_tensor_definition" in parity
    assert parity["selection_mse"]["definition"] != \
        parity["final_validation_mse_tensor_definition"]["definition"]
    # Deliberately diverge the selection MSE only => still trips.
    rec_a2 = dict(rec_a)
    metrics = dict(rec_a["metrics"])
    metrics["validation_mse"] = metrics["validation_mse"] + 1e-12
    rec_a2["metrics"] = metrics
    parity2 = _h().compare_epoch_parity(rec_l, rec_a2)
    assert parity2["passed"] is False
    assert any("selection" in p.lower() or "mse" in p.lower()
               for p in parity2["problems"])


# ---------------------------------------------------------------------------
# 9. Modes differ: calibrate-only is NOT an H acceptance; seal discipline
# ---------------------------------------------------------------------------

def _green_paired_report(request):
    h = _h()
    report = h.init_ab_report(request)
    report["mode"] = request.mode
    report["backends"]["legacy"].update({
        "completion": "completed", "epochs_run": 1,
        "measurement_kind": "real_fit_v2_model",
        "primary_epoch_wall_seconds": 10.0,
        "predictions_recorded": 34, "reload_verified": True})
    report["backends"]["array"].update({
        "completion": "completed", "epochs_run": 1,
        "measurement_kind": "real_fit_v2_model",
        "primary_epoch_wall_seconds": 5.0,
        "predictions_recorded": 34, "reload_verified": True})
    report["parity"] = {"passed": True, "tolerance": 0.0, "problems": []}
    report["environment"]["device_requested"] = "cuda"
    report["environment"]["cuda_available"] = True
    report["gpu_evidence"] = {
        "collected": True, "resolved_device": "cuda:0",
        "torch_cuda_available": True, "event_timed_operations": 4,
        "peak_allocated_mib": 100.0, "peak_reserved_mib": 200.0,
        "memory_scope": "OWN-process torch caching-allocator counters only",
        "observed_device_assignments": [{"object": "model",
                                         "device": "cuda:0"}]}
    report["caps"]["hits"] = []
    return report


def test_calibrate_only_completed_is_never_h_acceptance():
    h = _h()
    report = _green_paired_report(
        h.validate_ab_request(**_request_kwargs(Path("/tmp/x-unused"),
                                                mode="calibrate-only")))
    report["mode"] = "calibrate-only"
    passed, reasons = h.determine_h_acceptance(report)
    assert passed is False
    assert any("calibrate" in r.lower() for r in reasons)


def test_acceptance_requires_everything_and_cpu_is_never_gpu_acceptance():
    h = _h()
    req = h.validate_ab_request(**_request_kwargs(Path("/tmp/x-unused"),
                                                  mode="paired-epoch"))
    report = _green_paired_report(req)
    # CPU request: technically completable, but NEVER a GPU/H acceptance.
    report["environment"]["device_requested"] = "cpu"
    report["environment"]["cuda_available"] = False
    report["gpu_evidence"] = {"collected": False,
                              "collection_status": "not_applicable_cpu_request"}
    passed, reasons = h.determine_h_acceptance(report)
    assert passed is False
    assert any("cpu" in r.lower() or "gpu" in r.lower() for r in reasons)
    # Full green cuda paired-epoch WITH evidence => acceptance.
    report2 = _green_paired_report(req)
    passed2, reasons2 = h.determine_h_acceptance(report2)
    assert passed2 is True and reasons2 == []
    # Partial abort / skipped backend / missing prognoses / reload error /
    # parity failure all stay NON-success.
    for mutation in ("partial", "skipped", "no_preds", "reload", "parity"):
        broken = _green_paired_report(req)
        if mutation == "partial":
            broken["backends"]["array"]["completion"] = "aborted_mid_operation"
        elif mutation == "skipped":
            broken["backends"]["array"]["completion"] = "not_started"
        elif mutation == "no_preds":
            broken["backends"]["legacy"]["predictions_recorded"] = 0
        elif mutation == "reload":
            broken["backends"]["array"]["reload_verified"] = False
        elif mutation == "parity":
            broken["parity"] = {"passed": False, "problems": ["x"]}
        passed_b, reasons_b = h.determine_h_acceptance(broken)
        assert passed_b is False, mutation
        assert reasons_b


def test_seal_downgrades_cuda_run_without_genuine_evidence():
    h = _h()
    req = h.validate_ab_request(**_request_kwargs(Path("/tmp/x-unused"),
                                                  mode="paired-epoch"))
    report = _green_paired_report(req)
    report["gpu_evidence"] = {"collected": False,
                              "collection_status": "never_attempted"}
    h.seal_ab_report(report, status="completed", exit_code=0, reason=None,
                     t_start=time.monotonic())
    assert report["status"] == "failed"
    assert report["exit_code"] == 4  # missing GPU evidence, never 0


def test_seal_keeps_parity_failure_failed_even_with_proof():
    h = _h()
    req = h.validate_ab_request(**_request_kwargs(Path("/tmp/x-unused"),
                                                  mode="paired-epoch"))
    report = _green_paired_report(req)
    report["parity"] = {"passed": False, "problems": ["weights differ"]}
    h.seal_ab_report(report, status="failed", exit_code=3, reason="gate",
                     t_start=time.monotonic())
    assert report["status"] == "failed"
    assert report["exit_code"] == 3
    assert report["h_acceptance_passed"] is False


# ---------------------------------------------------------------------------
# 10. Private artifact persistence + reload verification (no arbitrary
#     pickle deserialization of foreign objects)
# ---------------------------------------------------------------------------

def test_state_persistence_roundtrips_and_corruption_fails_closed(tmp_path):
    h = _h()
    legacy, array_cache, bundle = _tiny_caches(tmp_path)
    device = torch.device("cpu")
    rec = h.run_backend_epoch(legacy, "legacy", SPEC, device, seed=0,
                              batch_size=4, epochs=1,
                              validation_rows=bundle.validation)
    out = tmp_path / "private"
    zstats = h.NumericZScoreStats((50,), (100.0,), (2.0,))
    proof = h.persist_private_artifacts(
        out, records={"legacy": rec}, zscore_manifest=zstats.to_manifest(),
        spec_signature=h.input_signature(SPEC))
    assert proof["states"]["legacy"]["parameters"] > 0
    # Reload reproduces the recorded predictions bit-exactly on the
    # calibration validation batches with the PERSISTED train stats.
    from market_trader import perf1g_probe as g
    el_tr, el_va = g._eligible_rows(bundle, 50)
    val_positions = list(range(len(el_tr), len(el_tr) + 2))  # first full-ish
    result = h.verify_final_state_reload(
        out, records={"legacy": rec}, caches={"legacy": legacy}, spec=SPEC,
        device=device, validation_positions=val_positions)
    assert result["verified"] is True
    assert result["problems"] == []
    # Corrupt ONE state file => checksum mismatch => fail closed (error,
    # never a silent pass).
    manifest_path = out / "private" / "states" / "legacy" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    first_file = manifest["parameters"][0]["file"]
    blob = bytearray((out / "private" / "states" / "legacy" / first_file)
                     .read_bytes())
    blob[0] ^= 0xFF
    (out / "private" / "states" / "legacy" / first_file).write_bytes(bytes(blob))
    with pytest.raises(Exception):
        h.verify_final_state_reload(
            out, records={"legacy": rec}, caches={"legacy": legacy},
            spec=SPEC, device=device, validation_positions=val_positions)


# ---------------------------------------------------------------------------
# 11. Orchestrator on the synthetic big world (CPU; calibrate-only + gate)
# ---------------------------------------------------------------------------

def _run_big(world, tmp_path, **over):
    h = _h()
    kwargs = _request_kwargs(
        tmp_path,
        legacy_render_cache=str(world["rc_dir"]),
        array_cache_dir=str(world["array_dir"]),
        output_dir=str(tmp_path / "out"),
        expected_train_rows=128, expected_validation_rows=34,
        **over)
    request = h.validate_ab_request(**kwargs)
    return h.run_ab(request, source_provider=world["source_provider"],
                    array_cache_provider=world["array_provider"])


def test_orchestrator_calibrate_only_completes_but_is_not_h_acceptance(
        big_world, tmp_path):
    h = _h()
    report = _run_big(big_world, tmp_path, mode="calibrate-only")
    assert report["format"] == h.REPORT_FORMAT
    assert report["status"] == "completed"
    assert report["exit_code"] == 0
    assert report["h_acceptance_passed"] is False
    assert any("calibrate" in r.lower()
               for r in report["h_acceptance"]["reasons"])
    # Calibration really ran per backend: warmup + 4 measured train steps
    # + 2 measured validation batches; selection IDs saved beforehand.
    calib = report["calibration"]
    for backend in ("legacy", "array"):
        rec = calib["backends"][backend]
        assert rec["warmup_steps_executed"] == h.CALIB_WARMUP_STEPS
        assert len(rec["measured_train_steps"]) == h.CALIB_TRAIN_STEPS
        assert len(rec["measured_validation_batches"]) == h.CALIB_VAL_BATCHES
    assert calib["selection_saved_before_execution"] is True
    assert calib["backends"]["legacy"]["max_train_step_seconds"] > 0.0
    # Budget gate persisted with numbers/assumptions/verdict BEFORE stopping.
    gate = report["budget_gates"][0]
    assert gate["fits_remaining_budget"] is True
    assert gate["reserve_seconds"] == pytest.approx(
        h.RESERVE_FRACTION * gate["projected_remaining_work_seconds"])
    assert gate["finalization_seconds"] == pytest.approx(60.0)
    # NO epochs ran in calibrate-only mode.
    assert report["backends"]["legacy"]["completion"] == "not_started"
    assert report["backends"]["array"]["completion"] == "not_started"
    # Warm contract counters: strictly read-only, zero renders/writes/misses.
    counters = report["legacy_cache_counters"]
    assert counters["renders"] == 0 and counters["writes"] == 0
    assert counters["misses"] == 0 and counters["hits"] > 0
    # The report file exists in the NEW output dir and is re-readable.
    report_path = Path(report["_report_path"])
    assert report_path.name == h.REPORT_FILE
    on_disk = json.loads(report_path.read_text(encoding="utf-8"))
    assert on_disk["format"] == h.REPORT_FORMAT
    assert on_disk["h_acceptance_passed"] is False


def test_orchestrator_budget_gate_refusal_blocks_epoch_start(monkeypatch,
                                                             big_world,
                                                             tmp_path):
    """Insufficient remaining budget REFUSES the start of the full epochs
    (aborted, non-zero exit); the gate numbers are persisted BEFORE the
    failure; no backend epoch begins."""
    h = _h()
    real_measure = h.measure_train_step

    def inflate(*args, **kwargs):
        rec = real_measure(*args, **kwargs)
        rec["timing"]["total_seconds"] = 5000.0
        return rec

    monkeypatch.setattr(h, "measure_train_step", inflate)
    report = _run_big(big_world, tmp_path, mode="paired-epoch",
                      max_wall_seconds=300.0)
    assert report["status"] == "aborted"
    assert report["exit_code"] != 0
    assert report["h_acceptance_passed"] is False
    assert report["backends"]["legacy"]["completion"] == "not_started"
    assert report["backends"]["array"]["completion"] == "not_started"
    gate = report["budget_gates"][-1]
    assert gate["fits_remaining_budget"] is False
    assert gate["problems"]
    assert gate["required_seconds"] > gate["remaining_budget_seconds"]


def test_orchestrator_paired_epoch_green_on_cpu_is_completed_but_not_gpu(
        big_world, tmp_path):
    """A FULLY GREEN paired-epoch run on CPU completes technically (exit 0)
    with exact parity + reload verification, but is NEVER presented as GPU
    acceptance (h_acceptance_passed stays False with explicit reasons)."""
    h = _h()
    report = _run_big(big_world, tmp_path, mode="paired-epoch")
    assert report["status"] == "completed"
    assert report["exit_code"] == 0
    assert report["h_acceptance_passed"] is False
    reasons = report["h_acceptance"]["reasons"]
    assert any("cpu" in r.lower() or "gpu" in r.lower() for r in reasons)
    # BOTH backends really ran one measured epoch each through the existing
    # trainer (a projected/skipped array run can never reach this state).
    for backend in ("legacy", "array"):
        rec = report["backends"][backend]
        assert rec["completion"] == "completed"
        assert rec["epochs_run"] == 1
        assert rec["measurement_kind"] == "real_fit_v2_model"
        assert rec["primary_epoch_wall_seconds"] > 0.0
        assert rec["predictions_recorded"] == 34
        assert rec["reload_verified"] is True
    # Parity contract PASSED at tolerance 0.0 across the real dual-backend
    # fit; predictions chronologically ordered and bit-identical.
    assert report["parity"]["passed"] is True
    assert report["parity"]["tolerance"] == 0.0
    assert report["parity"]["predictions_chronologically_ordered_equal"] \
        is True
    # Speedup reported from the TWO MEASURED primary epoch wall times, with
    # array_faster_observed SEPARATE from the technical completion.
    speed = report["speedup"]
    assert speed["basis"] == "measured_primary_epoch_wall_times"
    assert isinstance(speed["array_faster_observed"], bool)
    assert speed["legacy_primary_epoch_wall_seconds"] > 0.0
    assert speed["array_primary_epoch_wall_seconds"] > 0.0
    # Setup and total job costs are reported separately and completely.
    assert report["totals"]["setup_total_seconds"] > 0.0
    assert report["totals"]["total_job_wall_seconds"] > 0.0
    assert report["totals"]["calibration_total_seconds"] > 0.0
    # Executed rows/batches actually accounted.
    assert report["execution_accounting"]["rows_executed_legacy_train"] == 128
    assert report["execution_accounting"]["batches_executed_legacy_train"] == 4
    # Cache identity/semantics bound into the report.
    assert report["provenance"]["numeric_semantic_version"] == \
        h.NUMERIC_SEMANTIC_VERSION
    assert report["provenance"]["array_cache_identity"]


def test_orchestrator_refuses_cuda_on_cuda_less_host(tmp_path, monkeypatch):
    h = _h()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    request = h.validate_ab_request(**_request_kwargs(
        tmp_path, mode="paired-epoch", device="cuda"))
    report = h.run_ab(request, source_provider=lambda: _small_bundle(),
                      array_cache_provider=None)
    assert report["status"] in ("failed", "skipped")
    assert report["exit_code"] != 0
    assert report["h_acceptance_passed"] is False


@requires_no_cuda
def test_cli_requires_mode_and_skips_cleanly_without_gpu(tmp_path, capsys):
    module = _script_module()
    base_argv = ["--source-run", "/tmp/nonexistent-source",
                 "--legacy-render-cache", str(tmp_path / "rc"),
                 "--array-cache-dir", str(tmp_path / "array"),
                 "--output-dir", str(tmp_path / "out"),
                 "--device", "cuda", "--cache-state", "warm",
                 "--max-wall-seconds", "60", "--max-rss-mib", "512",
                 "--max-vram-mib", "1024", "--max-output-bytes", "65536"]
    # Missing --mode MUST NOT default to running: argparse refuses.
    with pytest.raises(SystemExit) as exc_info:
        module.main(base_argv)
    assert exc_info.value.code != 0
    assert not (tmp_path / "out").exists()
    # A cuda request on a CUDA-less host SKIPS cleanly with a NON-ZERO exit.
    rc = module.main(base_argv + ["--mode", "calibrate-only"])
    captured = capsys.readouterr()
    assert rc != 0
    assert "SKIPPED" in captured.err
    assert not (tmp_path / "out").exists()


def test_cli_child_mode_validates_and_maps_exit_codes():
    module = _script_module()
    # Documented, stable exit-code mapping; never 0 at a non-completed status.
    assert module._propagate_exit("completed", 0) == 0
    assert module._propagate_exit("aborted", 3) == 3
    assert module._propagate_exit("failed", 1) == 1
    assert module._propagate_exit("failed", 0) == 1  # never exit 0 on failed
    assert module._propagate_exit("completed", 4) == 4


# ---------------------------------------------------------------------------
# 12. H0 — mode-specific genuine-GPU-evidence repair (§H0.1–§H0.4).
#     EVERY test below is CPU/mock/synthetic — NONE of them is GPU evidence
#     or GPU acceptance; a real positive GPU proof requires the separately
#     commissioned run.
# ---------------------------------------------------------------------------

def _fake_phase_evidence(ops=2, device="cuda:0"):
    """Synthetic stand-in for probe.collect_gpu_evidence output (test double
    ONLY — never emitted by production code from mocks)."""
    return {
        "collected": True,
        "resolved_device": device,
        "torch_cuda_available": True,
        "event_timed_operations": ops,
        "peak_allocated_mib": 10.0,
        "peak_reserved_mib": 20.0,
        "memory_scope": "OWN-process torch caching-allocator counters only",
        "observed_device_assignments": [{"object": "model", "device": device}],
        "timing_method": "cuda_events_with_boundary_synchronize",
    }


def _fake_phase_slot(phase, *, collected=True, ops=2, device="cuda:0", **over):
    slot = {
        "collected_from_phase": phase,
        "collection_status": "collected" if collected else "not_started",
        "collected": collected,
        "error": None,
        "backends": {},
        "event_timed_operations": ops if collected else 0,
        "timing_method": ("cuda_events_with_boundary_synchronize"
                          if collected else None),
        "evidence": (_fake_phase_evidence(ops, device) if collected
                     else None),
    }
    slot.update(over)
    return slot


def _h0_report(request, *, calib_slot, epoch_slot):
    h = _h()
    report = h.init_ab_report(request)
    report["environment"]["device_requested"] = "cuda"
    report["environment"]["cuda_available"] = True
    report["gpu_evidence"]["phases"][h.EVIDENCE_PHASE_CALIBRATION] = calib_slot
    report["gpu_evidence"]["phases"][h.EVIDENCE_PHASE_PAIRED_EPOCH] = epoch_slot
    return report


def _green_epoch_slots(request):
    h = _h()
    backends = {}
    for backend in ("legacy", "array"):
        backends[backend] = {
            "completion": "completed", "epochs_run": 1,
            "measurement_kind": "real_fit_v2_model",
            "primary_epoch_wall_seconds": 10.0,
            "predictions_recorded": 34, "reload_verified": True}
    report = _h0_report(
        request,
        calib_slot=_fake_phase_slot(h.EVIDENCE_PHASE_CALIBRATION),
        epoch_slot=_fake_phase_slot(h.EVIDENCE_PHASE_PAIRED_EPOCH))
    report["backends"] = backends
    report["parity"] = {"passed": True, "tolerance": 0.0, "problems": []}
    report["caps"]["hits"] = []
    return report


def test_h0_counting_rule_is_documented_and_span_derived():
    """§H0.1: event_timed_operations derives from ACTUALLY-COMPLETED
    measurement spans (one start/end Event pair = one span), never from
    requested step counts or constants."""
    h = _h()
    assert "COMPLETED" in h.EVENT_SPAN_COUNTING_RULE
    assert "start/end" in h.EVENT_SPAN_COUNTING_RULE
    # Pure counting over executed records: one completed span each.
    assert h.completed_epoch_span_count({}) == 0
    records = {
        "legacy": {"phase_spans": [{}, {}, {}]},
        "array": {"phase_spans": [{}]},
    }
    assert h.completed_epoch_span_count(records) == 4  # NOT *2, NOT constant
    # A record without spans contributes NOTHING (unrun work never counted).
    assert h.completed_epoch_span_count(
        {"legacy": {"phase_spans": []}}) == 0


def test_h0_calibrate_only_seals_completed_with_valid_calibration_evidence():
    """§H0.3(1) REPRODUCTION: valid completed calibration + NO epoch
    phase_spans -> mode-specific SUCCESSFUL calibration seal (completed /
    exit 0), h_acceptance stays False, both epochs not_started, and the
    captured phase/op counts match the work. CPU/mock fixture."""
    h = _h()
    req = h.validate_ab_request(**_request_kwargs(Path("/tmp/x-unused-h0"),
                                                  mode="calibrate-only"))
    calib = _fake_phase_slot(h.EVIDENCE_PHASE_CALIBRATION, ops=22)
    calib["backends"] = {
        "legacy": {"event_timed_operations": 12},
        "array": {"event_timed_operations": 10},
    }
    epoch = _fake_phase_slot(h.EVIDENCE_PHASE_PAIRED_EPOCH, collected=False)
    report = _h0_report(req, calib_slot=calib, epoch_slot=epoch)
    h.seal_ab_report(report, status="completed", exit_code=0, reason=None,
                     t_start=time.monotonic())
    assert report["status"] == "completed"
    assert report["exit_code"] == 0
    assert report["h_acceptance_passed"] is False
    assert any("calibrate" in r.lower() for r in report["h_acceptance"]["reasons"])
    # Both epochs stay not_started; NO measured speedup exists.
    assert report["backends"]["legacy"]["completion"] == "not_started"
    assert report["backends"]["array"]["completion"] == "not_started"
    assert report["speedup"] is None
    # Calibration evidence is labelled calibration, NEVER paired_epoch.
    slot = report["gpu_evidence"]["phases"][h.EVIDENCE_PHASE_CALIBRATION]
    assert slot["collected_from_phase"] == "calibration"
    assert slot["event_timed_operations"] == 22  # matches the captured work
    assert report["gpu_evidence"]["phases"][
        h.EVIDENCE_PHASE_PAIRED_EPOCH]["collection_status"] == "not_started"


@pytest.mark.parametrize("variant", ["not_collected", "cpu_assignment",
                                     "zero_ops", "mislabelled_phase"])
def test_h0_invalid_calibration_evidence_never_seals_completed(variant):
    """§H0.3(2): calibration WITHOUT real event evidence (or with CPU
    model/tensors under a cuda request, or positive-looking counters with
    zero completed ops) -> NON-ZERO exit; a blanket collected=true is
    insufficient. CPU/mock fixtures."""
    h = _h()
    req = h.validate_ab_request(**_request_kwargs(Path("/tmp/x-unused-h0"),
                                                  mode="calibrate-only"))
    if variant == "not_collected":
        calib = _fake_phase_slot(h.EVIDENCE_PHASE_CALIBRATION, collected=False,
                                 collection_status="collection_failed",
                                 error="simulated collection failure")
    elif variant == "cpu_assignment":
        calib = _fake_phase_slot(h.EVIDENCE_PHASE_CALIBRATION, ops=5,
                                 device="cpu")
    elif variant == "zero_ops":
        # Positive-looking backend counters alone must NOT green-light.
        calib = _fake_phase_slot(h.EVIDENCE_PHASE_CALIBRATION, ops=0)
        calib["backends"] = {"legacy": {"steps_requested": 4,
                                        "counters_positive": True}}
    else:
        calib = _fake_phase_slot(h.EVIDENCE_PHASE_CALIBRATION, ops=3)
        calib["collected_from_phase"] = "paired_epoch"  # mislabel trap
    epoch = _fake_phase_slot(h.EVIDENCE_PHASE_PAIRED_EPOCH, collected=False)
    report = _h0_report(req, calib_slot=calib, epoch_slot=epoch)
    h.seal_ab_report(report, status="completed", exit_code=0, reason=None,
                     t_start=time.monotonic())
    assert report["status"] == "failed"
    assert report["exit_code"] != 0
    assert report["exit_code"] == h.EXIT_CODE_MISSING_GPU_EVIDENCE
    assert report["h_acceptance_passed"] is False
    assert report["gpu_evidence"]["problems"]


def test_h0_paired_orders_calibration_evidence_then_gate_then_epochs(
        monkeypatch, big_world, tmp_path):
    """§H0.2: paired-epoch validates calibration evidence FIRST; a stop
    there means NO budget-gate epoch start and NO epoch begins. The wiring
    position is proven with an injected stop; the real validator is proven
    separately below."""
    h = _h()

    def injected_stop(*args, **kwargs):
        raise h.CalibrationEvidenceMissing(
            "simulated missing calibration evidence (test injection)")

    monkeypatch.setattr(h, "require_valid_calibration_evidence",
                        injected_stop, raising=False)
    report = _run_big(big_world, tmp_path, mode="paired-epoch")
    assert report["status"] == "failed"
    assert report["exit_code"] != 0
    assert report["h_acceptance_passed"] is False
    # Stopped BEFORE the budget gate and before ANY epoch:
    assert "budget_gate_1" not in report["execution"]["phases_completed"]
    assert report["backends"]["legacy"]["completion"] == "not_started"
    assert report["backends"]["array"]["completion"] == "not_started"
    assert report["budget_gates"] == []


def test_h0_require_valid_calibration_evidence_unit():
    """The real ordering validator: valid calibration slot passes; missing /
    inconsistent slots raise CalibrationEvidenceMissing. CPU/mock only."""
    h = _h()
    req = h.validate_ab_request(**_request_kwargs(Path("/tmp/x-unused-h0"),
                                                  mode="paired-epoch"))
    cuda_dev = torch.device("cuda")  # inspected as a value only; no GPU call
    good = _green_epoch_slots(req)
    h.require_valid_calibration_evidence(good, cuda_dev)  # must not raise
    for bad in (_fake_phase_slot(h.EVIDENCE_PHASE_CALIBRATION,
                                 collected=False),
                _fake_phase_slot(h.EVIDENCE_PHASE_CALIBRATION, ops=0),
                _fake_phase_slot(h.EVIDENCE_PHASE_CALIBRATION, device="cpu")):
        report = _h0_report(req, calib_slot=bad,
                            epoch_slot=_fake_phase_slot(
                                h.EVIDENCE_PHASE_PAIRED_EPOCH))
        with pytest.raises(h.CalibrationEvidenceMissing):
            h.require_valid_calibration_evidence(report, cuda_dev)
    # A cpu-resolved device carries no GPU evidence at all (never fabricated):
    cpu_report = _h0_report(req, calib_slot=_fake_phase_slot(
        h.EVIDENCE_PHASE_CALIBRATION, collected=False),
        epoch_slot=_fake_phase_slot(h.EVIDENCE_PHASE_PAIRED_EPOCH,
                                    collected=False))
    h.require_valid_calibration_evidence(cpu_report, torch.device("cpu"))


def test_h0_paired_positive_path_reachable_and_mutations_fail():
    """§H0.3(3): with GOOD calibration evidence but missing epoch evidence /
    wrong parity / failed reload / loosened tolerance -> H NOT passed; the
    positive full paired path stays reachable with all prior gates.
    CPU/mock fixtures."""
    h = _h()
    req = h.validate_ab_request(**_request_kwargs(Path("/tmp/x-unused-h0"),
                                                  mode="paired-epoch"))
    report = _green_epoch_slots(req)
    passed, reasons = h.determine_h_acceptance(report)
    assert passed is True and reasons == []
    h.seal_ab_report(report, status="completed", exit_code=0, reason=None,
                     t_start=time.monotonic())
    assert report["status"] == "completed" and report["exit_code"] == 0
    assert report["h_acceptance_passed"] is True

    # Missing/inconsistent EXECUTED-EPOCH evidence: good calibration evidence
    # NEVER replaces the epoch-evidence check.
    broken = _green_epoch_slots(req)
    broken["gpu_evidence"]["phases"][
        h.EVIDENCE_PHASE_PAIRED_EPOCH] = _fake_phase_slot(
            h.EVIDENCE_PHASE_PAIRED_EPOCH, collected=False)
    passed_b, reasons_b = h.determine_h_acceptance(broken)
    assert passed_b is False
    assert any("paired_epoch" in r for r in reasons_b)

    for mutation in ("parity", "tolerance", "reload", "backend_skipped"):
        mutated = _green_epoch_slots(req)
        if mutation == "parity":
            mutated["parity"] = {"passed": False, "tolerance": 0.0,
                                 "problems": ["x"]}
        elif mutation == "tolerance":
            mutated["parity"] = {"passed": True, "tolerance": 1e-5,
                                 "problems": []}
        elif mutation == "reload":
            mutated["backends"]["array"]["reload_verified"] = False
        else:
            mutated["backends"]["array"]["completion"] = "not_started"
        passed_m, reasons_m = h.determine_h_acceptance(mutated)
        assert passed_m is False, mutation
        assert reasons_m


def test_h0_partial_failure_preserves_records_and_evidence(monkeypatch,
                                                           big_world,
                                                           tmp_path):
    """§H0.3(4): error after only ONE backend -> the executed backend's
    records/evidence are PRESERVED, the missing backend is marked not_started
    (never fabricated), exit code stays non-zero, H stays false."""
    h = _h()
    real_epoch = h.run_backend_epoch

    def failing_array(cache, backend, *args, **kwargs):
        if backend == h.INPUT_BACKEND_ARRAY:
            raise RuntimeError("simulated array epoch failure")
        return real_epoch(cache, backend, *args, **kwargs)

    monkeypatch.setattr(h, "run_backend_epoch", failing_array)
    report = _run_big(big_world, tmp_path, mode="paired-epoch")
    assert report["status"] == "failed"
    assert report["exit_code"] != 0
    assert report["h_acceptance_passed"] is False
    assert report["execution"]["partially_executed"] is True
    # Executed legacy work is preserved:
    legacy = report["backends"]["legacy"]
    assert legacy["completion"] == "completed"
    assert legacy["predictions_recorded"] == 34
    assert legacy["phase_spans"]
    assert report["backends"]["array"]["completion"] == "failed"
    # Epoch-phase evidence: legacy facts preserved with span-derived counts;
    # array marked not_started — NOTHING fabricated for it.
    slot = report["gpu_evidence"]["phases"][h.EVIDENCE_PHASE_PAIRED_EPOCH]
    assert slot["collected_from_phase"] == "paired_epoch"
    assert slot["collected"] is False
    assert slot["backends"]["legacy"]["event_timed_operations"] == \
        len(legacy["phase_spans"]) > 0
    assert slot["backends"]["array"]["status"] == "not_started"
    assert slot["backends"]["array"]["event_timed_operations"] == 0


def test_h0_mid_calibration_failure_preserves_partial_counts(monkeypatch,
                                                             big_world,
                                                             tmp_path):
    """§H0.3(4): mid-calibration error -> completed sub-work counts are
    PRESERVED (legacy fully calibrated; array only up to its measured train
    steps), missing work is NOT fabricated, exit code non-zero."""
    h = _h()
    real_val = h.measure_validation_batch
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:  # legacy finished (2 batches); fail in ARRAY
            raise RuntimeError("simulated mid-calibration failure")
        return real_val(*args, **kwargs)

    monkeypatch.setattr(h, "measure_validation_batch", flaky)
    report = _run_big(big_world, tmp_path, mode="calibrate-only")
    assert report["status"] == "failed"
    assert report["exit_code"] != 0
    assert report["h_acceptance_passed"] is False
    calib = report["calibration"]["backends"]
    assert calib["legacy"]["completion"] == "completed"
    assert calib["array"]["completion"] == "failed"
    slot = report["gpu_evidence"]["phases"][h.EVIDENCE_PHASE_CALIBRATION]
    assert slot["collected"] is False
    # Real partial counts: legacy 4 train steps * 5 completed sub-spans +
    # 2 validation-batch spans = 22; array died after its 4 train steps
    # (4 * 5 = 20) — preserved, and the missing validation work NOT invented.
    assert slot["backends"]["legacy"]["event_timed_operations"] == 22
    assert slot["backends"]["array"]["event_timed_operations"] == 20
    assert slot["backends"]["array"]["status"] == "failed"


def test_h0_caps_and_budget_stay_fail_closed(big_world, tmp_path,
                                             monkeypatch):
    """§H0.3(5): budget refusal and real wall/RSS/output overruns stay
    fail-closed; calibration/projection can NEVER become H acceptance."""
    h = _h()
    # Output-byte cap exceeded -> aborted with a cap hit, H false.
    report = _run_big(big_world, tmp_path / "cap-out", mode="calibrate-only",
                      max_output_bytes=64)
    assert report["status"] == "aborted"
    assert report["exit_code"] != 0
    assert report["h_acceptance_passed"] is False
    assert any(hit["cap"] == "max_output_bytes" for hit in report["caps"]["hits"])
    # Wall cap breached -> aborted, non-zero.
    report2 = _run_big(big_world, tmp_path / "wall-out", mode="calibrate-only",
                       max_wall_seconds=1e-9)
    assert report2["status"] == "aborted"
    assert report2["exit_code"] != 0
    assert report2["h_acceptance_passed"] is False
    # RSS cap breached -> aborted, non-zero (patch scoped so later runs
    # are unaffected).
    import market_trader.perf1g_probe as gp
    with monkeypatch.context() as mp:
        mp.setattr(gp, "_current_rss_mib", lambda: 99999.0)
        report3 = _run_big(big_world, tmp_path / "rss-out",
                           mode="calibrate-only", max_rss_mib=1.0)
    assert report3["status"] == "aborted"
    assert report3["exit_code"] != 0
    assert report3["h_acceptance_passed"] is False
    # A completed calibration with perfect projections is NEVER H acceptance.
    report4 = _run_big(big_world, tmp_path / "cal-ok", mode="calibrate-only")
    assert report4["status"] == "completed" and report4["exit_code"] == 0
    assert report4["h_acceptance_passed"] is False
    assert report4["speedup"] is None


def test_h0_projections_are_named_as_projections_not_measurements(
        big_world, tmp_path):
    """§H0.4: the projected per-backend figures (incl. three eval passes)
    and the primary-epoch projection (train + exactly one epochal
    validation) are named SEPARATELY; they are projections, never measured
    epoch times, and the ~8x is not a measured speedup."""
    h = _h()
    report = _run_big(big_world, tmp_path, mode="calibrate-only")
    proj = report["projections"]
    assert proj["is_projection"] is True
    assert proj["three_eval_passes_projection_seconds"] == \
        report["budget_gates"][0]["per_backend_projection_seconds"]
    primary = proj["primary_epoch_projection_seconds"]
    assert set(primary) == {"legacy", "array"}
    for backend in ("legacy", "array"):
        base = report["calibration"]["backends"][backend]
        expected = (base["max_train_step_seconds"] * 4
                    + base["max_validation_batch_seconds"] * 2)
        assert primary[backend] == pytest.approx(expected)
        # Primary projection (train + ONE epochal validation) is strictly
        # smaller than the three-pass budget projection.
        assert primary[backend] < \
            proj["three_eval_passes_projection_seconds"][backend]
    assert "NOT a measured speedup" in proj["speedup_note"]
    assert report["speedup"] is None  # nothing measured in calibrate-only


def test_h0_parity_tolerance_stays_exactly_zero():
    """PARITY TOLERANCE stays EXACTLY 0.0 — asserted, never loosened."""
    h = _h()
    assert h.PARITY_TOLERANCE == 0.0
    assert h.PARITY_TOLERANCE_DEFAULT == 0.0
    req = h.validate_ab_request(**_request_kwargs(Path("/tmp/x-unused-h0"),
                                                  mode="paired-epoch"))
    report = _green_epoch_slots(req)
    report["parity"] = {"passed": True, "tolerance": 1e-9, "problems": []}
    passed, reasons = h.determine_h_acceptance(report)
    assert passed is False
    assert any("tolerance" in r.lower() for r in reasons)


# ---------------------------------------------------------------------------
# 13. H-M — durable phase markers + OWN-child memory telemetry (§H-M1–M3).
#     EVERY test below is CPU/synthetic/mock: the subprocess fixtures are
#     tiny throwaway python processes, NEVER a real fit/epoch/GPU run, and a
#     passing CPU/mock telemetry test is NEVER presented as a real GPU
#     memory proof. No cap, tolerance, recipe or trainer semantic is altered.
# ---------------------------------------------------------------------------

def _fake_proc_tree(root, pid, *, starttime=1000, state="S",
                    rss_kib=2048, hwm_kib=4096, anon_kib=1024, file_kib=512,
                    shmem_kib=64, smaps=True, status_overrides=None,
                    drop_status_fields=()):
    """Synthetic /proc tree fixture (pure test double — no real process)."""
    pdir = Path(root) / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    filler = " ".join("0" for _ in range(18))
    (pdir / "stat").write_text(
        f"{pid} (python) {state} {filler} {starttime} 0 0 0 0 0 0 0 0 0 0 0\n",
        encoding="utf-8")
    lines = ["Name:\tpython", f"State:\t{state} (sleeping)"]
    values = {"VmRSS": rss_kib, "VmHWM": hwm_kib, "RssAnon": anon_kib,
              "RssFile": file_kib, "RssShmem": shmem_kib}
    for key in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem"):
        if key in drop_status_fields:
            continue
        value = (status_overrides or {}).get(key, values[key])
        lines.append(f"{key}:\t{value} kB")
    (pdir / "status").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if smaps:
        (pdir / "smaps_rollup").write_text(
            f"Rss:\t{rss_kib} kB\nPss:\t{rss_kib - 200} kB\n"
            f"Anonymous:\t{anon_kib} kB\nFile:\t{file_kib} kB\n",
            encoding="utf-8")
    return Path(root)


def _fake_meminfo(path, available_kib=2638312):
    Path(path).write_text(
        f"MemTotal:\t4009852 kB\nMemFree:\t1000000 kB\n"
        f"MemAvailable:\t{available_kib} kB\n", encoding="utf-8")
    return Path(path)


def test_hm_telemetry_defaults_and_budget_constants(tmp_path):
    """§H-M1: construction is side-effect-free; the FIXED telemetry sub-budget
    is 8 MiB and is clamped INTO (never above) the existing total output cap;
    production sampling cadence is 1 s (status) / 5 s (smaps_rollup)."""
    h = _h()
    assert h.TELEMETRY_SUB_BUDGET_BYTES == 8 * 1024 * 1024
    before = _dir_snapshot(tmp_path)
    sampler = h.MemoryTelemetrySampler(tmp_path / "never-created")
    assert _dir_snapshot(tmp_path) == before  # NOTHING created on construction
    assert sampler.status_interval == 1.0 and sampler.rollup_interval == 5.0
    assert sampler.budget_bytes == h.TELEMETRY_SUB_BUDGET_BYTES
    # the sub-budget can only ever shrink with the total output cap — never
    # raise a cap:
    assert h.telemetry_sub_budget(256 * 1024 * 1024) == 8 * 1024 * 1024
    assert h.telemetry_sub_budget(1024 * 1024) == 1024 * 1024
    assert h.telemetry_sub_budget(64) == 64
    # caps/tolerances/modes are UNTOUCHED by the telemetry work:
    assert h.PARITY_TOLERANCE == 0.0 and h.PARITY_TOLERANCE_DEFAULT == 0.0
    assert h.MODES == ("calibrate-only", "paired-epoch")
    module = _script_module()
    with pytest.raises(SystemExit):
        module.build_parser().parse_args(
            ["--source-run", "/tmp/x", "--legacy-render-cache", "/tmp/x",
             "--array-cache-dir", "/tmp/x", "--output-dir", "/tmp/x",
             "--device", "cpu", "--cache-state", "warm",
             "--max-wall-seconds", "1", "--max-rss-mib", "1",
             "--max-vram-mib", "1", "--max-output-bytes", "1"])  # no --mode


def test_hm_proc_parsers_missing_never_zero():
    """§H-M1 parser contract: current vs high-water RSS are SEPARATE keys;
    Anon/File/Shmem parse; every missing/inconsistent field is explicitly
    'unavailable' — NEVER a measured 0 and NEVER derived from an RSS diff."""
    h = _h()
    full = ("Name:\tpython\nState:\tS (sleeping)\n"
            "VmRSS:\t   2048 kB\nVmHWM:\t   4096 kB\nRssAnon:\t   1024 kB\n"
            "RssFile:\t   512 kB\nRssShmem:\t     64 kB\n")
    parsed = h.parse_proc_status_memory(full)
    assert parsed["vm_rss_kib"] == 2048 and parsed["vm_hwm_kib"] == 4096
    assert parsed["vm_rss_kib"] != parsed["vm_hwm_kib"]  # named separately
    assert parsed["rss_anon_kib"] == 1024
    assert parsed["rss_file_kib"] == 512
    assert parsed["rss_shmem_kib"] == 64
    assert parsed["state"] == "S"
    dropped = h.parse_proc_status_memory(
        "Name:\tpython\nVmRSS:\t   2048 kB\nVmHWM:\t   4096 kB\n")
    for key in ("rss_anon_kib", "rss_file_kib", "rss_shmem_kib", "state"):
        assert dropped[key] == "unavailable", f"{key} must not become 0"
    bad = h.parse_proc_status_memory(
        "VmRSS:\t   not_a_number kB\nVmHWM:\t   -5 kB\nRssAnon:\t\n")
    assert (bad["vm_rss_kib"], bad["vm_hwm_kib"], bad["rss_anon_kib"]) == \
        ("unavailable", "unavailable", "unavailable")
    empty = h.parse_proc_status_memory("")
    assert all(value == "unavailable" for value in empty.values())
    smaps = h.parse_smaps_rollup_fields(
        "Rss:\t  2048 kB\nPss:\t  1848 kB\nAnonymous:\t  1024 kB\n"
        "File:\t   512 kB\n")
    # stored under their ACTUAL smaps_rollup field names:
    assert smaps["Rss"] == 2048 and smaps["Pss"] == 1848
    assert smaps["Anonymous"] == 1024 and smaps["File"] == 512
    partial = h.parse_smaps_rollup_fields("Rss:\t  2048 kB\nFile:\t  512 kB\n")
    assert partial["Pss"] == "unavailable"
    # Anonymous is NEVER derived from an RSS difference:
    assert partial["Anonymous"] == "unavailable"
    assert partial["Rss"] == 2048
    assert h.parse_smaps_rollup_fields("") == {
        "Rss": "unavailable", "Pss": "unavailable",
        "Anonymous": "unavailable", "File": "unavailable"}
    assert h.parse_meminfo_available_kib(
        "MemTotal:\t4009852 kB\nMemAvailable:\t2638312 kB\n") == 2638312
    assert h.parse_meminfo_available_kib("MemTotal:\t1 kB\n") == "unavailable"


def test_hm_sampler_own_child_only_and_rollup_fields(tmp_path):
    """§H-M1: the sampler watches ONLY the captured OWN child PID (fake proc
    tree), stores status + rollup facts, links the last durable progress
    seq/phase, and marks unreadable/missing diagnostics 'unavailable'."""
    h = _h()
    out = tmp_path / "run"
    out.mkdir()
    proc_root = _fake_proc_tree(tmp_path / "proc", 4242)
    mem = _fake_meminfo(tmp_path / "meminfo")
    (out / h.PROGRESS_FILE).write_text(json.dumps({
        "format": h.PROGRESS_FORMAT, "sequence": 3,
        "latest": {"phase": "calibration:legacy", "event": "started",
                   "backend": "legacy"},
        "completed_phases": ["setup"],
        "telemetry": {"bytes_written": 10, "active": True}}),
        encoding="utf-8")
    sampler = h.MemoryTelemetrySampler(
        out, proc_root=str(proc_root), meminfo_path=str(mem),
        status_interval=0.05, rollup_interval=0.25)
    sampler.child_spawned(4242, start_thread=False)
    status = sampler.sample_once(kind="status")
    assert status["pid"] == 4242 and status["pid_starttime_ticks"] == 1000
    assert status["vm_rss_kib"] == 2048 and status["vm_hwm_kib"] == 4096
    assert status["rss_anon_kib"] == 1024 and status["rss_file_kib"] == 512
    assert status["rss_shmem_kib"] == 64
    assert status["host_mem_available_kib"] == 2638312
    assert status["progress_state"] == "ok"
    assert status["progress_sequence"] == 3
    assert status["progress_phase"] == "calibration:legacy"
    assert status["progress_backend"] == "legacy"
    rollup = sampler.sample_once(kind="smaps_rollup")
    assert rollup["Rss"] == 2048 and rollup["Pss"] == 1848
    assert rollup["Anonymous"] == 1024 and rollup["File"] == 512
    # every emitted line is flushed JSONL in memory.jsonl:
    lines = [json.loads(line) for line in
             (out / h.MEMORY_TRACE_FILE).read_text(encoding="utf-8")
             .splitlines()]
    assert len(lines) == 2
    summary = sampler.summary()
    assert summary["lines"] == 2
    assert summary["max_vm_rss_kib"] == 2048
    assert summary["max_vm_hwm_kib"] == 4096  # current vs high-water separate
    assert summary["errors"] == []
    sampler.shutdown()


def test_hm_sampler_pid_change_vanish_zombie_and_unreadable(tmp_path):
    """§H-M1/H-M3(b): PID reuse is excluded via starttime identity; a
    vanished/zombie child ends sampling with a terminal record; an
    unreadable smaps_rollup is 'unavailable' — never 0, never derived."""
    h = _h()
    out = tmp_path / "run"
    out.mkdir()
    proc_root = _fake_proc_tree(tmp_path / "proc", 777)
    mem = _fake_meminfo(tmp_path / "meminfo")
    # --- PID change (starttime mismatch => reuse exclusion) ---------------
    sampler = h.MemoryTelemetrySampler(
        out, proc_root=str(proc_root), meminfo_path=str(mem))
    sampler.child_spawned(777, start_thread=False)
    assert sampler.sample_once(kind="status")["event"] == "sample"
    _fake_proc_tree(tmp_path / "proc", 777, starttime=2000)
    record = sampler.sample_once(kind="status")
    assert record["event"] == "pid_identity_changed"
    assert sampler.summary()["active"] is False
    assert sampler.summary()["stopped_reason"] == "pid_identity_changed"
    assert sampler.sample_once(kind="status") is None  # no foreign queries
    # --- vanished /proc directory -----------------------------------------
    out2 = tmp_path / "run2"
    out2.mkdir()
    _fake_proc_tree(tmp_path / "proc2", 888)
    s2 = h.MemoryTelemetrySampler(
        out2, proc_root=str(tmp_path / "proc2"), meminfo_path=str(mem))
    s2.child_spawned(888, start_thread=False)
    shutil.rmtree(tmp_path / "proc2" / "888")
    assert s2.sample_once(kind="status")["event"] == "child_gone"
    assert s2.summary()["active"] is False
    # --- zombie state (post-kill window): treated as gone, never zeros ----
    out3 = tmp_path / "run3"
    out3.mkdir()
    _fake_proc_tree(tmp_path / "proc3", 999, state="Z")
    s3 = h.MemoryTelemetrySampler(
        out3, proc_root=str(tmp_path / "proc3"), meminfo_path=str(mem))
    s3.child_spawned(999, start_thread=False)
    assert s3.sample_once(kind="status")["event"] == "child_gone"
    # --- unreadable smaps_rollup ------------------------------------------
    out4 = tmp_path / "run4"
    out4.mkdir()
    _fake_proc_tree(tmp_path / "proc4", 1111, smaps=False)
    s4 = h.MemoryTelemetrySampler(
        out4, proc_root=str(tmp_path / "proc4"), meminfo_path=str(mem))
    s4.child_spawned(1111, start_thread=False)
    rollup = s4.sample_once(kind="smaps_rollup")
    assert rollup["rollup_status"] == "unavailable"
    assert rollup["Rss"] == "unavailable"
    assert rollup["Anonymous"] == "unavailable"  # NOT derived from Rss-File
    assert s4.summary()["active"] is True  # status sampling continues
    # --- missing status fields stay 'unavailable', never 0 -----------------
    out5 = tmp_path / "run5"
    out5.mkdir()
    _fake_proc_tree(tmp_path / "proc5", 2222, drop_status_fields=("RssAnon",))
    s5 = h.MemoryTelemetrySampler(
        out5, proc_root=str(tmp_path / "proc5"), meminfo_path=str(mem))
    s5.child_spawned(2222, start_thread=False)
    status = s5.sample_once(kind="status")
    assert status["rss_anon_kib"] == "unavailable"
    assert status["vm_rss_kib"] == 2048


def test_hm_sampler_budget_and_write_errors_fail_closed(tmp_path):
    """§H-M1/H-M3(c): a fixed telemetry sub-budget and write errors stop
    sampling VISIBLY (fail-closed) WITHOUT destroying already-persisted
    evidence and WITHOUT raising any cap."""
    h = _h()
    out = tmp_path / "run"
    out.mkdir()
    proc_root = _fake_proc_tree(tmp_path / "proc", 3333)
    mem = _fake_meminfo(tmp_path / "meminfo")
    # Pre-existing evidence in the trace file MUST survive a blocked write:
    sentinel = '{"event": "pre-existing-evidence-line"}\n'
    (out / h.MEMORY_TRACE_FILE).write_text(sentinel, encoding="utf-8")
    # A budget smaller than ANY plausible line blocks the FIRST append —
    # deterministic fail-closed (no size guesswork from float reprs):
    tight = h.MemoryTelemetrySampler(
        out, proc_root=str(proc_root), meminfo_path=str(mem),
        budget_bytes=10)
    tight.child_spawned(3333, start_thread=False)
    blocked = tight.sample_once(kind="status")
    assert blocked is None or blocked.get("event") == "budget_exhausted"
    summary = tight.summary()
    assert summary["active"] is False
    assert summary["stopped_reason"] == "budget_exhausted"
    assert any("budget" in err.lower() for err in summary["errors"])
    # the pre-existing evidence SURVIVES (no truncation/overwrite):
    assert (out / h.MEMORY_TRACE_FILE).read_text(encoding="utf-8") == \
        sentinel
    assert summary["bytes_written"] <= summary["budget_bytes"]
    # write error (read-only directory) fails closed visibly:
    ro = tmp_path / "readonly"
    ro.mkdir()
    os.chmod(ro, 0o555)
    try:
        writer = h.MemoryTelemetrySampler(
            ro, proc_root=str(proc_root), meminfo_path=str(mem))
        writer.child_spawned(3333, start_thread=False)
        record = writer.sample_once(kind="status")
        assert record is None or record.get("event") == "write_error"
        wsum = writer.summary()
        assert wsum["active"] is False
        assert any("write" in err.lower() for err in wsum["errors"])
    finally:
        os.chmod(ro, 0o755)


def test_hm_sampler_thread_ends_with_job_no_background_left(tmp_path):
    """§H-M3(c): the sampler thread ENDS WITH THE JOB — after shutdown() no
    background thread/process of the sampler remains."""
    h = _h()
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"])
    base_threads = threading.active_count()
    try:
        out = tmp_path / "run"
        sampler = h.MemoryTelemetrySampler(
            out, status_interval=0.05, rollup_interval=0.25)
        sampler.child_spawned(child.pid)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if sampler.summary()["lines"] >= 1:
                break
            time.sleep(0.02)
        assert sampler.summary()["lines"] >= 1  # real /proc sampling worked
        last_before = sampler.summary()["last_record"]
        assert last_before["vm_rss_kib"] != "unavailable"
        sampler.pre_kill("test: simulated cap hit")
        assert sampler.summary()["last_record"].get("pre_kill") == \
            "test: simulated cap hit"
        sampler.shutdown()
        assert sampler.thread is None or not sampler.thread.is_alive()
        assert threading.active_count() == base_threads
        assert sampler.summary()["active"] is False
        assert sampler.summary()["stopped_reason"] == "supervisor_stopped"
    finally:
        child.kill()
        child.wait()


def test_hm_progress_journal_atomicity_and_error_paths(tmp_path):
    """§H-M1/H-M3(c): progress.json is updated ATOMICALLY with monotonic+UTC
    time, sequence, PID identity, mode/backend/phase and started|completed|
    failed; a mid-update crash or a write/budget error NEVER destroys the
    last durable evidence and NEVER manufactures success."""
    h = _h()
    out = tmp_path / "run"
    journal = h.ProgressJournal(out, mode="paired-epoch", device="cpu")
    assert journal.mark("setup_source_and_cohort", "started") is True
    assert journal.mark("setup_source_and_cohort", "completed",
                        detail={"rows": 12}) is True
    snapshot = h.read_progress_snapshot(out)
    assert snapshot["state"] == "ok"
    assert snapshot["format"] == h.PROGRESS_FORMAT
    assert snapshot["sequence"] == 2
    assert snapshot["latest"]["phase"] == "setup_source_and_cohort"
    assert snapshot["latest"]["event"] == "completed"
    assert snapshot["latest"]["backend"] is None
    assert snapshot["mode"] == "paired-epoch"
    assert snapshot["child_pid"] == os.getpid()
    assert isinstance(snapshot["updated_monotonic"], float)
    assert snapshot["updated_utc"]
    assert snapshot["completed_phases"] == ["setup_source_and_cohort"]
    # vocabulary is enforced (fail closed on misuse):
    with pytest.raises(ValueError):
        journal.mark("setup", "maybe")
    # detail sanitisation: NO tensors/models/raw data ever enter the file:
    journal.mark("calibration:legacy", "started", backend="legacy",
                 detail={"weights": torch.zeros(4), "model": object(),
                         "note": "x" * 500, "step": 3, "batch": [1, 2]})
    text = (out / h.PROGRESS_FILE).read_text(encoding="utf-8")
    assert "Tensor" in text and "omitted" in text  # placeholder only
    assert len(text) < 64 * 1024
    snapshot = h.read_progress_snapshot(out)
    detail = snapshot["latest"]["detail"]
    assert detail["weights"].startswith("<") and detail["step"] == 3
    assert len(detail["note"]) <= 200
    # a STRAY tmp file from a crashed mid-update write cannot corrupt the
    # durable file (atomic replace semantics):
    (out / f"{h.PROGRESS_FILE}.99999.tmp").write_text("{corrupt",
                                                      encoding="utf-8")
    snapshot = h.read_progress_snapshot(out)
    assert snapshot["state"] == "ok"
    assert snapshot["sequence"] == 3
    # write error mid-run: prior evidence intact, journal fails closed:
    out2 = tmp_path / "run2"
    journal2 = h.ProgressJournal(out2, mode="calibrate-only", device="cpu")
    assert journal2.mark("setup", "started") is True
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] >= 1:
            raise OSError("simulated disk failure")
        return real_replace(src, dst)

    original = h.os.replace
    h.os.replace = flaky_replace
    try:
        assert journal2.mark("setup", "completed") is False
        assert journal2.mark("calibration", "started") is False
    finally:
        h.os.replace = original
    snapshot2 = h.read_progress_snapshot(out2)
    assert snapshot2["state"] == "ok"
    assert snapshot2["sequence"] == 1  # LAST DURABLE state preserved
    assert snapshot2["latest"]["event"] == "started"
    summary = journal2.summary()
    assert summary["active"] is False
    assert any("OSError" in err or "write" in err.lower()
               for err in summary["errors"])
    # budget exhaustion stops writing without touching existing evidence:
    out3 = tmp_path / "run3"
    journal3 = h.ProgressJournal(out3, mode="calibrate-only", device="cpu")
    assert journal3.mark("setup", "started") is True
    size = (out3 / h.PROGRESS_FILE).stat().st_size
    journal3.budget_bytes = size  # the NEXT rewrite cannot fit
    assert journal3.mark("setup", "completed") is False
    budget_summary = journal3.summary()
    assert budget_summary["active"] is False
    assert any("budget" in err.lower() for err in budget_summary["errors"])
    snapshot3 = h.read_progress_snapshot(out3)
    assert snapshot3["state"] == "ok" and snapshot3["sequence"] == 1
    # missing/broken snapshots are 'unknown', never fabricated:
    missing = h.read_progress_snapshot(tmp_path / "does-not-exist")
    assert missing["state"] == "missing"
    broken_dir = tmp_path / "broken"
    broken_dir.mkdir()
    (broken_dir / h.PROGRESS_FILE).write_text("{not json", encoding="utf-8")
    assert h.read_progress_snapshot(broken_dir)["state"] == "broken"


def test_hm_durable_observer_composes_recorder_unchanged(tmp_path):
    """§H-M1/H-M3(d): composing the EXISTING PhaseRecorder WITH persistence
    preserves training/validation times structure, end states, EXACT parity
    (tolerance 0.0) and callback-error behaviour — it is additive."""
    h = _h()
    legacy, _array_cache, bundle = _tiny_caches(tmp_path)
    device = torch.device("cpu")
    plain = h.run_backend_epoch(
        legacy, "legacy", SPEC, device, seed=0, batch_size=4, epochs=1,
        validation_rows=bundle.validation)
    out = tmp_path / "observer-run"
    journal = h.ProgressJournal(out, mode="paired-epoch", device="cpu")
    durable = h.run_backend_epoch(
        legacy, "legacy", SPEC, device, seed=0, batch_size=4, epochs=1,
        validation_rows=bundle.validation, progress_journal=journal)
    # end states BIT-IDENTICAL (measurement semantics unchanged):
    assert plain["initial_state_checksum"] == durable["initial_state_checksum"]
    assert plain["final_state_checksum"] == durable["final_state_checksum"]
    assert plain["training_info"] == durable["training_info"]
    assert [(s["phase"], s["epoch_index"]) for s in plain["phase_spans"]] == \
        [(s["phase"], s["epoch_index"]) for s in durable["phase_spans"]]
    assert plain["primary_epoch_wall_seconds"] > 0
    assert durable["primary_epoch_wall_seconds"] > 0
    # EXACT parity at tolerance 0.0 between plain and durable records:
    parity = h.compare_epoch_parity(plain, durable)
    assert parity["passed"] is True
    assert parity["tolerance"] == 0.0
    # the journal mirrored the trainer phase events with backend context:
    snapshot = h.read_progress_snapshot(out)
    assert snapshot["state"] == "ok"
    events = {record["phase"]: record["event"]
              for record in snapshot["history"]}
    for phase in ("train_epoch", "validation_epoch", "checkpoint_restore",
                  "final_validation"):
        assert events.get(phase) == "completed", phase
    backends = {record["backend"] for record in snapshot["history"]}
    assert backends == {"legacy"}
    assert snapshot["telemetry"]["active"] is True
    assert snapshot["telemetry"]["errors"] == []


def test_hm_durable_observer_callback_errors_propagate(tmp_path):
    """§H-M3(d): callback-error behaviour is PRESERVED through the
    composition: inner-observer errors propagate unchanged and NO marker is
    written for a rejected event; a broken journal never leaks into the
    trainer path."""
    h = _h()
    out = tmp_path / "err-run"
    journal = h.ProgressJournal(out, mode="calibrate-only", device="cpu")

    class Boom:
        def __call__(self, phase, event, epoch_index):
            raise RuntimeError("observer failure")

    observer = h.DurablePhaseObserver(Boom(), journal, backend="legacy")
    with pytest.raises(RuntimeError, match="observer failure"):
        observer("train_epoch", "start", 0)
    snapshot = h.read_progress_snapshot(out)
    assert snapshot["state"] == "missing" or snapshot["sequence"] == 0

    recorder = h.PhaseRecorder(torch.device("cpu"))
    strict = h.DurablePhaseObserver(recorder, journal, backend="legacy")
    with pytest.raises(ValueError):  # end without start fails closed
        strict("train_epoch", "end", 0)

    class BrokenJournal:
        def mark(self, phase, event, **kwargs):
            raise OSError("journal storage failure")

    recorder2 = h.PhaseRecorder(torch.device("cpu"))
    tolerant = h.DurablePhaseObserver(recorder2, BrokenJournal(),
                                      backend="legacy")
    tolerant("train_epoch", "start", 0)  # MUST NOT raise into the trainer
    assert len(recorder2.spans) == 0  # span opens only at end; start seen
    tolerant("train_epoch", "end", 0)
    assert len(recorder2.spans) == 1  # measurement continued unaffected


def _hm_child_overshoot_code(out_dir):
    """Synthetic CHILD fixture: real ProgressJournal markers, THEN a runaway
    allocation loop (simulated RSS overshoot). Tiny, throwaway, CPU-only."""
    return (
        "import sys, time\n"
        f"sys.path.insert(0, {str(SRC)!r})\n"
        "from market_trader.perf1h_ab import ProgressJournal\n"
        f"journal = ProgressJournal({str(out_dir)!r}, mode='paired-epoch',"
        " device='cpu')\n"
        "journal.mark('setup_source_and_cohort', 'started')\n"
        "journal.mark('setup_source_and_cohort', 'completed')\n"
        "journal.mark('calibration:legacy', 'started', backend='legacy')\n"
        "buffers = []\n"
        "while True:\n"
        "    buffers.append(bytearray(8 * 1024 * 1024))\n"
        "    time.sleep(0.02)\n"
    )


def test_hm_supervised_child_rss_overshoot_preserves_partial_evidence(
        tmp_path, capsys):
    """§H-M3(a) GREEN (CPU/synthetic): a real supervised child writes phase
    markers, then overshoots a LOW RSS cap and is SIGKILLed by the supervisor.
    The durable markers, the per-second memory trace and the correct
    PARTIAL-ABORT classification all SURVIVE; ONLY the own child is stopped;
    nothing is fabricated (status=aborted, non-zero exit, h_acceptance false,
    no GPU evidence)."""
    from market_trader import performance_probe as probe
    h = _h()
    module = _script_module()
    out = tmp_path / "hm-overshoot-out"
    out.mkdir()
    bystander = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"])
    sampler = h.MemoryTelemetrySampler(
        out, status_interval=0.05, rollup_interval=0.25,
        budget_bytes=h.telemetry_sub_budget(256 * 1024 * 1024))
    try:
        supervision = probe.supervise(
            [sys.executable, "-c", _hm_child_overshoot_code(out)],
            max_wall_seconds=90.0, max_rss_mib=400.0, poll_interval=0.05,
            observer=sampler)
        sampler.shutdown()
        assert supervision["status"] == "aborted"
        assert supervision["child_killed"] is True
        assert supervision["exit_code"] != 0
        assert "rss" in supervision["reason"].lower()
        # the OWN child is gone; the unrelated bystander SURVIVES:
        with pytest.raises(ProcessLookupError):
            os.kill(supervision["pid"], 0)
        assert bystander.poll() is None
        # durable progress markers SURVIVED the SIGKILL:
        snapshot = h.read_progress_snapshot(out)
        assert snapshot["state"] == "ok"
        assert snapshot["latest"]["phase"] == "calibration:legacy"
        assert snapshot["latest"]["event"] == "started"
        assert "setup_source_and_cohort" in snapshot["completed_phases"]
        # per-second memory trace SURVIVED with real sampled values:
        lines = [json.loads(line) for line in
                 (out / h.MEMORY_TRACE_FILE).read_text(encoding="utf-8")
                 .splitlines() if line.strip()]
        assert lines
        sampled = [line for line in lines
                   if isinstance(line.get("vm_rss_kib"), int)]
        assert sampled
        summary = sampler.summary()
        assert summary["lines"] == len(lines)
        assert summary["max_vm_hwm_kib"] is not None
        assert summary["max_vm_rss_kib"] is not None
        assert summary["max_vm_hwm_kib"] >= 400 * 1024  # overshot the cap
        # the supervisor abort report CLASSIFIES the partial abort honestly:
        module._write_abort_report(
            str(out), supervision, {"mode": "paired-epoch"},
            telemetry=summary, progress=snapshot)
        report = json.loads((out / h.REPORT_FILE).read_text(
            encoding="utf-8"))
        assert report["status"] == "aborted"
        assert report["exit_code"] != 0
        assert report["h_acceptance_passed"] is False
        diagnostics = report["abort_diagnostics"]
        assert diagnostics["last_observed_phase"] == "calibration:legacy"
        assert diagnostics["last_observed_backend"] == "legacy"
        assert diagnostics["completed_phases"] == ["setup_source_and_cohort"]
        assert diagnostics["observation"]["status_interval_seconds"] == 0.05
        assert "interval" in diagnostics["observation"]["lag_note"].lower()
        assert report["gpu_evidence"]["collected"] is False
        assert report["parity"] is None
        assert report["speedup"] is None
    finally:
        sampler.shutdown()
        bystander.kill()
        bystander.wait()


def test_hm_supervised_child_wall_kill_keeps_markers_and_unknowns(
        tmp_path):
    """§H-M3(a)/(b): a wall-limit SIGKILL of a synthetic child (fixture double
    writing schema-valid markers with plain json — the JOURNAL durability is
    proven by the unit/orchestrator tests above) keeps the markers and the
    trace; the abort report separates COMPLETED phases from the UNKNOWN
    remainder and never claims an exact peak cause from interval data alone."""
    from market_trader import performance_probe as probe
    h = _h()
    module = _script_module()
    out = tmp_path / "hm-wallkill-out"
    out.mkdir()
    child_code = (
        "import json, time\n"
        f"payload = json.dumps({{'format': {h.PROGRESS_FORMAT!r},"
        " 'sequence': 2,"
        " 'latest': {'phase': 'calibration:array', 'event': 'started',"
        " 'backend': 'array'},"
        " 'completed_phases': ['setup_source_and_cohort'],"
        " 'mode': 'paired-epoch'})\n"
        f"open({str(out / h.PROGRESS_FILE)!r}, 'w').write(payload)\n"
        "time.sleep(120)\n"
    )
    sampler = h.MemoryTelemetrySampler(
        out, status_interval=0.05, rollup_interval=0.25)
    try:
        supervision = probe.supervise(
            [sys.executable, "-c", child_code],
            max_wall_seconds=1.5, max_rss_mib=512.0, poll_interval=0.05,
            observer=sampler)
        sampler.shutdown()
        assert supervision["status"] == "aborted"
        assert "wall" in supervision["reason"].lower()
        snapshot = h.read_progress_snapshot(out)
        assert snapshot["state"] == "ok"
        assert snapshot["latest"]["phase"] == "calibration:array"
        lines = [json.loads(line) for line in
                 (out / h.MEMORY_TRACE_FILE).read_text(encoding="utf-8")
                 .splitlines() if line.strip()]
        assert lines
        module._write_abort_report(
            str(out), supervision, {"mode": "paired-epoch"},
            telemetry=sampler.summary(), progress=snapshot)
        report = json.loads((out / h.REPORT_FILE).read_text(encoding="utf-8"))
        assert report["status"] == "aborted"
        assert report["exit_code"] != 0
        assert report["h_acceptance_passed"] is False
        diagnostics = report["abort_diagnostics"]
        assert diagnostics["last_observed_phase"] == "calibration:array"
        assert diagnostics["completed_phases"] == ["setup_source_and_cohort"]
        assert "unknown" in diagnostics["remainder"].lower()
        # NO fabricated success material:
        assert report["gpu_evidence"]["collected"] is False
        assert report["backends"]["array"]["completion"] == \
            "unknown_supervisor_abort"
    finally:
        sampler.shutdown()


def test_hm_abort_report_existing_partial_report_is_never_overwritten(
        tmp_path):
    """§H-M2: an existing calibration/epoch partial report sealed by the
    child is NEVER replaced by the generic supervisor abort report."""
    h = _h()
    module = _script_module()
    out = tmp_path / "hm-sealed"
    out.mkdir()
    sealed = {"format": h.REPORT_FORMAT, "status": "failed",
              "sentinel": "child-sealed partial calibration report"}
    (out / h.REPORT_FILE).write_text(json.dumps(sealed), encoding="utf-8")
    supervision = {"status": "aborted", "reason": "aborted: test",
                   "exit_code": -9, "pid": 1, "child_killed": True,
                   "started_utc": "a", "finished_utc": "b"}
    module._write_abort_report(
        str(out), supervision, {"mode": "calibrate-only"},
        telemetry=None, progress=None)
    again = json.loads((out / h.REPORT_FILE).read_text(encoding="utf-8"))
    assert again == sealed  # byte-content preserved


def test_hm_run_ab_persists_progress_markers_in_output_dir(big_world,
                                                            tmp_path):
    """§H-M1 GREEN (CPU/synthetic orchestrator): a real calibrate-only run
    persists durable phase markers (setup/stats-trust/calibration) inside its
    OWN private run dir, the sealed report references the telemetry state,
    and the progress file stays tiny (no tensors/models/raw data)."""
    h = _h()
    report = _run_big(big_world, tmp_path, mode="calibrate-only")
    assert report["status"] == "completed"
    out = tmp_path / "out"
    snapshot = h.read_progress_snapshot(out)
    assert snapshot["state"] == "ok"
    events = {record["phase"]: record["event"]
              for record in snapshot["history"]}
    assert events.get("setup_source_and_cohort") == "completed"
    assert events.get("setup_legacy_warm_cache_stats") == "completed"
    assert events.get("setup_array_cache_trust_crossbind") == "completed"
    assert events.get("calibration:legacy") == "completed"
    assert events.get("calibration:array") == "completed"
    assert events.get("budget_gate_1") in ("started", "completed")
    assert snapshot["telemetry"]["active"] is True
    assert snapshot["telemetry"]["errors"] == []
    assert report["progress_telemetry"]["active"] is True
    size = (out / h.PROGRESS_FILE).stat().st_size
    assert size < 64 * 1024  # bounded: no bulk payloads
    text = (out / h.PROGRESS_FILE).read_text(encoding="utf-8")
    assert "<Tensor omitted>" in text or "Tensor" not in text


# ---------------------------------------------------------------------------
# 13. §H-MR — Supervisor/JOB-level regression gates (H-MR1 kill priority,
#     H-MR2 mandatory fail-closed telemetry, H-MR3 RED/GREEN regressions).
#     EVERY test below is CPU/synthetic with tiny throwaway child processes —
#     NONE of them is a real GPU/RAM proof or a completed H-M4 run.
# ---------------------------------------------------------------------------

def test_hmr_supervise_observer_required_contract_validation(tmp_path):
    """§H-MR2/H-MR3: ``observer_required`` is a PLANNED keyword-only opt-in
    with behaviour-neutral DEFAULT False; mandatory mode validates the
    observer contract BEFORE any child start (a rejected request spawns NO
    measurement child), and a PID-binding failure in mandatory mode aborts
    the OWN child immediately."""
    import inspect
    from market_trader import performance_probe as probe
    param = inspect.signature(probe.supervise).parameters["observer_required"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is False  # behaviour-neutral default

    marker = tmp_path / "child-ran"
    cmd = [sys.executable, "-c",
           f"open({str(marker)!r}, 'w').write('x')"]
    # observer=None in mandatory mode => refused, NO child start.
    with pytest.raises(probe.ProbeError):
        probe.supervise(cmd, max_wall_seconds=10.0, max_rss_mib=512.0,
                        poll_interval=0.05, observer=None,
                        observer_required=True)
    assert not marker.exists()
    # observer without poll_failure() => refused, NO child start.
    class NoPoll:
        def child_spawned(self, pid):
            pass
    with pytest.raises(probe.ProbeError):
        probe.supervise(cmd, max_wall_seconds=10.0, max_rss_mib=512.0,
                        poll_interval=0.05, observer=NoPoll(),
                        observer_required=True)
    assert not marker.exists()
    # PID-binding (spawn-hook) failure in mandatory mode aborts the OWN
    # child immediately — documented, no auto-retry, kill priority.
    class BadBinder:
        def child_spawned(self, pid):
            raise RuntimeError("injected binding failure")
        def poll_failure(self):
            return None
    bystander = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        result = probe.supervise(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            max_wall_seconds=30.0, max_rss_mib=512.0, poll_interval=0.05,
            observer=BadBinder(), observer_required=True)
        assert result["status"] == "aborted"
        assert "binding" in result["reason"].lower()
        assert result["child_killed"] is True
        assert result["telemetry_failure"]
        with pytest.raises(ProcessLookupError):
            os.kill(result["pid"], 0)
        assert bystander.poll() is None  # NOT killed by the supervisor
    finally:
        bystander.kill()
        bystander.wait()


def test_hmr_kill_priority_child_dies_while_sampler_io_blockade_held(
        tmp_path):
    """§H-MR1/H-MR3(a) RED-GREEN (CPU/synthetic): the sampler's diagnostic
    I/O is deliberately BLOCKED while it HOLDS the sampler I/O lock (a
    stuck smaps/status read stands in for a blocked fsync). A child that
    overshoots a LOW RSS cap MUST still be SIGKILLed by the supervisor
    BEFORE the blockade is released: in the mandatory path NOTHING that
    can block/delay (pre_kill callback, sampler lock, thread join, /proc
    read, flush/fsync) sits between the detected violation and the kill.
    Bounded events/handshakes only — no real GPU run, no huge allocation."""
    from market_trader import performance_probe as probe
    h = _h()
    out = tmp_path / "hmr-killprio"
    out.mkdir()
    bystander = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"])
    sampler = h.MemoryTelemetrySampler(
        out, status_interval=0.05, rollup_interval=0.25)
    io_entered = threading.Event()
    release_io = threading.Event()
    original_read = sampler._read_text

    def blocked_read(path):
        io_entered.set()
        release_io.wait(timeout=45)  # bounded safety valve
        return original_read(path)

    sampler._read_text = blocked_read
    # Synthetic overshoot child: plain-json marker (schema-valid), a short
    # settle delay, THEN a modest allocation loop (16 MiB chunks) — tiny,
    # throwaway, CPU-only.
    child_code = (
        "import json, time\n"
        f"payload = json.dumps({{'format': {h.PROGRESS_FORMAT!r},"
        " 'sequence': 1,"
        " 'latest': {'phase': 'calibration:legacy', 'event': 'started',"
        " 'backend': 'legacy'},"
        " 'completed_phases': ['setup_source_and_cohort'],"
        " 'mode': 'paired-epoch'})\n"
        f"open({str(out / h.PROGRESS_FILE)!r}, 'w').write(payload)\n"
        "time.sleep(0.5)\n"
        "buffers = []\n"
        "while True:\n"
        "    buffers.append(bytearray(16 * 1024 * 1024))\n"
        "    time.sleep(0.02)\n"
    )
    try:
        t0 = time.monotonic()
        supervision = probe.supervise(
            [sys.executable, "-c", child_code],
            max_wall_seconds=60.0, max_rss_mib=80.0, poll_interval=0.05,
            observer=sampler, observer_required=True)
        elapsed = time.monotonic() - t0
        assert supervision["status"] == "aborted"
        assert "rss" in supervision["reason"].lower()
        assert supervision["child_killed"] is True
        # The blockade was GENUINELY engaged and was NEVER released before
        # the kill: the supervisor answered while the I/O lock was held.
        assert io_entered.is_set()
        assert not release_io.is_set()
        assert elapsed < 30.0
        with pytest.raises(ProcessLookupError):
            os.kill(supervision["pid"], 0)
        assert bystander.poll() is None
        # The last ALREADY-PERSISTED evidence survives the kill.
        snapshot = h.read_progress_snapshot(out)
        assert snapshot["state"] == "ok"
        assert snapshot["latest"]["phase"] == "calibration:legacy"
    finally:
        release_io.set()
        sampler.shutdown(timeout=2.0, lock_timeout=2.0)
        bystander.kill()
        bystander.wait()


def test_hmr_poll_failure_nonblocking_lockfree_and_io_free(tmp_path):
    """§H-MR2/H-MR3: the H observer's ``poll_failure()`` is NON-BLOCKING
    and PURELY IN-MEMORY: it answers instantly while the sampler I/O lock
    is held by someone else and performs ZERO file I/O. Scope discipline:
    write/sub-budget faults and an unexpected worker-thread death ARE
    fatal; normal child-exit terminals, clean shutdown and missing
    OPTIONAL smaps fields are NOT synthetic fatals."""
    import builtins
    h = _h()
    out = tmp_path / "hmr-poll"
    out.mkdir()
    proc_root = _fake_proc_tree(tmp_path / "proc", 3333, smaps=False)
    mem = _fake_meminfo(tmp_path / "meminfo")
    sampler = h.MemoryTelemetrySampler(
        out, proc_root=str(proc_root), meminfo_path=str(mem))
    sampler.child_spawned(3333, start_thread=False)
    # Missing OPTIONAL smaps_rollup stays 'unavailable' — never fatal.
    rollup = sampler.sample_once(kind="smaps_rollup")
    assert rollup["rollup_status"] == "unavailable"
    assert rollup["Rss"] == h._UNAVAILABLE
    assert sampler.poll_failure() is None
    # Lock held by ANOTHER thread + every open() booby-trapped: poll
    # failure must answer promptly without waiting and without I/O.
    acquired = sampler._lock.acquire(timeout=2.0)
    assert acquired
    def exploding_open(*args, **kwargs):
        raise AssertionError("poll_failure performed file I/O")
    try:
        real_open = builtins.open
        builtins.open = exploding_open
        try:
            t0 = time.monotonic()
            assert sampler.poll_failure() is None
            elapsed = time.monotonic() - t0
        finally:
            builtins.open = real_open
        assert elapsed < 1.0
    finally:
        sampler._lock.release()
    # Fatal states ARE reported (in-memory attribute reads only).
    sampler.stopped_reason = "budget_exhausted"
    sampler.errors = ["sub-budget exhausted"]
    assert "budget_exhausted" in sampler.poll_failure()
    sampler.stopped_reason = "write_error"
    sampler.errors = ["trace write failed"]
    assert "write_error" in sampler.poll_failure()
    # Normal child-exit terminals are NOT telemetry defects.
    sampler.stopped_reason = "child_gone"
    sampler.errors = []
    assert sampler.poll_failure() is None
    sampler.stopped_reason = "pid_identity_changed"
    assert sampler.poll_failure() is None
    sampler.stopped_reason = "supervisor_stopped"
    assert sampler.poll_failure() is None
    # An UNEXPECTED worker-thread death while sampling is active IS fatal.
    sampler.stopped_reason = None
    sampler.active = True
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    sampler._thread = dead
    assert "unexpectedly" in sampler.poll_failure()
    sampler._thread = None
    sampler.active = False
    # A disrupted cleanup (capture gap) is reported honestly.
    sampler.cleanup_disrupted = True
    assert "DISRUPTED" in sampler.poll_failure()


def test_hmr_bounded_finalization_when_io_lock_stays_busy(tmp_path):
    """§H-MR1/H-MR3: cleanup/finalization is BOUNDED — after an expired
    join/lock timeout the sampler NEVER waits unboundedly on the same I/O
    lock; the capture gap/disrupted cleanup is flagged honestly and the
    last persisted state stays readable."""
    h = _h()
    out = tmp_path / "hmr-bounded"
    out.mkdir()
    proc_root = _fake_proc_tree(tmp_path / "proc", 4444)
    mem = _fake_meminfo(tmp_path / "meminfo")
    sampler = h.MemoryTelemetrySampler(
        out, proc_root=str(proc_root), meminfo_path=str(mem))
    sampler.child_spawned(4444, start_thread=False)
    holder_started = threading.Event()
    release = threading.Event()

    def hold_lock():
        with sampler._lock:
            holder_started.set()
            release.wait(timeout=15)

    holder = threading.Thread(target=hold_lock, daemon=True)
    holder.start()
    try:
        assert holder_started.wait(timeout=5.0)
        t0 = time.monotonic()
        sampler.shutdown(timeout=0.3, lock_timeout=0.3)
        elapsed = time.monotonic() - t0
        assert elapsed < 3.0  # bounded, never unbounded
        assert sampler.cleanup_disrupted is True
        assert sampler.active is False
        summary = sampler.summary(lock_timeout=0.2)
        assert summary.get("summary_unavailable") is True
        finding = sampler.poll_failure()
        assert finding and "DISRUPTED" in finding
    finally:
        release.set()
        holder.join(timeout=5.0)


def test_hmr_running_sampler_budget_fault_stops_own_child_only(
        tmp_path, capsys):
    """§H-MR2/H-MR3(b): a RUNNING sampler hits a sub-budget/write fault ->
    the OWN child is stopped by the supervisor, the result carries the
    documented non-zero telemetry failure, partial evidence survives, and
    the abort report keeps the PRIMARY reason with the telemetry finding
    reported ADDITIONALLY (never overwritten). No continued steps run to
    a successful seal."""
    from market_trader import performance_probe as probe
    h = _h()
    module = _script_module()
    out = tmp_path / "hmr-budget-fault"
    out.mkdir()
    bystander = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"])
    # A budget smaller than ANY plausible trace line fails the FIRST emit.
    sampler = h.MemoryTelemetrySampler(
        out, status_interval=0.05, rollup_interval=0.25, budget_bytes=10)
    child_code = (
        "import json, time\n"
        f"payload = json.dumps({{'format': {h.PROGRESS_FORMAT!r},"
        " 'sequence': 1,"
        " 'latest': {'phase': 'calibration:array', 'event': 'started',"
        " 'backend': 'array'},"
        " 'completed_phases': ['setup_source_and_cohort'],"
        " 'mode': 'paired-epoch'})\n"
        f"open({str(out / h.PROGRESS_FILE)!r}, 'w').write(payload)\n"
        "time.sleep(60)\n"
    )
    # Deterministic ordering: the sampler's FIRST sample waits (bounded)
    # until the child's first durable marker exists, so the fault-and-kill
    # exercise always has partial evidence to preserve. The fault itself
    # still arises from the REAL sub-budget path and the kill from the
    # REAL mandatory poll path.
    marker_path = out / h.PROGRESS_FILE
    real_sample_once = sampler.sample_once

    def gated_sample_once(*, kind="status"):
        if not marker_path.exists():
            deadline = time.monotonic() + 20.0
            while time.monotonic() < deadline \
                    and not marker_path.exists():
                time.sleep(0.02)
        return real_sample_once(kind=kind)

    sampler.sample_once = gated_sample_once
    try:
        t0 = time.monotonic()
        supervision = probe.supervise(
            [sys.executable, "-c", child_code],
            max_wall_seconds=30.0, max_rss_mib=512.0, poll_interval=0.05,
            observer=sampler, observer_required=True)
        elapsed = time.monotonic() - t0
        assert elapsed < 20.0  # stopped by the fault, NOT by the wall cap
        assert supervision["status"] == "aborted"
        assert "telemetry" in supervision["reason"].lower()
        assert supervision["telemetry_failure"]
        assert "budget" in supervision["telemetry_failure"].lower()
        assert supervision["child_killed"] is True
        with pytest.raises(ProcessLookupError):
            os.kill(supervision["pid"], 0)
        assert bystander.poll() is None
        # The partial durable evidence SURVIVES (never deleted).
        snapshot = h.read_progress_snapshot(out)
        assert snapshot["state"] == "ok"
        assert snapshot["latest"]["phase"] == "calibration:array"
        # The abort report: primary reason intact + findings ADDED.
        module._write_abort_report(
            str(out), supervision, {"mode": "paired-epoch"},
            telemetry=sampler.summary(), progress=snapshot,
            telemetry_findings=[supervision["telemetry_failure"]])
        report = json.loads((out / h.REPORT_FILE).read_text(
            encoding="utf-8"))
        assert report["status"] == "aborted"
        assert report["exit_code"] != 0
        assert report["h_acceptance_passed"] is False
        diagnostics = report["abort_diagnostics"]
        assert diagnostics["primary_abort_reason"] == supervision["reason"]
        assert diagnostics["mandatory_telemetry_findings"]
        assert "budget" in "; ".join(
            diagnostics["mandatory_telemetry_findings"]).lower()
    finally:
        sampler.shutdown(timeout=2.0, lock_timeout=2.0)
        bystander.kill()
        bystander.wait()


def test_hmr_cap_violation_stays_primary_with_additional_telemetry_finding(
        tmp_path, monkeypatch):
    """§H-MR2: when a CAP violation occurs WHILE mandatory telemetry ALSO
    reports a fault, the CAP stays the PRIMARY abort reason; the telemetry
    finding is reported additionally, never overwriting the cap cause."""
    from market_trader import performance_probe as probe
    monkeypatch.setattr(probe, "_child_rss_mib", lambda pid: 9999.0)

    class FaultObserver:
        def child_spawned(self, pid):
            pass
        def poll_failure(self):
            return "synthetic sampler write fault"

    result = probe.supervise(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        max_wall_seconds=30.0, max_rss_mib=512.0, poll_interval=0.05,
        observer=FaultObserver(), observer_required=True)
    assert result["status"] == "aborted"
    assert result["child_killed"] is True
    # PRIMARY reason = the cap violation ...
    assert "rss" in result["reason"].lower()
    assert "exceeded" in result["reason"].lower()
    # ... the telemetry fault is reported ADDITIONALLY only.
    assert result["telemetry_failure"] == "synthetic sampler write fault"
    with pytest.raises(ProcessLookupError):
        os.kill(result["pid"], 0)


def test_hmr_cli_telemetry_start_failure_refuses_child_start(
        tmp_path, monkeypatch, capsys):
    """§H-MR2/H-MR3(b): a FAILED sampler/staging initialization at the CLI
    means a NON-ZERO exit and NO child start — never a best-effort
    warning-and-continue that would lose the mandated diagnosis."""
    from market_trader import performance_probe as probe
    h = _h()
    module = _script_module()

    def exploding_sampler(*args, **kwargs):
        raise OSError("injected staging-volume failure")

    calls = []

    def spy_supervise(command, **kwargs):
        calls.append(kwargs)
        return {"status": "completed", "pid": 1, "exit_code": 0,
                "reason": None, "started_utc": "x", "finished_utc": "y",
                "child_killed": False, "telemetry_failure": None}

    monkeypatch.setattr(h, "MemoryTelemetrySampler", exploding_sampler)
    monkeypatch.setattr(probe, "supervise", spy_supervise)
    argv = ["--source-run", "/tmp/synthetic-source-not-loaded",
            "--legacy-render-cache", str(tmp_path / "rc"),
            "--array-cache-dir", str(tmp_path / "array"),
            "--output-dir", str(tmp_path / "out"),
            "--mode", "calibrate-only", "--device", "cpu",
            "--cache-state", "warm",
            "--max-wall-seconds", "60", "--max-rss-mib", "512",
            "--max-vram-mib", "1024", "--max-output-bytes", "65536"]
    rc = module.main(argv)
    captured = capsys.readouterr()
    assert rc != 0
    assert calls == []  # ZERO measurement children started
    assert "FAILED" in captured.err
    assert "mandatory memory telemetry" in captured.err


def test_hmr_journal_fault_unit_fail_closed_observer(tmp_path):
    """§H-MR2: a ProgressJournal fault probe and the composed observer's
    fail-closed opt-in: with ``fail_closed=True`` a refused/raising journal
    mark raises the DOCUMENTED MandatoryDiagnosisError (an ignored False
    can never end the diagnosis silently); the DEFAULT keeps the previous
    containment behaviour for every non-mandatory caller."""
    h = _h()
    out = tmp_path / "hmr-journal-unit"
    out.mkdir()
    journal = h.ProgressJournal(out, mode="paired-epoch", device="cpu")
    assert journal.fault() is None
    assert journal.mark("setup_source_and_cohort", "started") is True
    assert journal.fault() is None
    # Simulate a late write fault visibly recorded by the journal.
    with journal._lock:
        journal.active = False
        journal.stopped_reason = "write_error"
        journal.errors.append("injected write failure")
    fault = journal.fault()
    assert fault and "write_error" in fault

    recorder = h.PhaseRecorder(torch.device("cpu"))
    strict = h.DurablePhaseObserver(recorder, journal, backend="legacy",
                                    fail_closed=True)
    with pytest.raises(h.MandatoryDiagnosisError):
        strict("train_epoch", "start", 0)
    # Default (non-mandatory) containment stays byte-compatible.
    recorder2 = h.PhaseRecorder(torch.device("cpu"))
    tolerant = h.DurablePhaseObserver(recorder2, journal, backend="legacy")
    tolerant("train_epoch", "start", 0)  # MUST NOT raise


def test_hmr_run_ab_late_journal_fault_downgrades_completed_seal(
        big_world, tmp_path, monkeypatch):
    """§H-MR2/H-MR3(c): an otherwise-SUCCESSFUL calibrate-only run whose
    journal develops a late write fault must NOT seal 'completed': the
    final mandatory-diagnosis re-check downgrades the seal with a stable
    NON-ZERO exit, diagnosis_complete=false and h_acceptance_passed=false,
    while the EARLY durable markers are preserved (never deleted)."""
    h = _h()
    real_mark = h.ProgressJournal.mark
    state = {"n": 0}

    def faulty_mark(self, phase, event, **kwargs):
        state["n"] += 1
        if state["n"] <= 3:
            return real_mark(self, phase, event, **kwargs)
        with self._lock:
            self.active = False
            self.stopped_reason = "write_error"
            self.errors.append("injected late journal write failure")
        return False

    monkeypatch.setattr(h.ProgressJournal, "mark", faulty_mark)
    report = _run_big(big_world, tmp_path, mode="calibrate-only")
    assert report["status"] == "failed"
    assert report["exit_code"] != 0
    assert report["diagnosis_complete"] is False
    assert report["h_acceptance_passed"] is False
    assert report["diagnosis_problems"]
    # Early durable evidence SURVIVED the late fault.
    snapshot = h.read_progress_snapshot(tmp_path / "out")
    assert snapshot["state"] == "ok"
    assert snapshot["sequence"] >= 1
    assert "setup_source_and_cohort" in snapshot["completed_phases"]


def test_hmr_run_ab_journal_fault_before_epochs_blocks_continuation(
        big_world, tmp_path, monkeypatch):
    """§H-MR2/H-MR3(b)/(c): a journal fault present from the FIRST mark
    aborts the job AT the documented init phase point — no backend epoch
    continues toward a successful H seal; the failure is documented with a
    stable NON-ZERO exit and diagnosis_complete=false."""
    h = _h()

    def refusing_mark(self, phase, event, **kwargs):
        with self._lock:
            self.active = False
            self.stopped_reason = "write_error"
            self.errors.append("injected journal write failure")
        return False

    monkeypatch.setattr(h.ProgressJournal, "mark", refusing_mark)
    report = _run_big(big_world, tmp_path, mode="paired-epoch")
    assert report["status"] == "failed"
    assert report["exit_code"] != 0
    assert report["diagnosis_complete"] is False
    assert report["h_acceptance_passed"] is False
    # NO continued train/validation steps: neither backend ever ran.
    for backend in h.BACKEND_ORDER:
        assert report["backends"][backend]["completion"] == "not_started"


def test_hmr_missing_diagnosis_never_seals_success():
    """§H-MR2/H-MR3(c): a job with otherwise-successful train/parity/GPU
    stubs but MISSING mandatory diagnosis gets NO success seal. Asserting
    only ``sampler.active == False`` would be INSUFFICIENT — this gate
    checks the SEALED REPORT fields themselves. Reports WITHOUT the
    diagnosis keys keep their previous (backwards-compatible) behaviour."""
    h = _h()
    req = h.validate_ab_request(**_request_kwargs(Path("/tmp/x-unused"),
                                                  mode="paired-epoch"))
    broken = _green_paired_report(req)
    broken["diagnosis_complete"] = False
    h.seal_ab_report(broken, status="completed", exit_code=0, reason=None,
                     t_start=time.monotonic())
    assert broken["status"] == "failed"
    assert broken["exit_code"] != 0
    assert broken["h_acceptance_passed"] is False
    passed, reasons = h.determine_h_acceptance(broken)
    assert passed is False
    assert any("diagnosis" in r.lower() for r in reasons)
    # Backwards compatibility: a report WITHOUT the key seals as before.
    legacy = _green_paired_report(req)
    h.seal_ab_report(legacy, status="completed", exit_code=0, reason=None,
                     t_start=time.monotonic())
    assert legacy["status"] == "completed"
    assert legacy["h_acceptance_passed"] is True


def test_hmr_positive_healthy_telemetry_completes_normally(
        big_world, tmp_path):
    """§H-MR3(d) POSITIVE cases (CPU/synthetic): healthy mandatory
    telemetry lets the job finish NORMALLY (completed + diagnosis_complete
    true), a supervised quick-exit child completes under
    observer_required=True with NO telemetry failure, and a real
    calibrate-only run stamps the diagnosis evidence."""
    from market_trader import performance_probe as probe
    h = _h()
    report = _run_big(big_world, tmp_path, mode="calibrate-only")
    assert report["status"] == "completed"
    assert report["exit_code"] == 0
    assert report["diagnosis_complete"] is True
    assert report["diagnosis_problems"] == []

    out = tmp_path / "hmr-positive-supervised"
    out.mkdir()
    sampler = h.MemoryTelemetrySampler(
        out, status_interval=0.05, rollup_interval=0.25)
    try:
        supervision = probe.supervise(
            [sys.executable, "-c", "import time; time.sleep(0.4)"],
            max_wall_seconds=30.0, max_rss_mib=512.0, poll_interval=0.05,
            observer=sampler, observer_required=True)
        assert supervision["status"] == "completed"
        assert supervision["exit_code"] == 0
        assert supervision["telemetry_failure"] is None
        assert sampler.poll_failure() is None
    finally:
        sampler.shutdown(timeout=2.0, lock_timeout=2.0)


def test_hmr_legacy_observer_path_and_return_contract_unchanged(tmp_path):
    """§H-MR2 backward compatibility: WITHOUT observer_required the
    previous behaviour is preserved EXACTLY — the legacy pre_kill hook is
    still invoked before the kill and the result dict carries NO
    mandatory-mode keys."""
    from market_trader import performance_probe as probe
    events = []

    class LegacyObserver:
        def child_spawned(self, pid):
            events.append(("spawn", pid))
        def pre_kill(self, reason):
            events.append(("pre_kill", reason))

    result = probe.supervise(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        max_wall_seconds=0.5, max_rss_mib=512.0, poll_interval=0.05,
        observer=LegacyObserver())
    assert result["status"] == "aborted"
    assert "wall" in result["reason"].lower()
    assert any(kind == "pre_kill" for kind, _ in events)
    assert "telemetry_failure" not in result  # contract UNCHANGED
    with pytest.raises(ProcessLookupError):
        os.kill(result["pid"], 0)


def test_hmr_abort_report_logs_snapshot_age_without_fresh_claim(tmp_path):
    """§H-MR1: the abort report logs the LAST ALREADY-PERSISTED snapshot's
    age/sequence AFTER the kill and explicitly claims NO fresh measurement
    for the dead/capture-blocked child; without a last record the age stays
    'unavailable' (never fabricated)."""
    h = _h()
    module = _script_module()
    out = tmp_path / "hmr-age"
    out.mkdir()
    supervision = {"status": "aborted", "reason": "aborted: test cap",
                   "exit_code": -9, "pid": 1, "child_killed": True,
                   "started_utc": "a", "finished_utc": "b"}
    module._write_abort_report(
        str(out), supervision, {"mode": "paired-epoch"},
        telemetry={"last_record": {"t_monotonic": time.monotonic() - 2.5},
                   "lines": 3, "max_vm_hwm_kib": 123},
        progress=None)
    report = json.loads((out / h.REPORT_FILE).read_text(encoding="utf-8"))
    observation = report["abort_diagnostics"]["observation"]
    age = observation["last_persisted_snapshot_age_seconds_at_report"]
    assert isinstance(age, (int, float))
    assert 1.5 < age < 10.0
    assert "NO fresh measurement" in observation[
        "last_persisted_snapshot_note"]
    # Without a persisted last record the age stays 'unavailable'.
    out2 = tmp_path / "hmr-age-none"
    out2.mkdir()
    module._write_abort_report(
        str(out2), supervision, {"mode": "paired-epoch"},
        telemetry={"lines": 0}, progress=None)
    report2 = json.loads((out2 / h.REPORT_FILE).read_text(encoding="utf-8"))
    assert report2["abort_diagnostics"]["observation"][
        "last_persisted_snapshot_age_seconds_at_report"] == "unavailable"

