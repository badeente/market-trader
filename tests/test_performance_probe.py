"""PERF-1A/B performance-probe contract tests (RED-first, synthetic only).

These tests exercise `market_trader.performance_probe` and the thin CLI
`scripts/serie1_performance_probe.py` WITHOUT any real measurement, real
dataset, real research fit, or GPU hardware. Every fixture is hand-built and
tiny. The cuda-gated test SKIPS cleanly where no CUDA/ROCm GPU exists (this
server has none) and is never reported as GPU proof.

Mandatory coverage (PERF-1 plan, PERF-1D gate):
  invalid caps rejected; no auto-execution; stable sample/batch order;
  warmup separate from measurement counting; cold/warm separated;
  abort/child-exitcode handling; clean resource teardown; no false GPU
  acceptance on skip or timeout; batch parity EXACT vs the legacy path;
  v1-protection (frozen v1 modules untouched).
"""
import importlib.util
import json
import os
import stat
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from market_trader.cnn_v2_training import (
    V2Cache, _batch_tensors, _causal_history_count, _chunk_indices,
    _cohort_fingerprint,
)
from market_trader import performance_probe as probe
from market_trader.image_pixels_v2 import tensor_values
from market_trader.chart_images_v2 import render_candles

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "serie1_performance_probe.py"

try:
    import torch as _torch
    from market_trader.cnn_v2_model import CnnV2Model

    _HAS_CUDA = bool(_torch.cuda.is_available())
except ImportError:  # pragma: no cover - ap3 venv always has torch
    _torch = None
    CnnV2Model = None
    _HAS_CUDA = False

requires_torch = pytest.mark.skipif(
    _torch is None, reason="performance probe requires Torch")
requires_cuda = pytest.mark.skipif(
    not _HAS_CUDA, reason="needs a CUDA/ROCm GPU (skipped is NOT GPU proof)")


# --------------------------------------------------------------------------
# Tiny synthetic fixtures (no real data, no real fits)
# --------------------------------------------------------------------------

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
                          low=Decimal("0") + (close - Decimal("1")), close=close,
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


def _synthetic_bundle(candles=None):
    """Eligible (>=50 causal candles) train/validation rows on synthetic candles."""
    candles = candles if candles is not None else _candles(70)
    train = [_row_at(candles, i) for i in range(49, 59)]   # history 50..59
    validation = [_row_at(candles, i) for i in range(59, 69)]  # history 60..69
    return candles, train, validation


def _request_kwargs(**over):
    kwargs = dict(
        source_run="/tmp/does-not-matter-for-validation",
        output_dir="/tmp/probe-out-must-not-be-created-by-validation",
        arm="candles", model_seed=0, mode="compute-only", backend="legacy",
        device="cpu",
        max_wall_seconds=60.0, max_rss_mib=512.0, max_vram_mib=1024.0,
        max_output_mib=16.0,
        sample_count=4, batch_size=2, warmup_batches=1, repeats=2,
    )
    kwargs.update(over)
    return kwargs


def _populated_cache(tmp_path, candles, arm_spec):
    """Build a V2Cache over synthetic rows and populate its disk cache once."""
    _, train, validation = _synthetic_bundle(candles)
    cache_dir = tmp_path / "hist-cache"
    cache = V2Cache(train + validation, candles, arm_spec,
                    train_count=len(train), cache_dir=str(cache_dir),
                    cache_key=_cohort_fingerprint(candles))
    for i in range(cache.row_count):
        cache.row(i)  # populates the synthetic historical cache (fixture only)
    return cache


def _dir_snapshot(path):
    out = {}
    for p in sorted(Path(path).rglob("*")):
        if p.is_file():
            out[str(p.relative_to(path))] = (p.stat().st_size,
                                             p.read_bytes())
    return out


# --------------------------------------------------------------------------
# 1. Invalid caps / requests rejected (fail-closed, no silent fallback)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["max_wall_seconds", "max_rss_mib",
                                   "max_vram_mib", "max_output_mib"])
@pytest.mark.parametrize("bad", [-1.0, 0.0, float("nan"), float("inf"),
                                 True, "10", None])
def test_invalid_caps_rejected(field, bad):
    kwargs = _request_kwargs(**{field: bad})
    if bad is None:
        kwargs.pop(field)
    with pytest.raises(probe.ProbeError):
        probe.validate_probe_request(**kwargs)


def test_missing_required_argument_rejected():
    kwargs = _request_kwargs()
    kwargs.pop("mode")
    with pytest.raises(probe.ProbeError):
        probe.validate_probe_request(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"mode": "hot"}, {"backend": "array"}, {"backend": "turbo"},
    {"device": "mps"}, {"arm": "ema50"}, {"arm": ""},
    {"sample_count": 3}, {"sample_count": 2}, {"sample_count": 5000},
    {"sample_count": True}, {"sample_count": 4.0},
    {"batch_size": 0}, {"batch_size": -2}, {"batch_size": True},
    {"warmup_batches": -1}, {"repeats": 0}, {"model_seed": -1},
    {"model_seed": True},
])
def test_invalid_enum_or_count_combinations_rejected(kwargs):
    with pytest.raises(probe.ProbeError):
        probe.validate_probe_request(**_request_kwargs(**kwargs))


@requires_torch
@pytest.mark.skipif(_HAS_CUDA, reason="only meaningful where no GPU exists")
def test_cuda_request_without_gpu_errors_not_cpu_fallback():
    # Syntax validation accepts 'cuda'; RUNTIME resolution must ERROR loudly,
    # never silently fall back to CPU.
    request = probe.validate_probe_request(**_request_kwargs(device="cuda"))
    with pytest.raises(probe.ProbeError) as excinfo:
        probe.resolve_device(request)
    assert "cuda" in str(excinfo.value).lower()


# --------------------------------------------------------------------------
# 2. No auto-execution on import / bare invocation
# --------------------------------------------------------------------------

def test_script_import_does_not_execute(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("s1pp_import_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.syspath_prepend(str(REPO_ROOT / "src"))
    def explode():
        raise AssertionError("main() must not run on import")
    spec.loader.exec_module(module)  # module-level code only
    assert hasattr(module, "main")
    assert callable(module.main)
    assert list(tmp_path.iterdir()) == []


def test_script_cli_requires_arguments_and_creates_nothing(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert list(tmp_path.iterdir()) == []  # no side-effect artifacts
    proc_help = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=120)
    assert proc_help.returncode == 0
    assert "--source-run" in proc_help.stdout
    assert list(tmp_path.iterdir()) == []


def test_validation_creates_no_output_directory(tmp_path):
    out = tmp_path / "never-created"
    request = probe.validate_probe_request(**_request_kwargs(output_dir=str(out)))
    assert request.output_dir == str(out)
    assert not out.exists()  # validation alone must never touch the disk


# --------------------------------------------------------------------------
# 3. Stable, deterministic sample and batch order
# --------------------------------------------------------------------------

def test_sample_selection_is_deterministic_even_across_splits_with_endpoints():
    candles, train, validation = _synthetic_bundle()
    sel = probe.select_sample(train, validation, sample_count=4)
    sel2 = probe.select_sample(train, validation, sample_count=4)
    assert sel.digest == sel2.digest
    assert sel.digest  # non-empty sha256 manifest digest
    per_split = [e for e in sel.entries if e["split"] == "train"]
    assert len(per_split) == 2 and len(sel.entries) == 4
    # endpoints included, evenly distributed, integer floor positions
    positions = [e["position"] for e in sel.entries if e["split"] == "train"]
    assert positions[0] == 0 and positions[-1] == len(train) - 1
    # ordered by split (train first) then decision time
    times = [e["decision_at"] for e in sel.entries]
    train_times = [t for e, t in zip(sel.entries, times) if e["split"] == "train"]
    assert train_times == sorted(train_times)
    assert all(e["decision_at"] for e in sel.entries)


def test_sample_selection_rejects_too_small_splits_no_backfill():
    candles, train, validation = _synthetic_bundle()
    tiny = train[:1]
    with pytest.raises(probe.ProbeError):
        probe.select_sample(tiny, validation, sample_count=4)


def test_partition_includes_partial_batch_and_matches_legacy_chunking():
    candles, train, validation = _synthetic_bundle()
    sel = probe.select_sample(train, validation, sample_count=4)
    indices = list(range(7))
    parts = list(probe.partition_batches(indices, 3))
    assert parts == [[0, 1, 2], [3, 4, 5], [6]]  # partial batch included
    assert parts == [list(c) for c in _chunk_indices(indices, 3)]  # legacy parity
    assert probe.partition_batches([], 4) == []


# --------------------------------------------------------------------------
# 4. Warmup separated from measurement counting
# --------------------------------------------------------------------------

def test_phase_counters_separate_warmup_from_measured():
    counters = probe.phase_counters(batch_size=2, partitions_per_repeat=2,
                                    warmup_batches=1, repeats=3)
    assert counters["warmup_batches"] == 1
    assert counters["warmup_examples"] == 2
    assert counters["measured_batches"] == 6          # repeats * partitions
    assert counters["measured_examples"] == 12
    assert counters["requested_examples"] == 4        # sample_count itself


@requires_torch
def test_compute_only_never_mutates_frozen_model_and_counts_warmup_apart():
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles"]
    sel = probe.select_sample(train, validation, sample_count=4)
    model = CnnV2Model(spec, seed=7).to("cpu")
    before = _state_checksum(model)
    triples = [(tuple(int(b) for b in range(3 * 192 * 192)), (), 0.001)] * 4
    partitions = [list(range(2)), list(range(2, 4))]
    batches = [probe.build_batch([triples[i] for i in p], spec, "cpu")
               for p in partitions]
    result = probe.measure_compute_only(model, batches, repeats=2,
                                        warmup_batches=1)
    assert result["counters"]["warmup_batches"] == 1
    assert result["counters"]["measured_batches"] == 4  # 2 repeats x 2 batches
    assert len(result["batch_latencies_seconds"]) == 4
    assert _state_checksum(model) == before             # frozen: no optimizer
    assert result["is_training_step"] is False
    assert result["kind"] == "inference_lower_bound"


def _state_checksum(model):
    import hashlib
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------
# 5. Warm mode: strictly read-only; abort on miss; cold/warm separated
# --------------------------------------------------------------------------

def test_warm_adapter_reads_existing_entries_and_counts_io(tmp_path):
    candles = _candles(70)
    spec = probe.ARMS["candles"]
    cache = _populated_cache(tmp_path, candles, spec)
    adapter = probe.ReadOnlyRenderCache(cache)
    triple = adapter.get(0)
    assert len(triple[0]) == 3 * 192 * 192
    assert adapter.counters["hits"] == 1
    assert adapter.counters["misses"] == 0
    assert adapter.counters["files_read"] == 1
    assert adapter.counters["bytes_read"] > 0
    assert adapter.counters["deserializations"] == 1


def test_warm_adapter_aborts_on_cache_miss_without_any_write(tmp_path):
    candles = _candles(70)
    spec = probe.ARMS["candles"]
    cache = _populated_cache(tmp_path, candles, spec)
    # remove exactly row 0's historical entry -> strict abort, never re-render/write
    hist_dir = Path(tmp_path / "hist-cache")
    n_before = len(list(hist_dir.glob("*.pkl")))
    Path(cache._disk_path(0)).unlink()
    adapter = probe.ReadOnlyRenderCache(cache)
    with pytest.raises(probe.WarmCacheMissError):
        adapter.get(0)
    assert adapter.counters["misses"] == 1
    # nothing was written back into the historical cache directory
    assert len(list(hist_dir.glob("*.pkl"))) == n_before - 1


def test_warm_mode_measurement_is_read_only_end_to_end(tmp_path):
    candles = _candles(70)
    spec = probe.ARMS["candles"]
    cache = _populated_cache(tmp_path, candles, spec)
    before = _dir_snapshot(tmp_path / "hist-cache")
    _, train, validation = _synthetic_bundle(candles)
    sel = probe.select_sample(train, validation, sample_count=4)
    result = probe.measure_warm(cache, sel.indices, spec, batch_size=2,
                                device="cpu", model=None)
    after = _dir_snapshot(tmp_path / "hist-cache")
    assert before == after  # strictly read-only
    assert result["counters"]["cache_misses"] == 0
    assert result["counters"]["transfers_host_to_device"] == 2  # 2 partitions
    assert result["mode"] == "warm"
    assert result["kind"] != "cold"


def test_cold_mode_writes_only_into_its_own_output_dir(tmp_path):
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles"]
    hist = tmp_path / "hist"
    hist.mkdir()
    (hist / "keep.txt").write_text("untouched")
    out = tmp_path / "cold-out"
    result = probe.measure_cold_rows(candles, train + validation, spec,
                                     min_history=50, output_dir=out)
    assert result["mode"] == "cold"
    assert (hist / "keep.txt").read_text() == "untouched"
    assert list(hist.iterdir()) == [hist / "keep.txt"]  # nothing added to source
    assert out.exists() and any(out.rglob("*.pkl"))     # own cache written
    comps = result["component_seconds"]
    for key in ("eligibility_history", "causal_window", "rasterize_png_encode",
                "png_decode", "array_conversion", "persistent_write"):
        assert key in comps and comps[key]["method"]  # documented method
        assert comps[key]["total_seconds"] >= 0.0
    assert comps["ema"]["applicable"] is False           # candles arm: no EMA
    assert result["row_count"] == len(train) + len(validation)


@requires_torch
def test_cold_arm_with_ema_measures_ema_component():
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles+ema50"]
    result = probe.measure_cold_rows(candles[:60], train[:1] + validation[:1],
                                     spec, min_history=50,
                                     output_dir=None, persist=False)
    assert result["component_seconds"]["ema"]["applicable"] is True
    assert result["component_seconds"]["ema"]["total_seconds"] >= 0.0


# --------------------------------------------------------------------------
# 6. Batch parity vs the legacy path: EXACT equality (no loose tolerance)
# --------------------------------------------------------------------------

@requires_torch
def test_batch_parity_exact_image_numeric_target_and_float32_values():
    candles = _candles(70)
    spec = probe.ARMS["candles"]
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cache = _populated_cache(Path(td), candles, spec)
        idxs = [0, 1, 2, 3]
        images, numerics, targets, raw = _batch_tensors(
            cache, idxs, spec, with_raw_targets=True, device="cpu")
        triples = [cache.row(i) for i in idxs]
        got_images, got_numerics, got_targets, got_raw = probe.build_batch(
            triples, spec, "cpu")
        # EXACT equality for unchanged CPU conversion (contract, not tolerance)
        assert _torch.equal(images, got_images)
        assert (numerics is None) == (got_numerics is None)
        assert _torch.equal(targets, got_targets)
        assert got_raw == raw
        assert all(isinstance(v, float) for v in got_raw)


@requires_torch
def test_cold_render_produces_identical_png_bytes_and_tensor_values():
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles"]
    row = train[0]
    png_a = render_candles(candles, spec=spec, decision_at=row.decision_at)
    png_b = render_candles(candles, spec=spec, decision_at=row.decision_at)
    assert png_a == png_b  # renderer determinism: byte-identical
    vals_a = tensor_values(png_a, spec=spec)
    vals_b = tensor_values(png_b, spec=spec)
    assert vals_a == vals_b
    image_flat, numeric, target = probe.v2_row_input_equivalent(
        row, candles, spec)
    assert image_flat == vals_a
    assert numeric == ()
    assert target == float(row.target_return)


@requires_torch
def test_ema_arm_numeric_dimension_reconciles():
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles+ema50"]
    row = train[3]
    image_flat, numeric, target = probe.v2_row_input_equivalent(
        row, candles, spec)
    assert len(numeric) == 1
    assert isinstance(numeric[0], float)


# --------------------------------------------------------------------------
# 7. Eligibility recount surfaces the results.json header discrepancy
# --------------------------------------------------------------------------

def test_eligibility_recount_reports_both_header_and_actual():
    candles, train, validation = _synthetic_bundle()
    recount = probe.recount_eligibility(candles, train, validation,
                                        min_history=50)
    assert recount["train"] == len(train)
    assert recount["validation"] == len(validation)
    assert recount["total"] == len(train) + len(validation)
    header = {"train": len(train) + 7, "validation": len(validation)}
    discrepancy = probe.describe_cohort_discrepancy(header, recount)
    assert discrepancy["agrees"] is False
    assert discrepancy["header"] == header
    assert discrepancy["recount"] == recount
    assert discrepancy["delta_train"] == -7
    agreeing = probe.describe_cohort_discrepancy(
        {"train": recount["train"], "validation": recount["validation"]},
        recount)
    assert agreeing["agrees"] is True


def test_causal_history_count_matches_contract_semantics():
    candles = _candles(70)
    row = _row_at(candles, 49)
    assert _causal_history_count(candles, row.decision_at) == 50


# --------------------------------------------------------------------------
# 8. Supervisor: abort/child-exitcode handling, teardown, no foreign kills
# --------------------------------------------------------------------------

def _py(code):
    return [sys.executable, "-c", code]


def test_supervisor_records_child_exit_code():
    result = probe.supervise(_py("import sys; sys.exit(3)"),
                             max_wall_seconds=30.0, max_rss_mib=512.0,
                             poll_interval=0.05)
    assert result["status"] == "failed"
    assert result["exit_code"] == 3
    assert result["reason"] == "child exit code 3"
    assert result["pid"] > 0


def test_supervisor_aborts_on_wall_overrun_and_kills_only_own_child():
    # An unrelated long-lived process must survive the abort.
    bystander = subprocess.Popen(_py("import time; time.sleep(30)"))
    try:
        start = time.monotonic()
        result = probe.supervise(
            _py("import time; time.sleep(30)"),
            max_wall_seconds=0.4, max_rss_mib=1024.0, poll_interval=0.05)
        elapsed = time.monotonic() - start
        assert result["status"] == "aborted"
        assert "wall" in result["reason"]
        assert elapsed < 10.0
        assert result["child_killed"] is True
        with pytest.raises(ProcessLookupError):
            os.kill(result["pid"], 0)  # our child is gone (reaped)
        assert bystander.poll() is None  # NOT killed by the supervisor
    finally:
        bystander.kill()
        bystander.wait()


def test_supervisor_aborts_on_rss_overrun():
    code = (
        "bufs=[]\n"
        "import time\n"
        "while True:\n"
        "    bufs.append(bytearray(32*1024*1024))\n"
        "    time.sleep(0.05)\n"
    )
    result = probe.supervise(_py(code), max_wall_seconds=30.0,
                             max_rss_mib=64.0, poll_interval=0.05)
    assert result["status"] == "aborted"
    assert "rss" in result["reason"].lower()
    assert result["child_killed"] is True
    with pytest.raises(ProcessLookupError):
        os.kill(result["pid"], 0)


def test_supervisor_completed_status_on_clean_exit():
    result = probe.supervise(_py("print('ok')"), max_wall_seconds=30.0,
                             max_rss_mib=512.0, poll_interval=0.05)
    assert result["status"] == "completed"
    assert result["exit_code"] == 0


# --------------------------------------------------------------------------
# 9. Report: never a false GPU acceptance; measured vs projected separated
# --------------------------------------------------------------------------

def _report_shell(device="cpu"):
    request = probe.validate_probe_request(**_request_kwargs(device=device))
    report = probe.init_report(request)
    return report


def test_report_has_all_contract_sections_and_separates_measured_projected():
    report = _report_shell()
    report["measured"] = {"kind": "synthetic-fixture", "values": {"x": 1}}
    probe.seal_report(report, status="completed", exit_code=0, reason=None)
    assert report["format"] == "market-trader.serie1-performance.v1"
    for key in ("status", "exit_code", "started_utc", "finished_utc",
                "provenance", "environment", "budget", "counts", "timings",
                "io_counters", "resources", "measured", "projected",
                "bottlenecks", "cohort_discrepancy", "gpu_evidence"):
        assert key in report, key
    assert report["measured"] is not None
    # 'measured' vs 'projected' stay EXPLICITLY separate sections.
    assert report["projected"]["assumptions"]
    assert isinstance(report["projected"]["estimates"], dict)
    assert report["projected"] is not report["measured"]


def test_no_false_gpu_acceptance_when_gpu_measurement_unavailable():
    report = _report_shell(device="cuda")
    report["environment"]["device_requested"] = "cuda"
    report["resources"]["gpu_peak_mib"] = None
    report["resources"]["gpu_measurement"] = "unavailable"
    probe.seal_report(report, status="completed", exit_code=0, reason=None)
    # A cuda request without GPU evidence can NEVER be sealed as completed.
    assert report["status"] == "failed"
    assert "gpu" in report["reason"].lower()
    assert report["resources"]["gpu_peak_mib"] is None  # never a fake 0.0


def test_ranked_bottlenecks_and_single_next_change_decision():
    ranked = probe.rank_bottlenecks({
        "warm_deserialization": 4.0, "rasterize_png_encode": 1.0,
        "png_decode": 0.5, "compute_forward": 0.2})
    assert ranked[0]["component"] == "warm_deserialization"
    assert ranked[0]["share"] > ranked[-1]["share"]
    decision = probe.next_change_decision(ranked)
    assert decision["candidate"]  # exactly ONE recommended change
    assert isinstance(decision["rationale"], str)


# --------------------------------------------------------------------------
# 10. Source identity checks: symlinks / oversize / non-regular rejected
# --------------------------------------------------------------------------

def test_verify_source_artifact_rejects_symlink_oversize_and_directories(tmp_path):
    real = tmp_path / "real.pkl"
    real.write_bytes(b"x" * 64)
    fp = probe.verify_source_artifact(real, max_bytes=1024)
    assert fp["sha256"] and fp["size"] == 64
    link = tmp_path / "link.pkl"
    link.symlink_to(real)
    with pytest.raises(probe.ProbeError):
        probe.verify_source_artifact(link, max_bytes=1024)
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * 2048)
    with pytest.raises(probe.ProbeError):
        probe.verify_source_artifact(big, max_bytes=1024)
    with pytest.raises(probe.ProbeError):
        probe.verify_source_artifact(tmp_path, max_bytes=1024)  # directory
    with pytest.raises(probe.ProbeError):
        probe.verify_source_artifact(tmp_path / "missing", max_bytes=1024)


# --------------------------------------------------------------------------
# 11. Synthetic end-to-end probe run (injected source; NO real measurement)
# --------------------------------------------------------------------------

@requires_torch
def test_synthetic_probe_run_produces_sealed_report(tmp_path):
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles"]
    hist_cache = _populated_cache(tmp_path / "run", candles, spec)
    source = probe.SourceBundle(
        candles=candles, train=train, validation=validation,
        spec_signature=probe.input_signature(probe.ARMS["candles"]),
        header_counts={"train": len(train) + 3, "validation": len(validation)},
        identities={"synthetic": "sha256:fixture"},
    )
    out = tmp_path / "out"
    report = probe.run_probe(
        probe.validate_probe_request(
            **_request_kwargs(mode="warm", source_run="synthetic",
                              output_dir=str(out))),
        source_provider=lambda: source,
        warm_cache_provider=lambda: hist_cache,
        output_root=tmp_path)
    assert report["status"] == "completed"
    assert report["format"] == "market-trader.serie1-performance.v1"
    assert report["counts"]["measured_examples"] == 4
    assert report["cohort_discrepancy"]["agrees"] is False
    assert report["cohort_discrepancy"]["delta_train"] == -3
    payload = json.loads((out / "performance.json").read_text())
    assert payload["format"] == "market-trader.serie1-performance.v1"
    assert payload["status"] == "completed"
    assert report["timings"]["end_to_end_seconds"] > 0.0
    assert report["resources"]["peak_rss_mib"] >= 0.0


@requires_torch
def test_synthetic_compute_only_run_marks_inference_lower_bound(tmp_path):
    candles, train, validation = _synthetic_bundle()
    source = probe.SourceBundle(
        candles=candles, train=train, validation=validation,
        spec_signature=probe.input_signature(probe.ARMS["candles"]),
        header_counts={"train": len(train), "validation": len(validation)},
        identities={"synthetic": "sha256:fixture"},
    )
    out = tmp_path / "out2"
    report = probe.run_probe(
        probe.validate_probe_request(
            **_request_kwargs(mode="compute-only", source_run="synthetic",
                              output_dir=str(out), sample_count=4,
                              batch_size=2, warmup_batches=1, repeats=2)),
        source_provider=lambda: source,
        output_root=tmp_path)
    assert report["status"] == "completed"
    assert report["measured"]["kind"] == "inference_lower_bound"
    assert report["measured"]["is_training_step"] is False
    assert report["counts"]["warmup_batches"] == 1
    assert report["counts"]["measured_batches"] == 4


# --------------------------------------------------------------------------
# 12. v1-protection: frozen v1 modules are never touched by this package
# --------------------------------------------------------------------------

FROZEN_V1 = ["image_neural.py", "image_neural_seeded.py",
             "image_training_data.py", "baseline.py", "image_pixels_v1.py"]


def _v1_hashes():
    import hashlib
    out = {}
    for name in FROZEN_V1:
        p = REPO_ROOT / "src" / "market_trader" / name
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


@requires_torch
def test_frozen_v1_modules_unchanged_after_synthetic_probe_flow(tmp_path):
    before = _v1_hashes()
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles"]
    probe.measure_cold_rows(candles[:60], train[:2] + validation[:2], spec,
                            min_history=50, output_dir=tmp_path / "cold",
                            persist=False)
    cache = _populated_cache(tmp_path / "run", candles, spec)
    probe.measure_warm(cache, list(range(4)), spec, batch_size=2,
                       device="cpu", model=None)
    assert _v1_hashes() == before


@requires_cuda
def test_cuda_probe_paths_are_device_correct_when_gpu_present(tmp_path):
    # Separated GPU test: SKIPPED (not passed, not proof) where no GPU exists.
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles"]
    images, numerics, targets, raw = probe.build_batch(
        [(tuple(int(b) for b in range(3 * 192 * 192)), (), 0.001)] * 2,
        spec, "cuda")
    assert images.device.type == "cuda"
    assert targets.device.type == "cuda"
