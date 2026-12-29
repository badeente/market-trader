"""PERF-1E synthetic error-case tests for the repaired performance tooling.

Covers (all synthetic / CPU / non-GPU; NO real measurement, NO real data):
  * timing correctness primitives (monotonic CPU spans; GPU-event logic is
    proven structurally, hardware proof stays a separate commissioned step);
  * inference context: no_grad, distinct from training, NOT-APPLICABLE (not
    near-zero) forward time when no model is supplied;
  * genuine GPU proof: `completed` reachable ONLY with complete collected
    evidence; missing/mocked/CPU-tainted proof => failed + NON-ZERO exit;
  * no silent CPU fallback (collect/resolve refuse without a GPU);
  * setup costs reported in their OWN section, separate from measured times;
  * bounded fit_numeric_zscore diagnostic: subset caps, discarded stats,
    STOP verdict on untenable extrapolation;
  * warmup/repeat/example counting stays exact; abort/exit-code handling;
  * versioned report formats; historical reports never rewritten.

Mocked GPU events, cuda_available=true tricks or exit 0 at status=failed are
NEVER accepted as proof here — the fail-closed gate itself is under test.
"""
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from market_trader import performance_probe as probe
from market_trader.cnn_v2_training import (
    V2Cache, _cohort_fingerprint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "serie1_performance_probe.py"
WHOLE_EPOCH_SCRIPT = REPO_ROOT / "scripts" / "serie1_whole_epoch_ab.py"

try:
    import torch as _torch
    from market_trader.cnn_v2_model import CnnV2Model

    _HAS_CUDA = bool(_torch.cuda.is_available())
except ImportError:  # pragma: no cover
    _torch = None
    CnnV2Model = None
    _HAS_CUDA = False

requires_torch = pytest.mark.skipif(_torch is None, reason="needs Torch")
requires_cuda = pytest.mark.skipif(
    not _HAS_CUDA, reason="needs a CUDA/ROCm GPU (skipped is NOT GPU proof)")
no_cuda_host = pytest.mark.skipif(
    _HAS_CUDA, reason="only meaningful where no GPU exists")


# --------------------------------------------------------------------------
# Fixtures (hand-built, tiny — same shapes as test_performance_probe.py)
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


def _row_at(candles, i):
    return _Row(candles[i].close_time, float((i % 5) - 2) * 0.001)


def _synthetic_bundle(candles=None):
    candles = candles if candles is not None else _candles(70)
    train = [_row_at(candles, i) for i in range(49, 59)]
    validation = [_row_at(candles, i) for i in range(59, 69)]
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
    _, train, validation = _synthetic_bundle(candles)
    cache = V2Cache(train + validation, candles, arm_spec,
                    train_count=len(train), cache_dir=str(tmp_path / "hist"),
                    cache_key=_cohort_fingerprint(candles))
    for i in range(cache.row_count):
        cache.row(i)
    return cache


def _script_module(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO_ROOT / "src"))
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# 1. Timing primitives: monotonic CPU spans; no GPU fabrication on CPU hosts
# --------------------------------------------------------------------------

@requires_torch
def test_span_timer_cpu_is_monotonic_and_documents_its_method():
    with probe.SpanTimer("cpu") as span:
        pass
    assert isinstance(span.seconds, float) and span.seconds >= 0.0
    assert "monotonic" in span.timing_method
    # ordering: later spans never report negative durations
    with probe.SpanTimer("cpu") as a:
        pass
    with probe.SpanTimer("cpu") as b:
        pass
    assert a.seconds >= 0.0 and b.seconds >= 0.0


@requires_torch
@no_cuda_host
def test_sync_device_on_cpu_is_a_no_op_not_a_silent_gpu_claim():
    # Must not raise and must not fabricate any GPU evidence.
    probe.sync_device("cpu")
    probe.reset_gpu_peak_baseline("cpu")  # no-op on CPU, never raises


@requires_torch
@no_cuda_host
def test_collect_gpu_evidence_refuses_cpu_device_and_missing_gpu():
    # CPU device: never produces 'GPU evidence'.
    with pytest.raises(probe.ProbeError):
        probe.collect_gpu_evidence("cpu", timed_operations=3)
    # cuda requested where no GPU exists: REFUSE, never silently fall back.
    with pytest.raises(probe.ProbeError):
        probe.collect_gpu_evidence("cuda", timed_operations=3)


@requires_torch
def test_warm_reports_forward_not_applicable_not_near_zero(tmp_path):
    candles = _candles(70)
    spec = probe.ARMS["candles"]
    cache = _populated_cache(tmp_path, candles, spec)
    result = probe.measure_warm(cache, [0, 1, 2, 3], spec, batch_size=2,
                                device="cpu", model=None)
    fwd = result["component_seconds"]["frozen_forward_inference"]
    assert fwd["applicable"] is False
    assert fwd["total_seconds"] is None  # NEVER a 0.0 'negligible cost' claim
    assert "NOT-APPLICABLE" in fwd["method"]
    assert result["inference_context"] is None
    assert result["timing_methods"] == [
        "time.monotonic (strictly monotonic CPU walltime)"]
    assert result["timed_operations"] == 4  # 2 batches x (read+assembly)
    assert len(result["batch_latencies_seconds"]) == 2


@requires_torch
def test_warm_with_model_runs_under_no_grad_and_counts_separately(tmp_path):
    candles = _candles(70)
    spec = probe.ARMS["candles"]
    cache = _populated_cache(tmp_path, candles, spec)
    model = CnnV2Model(spec, seed=3).to("cpu")
    result = probe.measure_warm(cache, [0, 1, 2, 3], spec, batch_size=2,
                                device="cpu", model=model)
    fwd = result["component_seconds"]["frozen_forward_inference"]
    assert fwd["applicable"] is True
    assert isinstance(fwd["total_seconds"], float) and fwd["total_seconds"] >= 0.0
    assert result["inference_context"] == "torch.no_grad()"
    assert result["prediction_count"] == 2
    assert result["timed_operations"] == 6  # 2 batches x 3 spans
    # Inference stayed inference: the frozen model accumulated no gradients.
    assert not any(getattr(p, "grad", None) for p in model.parameters())


@requires_torch
def test_compute_only_timing_fields_and_exact_counters():
    spec = probe.ARMS["candles"]
    model = CnnV2Model(spec, seed=7).to("cpu")
    triples = [(tuple(range(3 * 192 * 192)), (), 0.001)] * 4
    partitions = [[0, 1], [2, 3]]
    batches = [probe.build_batch([triples[i] for i in p], spec, "cpu")
               for p in partitions]
    result = probe.measure_compute_only(model, batches, repeats=2,
                                        warmup_batches=1)
    # warmup excluded from every measured counter:
    assert result["counters"]["warmup_batches"] == 1
    assert result["counters"]["measured_batches"] == 4
    assert result["counters"]["measured_examples"] == 8
    assert len(result["batch_latencies_seconds"]) == 4
    assert result["timed_operations"] == 4
    assert result["inference_context"] == "torch.no_grad()"
    assert result["is_training_step"] is False
    assert result["model_state_unchanged"] is True


# --------------------------------------------------------------------------
# 2. GPU proof gate: completed ONLY with genuine evidence; fail-closed else
# --------------------------------------------------------------------------

def _cuda_shell(**env_over):
    request = probe.validate_probe_request(**_request_kwargs(device="cuda"))
    report = probe.init_report(request)
    report["environment"].update(env_over)
    return report


def _plausible_complete_evidence():
    """Structurally complete evidence blob (LOGIC-level fixture only; on a
    real GPU host this must come from collect_gpu_evidence itself)."""
    return {
        "collected": True,
        "resolved_device": "cuda:0",
        "torch_cuda_available": True,
        "device_name": "fixture GPU",
        "device_total_memory_mib": 24576.0,
        "runtime": {"torch": "2.x", "cuda": "12.x", "hip": None},
        "observed_device_assignments": [
            {"object": "model", "device": "cuda:0"},
            {"object": "tensor[0]", "device": "cuda:0"}],
        "event_timed_operations": 6,
        "timing_method": "real torch.cuda.Event pairs",
        "peak_allocated_mib": 12.5,
        "peak_reserved_mib": 30.0,
        "memory_scope": ("OWN-process torch caching-allocator counters ONLY "
                         "(max_memory_allocated / max_memory_reserved)"),
    }


def test_validate_gpu_evidence_accepts_only_complete_genuine_blobs():
    assert probe.validate_gpu_evidence(_plausible_complete_evidence()) == []
    # not collected -> never proof:
    assert probe.validate_gpu_evidence({"collected": False})
    assert probe.validate_gpu_evidence(None)
    # mocked/incomplete variants each fail closed:
    blob = _plausible_complete_evidence(); blob["event_timed_operations"] = 0
    assert probe.validate_gpu_evidence(blob)
    blob = _plausible_complete_evidence(); blob["event_timed_operations"] = True
    assert probe.validate_gpu_evidence(blob)
    blob = _plausible_complete_evidence()
    blob["resolved_device"] = "cpu"
    assert probe.validate_gpu_evidence(blob)
    blob = _plausible_complete_evidence()
    blob["observed_device_assignments"] = [{"object": "model", "device": "cpu"}]
    assert probe.validate_gpu_evidence(blob)  # CPU sneak-over rejected
    blob = _plausible_complete_evidence(); blob["peak_allocated_mib"] = -1.0
    assert probe.validate_gpu_evidence(blob)
    blob = _plausible_complete_evidence()
    blob["peak_reserved_mib"] = 1.0  # < allocated -> inconsistent
    assert probe.validate_gpu_evidence(blob)
    blob = _plausible_complete_evidence()
    blob["memory_scope"] = "some driver-wide number"
    assert probe.validate_gpu_evidence(blob)  # scope must name own allocator
    blob = _plausible_complete_evidence(); blob["torch_cuda_available"] = False
    assert probe.validate_gpu_evidence(blob)


def test_seal_failed_with_nonzero_exit_when_gpu_proof_missing():
    report = _cuda_shell()  # cuda requested, nothing collected
    report["resources"]["gpu_measurement"] = "unavailable"
    probe.seal_report(report, status="completed", exit_code=0, reason=None)
    assert report["status"] == "failed"
    assert report["exit_code"] != 0  # NEVER exit 0 at status=failed
    assert report["exit_code"] == probe.EXIT_CODE_MISSING_GPU_EVIDENCE
    assert "gpu" in report["reason"].lower()
    assert report["gpu_evidence"]["problems"]
    assert report["resources"]["gpu_peak_mib"] is None  # never a fake value


def test_seal_rejects_fabricated_evidence_on_a_host_without_cuda_runtime():
    # A blob claiming real collection while THIS process reports
    # cuda_available=False is mocked proof -> rejected, fail-closed.
    report = _cuda_shell()
    report["environment"]["cuda_available"] = False
    report["environment"]["device_resolved"] = "cuda:0"
    report["gpu_evidence"].update(_plausible_complete_evidence())
    report["resources"]["gpu_measurement"] = "measured"
    probe.seal_report(report, status="completed", exit_code=0, reason=None)
    assert report["status"] == "failed"
    assert report["exit_code"] == probe.EXIT_CODE_MISSING_GPU_EVIDENCE
    assert any("fabricated" in p or "mocked" in p
               for p in report["gpu_evidence"]["problems"])


def test_seal_completed_is_reachable_exactly_with_complete_genuine_proof():
    # LOGIC-level proof of reachability: complete evidence + live runtime
    # agreement + measured flag => 'completed' survives sealing with exit 0.
    # (On real hardware the SAME gate is exercised by collect_gpu_evidence;
    # the positive real-GPU smoke test is a separate commissioned step.)
    report = _cuda_shell()
    report["environment"]["cuda_available"] = True   # simulated GPU host
    report["environment"]["device_resolved"] = "cuda:0"
    report["gpu_evidence"].update(_plausible_complete_evidence())
    report["resources"]["gpu_measurement"] = "measured"
    report["resources"]["gpu_peak_mib"] = 12.5
    probe.seal_report(report, status="completed", exit_code=0, reason=None)
    assert report["status"] == "completed"
    assert report["exit_code"] == 0
    assert report["gpu_evidence"]["problems"] == []


def test_seal_keeps_existing_failure_reason_and_forces_nonzero_exit():
    report = _cuda_shell()
    probe.seal_report(report, status="failed", exit_code=2, reason="boom")
    assert report["status"] == "failed"
    assert report["exit_code"] == 2  # preserved non-zero, documented reason
    assert "boom" in report["reason"]


def test_propagate_exit_never_returns_zero_for_failed_status():
    module = _script_module("s1pp_exit_test")
    assert module._propagate_exit("completed", 0) == 0
    assert module._propagate_exit("aborted", 9) == module.EXIT_ABORTED
    assert module._propagate_exit("failed", 4) == 4       # propagated
    assert module._propagate_exit("failed", 0) == module.EXIT_FAILED  # never 0
    assert module._propagate_exit("failed", None) == module.EXIT_FAILED
    assert module._propagate_exit("failed", True) == module.EXIT_FAILED


# --------------------------------------------------------------------------
# 3. Setup costs reported SEPARATELY from measured times
# --------------------------------------------------------------------------

@requires_torch
def test_synthetic_run_reports_setup_phases_separately(tmp_path):
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles+ema50"]
    hist_cache = _populated_cache(tmp_path / "run", candles, spec)
    source = probe.SourceBundle(
        candles=candles, train=train, validation=validation,
        spec_signature=probe.input_signature(spec),
        header_counts={"train": len(train), "validation": len(validation)},
        identities={"synthetic": "sha256:fixture"},
    )
    out = tmp_path / "out"
    report = probe.run_probe(
        probe.validate_probe_request(
            **_request_kwargs(mode="warm", arm="candles+ema50",
                              source_run="synthetic", output_dir=str(out))),
        source_provider=lambda: source,
        warm_cache_provider=lambda: hist_cache,
        output_root=tmp_path)
    assert report["status"] == "completed"
    setup = report["setup"]
    assert setup["total_seconds"] is not None
    phases = setup["phases"]
    for expected in ("source_verification_and_hashes",
                     "eligibility_recount_and_filter",
                     "normalization_stats_fit_diagnostic",
                     "cache_open_and_verify"):
        assert expected in phases, expected
        assert phases[expected]["method"]
        assert phases[expected]["seconds"] >= 0.0
    # setup NEVER disappears into the measured/warm time: separate sections
    assert report["timings"]["end_to_end_seconds"] > 0.0
    # the REAL check is structural: no setup phase leaks into 'timings':
    assert "setup" not in report["timings"]
    assert report["measured"]["values"]["component_seconds"].keys() \
        != set(report["setup"]["phases"])  # distinct namespaces
    # diagnostic profile is present, bounded, and its stats are discarded:
    profile = report["diagnostics"]["fit_numeric_zscore_profile"]
    assert profile["applicable"] is True
    assert profile["diagnostic_only"] is True
    assert profile["stats_discarded"] is True
    assert profile["subset_rows"] <= probe.DEFAULT_DIAGNOSTIC_SUBSET_ROWS
    assert "stats" not in profile and "means" not in profile
    payload = json.loads((out / "performance.json").read_text())
    assert payload["format"] == probe.REPORT_FORMAT
    assert payload["setup"]["phases"]


@requires_torch
def test_profiling_phase_marks_ema_free_arm_not_applicable(tmp_path):
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles"]
    hist_cache = _populated_cache(tmp_path / "run", candles, spec)
    source = probe.SourceBundle(
        candles=candles, train=train, validation=validation,
        spec_signature=probe.input_signature(spec),
        header_counts={"train": len(train), "validation": len(validation)},
        identities={"synthetic": "sha256:fixture"},
    )
    report = probe.run_probe(
        probe.validate_probe_request(
            **_request_kwargs(mode="warm", source_run="synthetic",
                              output_dir=str(tmp_path / "out2"))),
        source_provider=lambda: source,
        warm_cache_provider=lambda: hist_cache,
        output_root=tmp_path)
    profile = report["diagnostics"]["fit_numeric_zscore_profile"]
    assert profile["applicable"] is False
    assert report["status"] == "completed"


# --------------------------------------------------------------------------
# 4. Bounded fit_numeric_zscore diagnostic profiler
# --------------------------------------------------------------------------

def test_profiler_enforces_subset_caps_fail_closed():
    candles, train, _validation = _synthetic_bundle()
    with pytest.raises(probe.ProbeError):
        probe.profile_fit_numeric_zscore(candles, train, (50,), subset_size=0)
    with pytest.raises(probe.ProbeError):
        probe.profile_fit_numeric_zscore(
            candles, train, (50,), subset_size=probe.MAX_DIAGNOSTIC_SUBSET_ROWS + 1)
    with pytest.raises(probe.ProbeError):
        probe.profile_fit_numeric_zscore(candles, train, (50,), subset_size=True)
    with pytest.raises(probe.ProbeError):
        probe.profile_fit_numeric_zscore(
            candles, train, (50,), stop_threshold_seconds=float("nan"))
    with pytest.raises(probe.ProbeError):
        probe.profile_fit_numeric_zscore(candles, [], (50,))


def test_profiler_is_bounded_deterministic_and_discards_stats():
    candles, train, _validation = _synthetic_bundle()
    result = probe.profile_fit_numeric_zscore(
        candles, train, (50,), spec=probe.ARMS["candles+ema50"], subset_size=8)
    assert result["applicable"] is True
    assert result["diagnostic_only"] is True and result["stats_discarded"] is True
    assert result["subset_rows"] == min(8, len(train))
    assert result["full_cohort_train_rows"] == len(train)
    assert result["seconds_per_train_row"] >= 0.0
    assert result["extrapolated_full_fit_seconds_linear"] >= 0.0
    # no fitted-stats object ever escapes the profiler:
    assert not any("stat" in key for key in result if key != "stats_discarded")
    # EMA-free arm: nothing to profile, never an error:
    empty = probe.profile_fit_numeric_zscore(candles, train, ())
    assert empty["applicable"] is False


def test_profiler_stop_verdict_when_extrapolation_is_untenable():
    candles, train, _validation = _synthetic_bundle()
    result = probe.profile_fit_numeric_zscore(
        candles, train, (50,), spec=probe.ARMS["candles+ema50"],
        subset_size=4, stop_threshold_seconds=1e-9)
    assert result["verdict"].startswith("STOP")
    assert "do_not_start_blind_full_fit" in result["verdict"]


# --------------------------------------------------------------------------
# 5. Versioned formats + historical-report protection
# --------------------------------------------------------------------------

def test_report_formats_are_versioned_and_superseded_versions_listed():
    assert probe.REPORT_FORMAT == "market-trader.serie1-performance.v2"
    assert "market-trader.serie1-performance.v1" in \
        probe.SUPERSEDED_REPORT_FORMATS
    module = _script_module("s1pp_fmt_test")
    assert module.EXIT_COMPLETED == 0
    spec = importlib.util.spec_from_file_location("we_fmt", WHOLE_EPOCH_SCRIPT)
    whole = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(whole)
    assert whole.REPORT_FORMAT == "market-trader.serie1-whole-epoch-ab.v2"


def test_existing_v1_report_on_disk_is_never_rewritten(tmp_path):
    # A historical v1 report must survive any new-run machinery untouched.
    legacy = tmp_path / "performance.json"
    legacy.write_text(json.dumps({"format": "market-trader.serie1-performance.v1",
                                  "status": "completed"}) + "\n", encoding="utf-8")
    before = legacy.read_bytes()
    # init/seal operate on dicts only; nothing in this package rewrites files
    # outside a NEW private output dir:
    report = probe.init_report(
        probe.validate_probe_request(**_request_kwargs()))
    probe.seal_report(report, status="completed", exit_code=0, reason=None)
    assert legacy.read_bytes() == before
    assert report["format"] != "market-trader.serie1-performance.v1"


# --------------------------------------------------------------------------
# 6. Positive real-GPU smoke test — SEPARATELY commissioned (skipped here)
# --------------------------------------------------------------------------

@requires_cuda
def test_positive_real_gpu_smoke_completed_with_genuine_evidence(tmp_path):
    """PROVES `completed` with genuine GPU evidence on real hardware.

    Deliberately SKIPPED on CPU-only hosts (this server): a skip is NOT
    proof, and this test must never be reported as passed without a GPU.
    """
    candles, train, validation = _synthetic_bundle()
    spec = probe.ARMS["candles"]
    images, _numerics, targets, _raw = probe.build_batch(
        [(tuple(int(b) for b in range(3 * 192 * 192)), (), 0.001)] * 2,
        spec, "cuda")
    model = CnnV2Model(spec, seed=0).to("cuda")
    batches = [(images, None, targets, _raw)]
    result = probe.measure_compute_only(model, batches, repeats=1,
                                        warmup_batches=1)
    probe.reset_gpu_peak_baseline("cuda")
    evidence = probe.collect_gpu_evidence(
        "cuda", model=model, tensors=[images, targets],
        device_strings=result["measured_object_devices"],
        timed_operations=result["timed_operations"])
    assert probe.validate_gpu_evidence(evidence) == []
    report = probe.init_report(
        probe.validate_probe_request(**_request_kwargs(device="cuda")))
    report["environment"]["device_resolved"] = "cuda:0"
    report["gpu_evidence"].update(evidence)
    report["resources"]["gpu_measurement"] = "measured"
    report["resources"]["gpu_peak_mib"] = evidence["peak_allocated_mib"]
    probe.seal_report(report, status="completed", exit_code=0, reason=None)
    assert report["status"] == "completed"
    assert report["exit_code"] == 0
