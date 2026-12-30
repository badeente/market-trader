"""PERF-1G tests: the bounded REAL-training PROBE harness for BOTH input
backends — staged gating, capped fail-closed stops, identical-state
isolation, fixed-tolerance parity, cache-trust/stale/no-auto-build rules,
device handling and report versioning.

Coverage contract (small SYNTHETIC data only; CPU; NO real research fit,
NO full-cohort build, NO PERF-1H epoch work):

* Request validation fail-closed (caps, enums, seed, tolerance, step caps).
* Device resolution: a cuda request without a GPU RAISES — never a silent
  CPU fallback; the CLI SKIPS cleanly (exit 2) on a CUDA-less host.
* Full staged probe completion on synthetic fixtures: Stage 1 (one real
  training step per backend, separated timings/devices/own-memory) gates
  Stage 2 (<=4 fixed steps + SHORT validation pass with a PARTIAL last
  batch); cross-backend parity EXACT (tolerance 0.0 fixed before the run).
* Identical initial state: same seed => byte-identical initial weights
  across constructions AND across backends; warmup runs ONLY on
  disposable copies and cannot bleed into the compared measurements
  (weight-delta checksum identical for warmup=0 vs warmup=2).
* Stage-1 gate blocks Stage 2: a poisoned array batch (perturbed image
  value) fails parity => status failed, NON-ZERO exit, stage2 never runs.
* Caps enforced fail-closed: wall, RSS and output-byte violations stop
  the probe with a NON-ZERO exit and a documented cap hit; the VRAM cap
  is explicitly not-applicable without a GPU device.
* Cache rules: missing per-arm cache ABORTS (no auto-build, nothing
  created); stale/pre-correction raw-EMA manifests are REJECTED; a cache
  failing NON-CIRCULAR trust verification against the source fails.
* Seal discipline: a cuda request sealed WITHOUT genuine GPU evidence
  downgrades to failed with the documented NON-ZERO code (exit 0 at
  status=failed is impossible); supervisor exit-code propagation never
  maps a non-completed status to 0.
* Report versioning + no-overwrite: the NEW versioned format is written
  once; a second run into the same dir is refused and the historical
  report bytes stay untouched.

Mocked GPU events / cuda_available=True tricks are NEVER accepted as
proof here (same discipline as PERF-1E): the GPU-evidence seal gate and
the CLI device-skip path are under test, not faked around.
"""
import hashlib
import importlib
import importlib.util
import json
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from market_trader import perf1g_probe as g
from market_trader import performance_probe as probe
from market_trader.cnn_v2_training import (
    NumericZScoreStats, V2Cache, _cohort_fingerprint,
)
from market_trader.image_spec import input_signature
from market_trader.performance_probe import SourceBundle

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "serie1_perf1g_probe.py"

import torch

_HAS_CUDA = bool(torch.cuda.is_available())
requires_no_cuda = pytest.mark.skipif(
    _HAS_CUDA, reason="CUDA-less-host behavior only meaningful without GPU")


# ---------------------------------------------------------------------------
# Tiny synthetic fixtures (same universe family as the PERF-1C/1F tests)
# ---------------------------------------------------------------------------

SPEC = probe.ARMS["candles+ema50"]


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


def _fixture():
    """8 eligible train rows (49..56) + 6 validation rows (57..62) over 70
    candles; every row has >= 50 causal candles."""
    candles = _candles(70)
    train = [_row_at(candles, i) for i in range(49, 57)]
    validation = [_row_at(candles, i) for i in range(57, 63)]
    bundle = SourceBundle(
        candles=candles, train=train, validation=validation,
        spec_signature=input_signature(SPEC),
        header_counts={"train": len(train), "validation": len(validation)},
        identities={"synthetic": "test-fixture"})
    return bundle


def _request_kwargs(tmp_path, **over):
    kwargs = dict(
        source_run="/tmp/synthetic-source-not-loaded",
        output_dir=str(tmp_path / "probe-out"),
        arm="candles+ema50", seed=0, device="cpu",
        array_cache_root=str(tmp_path / "array-root"),
        batch_size=3, stage2_steps=4, warmup_steps=1,
        parity_tolerance=0.0, min_history=50,
        stage2_validation_rows=None,
        max_wall_seconds=600.0, max_rss_mib=4096.0,
        max_vram_mib=8192.0, max_output_bytes=4 * 1024 * 1024,
    )
    kwargs.update(over)
    return kwargs


def _providers(tmp_path, candles=None, mutate_manifest=None, bundle=None):
    """Build (source_provider, array_cache_provider) over a normalized
    array cache built from the SAME synthetic cohort the legacy path uses.
    ``bundle`` optionally injects a pre-built synthetic SourceBundle (used
    by the PERF-1G-S1 tests for larger cohorts); ``mutate_manifest``
    post-processes the built cache dir contents (e.g. to simulate a stale
    raw-EMA manifest); the OPEN identity is then read back from the
    (possibly resealed) manifest on disk."""
    bundle = bundle if bundle is not None else _fixture()
    out = tmp_path / "array-cache"
    mod = importlib.import_module("market_trader.v2_array_cache")
    built = mod.build_array_cache(
        _Cohort(bundle.candles, bundle.train, bundle.validation),
        SPEC, str(out), None, min_history=50)
    if mutate_manifest is not None:
        mutate_manifest(out, built, mod)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    identity = manifest["identity"]
    opened = mod.open_array_cache(str(out), identity)
    return (lambda: bundle), (lambda: opened), built


def _reseal(manifest: dict, mod) -> dict:
    body = {k: v for k, v in manifest.items() if k != "identity"}
    manifest["identity"] = mod._identity_digest(body)
    return manifest


class _PoisonArrayCache:
    """Delegating wrapper whose batch_tensors PERTURBS one image value —
    forces the Stage-1 parity gate to fire through the real machinery."""

    def __init__(self, inner, eps=1e-3):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_eps", eps)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def batch_tensors(self, indices, **kwargs):
        images, numerics, targets, raw = \
            self._inner.batch_tensors(indices, **kwargs)
        images = images.clone()
        images[0, 0, 0, 0] = images[0, 0, 0, 0] + self._eps
        return images, numerics, targets, raw


# ---------------------------------------------------------------------------
# 1. Request validation (fail-closed)
# ---------------------------------------------------------------------------

def test_validate_probe_request_accepts_minimal_valid():
    req = g.validate_probe_request(**_request_kwargs(Path("/tmp/x-unused")))
    assert req.device == "cpu"
    assert req.parity_tolerance == 0.0
    assert req.stage2_steps == g.DEFAULT_STAGE2_STEPS


def test_validate_probe_request_rejects_bad_inputs(tmp_path):
    base = _request_kwargs(tmp_path)
    for field, value in (
        ("arm", "turbo"), ("device", "tpu"), ("seed", -1),
        ("seed", True), ("batch_size", 0), ("batch_size", True),
        ("stage2_steps", 0), ("stage2_steps", g.MAX_STAGE2_STEPS + 1),
        ("warmup_steps", -1), ("warmup_steps", g.MAX_WARMUP_STEPS + 1),
        ("parity_tolerance", -1e-9), ("parity_tolerance", True),
        ("min_history", -1), ("max_wall_seconds", 0.0),
        ("max_wall_seconds", float("nan")), ("max_rss_mib", -5.0),
        ("max_vram_mib", float("inf")), ("max_output_bytes", 0),
        ("source_run", "  "), ("array_cache_root", ""),
    ):
        kwargs = dict(base)
        kwargs[field] = value
        with pytest.raises(probe.ProbeError):
            g.validate_probe_request(**kwargs)
    kwargs = dict(base)
    kwargs.pop("device")
    with pytest.raises(probe.ProbeError, match="missing required"):
        g.validate_probe_request(**kwargs)
    kwargs = dict(base)
    kwargs["unknown_knob"] = 1
    with pytest.raises(probe.ProbeError, match="unknown arguments"):
        g.validate_probe_request(**kwargs)


# ---------------------------------------------------------------------------
# 2. Device handling: no silent CPU fallback; clean CLI SKIP on no-GPU host
# ---------------------------------------------------------------------------

def test_resolve_device_cuda_without_gpu_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(probe.ProbeError, match="refusing to silently"):
        g.resolve_device("cuda")
    assert g.resolve_device("cpu") == torch.device("cpu")


@requires_no_cuda
def test_cli_skips_cleanly_on_cuda_less_host(tmp_path, capsys):
    module = _script_module()
    argv = ["--source-run", "/tmp/nonexistent-source",
            "--output-dir", str(tmp_path / "gpu-out"),
            "--array-cache-root", str(tmp_path / "root"),
            "--arm", "candles+ema50", "--seed", "0", "--device", "cuda",
            "--max-wall-seconds", "60", "--max-rss-mib", "512",
            "--max-vram-mib", "1024", "--max-output-bytes", "65536"]
    rc = module.main(argv)
    captured = capsys.readouterr()
    assert rc == g.EXIT_VALIDATION
    assert "SKIPPED" in captured.err
    # No child was ever spawned and NO output dir was created for it:
    assert not (tmp_path / "gpu-out").exists()


def test_module_run_probe_cuda_request_on_cpu_host_fails_documented(
        tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    request = g.validate_probe_request(**_request_kwargs(tmp_path,
                                                         device="cuda"))
    report = g.run_probe(request)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    assert "cuda" in (report["reason"] or "").lower()


def _script_module():
    loader = importlib.util.spec_from_file_location("s1_perf1g_cli", SCRIPT)
    module = importlib.util.module_from_spec(loader)
    sys.modules["s1_perf1g_cli"] = module
    loader.loader.exec_module(module)
    return module


def test_supervisor_exit_propagation_never_zero_when_not_completed():
    module = _script_module()
    assert module._propagate_exit("completed", 0) == g.EXIT_COMPLETED
    assert module._propagate_exit(
        "failed", probe.EXIT_CODE_MISSING_GPU_EVIDENCE) == 4
    assert module._propagate_exit("failed", 0) == g.EXIT_TECHNICAL_FAILURE
    assert module._propagate_exit("failed", None) == g.EXIT_TECHNICAL_FAILURE
    assert module._propagate_exit("aborted", 3) == g.EXIT_STOPPED
    assert module._propagate_exit("failed", True) == g.EXIT_TECHNICAL_FAILURE


def test_cli_rejects_invalid_request_before_spawning(tmp_path):
    module = _script_module()
    argv = ["--source-run", "/tmp/x", "--output-dir", str(tmp_path / "o"),
            "--array-cache-root", str(tmp_path / "r"),
            "--arm", "candles+ema50", "--seed", "0", "--device", "cpu",
            "--stage2-steps", "9",
            "--max-wall-seconds", "60", "--max-rss-mib", "512",
            "--max-vram-mib", "1024", "--max-output-bytes", "65536"]
    assert module.main(argv) == g.EXIT_VALIDATION
    assert not (tmp_path / "o").exists()


# ---------------------------------------------------------------------------
# 3. Identical initial state + warmup isolation (no cross-backend bleed)
# ---------------------------------------------------------------------------

def test_same_seed_yields_byte_identical_initial_state():
    device = torch.device("cpu")
    c1 = g.CommonInitialState(SPEC, 0, device)
    c2 = g.CommonInitialState(SPEC, 0, device)
    assert c1.initial_checksum == c2.initial_checksum
    m1, _ = c1.fresh_model_and_optimizer()
    m2, _ = c2.fresh_model_and_optimizer()
    s1 = {k: v.detach() for k, v in m1.state_dict().items()}
    s2 = {k: v.detach() for k, v in m2.state_dict().items()}
    assert all(torch.equal(s1[k], s2[k]) for k in s1)
    # A different seed produces a DIFFERENT state (the seed truly drives it):
    c3 = g.CommonInitialState(SPEC, 7, device)
    assert c3.initial_checksum != c1.initial_checksum


def test_warmup_on_disposable_copies_cannot_bleed(tmp_path):
    bundle = _fixture()
    legacy = V2Cache(bundle.train + bundle.validation, bundle.candles, SPEC,
                     train_count=len(bundle.train))
    _, array_provider, _ = _providers(tmp_path)
    array = array_provider()
    common = g.CommonInitialState(SPEC, 0, torch.device("cpu"))
    before = common.initial_checksum
    indices = [0, 1, 2]
    # Warmup HARD on disposable copies (both backends):
    g._warmup_disposable(common, legacy, "legacy", indices, SPEC,
                         torch.device("cpu"), 3)
    g._warmup_disposable(common, array, "array", indices, SPEC,
                         torch.device("cpu"), 3)
    assert common.initial_checksum == before  # saved state untouched
    # Measured steps with warmup=0 vs warmup=2 produce IDENTICAL weight
    # deltas and losses => warmup updates never enter the comparison:
    r0 = g._measure_single_step(legacy, "legacy", indices, SPEC,
                                torch.device("cpu"), common, 0)
    r2 = g._measure_single_step(legacy, "legacy", indices, SPEC,
                                torch.device("cpu"), common, 2)
    assert r0["weight_delta_checksum"] == r2["weight_delta_checksum"]
    assert r0["loss"] == r2["loss"]
    assert r0["initial_state_checksum"] == r2["initial_state_checksum"] == before


def test_full_run_initial_state_checksums_agree_across_backends(tmp_path):
    source_provider, array_provider, _ = _providers(tmp_path)
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "completed", report.get("reason")
    backends = report["stage1"]["backends"]
    checksums = {b: rec["initial_state_checksum"]
                 for b, rec in backends.items()}
    assert len(set(checksums.values())) == 1  # byte-identical start
    # And the resulting weight deltas agree EXACTLY (tolerance 0.0):
    assert backends["legacy"]["weight_delta_checksum"] == \
        backends["array"]["weight_delta_checksum"]


# ---------------------------------------------------------------------------
# 4. Full staged probe: structure, separated timings, parity, partial batch
# ---------------------------------------------------------------------------

def test_full_probe_completes_with_separated_timings_and_exact_parity(
        tmp_path):
    source_provider, array_provider, built = _providers(tmp_path)
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "completed", report.get("reason")
    assert report["exit_code"] == 0
    assert report["format"] == "market-trader.serie1-perf1g-probe.v1"

    stage1 = report["stage1"]
    assert stage1["executed"] is True
    for backend in ("legacy", "array"):
        rec = stage1["backends"][backend]
        timing = rec["timing"]
        for key in ("input_assembly_seconds", "forward_seconds",
                    "backward_seconds", "optimizer_seconds",
                    "total_seconds"):
            assert isinstance(timing[key], float) and timing[key] >= 0.0
        assert rec["devices"]["resolved"] == "cpu"
        assert rec["devices"]["model"].startswith("cpu")
        peak = rec["peak_memory"]
        assert peak["peak_allocated_mib"] is None  # CPU: never fabricated
        assert "not applicable" in peak["scope"].lower()
    parity = stage1["parity"]
    assert parity["passed"] is True
    assert parity["tolerance"] == 0.0
    assert parity["overall_max_abs_error"] == 0.0
    assert parity["batch_raw_target_bits_equal"] is True

    stage2 = report["stage2"]
    assert stage2["executed"] is True
    assert 1 <= stage2["steps_per_backend"]["legacy"] <= g.MAX_STAGE2_STEPS
    assert stage2["steps_per_backend"]["legacy"] == \
        stage2["steps_per_backend"]["array"]
    for backend in ("legacy", "array"):
        validation = stage2["backends"][backend]["validation"]
        assert validation["partial_last_batch"] is True
        assert validation["chunk_sizes"][-1] < request.batch_size
        assert validation["measured_separately_from_training"] is True
    assert stage2["parity"]["passed"] is True
    assert stage2["parity"]["validation_mse_abs_diff"] <= 0.0

    # Cache identity + numeric semantic version bound into the report:
    from market_trader.cnn_v2_training import NUMERIC_SEMANTIC_VERSION
    assert report["provenance"]["array_cache_identity"] == built["identity"]
    assert report["provenance"]["numeric_semantic_version"] == \
        NUMERIC_SEMANTIC_VERSION
    assert report["caps"]["hits"] == []

    # The report file exists and parses:
    path = tmp_path / "probe-out" / "perf1g_probe.json"
    assert path.is_file()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["format"] == g.REPORT_FORMAT
    assert on_disk["status"] == "completed"


def test_stage1_indices_and_selection_are_deterministic(tmp_path):
    source_provider, array_provider, _ = _providers(tmp_path)
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    positions = report["provenance"]["stage1_indices"]
    assert positions == g._even_positions(8, 3)
    assert len(set(positions)) == 3
    # Stage-2 train chunks follow the trainer's sequential mini-batch order:
    assert report["provenance"]["stage2_train_chunk_sizes"] == [3, 3, 2]


def test_even_positions_helper():
    assert g._even_positions(8, 3) == [0, 3, 7]
    assert g._even_positions(4, 1) == [0]
    assert g._even_positions(4, 4) == [0, 1, 2, 3]
    with pytest.raises(probe.ProbeError):
        g._even_positions(2, 3)


# ---------------------------------------------------------------------------
# 5. Stage-1 gate BLOCKS Stage 2 (parity failure stops everything)
# ---------------------------------------------------------------------------

def test_stage1_parity_failure_blocks_stage2(tmp_path):
    source_provider, array_provider, _ = _providers(tmp_path)
    poisoned = _PoisonArrayCache(array_provider())
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=lambda: poisoned)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_STOPPED  # NON-ZERO
    assert report["stage2"] is None  # Stage 2 NEVER ran
    assert "parity" in (report["reason"] or "").lower()
    # G-R1: BOTH Stage-1 records AND the parity comparison are serialized
    # into the private report BEFORE the gate decision — a parity failure
    # must NOT blank stage1 to null anymore.
    stage1 = report["stage1"]
    assert stage1 is not None
    assert stage1["executed"] is False  # the STAGE did not complete
    assert stage1["gate"]["passed"] is False
    assert stage1["gate"]["stage2_allowed"] is False
    assert set(stage1["completed_backends"]) == {"legacy", "array"}
    for backend in ("legacy", "array"):
        rec = stage1["backends"][backend]
        assert rec["completion"] == "completed"
        assert rec["timing"]["total_seconds"] >= 0.0
    parity = stage1["parity"]
    assert parity is not None
    assert parity["passed"] is False
    assert parity["problems"], "parity problems must be recorded"
    assert any("images" in p for p in parity["problems"])
    # The primary parity error is reported separately from the stages and
    # from the evidence-collection status:
    execution = report["execution"]
    assert execution["primary_error"]
    assert "stage2" in execution["stages_not_reached"]
    assert execution["partially_executed"] is False
    # fully executed Stage 1 + fired gate is complete-but-FAILED, and the
    # on-disk report carries the same serialized records/comparison:
    path = tmp_path / "probe-out" / "perf1g_probe.json"
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["stage1"]["parity"]["passed"] is False
    assert set(on_disk["stage1"]["backends"]) == {"legacy", "array"}


def test_stage1_error_after_first_backend_records_only_that_one(
        tmp_path, monkeypatch):
    """G-R1: an error AFTER the first backend must leave exactly that one
    backend recorded as executed — never a false success, never a blank."""
    source_provider, array_provider, _ = _providers(tmp_path)
    real_measure = g._measure_single_step
    calls = {"n": 0}

    def exploding_measure(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated failure after the first backend")
        return real_measure(*args, **kwargs)

    monkeypatch.setattr(g, "_measure_single_step", exploding_measure)
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] != 0
    assert report["stage2"] is None
    stage1 = report["stage1"]
    assert stage1 is not None
    assert stage1["executed"] is False
    assert stage1["completed_backends"] == ["legacy"]
    legacy_rec = stage1["backends"]["legacy"]
    assert legacy_rec["completion"] == "completed"
    array_rec = stage1["backends"]["array"]
    assert array_rec["completion"] != "completed"
    assert "simulated failure" in str(array_rec.get("error", ""))
    assert stage1["parity"] is None  # comparison never ran
    execution = report["execution"]
    assert execution["partially_executed"] is True
    assert "RuntimeError" in (execution["primary_error"] or "")


def test_stage1_mid_operation_abort_is_marked_honest(tmp_path):
    """G-R1: a failure MID-operation publishes the partial record with the
    error instead of losing it silently."""
    source_provider, array_provider, _ = _providers(tmp_path)

    class FailingOnMeasuredStep:
        """Warmup call succeeds; the MEASURED batch assembly explodes."""

        def __init__(self, inner):
            object.__setattr__(self, "_inner", inner)
            object.__setattr__(self, "_calls", {"n": 0})

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "_inner"), name)

        def batch_tensors(self, indices, **kwargs):
            self._calls["n"] += 1
            if self._calls["n"] >= 2:
                raise ValueError("simulated mid-operation input failure")
            return self._inner.batch_tensors(indices, **kwargs)

    failing = FailingOnMeasuredStep(array_provider())
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=lambda: failing)
    assert report["status"] == "failed"
    assert report["exit_code"] != 0
    stage1 = report["stage1"]
    assert stage1["backends"]["legacy"]["completion"] == "completed"
    array_rec = stage1["backends"]["array"]
    assert array_rec["completion"] == "aborted_mid_operation"
    assert "simulated mid-operation input failure" in str(
        array_rec.get("error", ""))
    assert report["execution"]["partially_executed"] is True


def test_gpu_evidence_collection_failure_stays_visible_without_gpu(
        monkeypatch):
    """G-R1: a genuine collection error is DOCUMENTED with its cause —
    never silently skipped, never fabricated. Synthetic (no GPU here): a
    cuda-device request on a CUDA-less host must yield collection_failed."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    request = g.validate_probe_request(**_request_kwargs(Path("/tmp/x-ev")))
    report = g.init_report(request)
    geo = report["gpu_evidence"]
    assert geo["collection_status"] == "never_attempted"
    g._record_gpu_evidence_collection(
        report, torch.device("cuda"), [], phase="synthetic-test")
    assert geo["collected"] is False
    assert geo["collection_status"] == "collection_failed"
    assert "is_available" in (geo["collection_error"] or "")
    # A cpu request is explicitly NOT APPLICABLE (and says so), never
    # misreported as a failed collection:
    report2 = g.init_report(request)
    g._record_gpu_evidence_collection(
        report2, torch.device("cpu"), [], phase="synthetic-test")
    assert report2["gpu_evidence"]["collection_status"] \
        == "not_applicable_cpu_request"
    assert report2["gpu_evidence"]["collected"] is False


def test_seal_keeps_parity_failure_failed_even_with_gpu_proof():
    """G-R1: EVEN WITH genuine GPU proofs a failed parity check stays
    'failed' with its NON-ZERO exit code — evidence never upgrades a gate
    failure, and sealing never discards existing proofs."""
    request = g.validate_probe_request(**_request_kwargs(Path("/tmp/x-seal"),
                                                         device="cuda"))
    report = g.init_report(request)
    report["stage1"] = {
        "executed": False,
        "backends": {"legacy": {"completion": "completed"},
                     "array": {"completion": "completed"}},
        "completed_backends": ["legacy", "array"],
        "parity": {"passed": False, "problems": ["parity: images ..."]},
        "gate": {"passed": False, "stage2_allowed": False},
    }
    report["resources"]["gpu_measurement"] = "measured"
    report["gpu_evidence"].update({
        "collected": True, "collection_status": "collected",
        "resolved_device": "cuda:0", "torch_cuda_available": True,
        "event_timed_operations": 10, "peak_allocated_mib": 1.0,
        "peak_reserved_mib": 2.0,
        "memory_scope": "OWN-process torch caching-allocator scope",
        "observed_device_assignments": [{"object": "model",
                                         "device": "cuda:0"}],
    })
    sealed = g.seal_probe_report(report, status="failed",
                                 exit_code=g.EXIT_STOPPED,
                                 reason="stopped at gate: parity")
    assert sealed["status"] == "failed"
    assert sealed["exit_code"] == g.EXIT_STOPPED  # stays 3, never 0/4-upgrade
    assert sealed["gpu_evidence"]["collected"] is True  # proofs preserved
    assert sealed["execution"]["partially_executed"] is False


def test_gates_and_caps_are_not_weakened():
    """G-R1 acceptance: the parity tolerance default stays EXACT (0.0), the
    stage caps are unchanged, and tolerance overrides stay fail-closed."""
    assert g.DEFAULT_PARITY_TOLERANCE == 0.0
    assert g.MAX_STAGE2_STEPS == 4
    assert g.DEFAULT_STAGE2_STEPS == 4
    assert g.MAX_WARMUP_STEPS == 4
    assert g.DEFAULT_BATCH_SIZE == 32
    base = _request_kwargs(Path("/tmp/x-gates"))
    for bad in (-1e-12, True, float("nan"), float("inf")):
        kwargs = dict(base)
        kwargs["parity_tolerance"] = bad
        with pytest.raises(probe.ProbeError):
            g.validate_probe_request(**kwargs)
    for field, bad in (("stage2_steps", g.MAX_STAGE2_STEPS + 1),
                       ("warmup_steps", g.MAX_WARMUP_STEPS + 1),
                       ("batch_size", g.MAX_BATCH_SIZE + 1)):
        kwargs = dict(base)
        kwargs[field] = bad
        with pytest.raises(probe.ProbeError):
            g.validate_probe_request(**kwargs)


def test_device_surprise_gate_is_detectable():
    problems = g._device_problems(
        "cuda", {"model": "cpu", "batch_images": "cuda:0",
                 "batch_numerics": "cuda:0", "batch_targets": "cuda:0"})
    assert problems and "sneak-over" in problems[0]
    problems = g._device_problems(
        "cpu", {"model": "cuda:0", "batch_images": "cpu",
                "batch_numerics": "cpu", "batch_targets": "cpu"})
    assert problems
    assert g._device_problems(
        "cpu", {"model": "cpu", "batch_images": "cpu",
                "batch_numerics": "cpu", "batch_targets": "cpu"}) == []


# ---------------------------------------------------------------------------
# 6. Caps enforced fail-closed
# ---------------------------------------------------------------------------

def test_wall_cap_violation_stops_with_nonzero_exit(tmp_path):
    source_provider, array_provider, _ = _providers(tmp_path)
    request = g.validate_probe_request(**_request_kwargs(
        tmp_path, max_wall_seconds=1e-9))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "aborted"
    assert report["exit_code"] == g.EXIT_STOPPED
    assert any(hit["cap"] == "max_wall_seconds"
               for hit in report["caps"]["hits"])
    assert report["stage2"] is None


def test_rss_cap_violation_stops_with_nonzero_exit(tmp_path):
    source_provider, array_provider, _ = _providers(tmp_path)
    request = g.validate_probe_request(**_request_kwargs(
        tmp_path, max_rss_mib=0.001))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "aborted"
    assert report["exit_code"] == g.EXIT_STOPPED
    assert any(hit["cap"] == "max_rss_mib"
               for hit in report["caps"]["hits"])


def test_output_byte_cap_documents_violation_with_nonzero_exit(tmp_path):
    source_provider, array_provider, _ = _providers(tmp_path)
    # A cap small enough that the FULL report cannot fit, but large enough
    # for the compact violation notice: the probe COMPLETES its stages and
    # the OUTPUT cap fires at write time — documented on disk, NON-ZERO.
    request = g.validate_probe_request(**_request_kwargs(
        tmp_path, max_output_bytes=2000))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "aborted"
    assert report["exit_code"] == g.EXIT_STOPPED
    assert any(hit["cap"] == "max_output_bytes"
               for hit in report["caps"]["hits"])
    path = tmp_path / "probe-out" / "perf1g_probe.json"
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["exit_code"] != 0
    assert path.stat().st_size <= 2000


def test_vram_cap_not_applicable_without_gpu(tmp_path):
    request = g.validate_probe_request(**_request_kwargs(
        tmp_path, max_vram_mib=0.001))
    watcher = g.CapWatcher(request, 0.0)
    # Must NOT raise even with an absurdly small cap on a cpu device:
    watcher.check_vram("phase", torch.device("cpu"))
    assert watcher.hits == []
    # ...and the own-memory record names the scope honestly on CPU:
    peak = g._own_peak_memory(torch.device("cpu"))
    assert peak["peak_allocated_mib"] is None
    assert "not applicable" in peak["scope"].lower()


# ---------------------------------------------------------------------------
# 7. Cache rules: trust required, stale rejected, missing aborts (no build)
# ---------------------------------------------------------------------------

def test_missing_array_cache_aborts_without_autobuild(tmp_path):
    root = tmp_path / "empty-root"
    root.mkdir()
    source_provider, _, _ = _providers(tmp_path / "cachehome")
    # Point the request at the EMPTY root but keep the synthetic source:
    request = g.validate_probe_request(**_request_kwargs(
        tmp_path, array_cache_root=str(root)))
    report = g.run_probe(request, source_provider=source_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    assert "MISSING" in (report["reason"] or "")
    # NO auto-build happened: the root is still empty.
    assert list(root.iterdir()) == []
    assert report["stage1"] is None and report["stage2"] is None


def test_stale_raw_ema_manifest_is_rejected(tmp_path):
    def strip_semantics(cache_dir, built, mod):
        manifest_path = cache_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        del manifest[mod.NUMERIC_SEMANTICS_KEY]
        manifest["provenance"].pop("numeric_normalization", None)
        _reseal(manifest, mod)  # self-consistent but SEMANTICALLY stale
        manifest_path.write_text(json.dumps(manifest, indent=2,
                                            sort_keys=True) + "\n",
                                 encoding="utf-8")

    mod = importlib.import_module("market_trader.v2_array_cache")
    with pytest.raises(mod.ArrayCacheError, match="STALE"):
        _providers(tmp_path, mutate_manifest=strip_semantics)
    # And through the full probe path the stale cache is REJECTED, not used:
    root = tmp_path / "roots"
    arm_dir = root / "candles_ema50"
    arm_dir.parent.mkdir(parents=True)

    def build_stale_under_root(cache_dir, built, mod):
        import shutil
        shutil.copytree(cache_dir, arm_dir)
        strip_semantics(arm_dir, built, mod)

    _providers(tmp_path / "stalebuild", mutate_manifest=build_stale_under_root)
    source_provider, _, _ = _providers(tmp_path / "freshforstale")
    request = g.validate_probe_request(**_request_kwargs(
        tmp_path / "stabort", array_cache_root=str(root)))
    report = g.run_probe(request, source_provider=source_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    assert "REJECTED" in (report["reason"] or "")
    assert report["stage2"] is None


def test_trust_verification_against_source_is_required(tmp_path):
    # NON-CIRCULAR trust: the cache was built from DIFFERENT (mutated)
    # candles, but TODAY's verified source is the ORIGINAL bundle — the
    # trust check re-derives the expectation from the SOURCE and must
    # REJECT the mismatched cache (no silent fallback, no stage work).
    from market_trader.domain import Candle
    bundle = _fixture()
    mutated = list(_candles(70))
    mid = 35
    candle = mutated[mid]
    mutated[mid] = Candle(instrument=candle.instrument,
                          interval=candle.interval,
                          open_time=candle.open_time,
                          close_time=candle.close_time,
                          available_at=candle.available_at,
                          open=candle.open + Decimal("0.25"),
                          high=candle.high, low=candle.low,
                          close=candle.close + Decimal("0.25"),
                          volume=candle.volume)
    out = tmp_path / "wrong-array-cache"
    mod = importlib.import_module("market_trader.v2_array_cache")
    built = mod.build_array_cache(
        _Cohort(tuple(mutated), bundle.train, bundle.validation),
        SPEC, str(out), None, min_history=50)
    opened = mod.open_array_cache(str(out), built["identity"])
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    report = g.run_probe(request, source_provider=lambda: bundle,
                         array_cache_provider=lambda: opened)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    assert "trust FAILED" in (report["reason"] or "")
    assert report["stage1"] is None and report["stage2"] is None


# ---------------------------------------------------------------------------
# 8. Seal discipline: no exit 0 without genuine GPU evidence
# ---------------------------------------------------------------------------

def test_seal_downgrades_completed_cuda_run_without_evidence():
    request = g.validate_probe_request(**_request_kwargs(Path("/tmp/x-s"),
                                                         device="cuda"))
    report = g.init_report(request)
    sealed = g.seal_probe_report(report, status="completed", exit_code=0,
                                 reason=None)
    assert sealed["status"] == "failed"
    assert sealed["exit_code"] == 4  # documented NON-ZERO code
    assert sealed["exit_code"] != 0
    assert "evidence" in (sealed["reason"] or "").lower()


def test_seal_keeps_completed_for_cpu_requests():
    request = g.validate_probe_request(**_request_kwargs(Path("/tmp/x-c")))
    report = g.init_report(request)
    sealed = g.seal_probe_report(report, status="completed", exit_code=0,
                                 reason=None)
    assert sealed["status"] == "completed"
    assert sealed["exit_code"] == 0


# ---------------------------------------------------------------------------
# 9. Report versioning + no-overwrite of historical reports
# ---------------------------------------------------------------------------

def test_second_run_into_same_dir_refused_and_history_untouched(tmp_path):
    source_provider, array_provider, _ = _providers(tmp_path)
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    first = g.run_probe(request, source_provider=source_provider,
                        array_cache_provider=array_provider)
    assert first["status"] == "completed"
    path = tmp_path / "probe-out" / "perf1g_probe.json"
    digest_before = hashlib.sha256(path.read_bytes()).hexdigest()

    second = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert second["status"] == "failed"
    assert second["exit_code"] == g.EXIT_VALIDATION
    assert "NEW and empty" in (second["reason"] or "")
    # Historical report bytes UNTOUCHED:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest_before


def test_partial_last_batch_guarantee_or_refusal(tmp_path):
    # batch_size=1 can NEVER produce a partial last validation batch:
    # the probe must REFUSE (fail closed) instead of silently dropping
    # the contract requirement.
    source_provider, array_provider, _ = _providers(tmp_path / "bs1")
    request = g.validate_probe_request(**_request_kwargs(
        tmp_path / "bs1", batch_size=1))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    assert "PARTIAL" in (report["reason"] or "")



# ---------------------------------------------------------------------------
# 10. PERF-1G-R2: synthetic conversion / repeatability diagnostics
#     (CPU-testable; the REAL-GPU device-conversion run is a separate
#      Parent step on the PC — these tests are NOT GPU proof)
# ---------------------------------------------------------------------------

def test_u8_fixture_covers_all_bytes_extremes_and_fixed_order():
    fixture = g.build_full_coverage_fixture()
    identity = g.fixture_identity(fixture)
    assert identity["covers_all_bytes_0_255"] is True
    assert identity["extremes_present"] is True
    assert identity["min_byte"] == 0 and identity["max_byte"] == 255
    # Deterministic + fixed order: same salt => byte-identical fixture.
    again = g.build_full_coverage_fixture()
    assert fixture.tobytes() == again.tobytes()
    assert identity["sha256"] == g.fixture_identity(again)["sha256"]
    # A different salt produces DIFFERENT bytes (the salt truly varies it).
    other = g.build_full_coverage_fixture(salt=3)
    assert other.tobytes() != fixture.tobytes()
    # Small fixtures honestly report partial coverage (never claim more).
    small = g.build_u8_rgb_fixture(4)
    assert g.fixture_identity(small)["covers_all_bytes_0_255"] is False


def test_fixture_builder_rejects_bad_row_counts():
    for bad in (0, -1, True, 2.5):
        with pytest.raises(probe.ProbeError):
            g.build_u8_rgb_fixture(bad)


def test_pre_cast_comparison_exact_and_sensitive(tmp_path):
    """Image bytes, raw targets and normalized numerics are compared
    BEFORE the float32 cast/transfer — EXACTLY, and every field is
    sensitive to its own corruption."""
    images = g.build_full_coverage_fixture()
    targets, numerics = g.build_target_and_numeric_fixtures(
        images.shape[0], numeric_dim=2)
    left = {"images_u8": images, "targets": list(targets),
            "numerics": numerics}
    right = {"images_u8": images.copy(), "targets": list(targets),
             "numerics": numerics.copy()}
    clean = g.compare_raw_payloads_before_cast(left, right)
    assert clean["all_inputs_identical_before_cast"] is True
    assert clean["comparison_stage"] == "before_float32_cast_and_transfer"
    # One corrupted IMAGE BYTE fails image equality only:
    corrupted = images.copy()
    corrupted[0, 0, 0, 0] ^= 0xFF
    bad_images = g.compare_raw_payloads_before_cast(
        {**left, "images_u8": corrupted}, right)
    assert bad_images["image_bytes_identical"] is False
    assert bad_images["raw_targets_bit_identical"] is True
    # One corrupted TARGET (1 ulp) fails target bit-equality only:
    tampered_targets = list(targets)
    tampered_targets[0] = np.nextafter(tampered_targets[0], np.inf)
    bad_targets = g.compare_raw_payloads_before_cast(
        {**left, "targets": tampered_targets}, right)
    assert bad_targets["raw_targets_bit_identical"] is False
    assert bad_targets["image_bytes_identical"] is True
    # Corrupted NUMERIC fails the numeric field only:
    bad_numerics = numerics.copy()
    bad_numerics[1, 0] += 1e-12
    bad_num = g.compare_raw_payloads_before_cast(
        {**left, "numerics": bad_numerics}, right)
    assert bad_num["normalized_numerics_identical"] is False
    assert bad_num["all_inputs_identical_before_cast"] is False


def test_conversion_steps_compared_individually_on_cpu():
    """Each conversion step is applied and compared SEPARATELY; on CPU all
    three orders must be BITWISE identical (exactness, not tolerance), and
    the outputs must equal the explicit reference uint8/255 float32 values
    including the extremes 0 and 255."""
    fixture = g.build_full_coverage_fixture()
    outputs = {}
    for mode in g.CONVERSION_MODES:
        out = g.convert_u8_images(fixture, mode=mode, device="cpu")
        assert out.dtype == torch.float32
        assert str(out.device) == "cpu"
        outputs[mode] = out
    reference = torch.tensor(fixture.astype(np.float32) / 255.0)
    for mode, out in outputs.items():
        assert torch.equal(out, reference), mode
        assert out.numpy().tobytes() == reference.numpy().tobytes(), mode
    # The extremes survived the conversion exactly:
    flat = outputs[g.CONVERSION_MODES[0]].reshape(-1)
    assert float(flat.min()) == 0.0
    assert float(flat.max()) == pytest.approx(255.0 / 255.0)
    # Unknown modes and non-uint8 input fail closed:
    with pytest.raises(probe.ProbeError):
        g.convert_u8_images(fixture, mode="teleport", device="cpu")
    with pytest.raises(probe.ProbeError):
        g.convert_u8_images(fixture.astype(np.float64), mode="legacy_device_div",
                            device="cpu")


def test_device_conversion_hook_refuses_cuda_without_gpu(monkeypatch):
    """The device-conversion hook EXISTS and REFUSES/SKIPS cleanly when no
    GPU is present — never a silent CPU fallback, never fabricated proof."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    fixture = g.build_full_coverage_fixture()
    with pytest.raises(probe.ProbeError, match="refusing a silent CPU"):
        g.diagnose_device_conversion(fixture, device="cuda")
    with pytest.raises(probe.ProbeError, match="refusing a silent CPU"):
        g.convert_u8_images(fixture, mode="legacy_device_div", device="cuda")
    # On this CUDA-less host the CPU run works and is explicitly labeled
    # NON-GPU synthetic evidence:
    result = g.diagnose_device_conversion(fixture, device="cpu", repeats=2)
    assert result["gpu_proof"] is False
    assert result["synthetic_cpu_results_are_not_gpu_proof"] is True
    assert result["is_epoch_comparison"] is False
    assert result["triggers_seed_sweep"] is False
    assert result["builds_full_cache"] is False
    assert set(result["pairwise_deviations"]) == {
        "array_cpu_div_then_transfer__vs__legacy_device_div",
        "array_cpu_div_then_transfer__vs__array_transfer_then_device_div",
        "legacy_device_div__vs__array_transfer_then_device_div"}
    for pair in result["pairwise_deviations"].values():
        assert pair["max_abs_error"] == 0.0
        assert pair["bitwise_identical"] is True
    assert result["run_counts"]["repeats_per_mode"] == 2
    # repeats outside [1, 8] fail closed (bounded micro-diagnosis):
    with pytest.raises(probe.ProbeError):
        g.diagnose_device_conversion(fixture, device="cpu", repeats=0)
    with pytest.raises(probe.ProbeError):
        g.diagnose_device_conversion(fixture, device="cpu", repeats=9)


@requires_no_cuda
def test_device_conversion_diagnostic_runs_on_host_without_gpu(tmp_path):
    """Full diagnostic structure on a CPU-only host (this server): run
    counts, identities, devices, synchronization method and error
    magnitudes are all documented; nothing is fabricated."""
    fixture = g.build_full_coverage_fixture()
    result = g.diagnose_device_conversion(fixture, device="cpu", repeats=1)
    assert result["fixture_identity"]["sha256"] == \
        g.fixture_identity(fixture)["sha256"]
    assert result["device_resolved"] == "cpu"
    for mode, record in result["per_mode"].items():
        assert len(record["runs"]) == 1
        run = record["runs"][0]
        assert run["wall_seconds"] >= 0.0
        assert run["output_dtype"] == "torch.float32"
        assert record["repeat_bit_identical"] is True
        assert "monotonic" in record["synchronization"]
    assert isinstance(result["code_identity"], dict)


def _diagnostic_caches(tmp_path):
    source_provider, array_provider, _ = _providers(tmp_path)
    from market_trader.cnn_v2_training import V2Cache, _cohort_fingerprint
    bundle = source_provider()
    legacy = V2Cache(bundle.train + bundle.validation, bundle.candles, SPEC,
                     train_count=len(bundle.train),
                     cache_key=_cohort_fingerprint(bundle.candles))
    return legacy, array_provider()


def test_self_comparison_per_backend_is_deterministic(tmp_path):
    """Legacy<->Legacy and Array<->Array each run TWICE from byte-identical
    initialization with a FRESH optimizer and restored RNG; inputs,
    predictions/loss, gradients and updates are reported SEPARATELY and
    must be identical on CPU. Nothing carries between repetitions."""
    legacy, array = _diagnostic_caches(tmp_path)
    common = g.CommonInitialState(SPEC, 0, torch.device("cpu"))
    checksum_before = common.initial_checksum
    indices = [0, 1, 2]
    reports = {}
    for backend, cache in (("legacy", legacy), ("array", array)):
        report = g.self_comparison_pair(cache, backend, indices, SPEC,
                                        torch.device("cpu"), common)
        reports[backend] = report
        assert report["byte_identical_initialization"] is True
        assert report["input_identical"] is True
        assert report["prediction_identical"] is True
        assert report["gradients_identical"] is True
        assert report["updates_identical"] is True
        assert report["loss_abs_diff"] == 0.0
        assert report["weights_or_warmup_carried_between_repetitions"] \
            is False
        assert report["first"]["initial_state_checksum"] == checksum_before
        assert report["second"]["initial_state_checksum"] == checksum_before
    # Cross-backend comparison is a SEPARATE step and exact on CPU:
    cross = g.compare_arm_reports(reports["legacy"], reports["array"])
    assert cross["inputs_identical"] is True
    assert cross["prediction_checksums_identical"] is True
    assert cross["gradient_checksums_identical"] is True
    assert cross["update_checksums_identical"] is True
    assert cross["loss_max_abs_diff"] == 0.0
    assert cross["fields_compared_separately"] is True
    assert cross["tolerance_overridden_from_exact"] is False
    # Tolerance overrides are recorded, and invalid ones fail closed:
    overridden = g.compare_arm_reports(reports["legacy"], reports["array"],
                                       tolerance=1e-6)
    assert overridden["tolerance_overridden_from_exact"] is True
    for bad in (-1.0, True, float("nan")):
        with pytest.raises(probe.ProbeError):
            g.compare_arm_reports(reports["legacy"], reports["array"],
                                  tolerance=bad)


def test_self_comparison_warmup_does_not_bleed_into_repetitions(tmp_path):
    """Warmup-style prior updates must NOT leak: running an EXTRA throwaway
    step on the same common state before the pair leaves both repetitions
    byte-identical to the saved initial state."""
    legacy, _ = _diagnostic_caches(tmp_path)
    common = g.CommonInitialState(SPEC, 0, torch.device("cpu"))
    checksum_before = common.initial_checksum
    # A disposable extra step (simulating warmup bleed attempt):
    g._one_repeatable_step(legacy, "legacy", [0, 1, 2], SPEC,
                           torch.device("cpu"), common)
    assert common.initial_checksum == checksum_before  # saved state intact
    report = g.self_comparison_pair(legacy, "legacy", [0, 1, 2], SPEC,
                                    torch.device("cpu"), common)
    assert report["first"]["initial_state_checksum"] == checksum_before
    assert report["second"]["initial_state_checksum"] == checksum_before
    assert report["input_identical"] and report["updates_identical"]


# ---------------------------------------------------------------------------
# 11. PERF-1G-S1: outstanding-scope feasibility gate (bounded G scope ONLY)
#     Synthetic/CPU only. The former gate extrapolated ONE measured step to
#     a FULL train epoch and halted the SHORT probe when that exceeded the
#     wall budget (the real R4 failure: ~2361.8s > 900s despite exact Stage-1
#     parity). The gate now projects the STILL-OUTSTANDING bounded scope
#     against the REMAINING budget (job wall limit minus actually-elapsed
#     wall INCLUDING setup); the full-epoch figure survives only as a
#     separate, labelled NON-ABORT diagnostic.
# ---------------------------------------------------------------------------

def _scope_gate(**over):
    kwargs = dict(
        elapsed_wall_seconds=10.0,
        wall_limit_seconds=600.0,
        per_backend_step_total_seconds={"legacy": 1.0, "array": 0.5},
        remaining_train_batches_per_backend=4,
        validation_rows=10,
        validation_chunk_count=4,
        warmup_steps_per_backend=1,
        backends=("legacy", "array"),
    )
    kwargs.update(over)
    return g.evaluate_outstanding_scope_feasibility(**kwargs)


def test_scope_gate_pure_r4_replay_fits_despite_untenable_epoch():
    """REAL R4 numbers replayed through the PURE gate: setup+Stage-1 took
    ~343.6s of the 900s job budget and the legacy uncached step measured
    ~4.086s (a FULL epoch would project to ~2361.7s > 900s — the old halt),
    yet the STILL-OUTSTANDING bounded scope (2 backends x (4 train batches +
    4 validation chunks + 1 warmup)) + finalization + reserve fits the
    REMAINING ~556.4s => Stage 2 must be ALLOWED."""
    elapsed = 175.220359 + 168.367994  # setup total + stage1 phase (R4)
    res = _scope_gate(elapsed_wall_seconds=elapsed, wall_limit_seconds=900.0,
                      per_backend_step_total_seconds={"legacy": 4.086,
                                                      "array": 0.041},
                      remaining_train_batches_per_backend=4,
                      validation_rows=127, validation_chunk_count=4,
                      warmup_steps_per_backend=1)
    expected_work = (4.086 + 0.041) * (4 + 4 + 1)
    expected_reserve = max(g.MIN_SCOPE_RESERVE_SECONDS,
                           g.SCOPE_RESERVE_FRACTION * elapsed)
    expected_final = max(g.MIN_FINALIZATION_ESTIMATE_SECONDS,
                         g.FINALIZATION_FRACTION * elapsed)
    assert res["verdict"]["fits_remaining_budget"] is True
    assert res["verdict"]["stage2_allowed"] is True
    assert res["problems"] == []
    assert res["budget"]["remaining_budget_seconds"] == \
        pytest.approx(900.0 - elapsed, abs=1e-6)
    assert res["remaining_work_projection_seconds"]["total"] == \
        pytest.approx(expected_work, abs=1e-6)
    assert res["verdict"]["required_seconds"] == \
        pytest.approx(expected_work + expected_reserve + expected_final,
                      abs=1e-6)
    # The gate NEVER sees an epoch term: its own output carries NO
    # epoch-derived quantity (descriptive text may say 'NOT a full epoch';
    # the numeric epoch projections live ONLY in the caller's separate
    # NON-ABORT diagnostic section).
    serialized = json.dumps(res, sort_keys=True)
    assert "projected_epoch" not in serialized
    assert "batches_per_epoch" not in serialized
    assert "tenable" not in serialized


def test_scope_gate_pure_stops_when_work_plus_reserve_does_not_fit():
    """RED side: the outstanding scope PLUS the pre-set reserve exceeds the
    REMAINING budget => fail-closed STOP verdict with a justified reason."""
    res = _scope_gate(elapsed_wall_seconds=590.0, wall_limit_seconds=600.0,
                      per_backend_step_total_seconds={"legacy": 5.0,
                                                      "array": 5.0})
    # remaining = 10s; work = (5+5)*(4+4+1) = 90s; + reserve + finalization
    assert res["verdict"]["fits_remaining_budget"] is False
    assert res["verdict"]["stage2_allowed"] is False
    assert res["problems"], "a STOP verdict must carry a justified reason"
    assert "does NOT" in " ".join(res["problems"]) or \
        "fit the remaining budget" in " ".join(res["problems"])
    assert res["budget"]["remaining_budget_seconds"] == pytest.approx(10.0)


def test_scope_gate_pure_missing_basis_is_never_zero_cost():
    """A MISSING/invalid measured basis is NEVER substituted as zero cost:
    fail closed with an explicit problem instead of projecting 'free' work."""
    for bad in (None, -1.0, 0.0, float("nan"), float("inf"), "1.0"):
        res = _scope_gate(per_backend_step_total_seconds={
            "legacy": bad, "array": 0.5})
        assert res["verdict"]["fits_remaining_budget"] is False, bad
        assert res["verdict"]["stage2_allowed"] is False, bad
        joined = " ".join(res["problems"])
        assert "NEVER substituted as zero cost" in joined, bad
    # A wholly absent backend key behaves the same:
    res = _scope_gate(per_backend_step_total_seconds={"legacy": 1.0})
    assert res["verdict"]["fits_remaining_budget"] is False
    assert any("array" in p for p in res["problems"])


def test_scope_gate_pure_negative_or_missing_elapsed_is_never_a_go():
    for bad in (-1.0, None, float("nan"), "x"):
        res = _scope_gate(elapsed_wall_seconds=bad)
        assert res["verdict"]["fits_remaining_budget"] is False, bad
        assert any("NEVER treated as a go" in p for p in res["problems"]), bad
    # An invalid job wall limit is likewise never a go:
    for bad in (0.0, -5.0, None, float("inf")):
        res = _scope_gate(wall_limit_seconds=bad)
        assert res["verdict"]["fits_remaining_budget"] is False, bad


def test_scope_gate_pure_setup_elapsed_counts_toward_consumed_budget():
    """Elapsed SETUP wall time is subtracted ONCE from the EXISTING limit:
    the SAME scope flips from fits to not-fits purely because more wall
    (setup included) elapsed, and remaining == limit - elapsed exactly."""
    bases = {"legacy": 2.0, "array": 2.0}
    work = (2.0 + 2.0) * (4 + 4 + 1)  # 72s
    fits = _scope_gate(elapsed_wall_seconds=100.0, wall_limit_seconds=600.0,
                       per_backend_step_total_seconds=bases)
    assert fits["verdict"]["fits_remaining_budget"] is True
    tight = _scope_gate(elapsed_wall_seconds=560.0, wall_limit_seconds=600.0,
                        per_backend_step_total_seconds=bases)
    # remaining = 40s < work 72s (+reserve+finalization) => STOP
    assert tight["verdict"]["fits_remaining_budget"] is False
    assert tight["budget"]["remaining_budget_seconds"] == \
        pytest.approx(40.0)
    assert fits["budget"]["remaining_budget_seconds"] == \
        pytest.approx(500.0)
    # Boundary: required == remaining fits (<=), one microsecond less stops.
    exact_limit = ((2.0 + 2.0) * 9
                   + max(g.MIN_FINALIZATION_ESTIMATE_SECONDS, 0.0)
                   + max(g.MIN_SCOPE_RESERVE_SECONDS, 0.0))
    edge = _scope_gate(elapsed_wall_seconds=0.0, wall_limit_seconds=exact_limit,
                       per_backend_step_total_seconds=bases)
    assert edge["verdict"]["fits_remaining_budget"] is True
    assert edge["verdict"]["slack_seconds"] == pytest.approx(0.0, abs=1e-9)
    under = _scope_gate(elapsed_wall_seconds=0.0,
                        wall_limit_seconds=exact_limit - 1e-6,
                        per_backend_step_total_seconds=bases)
    assert under["verdict"]["fits_remaining_budget"] is False


def test_scope_gate_pure_counts_and_reserve_policy():
    """Batch/validation/warmup counts are echoed EXACTLY, and the reserve +
    finalization allowances are PRE-SET and NEVER zero (also at elapsed=0)."""
    res = _scope_gate(elapsed_wall_seconds=0.0,
                      remaining_train_batches_per_backend=2,
                      validation_rows=7, validation_chunk_count=3,
                      warmup_steps_per_backend=2)
    scope = res["scope"]
    assert scope["remaining_train_batches_per_backend"] == 2
    assert scope["validation_rows"] == 7
    assert scope["validation_chunk_count"] == 3
    assert scope["warmup_steps_per_backend"] == 2
    assert scope["backends"] == ["legacy", "array"]
    assert res["reserve_seconds"] == g.MIN_SCOPE_RESERVE_SECONDS > 0
    assert res["finalization_estimate_seconds"] == \
        g.MIN_FINALIZATION_ESTIMATE_SECONDS > 0
    per = res["remaining_work_projection_seconds"]["per_backend"]
    assert per["legacy"]["projected_backend_seconds"] == \
        pytest.approx(1.0 * (2 + 3 + 2))
    assert per["array"]["projected_backend_seconds"] == \
        pytest.approx(0.5 * (2 + 3 + 2))
    # Invalid counts are refused, never guessed:
    for bad in (0, -1, None, "4", True):
        r = _scope_gate(remaining_train_batches_per_backend=bad)
        assert r["verdict"]["fits_remaining_budget"] is False, bad
    r = _scope_gate(warmup_steps_per_backend=-1)
    assert r["verdict"]["fits_remaining_budget"] is False
    # Policy constants stay strictly positive (fail-closed buffers):
    assert g.MIN_SCOPE_RESERVE_SECONDS > 0 and g.SCOPE_RESERVE_FRACTION > 0
    assert g.MIN_FINALIZATION_ESTIMATE_SECONDS > 0
    assert g.FINALIZATION_FRACTION > 0
    # The gate output is JSON-safe for the report:
    json.dumps(res, sort_keys=True)


def _big_fixture():
    """200 eligible train rows (indices 49..248) + 10 validation rows
    (249..258) over 260 candles: every row has >= 50 causal candles. The
    large cohort makes batches_per_epoch (~67 at batch 3) dwarf the bounded
    remaining scope, reproducing the R4 divergence synthetically."""
    candles = _candles(260)
    train = [_row_at(candles, i) for i in range(49, 249)]
    validation = [_row_at(candles, i) for i in range(249, 259)]
    return SourceBundle(
        candles=candles, train=train, validation=validation,
        spec_signature=input_signature(SPEC),
        header_counts={"train": len(train), "validation": len(validation)},
        identities={"synthetic": "test-fixture-big"})


def _inflate_stage1_step_totals(monkeypatch, target_total):
    """Scale the MEASURED Stage-1 span totals to ``target_total`` seconds
    (sub-spans proportionally) so the synthetic gate math mirrors a slow
    real device without any sleeping. Parity/tensor semantics untouched."""
    real = g._measure_single_step

    def wrapper(*args, **kwargs):
        rec = real(*args, **kwargs)
        real_total = float(rec["timing"]["total_seconds"])
        if real_total > 0:
            factor = target_total / real_total
            for key in list(rec["timing"]):
                value = rec["timing"][key]
                if key.endswith("_seconds") and isinstance(value, (int, float)):
                    rec["timing"][key] = value * factor
            rec["timing"]["total_seconds"] = target_total
        return rec

    monkeypatch.setattr(g, "_measure_single_step", wrapper)


def test_run_probe_green_full_epoch_exceeds_budget_but_stage2_runs(
        tmp_path, monkeypatch):
    """GREEN (the R4 fix, end-to-end): a HYPOTHETICAL full epoch projects
    past the 900s probe budget (~1340s) WHILE the short outstanding scope
    fits => Stage 2 is ALLOWED and the run COMPLETES. The full-epoch figure
    is recorded ONLY as a separate NON-ABORT diagnostic; Stage-1 PARITY and
    remaining-probe FEASIBILITY are reported SEPARATELY."""
    _inflate_stage1_step_totals(monkeypatch, 20.0)
    source_provider, array_provider, _ = _providers(tmp_path,
                                                    bundle=_big_fixture())
    request = g.validate_probe_request(**_request_kwargs(
        tmp_path, max_wall_seconds=900.0))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "completed", report.get("reason")
    assert report["exit_code"] == g.EXIT_COMPLETED
    # Stage 2 RAN despite the untenable-looking epoch figure:
    assert report["stage2"]["executed"] is True
    assert report["stage2"]["steps_per_backend"]["legacy"] == \
        g.DEFAULT_STAGE2_STEPS
    s1 = report["stage1"]
    diag = s1["projection"]
    assert diag["is_abort_criterion"] is False
    assert "NON-ABORT" in diag["role"]
    legacy_epoch = diag["per_backend"]["legacy"][
        "projected_epoch_seconds_linear"]
    # 200 rows / batch 3 => 67 batches x 20s inflated = ~1340s > 900s:
    assert legacy_epoch == pytest.approx(67 * 20.0, rel=0.05)
    assert legacy_epoch > request.max_wall_seconds
    assert diag["per_backend"]["legacy"][
        "exceeds_short_probe_wall_budget"] is True
    feas = s1["scope_feasibility"]
    assert feas["verdict"]["fits_remaining_budget"] is True
    assert feas["verdict"]["stage2_allowed"] is True
    # ACTUAL remaining counts are echoed and match the run's own provenance:
    assert feas["scope"]["remaining_train_batches_per_backend"] == \
        len(report["provenance"]["stage2_train_chunk_sizes"])
    assert feas["scope"]["validation_rows"] == \
        report["provenance"]["stage2_validation_rows"]
    assert feas["scope"]["warmup_steps_per_backend"] == request.warmup_steps
    # Elapsed (INCLUDING setup) was subtracted from the EXISTING limit:
    budget = feas["budget"]
    assert budget["job_wall_limit_seconds"] == request.max_wall_seconds
    assert budget["elapsed_wall_seconds_including_setup"] >= \
        report["setup"]["total_seconds"]
    assert budget["remaining_budget_seconds"] == pytest.approx(
        request.max_wall_seconds
        - budget["elapsed_wall_seconds_including_setup"], abs=1e-3)
    # PARITY and FEASIBILITY reported SEPARATELY, both true here:
    gate = s1["gate"]
    assert gate["parity_passed"] is True
    assert gate["scope_feasibility_passed"] is True
    assert gate["passed"] is True and gate["stage2_allowed"] is True
    assert s1["parity"]["passed"] is True
    # Hard caps untouched: the request limits are bound verbatim, no hits:
    assert report["caps"]["limits"]["max_wall_seconds"] == 900.0
    assert report["caps"]["hits"] == []
    # The sealed on-disk report carries the same separated story:
    on_disk = json.loads((tmp_path / "probe-out" / "perf1g_probe.json")
                         .read_text(encoding="utf-8"))
    assert on_disk["stage1"]["scope_feasibility"]["verdict"][
        "fits_remaining_budget"] is True
    assert on_disk["stage1"]["projection"]["is_abort_criterion"] is False


def test_run_probe_red_infeasible_outstanding_scope_stops_cleanly(
        tmp_path, monkeypatch):
    """RED side end-to-end: the outstanding bounded scope PLUS reserve does
    NOT fit the remaining budget => NON-ZERO exit, Stage 2 NEVER started,
    partial records + parity comparison PRESERVED, and the gate verdict /
    scope / elapsed / reserve / projection were saved BEFORE the exception
    (they are on disk). The hard caps did NOT fire (no cap hits): the STOP
    comes from the scope gate alone."""
    _inflate_stage1_step_totals(monkeypatch, 1.0e4)
    source_provider, array_provider, _ = _providers(tmp_path)
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_STOPPED  # NON-ZERO (3)
    assert "outstanding bounded scope" in (report["reason"] or "")
    assert report["stage2"] is None  # Stage 2 NEVER started
    execution = report["execution"]
    assert "stage2" in execution["stages_not_reached"]
    assert execution["primary_error"]  # documented, never blank
    # Partial records PRESERVED (both Stage-1 backends fully ran):
    s1 = report["stage1"]
    assert set(s1["completed_backends"]) == {"legacy", "array"}
    for backend in ("legacy", "array"):
        assert s1["backends"][backend]["completion"] == "completed"
    assert s1["parity"]["passed"] is True  # parity itself was FINE
    # The gate saved verdict/scope/elapsed/reserve/projection BEFORE raising:
    feas = s1["scope_feasibility"]
    assert feas["verdict"]["fits_remaining_budget"] is False
    assert feas["verdict"]["stage2_allowed"] is False
    assert feas["problems"]
    assert feas["reserve_seconds"] > 0
    assert feas["remaining_work_projection_seconds"]["total"] > 0
    assert feas["budget"]["elapsed_wall_seconds_including_setup"] >= \
        report["setup"]["total_seconds"]  # setup counted in consumed budget
    gate = s1["gate"]
    assert gate["passed"] is False
    assert gate["parity_passed"] is True          # reported SEPARATELY
    assert gate["scope_feasibility_passed"] is False
    assert gate["stage2_allowed"] is False
    # The NON-ABORT epoch diagnostic exists too (not the stop reason):
    assert s1["projection"]["is_abort_criterion"] is False
    # Hard caps UNTOUCHED and silent: the stop was the gate, not a cap:
    assert report["caps"]["hits"] == []
    assert report["caps"]["limits"]["max_wall_seconds"] == \
        request.max_wall_seconds
    on_disk = json.loads((tmp_path / "probe-out" / "perf1g_probe.json")
                         .read_text(encoding="utf-8"))
    on_disk_feas = on_disk["stage1"]["scope_feasibility"]
    assert on_disk_feas["verdict"]["fits_remaining_budget"] is False
    assert on_disk_feas["problems"]
    assert on_disk["stage1"]["backends"]["legacy"]["completion"] == \
        "completed"


def test_run_probe_completed_run_reports_parity_and_feasibility_separately(
        tmp_path):
    """Plain synthetic completion: the report distinguishes Stage-1 PARITY
    from remaining-probe FEASIBILITY, marks the epoch figure NON-ABORT, and
    leaves every hard cap limit verbatim with zero hits."""
    source_provider, array_provider, _ = _providers(tmp_path)
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "completed", report.get("reason")
    s1 = report["stage1"]
    assert s1["gate"]["parity_passed"] is True
    assert s1["gate"]["scope_feasibility_passed"] is True
    assert s1["scope_feasibility"]["verdict"]["fits_remaining_budget"] is True
    assert s1["projection"]["is_abort_criterion"] is False
    assert s1["parity"]["tolerance"] == 0.0  # DEFAULT tolerance unchanged
    assert g.DEFAULT_PARITY_TOLERANCE == 0.0
    assert report["caps"]["hits"] == []
    for key, value in (("max_wall_seconds", request.max_wall_seconds),
                       ("max_rss_mib", request.max_rss_mib),
                       ("max_vram_mib", request.max_vram_mib),
                       ("max_output_bytes", request.max_output_bytes)):
        assert report["caps"]["limits"][key] == value


# ---------------------------------------------------------------------------
# 12. PERF-1G-S3: WARM measurement contract (--cache-state warm +
#     --legacy-render-cache) — fair WARM-Legacy-vs-WARM-Array reference for
#     PERF-1H. Synthetic/CPU only: NO full epoch, NO PERF-1H work, NO big
#     cache build. The pre-built render caches below are tiny TEST FIXTURES
#     (14 rows), never research artifacts.
# ---------------------------------------------------------------------------

def _warm_request_kwargs(tmp_path, render_cache, **over):
    kwargs = _request_kwargs(tmp_path, **over)
    kwargs.update({
        "cache_state": "warm",
        "legacy_render_cache": str(render_cache),
        "cache_adapter_check": False,
    })
    return kwargs


def _build_render_cache_fixture(tmp_path, bundle=None, *, name="render-cache",
                                candles=None):
    """Populate a SMALL synthetic PRE-BUILT legacy render cache (RAW pickle
    entries, exactly what ``V2Cache``'s optional disk cache stores) over the
    given verified bundle. Test fixture only — NOT a research cache build."""
    bundle = bundle if bundle is not None else _fixture()
    cdl = candles if candles is not None else bundle.candles
    tr, va = g._eligible_rows(bundle, 50)
    rows = tr + va
    out = Path(tmp_path) / name
    view = V2Cache(rows, cdl, SPEC, train_count=len(tr),
                   cache_dir=str(out), cache_key=_cohort_fingerprint(cdl))
    for i in range(view.row_count):
        view.row(i)  # renders + stores RAW entries (fixture preparation)
    return out, view, rows


def _dir_snapshot(root):
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in Path(root).iterdir()}


def _warm_providers(tmp_path, *, mutated_candles=False, tamper_index=None,
                    delete_index=None, tail_mutated=False):
    """(source_provider, array_provider, render_cache_dir) over ONE synthetic
    cohort; optional corruption knobs simulate wrong-source/tamper/miss."""
    from market_trader.domain import Candle
    bundle = _fixture()
    cache_candles = bundle.candles
    if mutated_candles or tail_mutated:
        cache_candles = list(bundle.candles)
        idx = len(cache_candles) - 1 if tail_mutated else 35
        candle = cache_candles[idx]
        cache_candles[idx] = Candle(
            instrument=candle.instrument, interval=candle.interval,
            open_time=candle.open_time, close_time=candle.close_time,
            available_at=candle.available_at,
            open=candle.open + Decimal("0.25"), high=candle.high,
            low=candle.low, close=candle.close + Decimal("0.25"),
            volume=candle.volume)
        cache_candles = tuple(cache_candles)
    render_dir, view, rows = _build_render_cache_fixture(
        tmp_path / "rc-home", bundle, candles=cache_candles)
    if delete_index is not None:
        Path(view._disk_path(delete_index)).unlink()
    if tamper_index is not None:
        import pickle as _pickle
        path = Path(view._disk_path(tamper_index))
        with open(path, "rb") as fh:
            data = _pickle.load(fh)
        image_flat, numeric, target = data["input"]
        numeric = tuple(
            (v + 1.0 if j == 0 else v) for j, v in enumerate(numeric))
        with open(path, "wb") as fh:
            _pickle.dump({"input": (image_flat, numeric, target)}, fh,
                         protocol=_pickle.HIGHEST_PROTOCOL)
    source_provider, array_provider, _ = _providers(
        tmp_path / "array-home", bundle=bundle)
    return source_provider, array_provider, render_dir


def test_s3_request_validation_contract_combinations(tmp_path):
    """--cache-state warm REQUIRES --legacy-render-cache; a render cache
    WITHOUT the warm contract is refused; --cache-adapter-check is bound to
    the warm contract; unknown cache states fail closed."""
    base = _request_kwargs(tmp_path)
    kwargs = dict(base)
    kwargs["cache_state"] = "warm"
    with pytest.raises(probe.ProbeError, match="REQUIRES"):
        g.validate_probe_request(**kwargs)
    kwargs = dict(base)
    kwargs["legacy_render_cache"] = str(tmp_path / "rc")
    with pytest.raises(probe.ProbeError, match="requires --cache-state warm"):
        g.validate_probe_request(**kwargs)
    kwargs = dict(base)
    kwargs["cache_adapter_check"] = True
    with pytest.raises(probe.ProbeError, match="requires --cache-state warm"):
        g.validate_probe_request(**kwargs)
    kwargs = dict(base)
    kwargs["cache_state"] = "cold-ish"
    with pytest.raises(probe.ProbeError, match="cache_state"):
        g.validate_probe_request(**kwargs)
    kwargs = dict(base)
    kwargs["cache_state"] = "warm"
    kwargs["legacy_render_cache"] = "   "
    with pytest.raises(probe.ProbeError):
        g.validate_probe_request(**kwargs)
    kwargs = dict(base)
    kwargs["cache_state"] = "warm"
    kwargs["legacy_render_cache"] = str(tmp_path / "rc")
    req = g.validate_probe_request(**kwargs)
    assert req.cache_state == "warm"
    assert req.legacy_render_cache == str(tmp_path / "rc")
    assert req.cache_adapter_check is False
    # Historical callers keep working: absent contract => None/False.
    req2 = g.validate_probe_request(**base)
    assert req2.cache_state is None and req2.cache_adapter_check is False
    assert g.CACHE_STATES == ("warm",)


def test_s3_cli_options_env_fallbacks_and_child_propagation(tmp_path,
                                                            monkeypatch):
    """The CLI accepts --cache-state/--legacy-render-cache/--cache-adapter-check
    (args AND env fallbacks, never hardcoded) and propagates them to the
    supervised child."""
    module = _script_module()
    monkeypatch.setenv("SERIE1_PERF1G_CACHE_STATE", "warm")
    monkeypatch.setenv("SERIE1_PERF1G_LEGACY_RENDER_CACHE",
                       str(tmp_path / "env-rc"))
    monkeypatch.setenv("SERIE1_PERF1G_CACHE_ADAPTER_CHECK", "1")
    argv = ["--source-run", "/tmp/x", "--output-dir", str(tmp_path / "o"),
            "--array-cache-root", str(tmp_path / "r"),
            "--arm", "candles+ema50", "--device", "cpu",
            "--max-wall-seconds", "60", "--max-rss-mib", "512",
            "--max-vram-mib", "1024", "--max-output-bytes", "65536"]
    args = module.build_parser().parse_args(argv)
    kwargs = module._cli_to_kwargs(args)
    assert kwargs["cache_state"] == "warm"
    assert kwargs["legacy_render_cache"] == str(tmp_path / "env-rc")
    assert kwargs["cache_adapter_check"] is True
    # Explicit args win over env; flag off via env "0".
    monkeypatch.setenv("SERIE1_PERF1G_CACHE_ADAPTER_CHECK", "0")
    argv2 = argv + ["--cache-state", "warm",
                    "--legacy-render-cache", str(tmp_path / "arg-rc")]
    args2 = module.build_parser().parse_args(argv2)
    kwargs2 = module._cli_to_kwargs(args2)
    assert kwargs2["legacy_render_cache"] == str(tmp_path / "arg-rc")
    assert kwargs2["cache_adapter_check"] is False
    # Supervisor forwards the contract flags to the child.
    captured = {}

    def fake_supervise(command, **kw):
        captured["argv"] = list(command)
        return {"status": "completed", "pid": 1234, "exit_code": 0,
                "reason": None, "started_utc": "x", "finished_utc": "y",
                "child_killed": False}

    monkeypatch.setattr(probe, "supervise", fake_supervise)
    rc = module.main(argv2)
    assert rc == g.EXIT_COMPLETED
    child = captured["argv"]
    assert "--cache-state" in child and "warm" in child
    assert "--legacy-render-cache" in child
    assert str(tmp_path / "arg-rc") in child
    assert "--cache-adapter-check" not in child


def test_s3_warm_staged_probe_uses_render_cache_identical_inputs(tmp_path):
    """GREEN: the warm staged probe COMPLETES with the legacy backend
    consuming the PRE-BUILT render cache (counters: hits>0, misses==0,
    renders==0, writes==0), the array backend on the verified memmap cache,
    EXACT parity (tolerance 0.0) unchanged, the single-pass audit passed,
    and SEPARATE + explicit timing totals incl. total job wall time."""
    source_provider, array_provider, render_dir = _warm_providers(tmp_path)
    before = _dir_snapshot(render_dir)
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path, render_dir))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "completed", report.get("reason")
    assert report["exit_code"] == g.EXIT_COMPLETED
    contract = report["measurement_contract"]
    assert contract["cache_state"] == "warm"
    assert contract["is_h_budget_basis"] is False
    assert "NON-ABORT" in contract["h_budget_note"]
    assert "PERF-1H" in contract["h_budget_note"]
    assert contract["system_wide_cache_clearing_performed"] is False
    counters = report["legacy_cache_counters"]
    assert counters["hits"] > 0
    assert counters["misses"] == 0
    assert counters["renders"] == 0
    assert counters["writes"] == 0
    assert counters["files_read"] == counters["hits"]
    # Array side trust-verified NON-CIRCULARLY, legacy side preflighted:
    phases = report["setup"]["phases"]
    assert phases["array_cache_open_and_trust_verification"][
        "trust_verified"] is True
    assert "legacy_render_cache_open_preflight_and_stats_fit" in phases
    assert phases["legacy_stats_crossbind_to_array_manifest"][
        "bit_exact_match"] is True
    # Single-pass normalization audit PASSED on every consumed index:
    audit = report["normalization_audit"]
    assert audit["passed"] is True
    assert audit["audited_rows"] >= 1
    assert audit["image_pixels_reverified"] is False  # honest scope note
    # Parity contract UNCHANGED: exact, tolerance 0.0, bit-identical inputs:
    parity = report["stage1"]["parity"]
    assert parity["passed"] is True
    assert parity["tolerance"] == 0.0
    assert parity["batch_raw_target_bits_equal"] is True
    for slot, err in parity["batch_tensor_max_abs_error"].items():
        assert err == 0.0, slot
    assert parity["weight_delta_max_abs_error"] == 0.0
    assert report["stage2"]["executed"] is True
    # Timing separation + explicit total job wall time:
    ts = report["timing_summary"]
    assert ts["total_job_wall_seconds"] is not None
    assert ts["total_job_wall_seconds"] > 0
    assert ts["setup_total_seconds"] is not None
    assert ts["finalization_seconds"] is not None
    assert "SEPARATELY" in ts["separation_note"]
    # Fail-closed + read-only: the render cache was NOT modified, NOT
    # extended, no temp files left behind:
    assert _dir_snapshot(render_dir) == before
    on_disk = json.loads((tmp_path / "probe-out" / "perf1g_probe.json")
                         .read_text(encoding="utf-8"))
    assert on_disk["measurement_contract"]["cache_state"] == "warm"
    assert "legacy_cache_counters" in on_disk
    assert "timing_summary" in on_disk


def test_s3_uncached_mode_preserved_and_labelled_not_h_budget(tmp_path):
    """Without the explicit contract the historical UNCACHED diagnostic path
    still works and is CLEARLY labelled: not a warm prediction, NOT an H
    budget basis / speedup denominator."""
    source_provider, array_provider, _ = _providers(tmp_path)
    request = g.validate_probe_request(**_request_kwargs(tmp_path))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "completed", report.get("reason")
    contract = report["measurement_contract"]
    assert contract["cache_state"] is None
    assert "UNCACHED" in contract["legacy_input"]
    assert "MUST NOT become PERF-1H" in contract["h_budget_note"] or \
        "MUST NOT" in contract["h_budget_note"]
    assert contract["is_h_budget_basis"] is False
    assumptions = report["stage1"]["projection"]["scope_and_assumptions"]
    joined = " ".join(assumptions)
    assert "UNCACHED" in joined
    assert "NEVER PERF-1H" in joined or "budget basis" in joined


def test_s3_cache_miss_fails_closed_without_write_or_autobuild(tmp_path):
    """A MISS (deleted entry) aborts the warm probe BEFORE any stage work:
    NON-ZERO exit, documented reason, NO re-render, NO write fallback, NO
    auto-build — the cache directory is byte-for-byte untouched."""
    source_provider, array_provider, render_dir = _warm_providers(
        tmp_path, delete_index=3)
    before = _dir_snapshot(render_dir)
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path / "probe-out", render_dir))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    reason = report["reason"] or ""
    assert "INCOMPLETE" in reason or "MISSING" in reason
    assert "SEPARATE decision" in reason
    assert "NO re-render" in reason and "NO auto-build" in reason
    assert report["stage1"] is None and report["stage2"] is None
    # NOTHING was written into the cache dir (no repair, no temp files):
    assert _dir_snapshot(render_dir) == before
    assert not list(Path(render_dir).glob("*.tmp"))


def test_s3_missing_render_cache_dir_aborts_no_autobuild(tmp_path):
    """Warm contract with a NON-EXISTENT render cache directory: hard abort
    (exit 2), the directory is NEVER created (no auto-build), no stages run."""
    source_provider, array_provider, _ = _warm_providers(tmp_path)
    missing = tmp_path / "never-built-cache"
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path / "probe-out", missing))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    assert "MISSING" in (report["reason"] or "")
    assert "SEPARATE decision" in report["reason"]
    assert not missing.exists()  # auto-build refused
    assert report["stage1"] is None


def test_s3_wrong_source_middle_candles_caught_by_audit(tmp_path):
    """WRONG SOURCE (cache rendered from MUTATED inner candles — same cohort
    fingerprint, same keys, so the lstat preflight passes) is caught by the
    single-pass/source-consistency AUDIT: stored numerics are not the RAW
    EMA vectors of the VERIFIED source. Fails closed, cache untouched."""
    source_provider, array_provider, render_dir = _warm_providers(
        tmp_path, mutated_candles=True)
    before = _dir_snapshot(render_dir)
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path / "probe-out", render_dir))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    reason = report["reason"] or ""
    assert "audit" in reason.lower()
    assert "RAW source EMA" in reason or "pre-normalized" in reason
    assert report["stage1"] is None
    assert _dir_snapshot(render_dir) == before  # no writes/repairs


def test_s3_wrong_source_tail_candles_fail_preflight(tmp_path):
    """WRONG SOURCE that changes the cohort fingerprint (mutated tail candle)
    changes EVERY derived key: the coverage preflight reports the entries
    missing and aborts — fail closed, nothing written."""
    source_provider, array_provider, render_dir = _warm_providers(
        tmp_path, tail_mutated=True)
    before = _dir_snapshot(render_dir)
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path / "probe-out", render_dir))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    assert "INCOMPLETE" in (report["reason"] or "")
    assert report["stage1"] is None
    assert _dir_snapshot(render_dir) == before


def test_s3_tampered_entry_caught_before_stage_work(tmp_path):
    """A TAMPERED entry (perturbed RAW numerics, valid structure) passes the
    lstat preflight but FAILS the source-consistency audit before Stage 1 —
    and the tampered file is never 'repaired' (no writes)."""
    source_provider, array_provider, render_dir = _warm_providers(
        tmp_path, tamper_index=0)
    before = _dir_snapshot(render_dir)
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path / "probe-out", render_dir))
    report = g.run_probe(request, source_provider=source_provider,
                         array_cache_provider=array_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    assert "audit" in (report["reason"] or "").lower()
    assert report["stage1"] is None
    assert _dir_snapshot(render_dir) == before


def _open_fixture_adapter(tmp_path, bundle=None):
    bundle = bundle if bundle is not None else _fixture()
    render_dir, view, rows = _build_render_cache_fixture(
        tmp_path / "adapter-fixture", bundle)
    tr, va = g._eligible_rows(bundle, 50)
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path / "adapter-out", render_dir))
    adapter, _inner, zscore, proof = g.open_warm_legacy_render_cache(
        request, bundle, rows, train_count=len(tr), spec=SPEC)
    return adapter, zscore, rows, bundle, render_dir


def test_s3_single_pass_normalization_proven_exactly_once(tmp_path):
    """RAW pickle numerics are normalized EXACTLY ONCE: the adapter's egress
    numerics bit-match stats.apply(RAW stored values); they DIFFER from the
    RAW values (no raw leak) and from the DOUBLE application (no doubling);
    the audit passes on the clean fixture."""
    adapter, zscore, rows, bundle, render_dir = _open_fixture_adapter(
        tmp_path)
    assert zscore is not None  # EMA arm: stats were fitted
    before = _dir_snapshot(render_dir)
    checked = 0
    for i in (0, 3, 7, 8, 12):
        raw_image, raw_numeric, raw_target = adapter.read_raw_entry(i)
        out_image, out_numeric, out_target = adapter.row(i)
        assert out_image == raw_image and out_target == raw_target
        once = tuple(zscore.apply(raw_numeric))
        twice = tuple(zscore.apply(once))
        hexes = lambda vals: [float(v).hex() for v in vals]
        assert hexes(out_numeric) == hexes(once), i
        assert hexes(out_numeric) != hexes(raw_numeric), i  # not RAW
        assert hexes(out_numeric) != hexes(twice), i        # not doubled
        checked += 1
    assert checked == 5
    audit = g.audit_legacy_numerics_single_pass(
        adapter, source=bundle, rows=rows, spec=SPEC,
        indices=list(range(len(rows))))
    assert audit["passed"] is True
    assert audit["audited_rows"] == len(rows)
    assert audit["double_normalization_detector_active"] is True
    assert _dir_snapshot(render_dir) == before  # audit wrote nothing


def test_s3_audit_detects_double_normalized_egress(tmp_path):
    """NEGATIVE: an adapter whose egress applies the stats TWICE (or serves
    RAW values like the old ReadOnlyRenderCache) FAILS the audit — the
    double-normalization / raw-leak detectors fire; nothing is written."""
    adapter, zscore, rows, bundle, render_dir = _open_fixture_adapter(
        tmp_path)
    before = _dir_snapshot(render_dir)

    class TwiceAdapter:
        def numeric_zscore_stats(self_inner):
            return zscore

        def read_raw_entry(self_inner, i):
            return adapter.read_raw_entry(i)

        def row(self_inner, i):
            image, numeric, target = adapter.row(i)  # already z-scored once
            return image, zscore.apply(numeric), target  # ...and AGAIN

    class RawLeakAdapter:
        def numeric_zscore_stats(self_inner):
            return zscore

        def read_raw_entry(self_inner, i):
            return adapter.read_raw_entry(i)

        def row(self_inner, i):
            return adapter.read_raw_entry(i)  # RAW served as input

    indices = [0, 1, 2]
    bad_twice = g.audit_legacy_numerics_single_pass(
        TwiceAdapter(), source=bundle, rows=rows, spec=SPEC,
        indices=indices)
    assert bad_twice["passed"] is False
    assert any("DOUBLE" in p or "double" in p or "EXACTLY ONCE" in p
               for p in bad_twice["problems"])
    bad_raw = g.audit_legacy_numerics_single_pass(
        RawLeakAdapter(), source=bundle, rows=rows, spec=SPEC,
        indices=indices)
    assert bad_raw["passed"] is False
    assert any("EXACTLY ONCE" in p for p in bad_raw["problems"])
    assert _dir_snapshot(render_dir) == before


def test_s3_crossbind_bit_exact_and_mismatch_refused(tmp_path):
    """The stats the legacy adapter normalizes with must BIT-MATCH the stats
    sealed into the trust-verified array manifest; a mismatched/forged stat
    record is REFUSED (fail closed)."""
    source_provider, array_provider, render_dir = _warm_providers(tmp_path)
    opened = array_provider()
    bundle = source_provider()
    adapter, zscore, rows, _bundle, _rd = _open_fixture_adapter(
        tmp_path / "xbind")
    ok = g.crossbind_legacy_stats_to_array_manifest(zscore, opened)
    assert ok["applicable"] is True and ok["bit_exact_match"] is True
    assert ok["mode"] == "train-only-zscore"
    assert ok["fit_rows"] == "eligible-train-only"
    forged = NumericZScoreStats(
        zscore.periods,
        tuple(m + 1e-12 for m in zscore.means),
        zscore.stds)
    with pytest.raises(probe.ProbeError, match="crossbind FAILED"):
        g.crossbind_legacy_stats_to_array_manifest(forged, opened)
    # EMA-free consistency: None stats + sealed record present => refused;
    # None + None => not applicable.
    class FakeCache:
        manifest = {"provenance": {"numeric_normalization": {"mode": "x"}}}

    with pytest.raises(probe.ProbeError):
        g.crossbind_legacy_stats_to_array_manifest(None, FakeCache())

    class EmptyFake:
        manifest = {}

    none_ok = g.crossbind_legacy_stats_to_array_manifest(None, EmptyFake())
    assert none_ok["applicable"] is False


def test_s3_adapter_check_small_selection_mechanism(tmp_path):
    """The SMALL commissioned selection adapter check: bit-identical inputs
    across BOTH warm paths incl. a PARTIAL last validation batch; proves the
    legacy side consumed the render cache (counters); NO training steps, NO
    model fit, NO epoch; own versioned report file; bounded selection."""
    source_provider, array_provider, render_dir = _warm_providers(tmp_path)
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path, render_dir, batch_size=3,
        cache_adapter_check=True))
    report = g.run_cache_adapter_check(request, source_provider=source_provider,
                                       array_cache_provider=array_provider)
    assert report["status"] == "completed", report.get("reason")
    assert report["exit_code"] == g.EXIT_COMPLETED
    assert report["format"] == g.ADAPTER_CHECK_REPORT_FORMAT
    assert report["runs_training_steps"] is False
    assert report["fits_model"] is False
    assert report["builds_cache"] is False
    assert report["is_full_epoch_or_h"] is False
    selection = report["selection"]
    assert len(selection["train_positions"]) <= \
        g.ADAPTER_CHECK_MAX_TRAIN_ROWS
    assert selection["partial_last_validation_batch"] is True
    assert len(selection["validation_positions"]) <= \
        g.ADAPTER_CHECK_MAX_VALIDATION_ROWS
    comps = report["batch_comparisons"]
    assert comps and all(c["bit_identical"] for c in comps)
    assert any(c["partial_last_batch"] for c in comps)
    assert all(c["raw_target_bits_identical"] for c in comps)
    for c in comps:
        assert all(v is True for v in c["bitwise_identical_by_slot"].values())
    counters = report["legacy_cache_counters"]
    assert counters["hits"] > 0 and counters["misses"] == 0
    assert counters["renders"] == 0 and counters["writes"] == 0
    assert report["normalization_audit"]["passed"] is True
    contract = report["measurement_contract"]
    assert contract["cache_state"] == "warm"
    assert contract["system_wide_cache_clearing_performed"] is False
    assert "operating system" in \
        contract["application_warm_vs_os_file_cache"]
    totals = report["totals"]
    assert totals["total_job_wall_seconds"] is not None
    assert totals["comparison_total_seconds"] is not None
    assert totals["setup_total_seconds"] is not None
    path = tmp_path / "probe-out" / g.ADAPTER_CHECK_REPORT_FILE
    assert path.is_file()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["format"] == g.ADAPTER_CHECK_REPORT_FORMAT
    assert on_disk["status"] == "completed"


def test_s3_adapter_check_refuses_without_warm_contract(tmp_path):
    """H/pre-H safety: the adapter check REFUSES to proceed when the cache
    contract is absent (cache_state None) even if invoked directly."""
    import dataclasses
    source_provider, array_provider, render_dir = _warm_providers(tmp_path)
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path / "check-out", render_dir, cache_adapter_check=True))
    broken = dataclasses.replace(request, cache_state=None)
    report = g.run_cache_adapter_check(broken,
                                       source_provider=source_provider,
                                       array_cache_provider=array_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    assert "REFUSES" in (report["reason"] or "")
    assert report["batch_comparisons"] == []


def test_s3_adapter_check_miss_and_tamper_fail_closed(tmp_path):
    """The adapter check fails closed (NON-ZERO, documented) on a MISS and
    on a TAMPERED entry — with NO writes/fallback/auto-build into the cache."""
    source_provider, array_provider, render_dir = _warm_providers(
        tmp_path / "miss", delete_index=5)
    before = _dir_snapshot(render_dir)
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path / "miss" / "out", render_dir, cache_adapter_check=True))
    report = g.run_cache_adapter_check(request,
                                       source_provider=source_provider,
                                       array_cache_provider=array_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == g.EXIT_VALIDATION
    assert "INCOMPLETE" in (report["reason"] or "")
    assert _dir_snapshot(render_dir) == before

    source_provider2, array_provider2, render_dir2 = _warm_providers(
        tmp_path / "tamper", tamper_index=2)
    before2 = _dir_snapshot(render_dir2)
    request2 = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path / "tamper" / "out", render_dir2, cache_adapter_check=True))
    report2 = g.run_cache_adapter_check(request2,
                                        source_provider=source_provider2,
                                        array_cache_provider=array_provider2)
    assert report2["status"] == "failed"
    assert report2["exit_code"] == g.EXIT_VALIDATION
    assert "audit" in (report2["reason"] or "").lower()
    assert _dir_snapshot(render_dir2) == before2


def _adapter_plausible_gpu_evidence():
    """Structurally COMPLETE evidence blob (LOGIC-level fixture only; on a
    real GPU host this must come from collect_gpu_evidence itself — same
    discipline as tests/test_perf1e_probe_fixes.py)."""
    return {
        "collected": True,
        "resolved_device": "cuda:0",
        "torch_cuda_available": True,
        "event_timed_operations": 6,
        "timing_method": "real torch.cuda.Event pairs with synchronize",
        "peak_allocated_mib": 12.5,
        "peak_reserved_mib": 30.0,
        "memory_scope": ("OWN-process torch caching-allocator counters ONLY "
                         "(max_memory_allocated / max_memory_reserved)"),
        "observed_device_assignments": [
            {"object": "tensor[0]", "device": "cuda:0"}],
    }


def test_s3_adapter_check_init_environment_carries_seal_keys():
    """PERF-1G-S3 seal repair (init side): the adapter-check report's
    environment MUST carry every key seal_adapter_check_report subscripts —
    at minimum torch_cuda_available — mirroring the main probe path."""
    request = g.validate_probe_request(**_request_kwargs(Path("/tmp/x-s3env"),
                                                         device="cuda"))
    report = g.init_adapter_check_report(request)
    env = report["environment"]
    for key in ("python", "torch", "device_requested", "device_resolved",
                "threads", "platform", "torch_cuda_available"):
        assert key in env, f"adapter-check environment missing {key!r}"
    assert env["torch_cuda_available"] == bool(torch.cuda.is_available())
    assert env["device_requested"] == "cuda"
    # consistent with the report's own gpu_evidence capture:
    assert report["gpu_evidence"]["torch_cuda_available"] \
        == env["torch_cuda_available"]


def test_s3_adapter_check_seal_survives_collected_cuda_evidence(monkeypatch):
    """REGRESSION (the Nobara GPU-host crash): sealing an adapter-check
    report whose environment lacked torch_cuda_available raised KeyError
    OUTSIDE the run's try/except -> the child died BEFORE any sealed report
    existed. With genuine collected evidence on a cuda request (the exact
    state run_cache_adapter_check reaches after a successful comparison),
    sealing must complete and keep completed/0."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    request = g.validate_probe_request(**_request_kwargs(Path("/tmp/x-s3seal"),
                                                         device="cuda"))
    report = g.init_adapter_check_report(request)
    report["environment"]["device_resolved"] = "cuda:0"
    # mirror what run_cache_adapter_check records after real collection:
    report["gpu_evidence"]["collections"] = [_adapter_plausible_gpu_evidence()]
    report["gpu_evidence"].update(_adapter_plausible_gpu_evidence())
    report["gpu_evidence"]["collection_status"] = "collected"
    sealed = g.seal_adapter_check_report(
        report, status="completed", exit_code=g.EXIT_COMPLETED,
        reason=None, t_start=time.monotonic())
    assert sealed["status"] == "completed"
    assert sealed["exit_code"] == g.EXIT_COMPLETED
    assert sealed["gpu_evidence"]["problems"] == []
    assert sealed["finished_utc"] is not None
    assert sealed["totals"]["total_job_wall_seconds"] is not None


def test_s3_adapter_check_seal_stays_fail_closed_when_cuda_flag_unproven():
    """Complement: a 'collected' claim on a process whose environment says
    cuda-unavailable (or the flag is MISSING entirely) must NEVER seal as
    success — downgrade to failed with the documented NON-ZERO code. The
    defensive read must not weaken this gate."""
    request = g.validate_probe_request(**_request_kwargs(Path("/tmp/x-s3fc"),
                                                         device="cuda"))
    report = g.init_adapter_check_report(request)
    assert report["environment"]["torch_cuda_available"] is False
    report["gpu_evidence"].update(_adapter_plausible_gpu_evidence())
    sealed = g.seal_adapter_check_report(
        report, status="completed", exit_code=g.EXIT_COMPLETED,
        reason=None, t_start=time.monotonic())
    assert sealed["status"] == "failed"
    assert sealed["exit_code"] == g.EXIT_CODE_MISSING_GPU_EVIDENCE
    assert sealed["exit_code"] != 0
    assert "evidence" in (sealed["reason"] or "").lower()
    assert sealed["gpu_evidence"]["problems"]
    # and a report whose environment flag is MISSING must also fail closed
    # (never KeyError, never success):
    stripped = g.init_adapter_check_report(request)
    del stripped["environment"]["torch_cuda_available"]
    stripped["gpu_evidence"].update(_adapter_plausible_gpu_evidence())
    sealed2 = g.seal_adapter_check_report(
        stripped, status="completed", exit_code=g.EXIT_COMPLETED,
        reason=None, t_start=time.monotonic())
    assert sealed2["status"] == "failed"
    assert sealed2["exit_code"] == g.EXIT_CODE_MISSING_GPU_EVIDENCE


def test_s3_adapter_check_end_to_end_sealed_report_has_environment(tmp_path):
    """End-to-end on SYNTHETIC warm fixtures (CPU): run_cache_adapter_check
    seals AND writes its report; the written document carries the full
    environment (seal-readiness) and consistent status/exit."""
    source_provider, array_provider, render_dir = _warm_providers(tmp_path)
    request = g.validate_probe_request(**_warm_request_kwargs(
        tmp_path, render_dir, batch_size=3, cache_adapter_check=True))
    report = g.run_cache_adapter_check(request,
                                       source_provider=source_provider,
                                       array_cache_provider=array_provider)
    assert report["status"] == "completed", report.get("reason")
    assert report["exit_code"] == g.EXIT_COMPLETED
    path = tmp_path / "probe-out" / g.ADAPTER_CHECK_REPORT_FILE
    assert path.is_file()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    for key in ("device_requested", "device_resolved", "torch_cuda_available",
                "python", "torch", "threads", "platform"):
        assert key in on_disk["environment"], key
    assert on_disk["status"] == "completed"
    assert on_disk["exit_code"] == 0


def test_s3_compare_warm_batch_pair_is_exact_and_sensitive():
    """compare_warm_batch_pair demands BIT-IDENTITY (no tolerance knob) and
    is sensitive to per-slot corruption and raw-target-bit changes."""
    device = torch.device("cpu")
    common = g.CommonInitialState(SPEC, 0, device)
    legacy, _ = _diagnostic_caches(Path(tempfile.mkdtemp()))
    _, array = _diagnostic_caches(Path(tempfile.mkdtemp()))
    lb = g._batch_tensors(legacy, [0, 1, 2], SPEC, with_raw_targets=True,
                          device=device, backend="legacy")
    ab = g._batch_tensors(array, [0, 1, 2], SPEC, with_raw_targets=True,
                          device=device, backend="array")
    clean = g.compare_warm_batch_pair(lb, ab)
    assert clean["bit_identical"] is True
    assert clean["raw_target_bits_identical"] is True
    assert clean["problems"] == []
    poisoned = (lb[0].clone(), lb[1], lb[2], lb[3])
    poisoned[0][0, 0, 0, 0] = poisoned[0][0, 0, 0, 0] + 1e-3
    bad = g.compare_warm_batch_pair(poisoned, ab)
    assert bad["bit_identical"] is False
    assert any("images" in p for p in bad["problems"])
    raw_changed = (lb[0], lb[1], lb[2],
                   [np.nextafter(v, np.inf) for v in (lb[3] or [])])
    bad_raw = g.compare_warm_batch_pair(lb, raw_changed)
    assert bad_raw["bit_identical"] is False
    assert bad_raw["raw_target_bits_identical"] is False
    # No tolerance parameter exists anywhere in the warm comparison:
    import inspect
    params = inspect.signature(g.compare_warm_batch_pair).parameters
    assert "tolerance" not in params


def test_s3_gates_tolerance_caps_unchanged():
    """S3 added NO tolerance loosening, gate weakening or cap change: the
    fixed parity tolerance stays 0.0, stage/warmup/batch caps unchanged,
    the warm contract enum has exactly one state."""
    assert g.DEFAULT_PARITY_TOLERANCE == 0.0
    assert g.MAX_STAGE2_STEPS == 4 and g.DEFAULT_STAGE2_STEPS == 4
    assert g.MAX_WARMUP_STEPS == 4 and g.DEFAULT_BATCH_SIZE == 32
    assert g.CACHE_STATES == ("warm",)
    assert g.WARM_MAX_ENTRY_BYTES == 64 * 1024 * 1024
    assert g.ADAPTER_CHECK_MAX_TRAIN_ROWS == 64
    assert g.ADAPTER_CHECK_MAX_VALIDATION_ROWS == 64
    # The warm batch comparison has no tolerance knob (exactness contract):
    import inspect
    assert "tolerance" not in \
        inspect.signature(g.compare_warm_batch_pair).parameters
