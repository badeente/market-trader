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
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from market_trader import perf1g_probe as g
from market_trader import performance_probe as probe
from market_trader.cnn_v2_training import V2Cache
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


def _providers(tmp_path, candles=None, mutate_manifest=None):
    """Build (source_provider, array_cache_provider) over a normalized
    array cache built from the SAME synthetic cohort the legacy path uses.
    ``mutate_manifest`` post-processes the built cache dir contents (e.g.
    to simulate a stale raw-EMA manifest); the OPEN identity is then read
    back from the (possibly resealed) manifest on disk."""
    bundle = _fixture()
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
