"""PERF-1G-R2 DIAGNOSIS RUNNER tests — wiring of the existing G-R2 diagnostic
functions against both backend caches + CommonInitialState + a fixed batch,
bounded versioned JSON report, clean GPU-request skip on CUDA-less hosts,
and the honest NON-GPU labeling of CPU results.

Coverage contract (small SYNTHETIC data only; CPU; NO real research fit,
NO full-cohort build, NO epoch comparison, NO seed sweep):

* Runner wiring: both caches assemble over the SAME eligible rows, the
  fixed batch + CommonInitialState are wired, and all THREE diagnosis parts
  execute (conversion-order isolation via diagnose_device_conversion,
  per-backend self_comparison_pair for Legacy AND Array, cross-backend
  compare_arm_reports at the recorded tolerance).
* The conversion fixture is drawn from the REAL array-cache uint8 payload
  (read_batch), NOT a synthetic toy: its identity digest matches the cache's
  stored bytes at the selected indices.
* Report: NEW versioned format written into a NEW private dir; never
  overwrites an existing report; separates (i) conversion-order, (ii)
  residual kernel/update, (iii) self-repeatability with honest attribution;
  boundaries documented (no epoch comparison / no seed sweep / no cache
  build / no G-R3 fix); repeats bounded [1, 8].
* A cuda request on a CUDA-less host SKIPS cleanly (CLI exit 2, no output
  dir created); mocked GPU / cuda_available=True tricks are NEVER proof.
* CPU-resolved reports are explicitly labeled NON-GPU synthetic evidence.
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

from market_trader import perf1g_diagnose as d
from market_trader import perf1g_probe as g
from market_trader import performance_probe as probe
from market_trader.image_spec import input_signature
from market_trader.performance_probe import SourceBundle

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "serie1_perf1g_diagnose.py"

import torch

_HAS_CUDA = bool(torch.cuda.is_available())
requires_no_cuda = pytest.mark.skipif(
    _HAS_CUDA, reason="CUDA-less-host behavior only meaningful without GPU")


# ---------------------------------------------------------------------------
# Tiny synthetic fixtures (same universe family as the PERF-1G probe tests)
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


def _row_at(candles, i):
    return _Row(candles[i].close_time, float((i % 5) - 2) * 0.001)


def _fixture_bundle():
    """8 eligible train rows (49..56) + 6 validation rows (57..62) over 70
    candles; every row has >= 50 causal candles."""
    candles = _candles(70)
    train = [_row_at(candles, i) for i in range(49, 57)]
    validation = [_row_at(candles, i) for i in range(57, 63)]
    return SourceBundle(
        candles=candles, train=train, validation=validation,
        spec_signature=input_signature(SPEC),
        header_counts={"train": len(train), "validation": len(validation)},
        identities={"synthetic": "test-fixture"})


class _Cohort:
    def __init__(self, bundle):
        self.data = type("D", (), {"candles": bundle.candles})()
        self.training = type("S", (), {
            "train": bundle.train, "validation": bundle.validation})()


def _request_kwargs(tmp_path, **over):
    kwargs = dict(
        source_run="/tmp/synthetic-source-not-loaded",
        output_dir=str(tmp_path / "diag-out"),
        arm="candles+ema50", seed=0, device="cpu",
        array_cache_root=str(tmp_path / "array-root"),
        batch_size=3, repeats=2, tolerance=0.0, min_history=50,
    )
    kwargs.update(over)
    return kwargs


def _providers(tmp_path):
    """Build (source_provider, array_cache_provider) over a normalized
    array cache built from the SAME synthetic cohort the legacy path uses."""
    bundle = _fixture_bundle()
    out = tmp_path / "array-cache"
    mod = importlib.import_module("market_trader.v2_array_cache")
    built = mod.build_array_cache(_Cohort(bundle), SPEC, str(out), None,
                                  min_history=50)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    opened = mod.open_array_cache(str(out), manifest["identity"])
    return (lambda: bundle), (lambda: opened), opened


def _script_module():
    loader = importlib.util.spec_from_file_location("s1_perf1g_diag_cli",
                                                    SCRIPT)
    module = importlib.util.module_from_spec(loader)
    sys.modules["s1_perf1g_diag_cli"] = module
    loader.loader.exec_module(module)
    return module


def _run(tmp_path, **over):
    source_provider, array_provider, opened = _providers(tmp_path)
    request = d.validate_diagnose_request(**_request_kwargs(
        tmp_path, output_dir=str(tmp_path / "diag-out"), **over))
    report = d.run_diagnosis(request, source_provider=source_provider,
                             array_cache_provider=array_provider)
    return report, opened


# ---------------------------------------------------------------------------
# 1. Request validation (fail-closed, bounded)
# ---------------------------------------------------------------------------

def test_validate_accepts_minimal_valid():
    req = d.validate_diagnose_request(
        **_request_kwargs(Path("/tmp/x-unused")))
    assert req.device == "cpu"
    assert req.tolerance == 0.0
    assert req.repeats == 2


def test_validate_rejects_bad_inputs(tmp_path):
    base = _request_kwargs(tmp_path)
    for field, value in (
        ("arm", "turbo"), ("device", "tpu"), ("seed", -1), ("seed", True),
        ("batch_size", 0), ("batch_size", True),
        ("repeats", 0), ("repeats", d.MAX_REPEATS + 1), ("repeats", 9),
        ("tolerance", -1e-9), ("tolerance", True), ("min_history", -1),
        ("source_run", " "), ("array_cache_root", ""),
    ):
        kwargs = dict(base)
        kwargs[field] = value
        with pytest.raises(probe.ProbeError):
            d.validate_diagnose_request(**kwargs)
    kwargs = dict(base)
    kwargs.pop("device")
    with pytest.raises(probe.ProbeError, match="missing required"):
        d.validate_diagnose_request(**kwargs)
    kwargs = dict(base)
    kwargs["unknown_knob"] = 1
    with pytest.raises(probe.ProbeError, match="unknown arguments"):
        d.validate_diagnose_request(**kwargs)


# ---------------------------------------------------------------------------
# 2. Full wiring run: all three diagnosis parts, honest separation
# ---------------------------------------------------------------------------

def test_full_run_wires_all_three_parts_and_separates_them(tmp_path):
    report, opened = _run(tmp_path)
    assert report["status"] == "completed"
    assert report["exit_code"] == 0
    assert report["format"] == \
        "market-trader.serie1-perf1g-r2-diagnose.v1"
    diag = report["diagnosis"]

    # (i) conversion-order isolation on REAL cache u8 bytes
    conv = diag["conversion_order_isolation"]
    assert conv is not None
    assert conv["diagnostic"] == "perf1g-r2-device-conversion"
    assert set(conv["pairwise_deviations"]) == {
        "array_cpu_div_then_transfer__vs__legacy_device_div",
        "array_cpu_div_then_transfer__vs__array_transfer_then_device_div",
        "legacy_device_div__vs__array_transfer_then_device_div"}
    for pair in conv["pairwise_deviations"].values():
        assert pair["max_abs_error"] == 0.0
        assert pair["bitwise_identical"] is True
    for record in conv["per_mode"].values():
        assert record["repeat_bit_identical"] is True
        assert len(record["runs"]) == 2

    # The fixture came from the REAL array-cache payload, not a synthetic
    # toy: same sha256 as the raw u8 bytes read back at those indices.
    indices = report["provenance"]["fixture_row_indices"]
    expected_sha = hashlib.sha256(
        np.asarray(opened._images[np.asarray(indices, dtype=np.intp)]
                  ).tobytes()).hexdigest()
    assert report["fixture_identity"]["sha256"] == expected_sha
    assert report["fixture_identity"]["dtype"] == "uint8"
    assert report["fixture_identity"]["drawn_from"].startswith(
        "array cache raw uint8 payload")

    # (ii) per-backend self-repeatability ran for BOTH backends
    reps = diag["per_backend_self_repeatability"]
    assert set(reps) == {"legacy", "array"}
    for backend, rep in reps.items():
        assert rep["backend"] == backend
        assert rep["repetitions"] == 2
        assert rep["byte_identical_initialization"] is True
        assert rep["input_identical"] is True
        assert rep["prediction_identical"] is True
        assert rep["gradients_identical"] is True
        assert rep["updates_identical"] is True
        assert rep["loss_abs_diff"] == 0.0
        assert rep["weights_or_warmup_carried_between_repetitions"] is False

    # (iii) cross-backend comparison at the recorded EXACT tolerance
    cross = diag["cross_backend_comparison"]
    assert cross["tolerance"] == 0.0
    assert cross["tolerance_overridden_from_exact"] is False
    assert cross["inputs_identical"] is True
    assert cross["prediction_checksums_identical"] is True
    assert cross["gradient_checksums_identical"] is True
    assert cross["update_checksums_identical"] is True
    assert cross["loss_max_abs_diff"] == 0.0
    assert cross["fields_compared_separately"] is True

    # Honest separation section states the attribution facts, not 'benign'.
    sep = diag["interpretation_separation"]
    assert sep["self_repeatability_legacy_holds"] is True
    assert sep["self_repeatability_array_holds"] is True
    assert sep["inputs_identical_across_backends"] is True
    assert sep["conversion_order_max_abs_error"] == 0.0
    assert "benign" not in sep["attribution"]
    assert "honesty_note" in sep

    # Provenance/environment/boundaries are documented honestly.
    prov = report["provenance"]
    assert prov["source_identities"] == {"synthetic": "test-fixture"}
    assert prov["array_cache_identity"] == opened.identity
    assert prov["numeric_semantic_version"] == \
        "v2-numeric-train-zscore-2026-12"
    assert isinstance(prov["git"], dict)
    assert len(prov["batch_indices"]) == 3
    assert report["environment"]["device_resolved"] == "cpu"
    bnd = report["boundaries"]
    assert bnd["is_epoch_comparison"] is False
    assert bnd["triggers_seed_sweep"] is False
    assert bnd["builds_full_cache"] is False
    assert bnd["implements_gr3_fix"] is False
    assert bnd["seeds_used"] == [0]
    assert bnd["repeats_used"] == 2
    assert report["run_counts"]["self_comparison_repetitions_per_backend"] == 2
    assert report["run_counts"]["backends_self_compared"] == ["legacy",
                                                              "array"]


def test_tolerance_override_is_recorded_not_silent(tmp_path):
    report, _ = _run(tmp_path, tolerance=1e-6)
    assert report["status"] == "completed"
    cross = report["diagnosis"]["cross_backend_comparison"]
    assert cross["tolerance"] == 1e-6
    assert cross["tolerance_overridden_from_exact"] is True


def test_report_written_once_into_new_dir_and_never_overwritten(tmp_path):
    source_provider, array_provider, opened = _providers(tmp_path)
    req = d.validate_diagnose_request(
        **_request_kwargs(tmp_path, batch_size=3))
    report = d.run_diagnosis(req, source_provider=source_provider,
                             array_cache_provider=array_provider)
    path = tmp_path / "diag-out" / "perf1g_r2_diagnose.json"
    assert path.is_file()
    first_bytes = path.read_bytes()
    parsed = json.loads(first_bytes)
    assert parsed["format"] == d.REPORT_FORMAT
    # A second run into the SAME dir fails closed; the history is untouched.
    second = d.run_diagnosis(req, source_provider=source_provider,
                             array_cache_provider=array_provider)
    assert second["status"] == "failed"
    assert second["exit_code"] == d.EXIT_VALIDATION
    assert path.read_bytes() == first_bytes
    assert report["resources"]["output_bytes"] > 0


def test_missing_array_cache_aborts_without_autobuild(tmp_path):
    source_provider, _, _ = _providers(tmp_path)
    req = d.validate_diagnose_request(
        **_request_kwargs(tmp_path, array_cache_root=str(
            tmp_path / "nonexistent-root")))
    report = d.run_diagnosis(req, source_provider=source_provider)
    assert report["status"] == "failed"
    assert report["exit_code"] == d.EXIT_VALIDATION
    assert "MISSING" in (report["reason"] or "")
    assert not (tmp_path / "nonexistent-root").exists()
    # Diagnosis parts were never fabricated:
    assert report["diagnosis"]["conversion_order_isolation"] is None
    assert report["diagnosis"]["per_backend_self_repeatability"] == {}


# ---------------------------------------------------------------------------
# 3. Device handling: clean SKIP on CUDA-less hosts; honest NON-GPU labels
# ---------------------------------------------------------------------------

@requires_no_cuda
def test_cli_skips_cleanly_on_cuda_less_host(tmp_path, capsys):
    module = _script_module()
    argv = ["--source-run", "/tmp/nonexistent-source",
            "--output-dir", str(tmp_path / "gpu-out"),
            "--array-cache-root", str(tmp_path / "root"),
            "--arm", "candles+ema50", "--seed", "0", "--device", "cuda",
            "--repeats", "2"]
    rc = module.main(argv)
    captured = capsys.readouterr()
    assert rc == d.EXIT_VALIDATION
    assert "SKIPPED" in captured.err
    assert not (tmp_path / "gpu-out").exists()


def test_run_diagnosis_cuda_request_fails_documented_on_cpu_host(
        tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    req = d.validate_diagnose_request(
        **_request_kwargs(tmp_path, device="cuda"))
    report = d.run_diagnosis(req)
    assert report["status"] == "failed"
    assert report["exit_code"] == d.EXIT_VALIDATION
    assert "refusing" in (report["reason"] or "").lower()
    # No silent CPU downgrade happened: nothing was measured.
    assert report["diagnosis"]["conversion_order_isolation"] is None


def test_cpu_report_is_labeled_non_gpu_synthetic_evidence(tmp_path):
    report, _ = _run(tmp_path)
    assert report["gpu_labeling"]["non_gpu_synthetic_evidence"] is True
    assert report["environment"]["device_requested"] == "cpu"
    assert report["environment"]["cuda_available"] is False


# ---------------------------------------------------------------------------
# 4. Boundaries and non-regression discipline
# ---------------------------------------------------------------------------

def test_gates_and_caps_are_not_weakened():
    """The runner does not touch the probe's tolerance/gate machinery and
    does NOT implement the G-R3 fix: the G-R2 functions keep their own
    fail-closed bounds, and the runner only WIRES them."""
    import inspect
    import market_trader.perf1g_probe as probe_mod
    src = inspect.getsource(probe_mod)
    assert "DEFAULT_PARITY_TOLERANCE = 0.0" in src
    # The runner imports these functions but redefines/patches nothing:
    runner_src = inspect.getsource(d)
    for fn in ("diagnose_device_conversion", "self_comparison_pair",
               "compare_arm_reports", "CommonInitialState"):
        assert f"g.{fn}" in runner_src
    # No conversion-ALIGNING helper (the future G-R3 fix) was added here:
    names = {name for name, _ in inspect.getmembers(d, inspect.isfunction)}
    assert not [n for n in names
                if n.startswith(("apply_", "align_", "fix_"))
                or "_aligned" in n]


def test_diagnosis_does_not_change_semantics_of_conversions():
    """The conversion modes used by the diagnosis are exactly the three
    existing orders — no new alignment (the G-R3 fix) was added."""
    import inspect
    assert g.CONVERSION_MODES == (
        "array_cpu_div_then_transfer",
        "legacy_device_div",
        "array_transfer_then_device_div")
    src = inspect.getsource(g.convert_u8_images)
    # legacy mode still builds float32 ON the device then divides there:
    assert "dtype=torch.float32," in src and "device=dev" in src