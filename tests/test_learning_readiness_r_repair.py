"""LEARN-1R bounded repair package tests (LEARN1_REPAIR_PLAN.md R1–R4).

SYNTHETIC, CPU-ONLY fixtures throughout: tiny hand-built candle series and
rows, throwaway models, fake GPU allocators, real (tiny) subprocesses for
the supervision smokes. NOTHING here is a real market fit, GPU measurement
or learning proof. GPU-only checks skip cleanly where no device exists —
a skip is NOT GPU acceptance.

Coverage map (LEARN-1R):
* R1 — deterministically PRE-BOUNDED image perturbation: the first
  physically-valid OHLC candidate can quantize to the SAME image tensor;
  only an actually-DIFFERENT tensor counts as a geometric probe;
  exhausted candidates report explicit missing coverage (inconclusive),
  never a successful probe and never a crash; fixed attempt count;
  OHLC/causality/target/source preservation; invariance controls stay
  separate and unchanged.
* R2 — REAL own-process torch GPU-allocator VRAM limit: fake allocator
  verifies installation and its ordering BEFORE model/tensor work, wrong
  device / install / telemetry failures stop fail-closed, cpu is honest
  N/A (never a measured zero), an own cap hit is a distinct non-zero
  abort without a success seal.
* R3 — final parent report REALLY and fail-closed persisted: successful
  fake child + real on-disk readback shows the same final mandatory
  fields; a prior worker ``completed`` report survives on disk but is
  NOT the final artifact; kill/missing/corrupt child report, write /
  rename / final-validation errors and output limits all yield NON-ZERO
  exits; configured caps and observed values are kept with correct
  labels — missing measurements are explicitly missing, peaks are never
  fabricated from a cap.
* R4 — the curves gate requires BOTH a final A/input proof AND an
  acceptable B/tiny-fit proof (accepted real tiny-fit + BOTH synthetic
  controls meeting the ORIGINAL criterion individually); no evidence /
  only A / only B / negative / inconclusive / wrong identity / missing
  finalization / malformed / partial / stale / contradictory /
  terminal-failure proofs are refused BEFORE any source load — proven
  with a sentinel at the source loader; the single positive gate smoke
  also stops at the sentinel and trains nothing.
"""
import importlib
import importlib.util
import json
import subprocess
import sys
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
        "serie1_learning_readiness_under_test_r", str(SCRIPT_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# Tiny synthetic fixtures (mirrored from the existing test style)
# --------------------------------------------------------------------------

SPEC_BASE = dict(n_candles=8, horizon_bars=2, volume=False,
                 ema_init="sma", normalization="train-only-zscore",
                 price_scale="window-low-high-exact-rational",
                 renderer_version="v2", reduction_version="v2")
SPEC_EMA50 = {**SPEC_BASE, "ema_periods": (50,)}


def _utc(minutes):
    return datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)


class _Row:
    def __init__(self, decision_at, target_return):
        self.decision_at = decision_at
        self.target_return = target_return


def _spread_candles(n=90, spread=Decimal("50"), start=Decimal("100")):
    """Deterministic pseudo-prices spread over `spread` units; narrow
    band. With spread=50 the FIRST physically-valid close±0.25 candidate
    quantizes to the SAME image tensor (the original LEARN-1A no-op
    case), while a later candidate changes the real tensor."""
    from market_trader.domain import Candle
    out = []
    for i in range(n):
        ot = _utc(15 * i)
        ct = ot + timedelta(minutes=15)
        close = start + Decimal((i * 37) % 100) * spread / Decimal(100)
        out.append(Candle(instrument="deuidxeur",
                          interval=timedelta(minutes=15),
                          open_time=ot, close_time=ct, available_at=ct,
                          open=close - Decimal("0.1"),
                          high=close + Decimal("0.5"),
                          low=close - Decimal("0.5"),
                          close=close, volume=Decimal("1")))
    return tuple(out)


def _exhausted_candles(n=90, close=Decimal("600"),
                       band=Decimal("500")):
    """Flat prices with a huge band and open 1 unit below close: EVERY
    close±0.25 candidate inside the visible window quantizes to the SAME
    image tensor (color stays UP, geometry rounds to the same pixels) —
    the bounded candidate sequence is fully exhausted."""
    from market_trader.domain import Candle
    return tuple(Candle(instrument="deuidxeur",
                        interval=timedelta(minutes=15),
                        open_time=_utc(15 * i),
                        close_time=_utc(15 * i) + timedelta(minutes=15),
                        available_at=_utc(15 * i) + timedelta(minutes=15),
                        open=close - Decimal("1"),
                        high=close + band, low=close - band,
                        close=close, volume=Decimal("1"))
                 for i in range(n))


# --------------------------------------------------------------------------
# R1 — actually-effective, deterministically PRE-BOUNDED perturbations
# --------------------------------------------------------------------------

@requires_torch
def test_r1_first_valid_candidate_quantizes_later_candidate_changes_image():
    """RED reproduction of the original LEARN-1A defect + GREEN repair in
    one fixture: the OLD first-valid-candidate choice is a tensor no-op,
    while the NEW bounded probe skips it and counts only the candidate
    whose REAL image tensor differs."""
    lr = _lr()
    candles = _spread_candles(90, Decimal("50"))
    row = _Row(candles[70].close_time, 0.001)
    # The ORIGINAL defect: perturb_visible_window takes the first
    # physically-valid candidate — here it quantizes to the same tensor.
    old_series, old_index = lr.perturb_visible_window(
        row, candles, delta=Decimal("0.25"))
    base = lr.preprocess_row(row, candles, SPEC_EMA50, None)
    old_modified = lr.preprocess_row(row, old_series, SPEC_EMA50, None)
    old_cmp = lr.compare_preprocessed(base, old_modified)
    assert old_cmp["image_tensor_changed"] is False  # the no-op defect
    # The REPAIR: the bounded probe records the no-op attempt and counts
    # only the actually-different tensor.
    result = lr.bounded_image_perturbation(row, candles, SPEC_EMA50, None)
    assert result["status"] == "measured"
    assert result["counts_as_geometric_probe"] is True
    assert result["attempts"][0]["quantized_to_same_tensor"] is True
    differing = [a for a in result["attempts"]
                 if a["image_tensor_differs"]]
    assert len(differing) == 1
    assert differing[0]["changed_image_elements"] > 0
    assert result["comparison"]["image_tensor_changed"] is True
    # EMA recompute is reported SEPARATELY, never as an image intervention.
    assert result["native_ema_recompute_reported_separately"] is True
    assert "raw_ema_changed" in result["comparison"]


@requires_torch
def test_r1_bounded_probe_is_deterministic():
    lr = _lr()
    candles = _spread_candles(90, Decimal("50"))
    row = _Row(candles[70].close_time, 0.001)
    r1 = lr.bounded_image_perturbation(row, candles, SPEC_EMA50, None)
    r2 = lr.bounded_image_perturbation(row, candles, SPEC_EMA50, None)
    assert json.dumps(r1, sort_keys=True, default=str) == \
        json.dumps(r2, sort_keys=True, default=str)


@requires_torch
def test_r1_all_candidates_exhausted_reports_missing_coverage_not_crash():
    lr = _lr()
    candles = _exhausted_candles()
    row = _Row(candles[70].close_time, 0.001)
    result = lr.bounded_image_perturbation(row, candles, SPEC_EMA50, None)
    # A regular negative finding — NOT a crash, NOT a successful probe.
    assert result["status"] == "inconclusive"
    assert result["counts_as_geometric_probe"] is False
    assert result["candidates_attempted"] == lr.PERTURB_MAX_ATTEMPTS
    assert all(a["quantized_to_same_tensor"] for a in result["attempts"])
    assert "missing" in result["reason"].lower()
    assert "_modified_payload" not in result


@requires_torch
def test_r1_fixed_attempt_count_and_policy_recorded():
    lr = _lr()
    candles = _exhausted_candles()
    row = _Row(candles[70].close_time, 0.001)
    result = lr.bounded_image_perturbation(row, candles, SPEC_EMA50, None)
    policy = result["candidate_policy"]
    # Order, allowed changes and the maximum attempt count are recorded.
    assert policy["max_attempts"] == lr.PERTURB_MAX_ATTEMPTS == 16
    assert "newest->oldest" in policy["order"]
    assert "close" in policy["allowed_change"].lower()
    assert policy["candidates_generated"] <= policy["max_attempts"]
    assert result["candidates_attempted"] <= policy["max_attempts"]
    assert "never by target" in policy["selection_rule"]


@requires_torch
def test_r1_candidate_ohlc_causality_targets_and_source_preserved():
    lr = _lr()
    candles = _spread_candles(90, Decimal("50"))
    row = _Row(candles[70].close_time, 0.001)
    before = tuple(candles)
    target_before = row.target_return
    sequence = lr._perturbation_candidate_sequence(
        row, candles, delta=Decimal("0.25"))
    assert sequence
    usable = {i for i, c in enumerate(candles)
              if c.close_time <= row.decision_at
              and c.available_at <= row.decision_at}
    visible = sorted(usable)[-8:]
    for index, shift, new_candle in sequence:
        # Causality: only completed+available candles inside the window.
        assert index in set(visible)
        original = candles[index]
        # OHLC validity: the shifted close stays inside the candle band and
        # everything except the close is intact.
        assert original.low <= new_candle.close <= original.high
        assert new_candle.close == original.close + shift
        for field in ("instrument", "interval", "open_time", "close_time",
                      "available_at", "open", "high", "low", "volume"):
            assert getattr(new_candle, field) == getattr(original, field)
        assert new_candle.low <= min(new_candle.open, new_candle.close) \
            <= max(new_candle.open, new_candle.close) <= new_candle.high
    # Targets and the SOURCE series are never mutated.
    assert row.target_return == target_before
    assert candles == before
    # The bounded probe itself also leaves source and targets untouched.
    lr.bounded_image_perturbation(row, candles, SPEC_EMA50, None)
    assert candles == before
    assert row.target_return == target_before


@requires_torch
def test_r1_invariance_control_stays_separate_and_unchanged():
    """The common price transform invariance control is a SEPARATE control
    where equality is expected — the bounded perturbation repair does not
    touch it."""
    lr = _lr()
    candles = _spread_candles(90, Decimal("7"))
    train = [_Row(candles[i].close_time, float((i % 5) - 2) * 0.001)
             for i in range(49, 76)]
    row = train[3]
    stats = lr.fit_reference_stats(candles, train, SPEC_EMA50)
    scaled = lr._scale_candles(candles, Decimal(2))
    inv = lr.invariance_control(row, candles, scaled, SPEC_EMA50, stats)
    assert inv["image_identical"] is True
    assert inv["image_max_abs_diff"] == 0.0
    assert inv["numeric_changed"] is True
    # ...and the perturbation probe is a different kind of measurement.
    result = lr.bounded_image_perturbation(row, candles, SPEC_EMA50, stats)
    assert result["kind"] == "bounded_image_perturbation"
    assert result["status"] == "measured"
    assert result["comparison"]["image_tensor_changed"] is True


@requires_torch
def test_r1_stage_counts_only_real_tensor_changes_as_geometric_probes(
        tmp_path):
    """Stage-level wiring: every counted geometric probe has a REAL tensor
    change, coverage accounting is consistent, and prediction deltas are
    recorded per counted probe. Exhausted samples (if any) are listed as
    explicit missing coverage."""
    lr = _lr()
    from market_trader.v2_array_cache import build_array_cache
    candles = _spread_candles(90, Decimal("50"))
    train = [_Row(candles[i].close_time, float((i % 5) - 2) * 0.001)
             for i in range(49, 76)]
    val = [_Row(candles[i].close_time, float((i % 3) - 1) * 0.001)
           for i in range(76, 80)]

    class _Cohort:
        def __init__(self):
            self.data = type("D", (), {"candles": candles})()
            self.training = type("T", (), {"train": train,
                                           "validation": val})()

    built = build_array_cache(_Cohort(), SPEC_EMA50,
                              str(tmp_path / "cache"), None, min_history=50)

    class _Bundle:
        def __init__(self):
            self.candles = candles
            self.train = train
            self.validation = val

    report = lr.run_input_stage(
        source_provider=_Bundle, array_cache_dir=str(tmp_path / "cache"),
        output_dir=str(tmp_path / "out"), device="cpu", seed=0)
    assert report["execution_status"] == "completed"
    coverage = report["measurements"]["image_probe_coverage"]
    perts = report["measurements"]["perturbations"]
    assert len(perts) == lr.TRACE_SAMPLE_COUNT == coverage["expected"]
    counted = [p for p in perts if p["status"] == "measured"]
    assert coverage["geometric_probes_counted"] == len(counted)
    for pert in counted:
        # ONLY an actually-DIFFERENT image tensor counts.
        assert pert["comparison"]["image_tensor_changed"] is True
        assert pert["chosen_change"]["changed_image_elements"] > 0
        assert "prediction_delta_report" in pert
        assert pert["counts_as_geometric_probe"] is True
    inconclusive = [p for p in perts if p["status"] == "inconclusive"]
    assert coverage["complete"] == (len(counted) == coverage["expected"])
    assert sorted(coverage["missing_coverage_source_ids"]) == \
        sorted(p["source_id"] for p in inconclusive)
    if inconclusive:
        assert report["inconclusive"] is True
        assert report["missing_evidence"]
    # Branch probes ran ONLY for counted (real-change) perturbations.
    assert len(report["measurements"]["branch_probes"]) == len(counted)
    assert report["ema_ablation_auto_unlock"] is False


# --------------------------------------------------------------------------
# R2 — REAL own-process torch GPU-allocator VRAM limit (fake allocator)
# --------------------------------------------------------------------------

class _FakeCuda:
    """Fake torch.cuda backend recording every call in order."""

    def __init__(self, *, available=True, total_mib=8192,
                 set_fraction_error=None, reserved_mib=10.0,
                 allocated_mib=5.0, peak_reserved_mib=20.0,
                 peak_allocated_mib=15.0, telemetry_error=None):
        self.calls = []
        self._available = available
        self._total_mib = total_mib
        self._set_fraction_error = set_fraction_error
        self._reserved_mib = reserved_mib
        self._allocated_mib = allocated_mib
        self._peak_reserved_mib = peak_reserved_mib
        self._peak_allocated_mib = peak_allocated_mib
        self._telemetry_error = telemetry_error

    def is_available(self):
        self.calls.append("is_available")
        return self._available

    def get_device_properties(self, device):
        self.calls.append("get_device_properties")
        return type("P", (), {"total_memory": self._total_mib * 1024 * 1024})()

    def set_per_process_memory_fraction(self, fraction, device):
        self.calls.append(("set_per_process_memory_fraction", fraction,
                           str(device)))
        if self._set_fraction_error is not None:
            raise self._set_fraction_error

    def reset_peak_memory_stats(self, device):
        self.calls.append("reset_peak_memory_stats")

    def memory_reserved(self, device):
        self.calls.append("memory_reserved")
        if self._telemetry_error is not None:
            raise self._telemetry_error
        return int(self._reserved_mib * 1024 * 1024)

    def memory_allocated(self, device):
        self.calls.append("memory_allocated")
        if self._telemetry_error is not None:
            raise self._telemetry_error
        return int(self._allocated_mib * 1024 * 1024)

    def max_memory_reserved(self, device):
        self.calls.append("max_memory_reserved")
        if self._telemetry_error is not None:
            raise self._telemetry_error
        return int(self._peak_reserved_mib * 1024 * 1024)

    def max_memory_allocated(self, device):
        self.calls.append("max_memory_allocated")
        if self._telemetry_error is not None:
            raise self._telemetry_error
        return int(self._peak_allocated_mib * 1024 * 1024)


@requires_torch
def test_r2_fake_allocator_limit_installed_with_correct_fraction():
    import torch
    lr = _lr()
    fake = _FakeCuda(total_mib=8192)
    record = lr.install_vram_limit(1024.0, torch.device("cuda:0"),
                                   torch_cuda=fake)
    assert record["status"] == "installed"
    assert record["enforced"] is True
    expected_fraction = (1024.0 * 1024 * 1024) / (8192 * 1024 * 1024)
    set_calls = [c for c in fake.calls
                 if isinstance(c, tuple)
                 and c[0] == "set_per_process_memory_fraction"]
    assert len(set_calls) == 1
    assert set_calls[0][1] == pytest.approx(expected_fraction)
    # OWN-allocator semantics — never total physical VRAM.
    assert "OWN-process" in record["semantics"]
    assert "NOT total physical VRAM" in record["semantics"]
    assert record["installed_before_allocations"] is True
    assert record["cap_mib"] == 1024.0


@requires_torch
def test_r2_limit_installation_precedes_model_and_tensor_work(tmp_path):
    """Ordering lock: the stage installs the VRAM limit BEFORE the source
    load (and therefore before ANY model/tensor work). A source sentinel
    proves the install already happened when the load is reached."""
    lr = _lr()
    events = []
    real_install = lr.install_vram_limit

    def _spy_install(*args, **kwargs):
        events.append("vram_install")
        return real_install(*args, **kwargs)

    def _source_provider():
        events.append("source_load")
        raise RuntimeError("sentinel: source load reached")

    import pytest as _pytest
    mp = _pytest.MonkeyPatch()
    try:
        mp.setattr(lr, "install_vram_limit", _spy_install)
        with _pytest.raises(RuntimeError, match="sentinel"):
            lr.run_input_stage(
                source_provider=_source_provider,
                array_cache_dir="/nonexistent-cache",
                output_dir=str(tmp_path / "r2-order-out"),
                device="cpu", seed=0, max_vram_mib=512.0)
    finally:
        mp.undo()
    assert events[:2] == ["vram_install", "source_load"]


@requires_torch
def test_r2_install_failures_fail_closed_before_stage_work():
    import torch
    lr = _lr()
    # Wrong/unavailable device: cuda requested but not available.
    fake = _FakeCuda(available=False)
    with pytest.raises(lr.LearningReadinessError, match="fail-closed"):
        lr.install_vram_limit(1024.0, torch.device("cuda:0"),
                              torch_cuda=fake)
    # Installation error propagates as fail-closed (no warn-and-continue).
    fake = _FakeCuda(set_fraction_error=OSError("install denied"))
    with pytest.raises(lr.LearningReadinessError,
                       match="failing closed BEFORE any stage"):
        lr.install_vram_limit(1024.0, torch.device("cuda:0"),
                              torch_cuda=fake)
    # Telemetry (counter readback) error after install also fails closed.
    fake = _FakeCuda(telemetry_error=RuntimeError("counters unreadable"))
    with pytest.raises(lr.LearningReadinessError):
        lr.install_vram_limit(1024.0, torch.device("cuda:0"),
                              torch_cuda=fake)
    # Missing cap on cuda: the limit is NOT installable => fail closed.
    fake = _FakeCuda()
    with pytest.raises(lr.LearningReadinessError):
        lr.install_vram_limit(None, torch.device("cuda:0"),
                              torch_cuda=fake)
    # A cap ABOVE the device total cannot be expressed => fail closed
    # (no silently raised limit).
    fake = _FakeCuda(total_mib=512)
    with pytest.raises(lr.LearningReadinessError):
        lr.install_vram_limit(1024.0, torch.device("cuda:0"),
                              torch_cuda=fake)


@requires_torch
def test_r2_cpu_is_honest_not_applicable_never_a_measured_zero():
    import torch
    lr = _lr()
    fake = _FakeCuda()
    record = lr.install_vram_limit(4096.0, torch.device("cpu"),
                                   torch_cuda=fake)
    assert record["status"] == "not_applicable"
    assert record["enforced"] is False
    assert "not_applicable" in record["reason"]
    # The fake allocator was NEVER touched on cpu, and no measurement is
    # claimed (no fabricated 0.0 MiB observation anywhere).
    assert fake.calls == []
    assert "vram_observed" not in record
    for key in ("allocated_mib", "reserved_mib", "peak_allocated_mib",
                "peak_reserved_mib", "observed_peaks_mib"):
        assert key not in record
    # Boundary checks on a not-installed record are explicit no-ops.
    snapshot = lr.check_vram_boundary(record, torch.device("cpu"),
                                      torch_cuda=fake)
    assert snapshot["status"] == "not_applicable_or_not_installed"
    assert fake.calls == []


@requires_torch
def test_r2_boundary_check_cap_hit_and_telemetry_failure():
    import torch
    lr = _lr()
    record = {"status": "installed", "cap_mib": 100.0,
              "resolved_device": "cuda:0"}
    # Below the cap: honest snapshot with allocated/reserved/peaks
    # reported SEPARATELY.
    fake = _FakeCuda(reserved_mib=50.0, allocated_mib=40.0,
                     peak_reserved_mib=80.0, peak_allocated_mib=60.0)
    snapshot = lr.check_vram_boundary(record, torch.device("cuda:0"),
                                      torch_cuda=fake)
    assert snapshot["status"] == "ok"
    assert snapshot["allocated_mib"] == 40.0
    assert snapshot["reserved_mib"] == 50.0
    assert snapshot["peak_allocated_mib"] == 60.0
    assert snapshot["peak_reserved_mib"] == 80.0
    assert snapshot["cap_mib"] == 100.0
    # Own counters ABOVE the cap: a distinct CapAbortError (cap hit).
    fake = _FakeCuda(reserved_mib=150.0)
    with pytest.raises(lr.CapAbortError, match="cap hit"):
        lr.check_vram_boundary(record, torch.device("cuda:0"),
                               torch_cuda=fake)
    # Telemetry failure: fail-closed technical error, NOT a cap hit.
    fake = _FakeCuda(telemetry_error=RuntimeError("counters gone"))
    with pytest.raises(lr.LearningReadinessError,
                       match="telemetry"):
        lr.check_vram_boundary(record, torch.device("cuda:0"),
                               torch_cuda=fake)


@requires_torch
def test_r2_worker_cap_abort_exit_nonzero_without_success_seal(tmp_path):
    """A cap hit ends the job with its OWN non-zero exit code (3) and no
    success seal — it is not labelled as a generic failure nor sealed."""
    mod = _script_module()
    lr = _lr()
    source = tmp_path / "source"
    source.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "manifest.json").write_text("{}", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    args = mod._build_parser().parse_args([
        "--stage", "input", "--source-run", str(source),
        "--array-cache-dir", str(cache), "--output-dir", str(out),
        "--device", "cpu", "--seed", "0",
        "--max-wall-seconds", "10", "--max-rss-mib", "512",
        "--max-vram-mib", "512", "--max-output-bytes", "1048576",
        "--_internal-worker"])

    import pytest as _pytest
    mp = _pytest.MonkeyPatch()
    try:
        def _cap_stage(**kwargs):
            raise lr.CapAbortError(
                "OWN torch GPU allocator cap hit: reserved 5000.0 MiB > "
                "cap 512.0 MiB")

        mp.setattr(lr, "run_input_stage", _cap_stage)
        exit_code = mod._run_worker(args)
    finally:
        mp.undo()
    assert exit_code == lr.EXIT_CODE_ABORTED == 3
    assert exit_code != 0
    # No success seal was written by the worker path.
    assert not (out / "learning_readiness.json").exists() or \
        json.loads((out / "learning_readiness.json").read_text()) \
        .get("learning_readiness_passed") is not True


@requires_torch
@requires_cuda
def test_r2_real_gpu_install_smoke_skips_without_device():
    """GPU smoke: SKIPS cleanly where no CUDA device exists (a skip is
    NOT GPU acceptance). On a real device the limit installs and the
    boundary snapshot reads honest own-allocator counters."""
    import torch
    lr = _lr()
    record = lr.install_vram_limit(1024.0, torch.device("cuda"))
    assert record["status"] == "installed"
    snapshot = lr.check_vram_boundary(record, torch.device("cuda"))
    assert snapshot["status"] in ("ok",)
    assert snapshot["reserved_mib"] >= 0.0


# --------------------------------------------------------------------------
# R3 — final parent report REALLY and fail-closed persisted
# --------------------------------------------------------------------------

def _valid_child_report(stage="input", *, passed=None, inconclusive=False):
    lr = _lr()
    measurements = {"identities": {
        "source_identity": {"candles_sha256": "sha256:a"},
        "cache_identity": "sha256:cache",
        "normalization_identity": "sha256:norm",
    }}
    if stage == "input":
        measurements["image_probe_coverage"] = {
            "expected": 16, "geometric_probes_counted": 16,
            "complete": True}
    else:
        measurements["fits"] = [
            {"label": "real_tiny_set", "synthetic": False,
             "criterion": {"met": True}},
            {"label": "synthetic_control_numeric", "synthetic": True,
             "criterion": {"met": True}},
            {"label": "synthetic_control_image", "synthetic": True,
             "criterion": {"met": True}},
        ]
    return {
        "format": lr.REPORT_FORMAT,
        "stage": stage,
        "arm": "candles+ema50",
        "seed": 0,
        "spec_signature": lr.input_signature(
            lr.validate_spec(lr.ARM_CANDLES_EMA50)),
        "device": "cpu",
        "execution_status": "completed",
        "status": "completed",
        "exit_code": 0,
        "learning_readiness_passed": passed,
        "inconclusive": inconclusive,
        "ema_ablation_auto_unlock": False,
        "measurements": measurements,
        "resources": {},
        "completed_work": ["smoke"],
    }


_CHILD_WRITER = (
    "import sys, json, pathlib;"
    " out = pathlib.Path(sys.argv[1]);"
    " report = json.loads(sys.argv[2]);"
    " (out / 'learning_readiness.json').write_text"
    " (json.dumps(report, indent=2, sort_keys=True));"
    " print('child done')")


@requires_torch
def test_r3_successful_child_final_report_persisted_and_readback_matches(
        tmp_path):
    """Real subprocess child + REAL on-disk readback: the persisted final
    parent report carries the same mandatory fields as the returned
    completion, and the child report is explicitly preliminary."""
    mod = _script_module()
    out = tmp_path / "sup-out"
    out.mkdir()
    child_report = _valid_child_report("input")
    command = [sys.executable, "-c", _CHILD_WRITER, str(out),
               json.dumps(child_report)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=60.0,
        max_rss_mib=1024.0, max_vram_mib=512.0,
        max_output_bytes=10 * 1024 * 1024,
        source_run=str(tmp_path / "source"),
        spec_signature=child_report["spec_signature"],
        device="cpu")
    assert exit_code == 0
    assert sealed["execution_status"] == "completed"
    assert sealed["exit_code"] == 0
    assert sealed["learning_readiness_passed"] is None  # A verdict stays null
    assert sealed["ema_ablation_auto_unlock"] is False
    # The FINAL versioned parent report is on disk.
    final_path = out / "learning_readiness.parent_final.json"
    assert final_path.is_file()
    disk = json.loads(final_path.read_text(encoding="utf-8"))
    assert disk["format"] == sealed["format"]
    assert disk["parent_final"] is True
    assert disk["stage"] == sealed["stage"] == "input"
    assert disk["execution_status"] == sealed["execution_status"]
    assert disk["exit_code"] == sealed["exit_code"] == 0
    assert disk["ema_ablation_auto_unlock"] is False
    assert isinstance(disk["finalization"]["child_pid"], int)
    assert disk["finalization"]["work_completed"] is True
    assert disk["finalization"]["child_report_state"] == "sealed"
    assert disk["finalization_verified"]["on_disk_readback_matches"] is True
    # The child report is embedded as a PRELIMINARY measurement.
    assert disk["child_report"]["stage"] == "input"
    assert "PRELIMINARY" in disk["child_report_note"]
    # The child's own file survives as preliminary (not replaced by the
    # final artifact).
    assert (out / "learning_readiness.json").is_file()
    # Identity binding carried into the final report.
    assert disk["identities"]["source_run"] == str(tmp_path / "source")
    assert disk["identities"]["cache_identity"] == "sha256:cache"


@requires_torch
def test_r3_prior_worker_completed_report_survives_but_is_not_final(tmp_path):
    """An OLD worker ``completed`` report survives on disk, but when the
    supervised child FAILS the final parent report is ``failed`` — the old
    report can never masquerade as the final completion."""
    mod = _script_module()
    out = tmp_path / "sup-old"
    out.mkdir()
    stale = _valid_child_report("input")
    stale_path = out / "learning_readiness.json"
    stale_path.write_text(json.dumps(stale), encoding="utf-8")
    before = stale_path.read_text(encoding="utf-8")
    # Child fails (exit 2) and writes nothing.
    command = [sys.executable, "-c",
               "import sys; sys.exit(2)"]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=60.0,
        max_rss_mib=1024.0, max_output_bytes=10 * 1024 * 1024)
    assert exit_code != 0
    assert sealed["execution_status"] == "failed"
    assert sealed["learning_readiness_passed"] is not True
    assert sealed["ema_ablation_auto_unlock"] is False
    # The stale worker report SURVIVES unchanged on disk ...
    assert stale_path.read_text(encoding="utf-8") == before
    # ... but the FINAL parent report is a distinct, failing artifact.
    disk = json.loads(
        (out / "learning_readiness.parent_final.json").read_text())
    assert disk["execution_status"] == "failed"
    assert disk["finalization"]["work_completed"] is False
    assert disk["finalization"]["child_report_state"] == "provisional"


@requires_torch
def test_r3_kill_leaves_partial_evidence_and_aborted_final(tmp_path):
    mod = _script_module()
    out = tmp_path / "sup-kill"
    out.mkdir()
    counter = tmp_path / "runs.txt"
    child_code = (
        "import sys, time, pathlib;"
        " out = pathlib.Path(sys.argv[1]);"
        " counter = pathlib.Path(sys.argv[2]);"
        " counter.write_text((counter.read_text() if counter.exists() else '') + 'x');"
        " (out / 'learning_readiness.partial.json').write_text"
        " ('{\"execution_status\": \"pending\", \"marker\": 7}');"
        " time.sleep(30)")
    command = [sys.executable, "-c", child_code, str(out), str(counter)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=1.0,
        max_rss_mib=1024.0, max_output_bytes=10 * 1024 * 1024)
    assert exit_code == 3
    assert sealed["execution_status"] == "aborted"
    assert sealed["supervision"]["child_killed"] is True
    assert sealed["learning_readiness_passed"] is not True
    # Partial evidence survived the kill ...
    partial = json.loads((out / "learning_readiness.partial.json").read_text())
    assert partial["marker"] == 7
    # ... the child ran EXACTLY ONCE (no auto-retries) ...
    assert counter.read_text() == "x"
    # ... and the FINAL parent report is aborted, never a success seal.
    disk = json.loads(
        (out / "learning_readiness.parent_final.json").read_text())
    assert disk["execution_status"] == "aborted"
    assert disk["exit_code"] == 3
    assert disk["finalization"]["work_completed"] is False
    assert disk["finalization"]["child_report_state"] == "absent"
    assert disk["ema_ablation_auto_unlock"] is False


@requires_torch
def test_r3_missing_or_corrupt_child_report_yields_nonzero(tmp_path):
    mod = _script_module()
    out = tmp_path / "sup-corrupt"
    out.mkdir()
    (out / "learning_readiness.json").write_text("{not json",
                                                 encoding="utf-8")
    command = [sys.executable, "-c", "raise SystemExit(0)"]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=60.0,
        max_rss_mib=1024.0, max_output_bytes=10 * 1024 * 1024)
    # Child exited 0 but produced NO usable report => no success seal.
    assert exit_code != 0
    assert sealed["execution_status"] == "failed"
    assert sealed["learning_readiness_passed"] is not True
    disk = json.loads(
        (out / "learning_readiness.parent_final.json").read_text())
    assert disk["execution_status"] == "failed"


@requires_torch
def test_r3_mandatory_persistence_errors_force_nonzero_exit(tmp_path,
                                                            monkeypatch):
    """Write/rename failure and final-validation mismatch are NOT
    best-effort swallowed: they force a NON-ZERO exit even though the
    child completed successfully."""
    mod = _script_module()
    child_report = _valid_child_report("input")

    def _run(monkey_target, monkey_replacement):
        out = tmp_path / f"sup-{monkey_target}"
        out.mkdir()
        command = [sys.executable, "-c", _CHILD_WRITER, str(out),
                   json.dumps(child_report)]
        monkeypatch.setattr(mod, monkey_target, monkey_replacement)
        return mod.supervise_stage_command(
            command, output_dir=str(out), max_wall_seconds=60.0,
            max_rss_mib=1024.0, max_output_bytes=10 * 1024 * 1024)

    # (1) atomic write/rename fails with OSError.
    def _boom_write(*args, **kwargs):
        raise OSError("disk on fire")

    sealed, exit_code = _run("_write_report_atomic", _boom_write)
    assert exit_code != 0
    assert sealed["execution_status"] == "failed"
    assert "persistence failed" in sealed["reason"]
    assert sealed["learning_readiness_passed"] is not True

    # (2) on-disk readback verification fails.
    def _never_verified(*args, **kwargs):
        return False

    sealed, exit_code = _run("_verify_final_readback", _never_verified)
    assert exit_code != 0
    assert sealed["execution_status"] == "failed"
    assert sealed["learning_readiness_passed"] is not True


@requires_torch
def test_r3_output_budget_abort_persists_failed_final_and_keeps_evidence(
        tmp_path):
    mod = _script_module()
    out = tmp_path / "sup-budget"
    out.mkdir()
    child_code = (
        "import sys, time, pathlib;"
        " out = pathlib.Path(sys.argv[1]);"
        " (out / 'big.bin').write_bytes(b'x' * 4096); time.sleep(0.3)")
    command = [sys.executable, "-c", child_code, str(out)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=30.0,
        max_rss_mib=1024.0, max_output_bytes=64)
    assert exit_code != 0
    assert sealed["execution_status"] in ("aborted", "failed")
    assert "budget" in json.dumps(sealed).lower()
    assert (out / "big.bin").is_file()  # partial evidence kept
    assert sealed["learning_readiness_passed"] is not True
    disk = json.loads(
        (out / "learning_readiness.parent_final.json").read_text())
    assert disk["execution_status"] in ("aborted", "failed")
    assert disk["exit_code"] != 0


@requires_torch
def test_r3_no_fabricated_peaks_missing_measurements_explicit(tmp_path):
    """A child with EMPTY resources yields a final report whose caps are
    configured values but whose observed VRAM measurements are explicitly
    missing — a cap is NEVER turned into a fabricated measured peak."""
    mod = _script_module()
    out = tmp_path / "sup-nores"
    out.mkdir()
    child_report = _valid_child_report("input")
    child_report["resources"] = {}
    command = [sys.executable, "-c", _CHILD_WRITER, str(out),
               json.dumps(child_report)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=60.0,
        max_rss_mib=1024.0, max_vram_mib=4096.0,
        max_output_bytes=10 * 1024 * 1024)
    assert exit_code == 0
    resources = sealed["resources"]
    observed = resources["observed"]
    assert observed["vram_limit_record"] is None
    assert observed["vram_observed_snapshot"] is None
    assert "vram_limit_record" in resources["missing_measurements"]
    # Configured caps are kept SEPARATELY from observed values.
    assert resources["configured_caps"]["max_vram_mib"] == 4096.0
    # No measured peak anywhere equals the cap by fabrication.
    body = json.dumps(observed)
    assert "4096" not in body
    assert sealed["caps"]["max_vram_mib"] == 4096.0


@requires_torch
def test_r3_script_constants_match_module(tmp_path):
    """Drift lock: the script's pinned constants match the harness module."""
    mod = _script_module()
    lr = _lr()
    assert mod.lr_EXIT_ABORTED == lr.EXIT_CODE_ABORTED
    assert mod.lr_PARENT_FINAL_FORMAT == lr.PARENT_FINAL_FORMAT


# --------------------------------------------------------------------------
# R4 — C admission requires BOTH a final A proof AND an acceptable B proof
# --------------------------------------------------------------------------

def _write_parent_proof(directory, stage, *, spec_signature=None,
                       cache_identity="sha256:cache", **overrides):
    """Write a VALID final parent proof for ``stage``; ``overrides`` mutate
    individual fields to build the negative cases."""
    lr = _lr()
    spec_signature = spec_signature or lr.input_signature(
        lr.validate_spec(lr.ARM_CANDLES_EMA50))
    child = _valid_child_report(stage,
                                passed=(True if stage == "tiny-fit" else None))
    proof = {
        "format": lr.PARENT_FINAL_FORMAT,
        "parent_final": True,
        "stage": stage,
        "arm": "candles+ema50",
        "seed": 0,
        "spec_signature": spec_signature,
        "device": "cpu",
        "execution_status": "completed",
        "exit_code": 0,
        "learning_readiness_passed": child["learning_readiness_passed"],
        "inconclusive": False,
        "ema_ablation_auto_unlock": False,
        "finalization": {
            "child_pid": 4242,
            "child_killed": False,
            "work_completed": True,
            "child_report_state": "sealed",
            "auto_retries": 0,
        },
        "finalization_verified": {"on_disk_readback_matches": True},
        "resources": {
            "configured_caps": {"max_vram_mib": 4096.0},
            "observed": {"output_bytes_captured": 100,
                         "vram_limit_record": None,
                         "vram_observed_snapshot": None},
            "missing_measurements": ["vram_limit_record"],
        },
        "identities": {
            "source_identity": {"candles_sha256": "sha256:src"},
            "cache_identity": cache_identity,
            "normalization_identity": "sha256:norm",
            "source_run": "/synthetic/source",
        },
        "probe_coverage": {"expected": 16, "geometric_probes_counted": 16,
                           "complete": True},
        "child_report": child,
    }
    for key, value in overrides.items():
        if value is _DELETE:
            proof.pop(key, None)
        elif isinstance(value, dict) and isinstance(proof.get(key), dict):
            proof[key].update(value)
        else:
            proof[key] = value
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "learning_readiness.parent_final.json"
    path.write_text(json.dumps(proof, indent=2, sort_keys=True),
                    encoding="utf-8")
    return path


_DELETE = object()


def _sentinel_loader(monkeypatch):
    """Put a sentinel at the SOURCE LOADER: any call proves the gate did
    NOT refuse before data work."""
    import market_trader.performance_probe as probe

    calls = []

    def _sentinel(source_run, arm, **kwargs):
        calls.append((str(source_run), arm))
        raise AssertionError("SENTINEL: source loader reached")

    monkeypatch.setattr(probe, "load_source_bundle", _sentinel)
    return calls


def _run_gate(tmp_path, monkeypatch, search_paths, **kwargs):
    lr = _lr()
    out = tmp_path / "gate-out"
    return lr.run_curves_stage(
        source_run=str(tmp_path / "no-source"),
        array_cache_dir=str(tmp_path / "no-cache"),
        output_dir=str(out), device="cpu", seed=0,
        prior_evidence_search_paths=search_paths, **kwargs)


@requires_torch
def test_r4_gate_no_evidence_refuses_before_source_load(tmp_path,
                                                        monkeypatch):
    calls = _sentinel_loader(monkeypatch)
    report = _run_gate(tmp_path, monkeypatch, [])
    assert report["execution_status"] in ("aborted", "failed")
    assert report["learning_readiness_passed"] is not True
    assert report["ema_ablation_auto_unlock"] is False
    assert "gate" in json.dumps(report).lower()
    assert calls == []  # refused BEFORE any source load
    assert (tmp_path / "gate-out" / "learning_readiness.partial.json") \
        .is_file()


@requires_torch
def test_r4_gate_only_a_proof_refuses(tmp_path, monkeypatch):
    calls = _sentinel_loader(monkeypatch)
    _write_parent_proof(tmp_path / "ev-a", "input")
    report = _run_gate(tmp_path, monkeypatch, [str(tmp_path / "ev-a")])
    assert report["execution_status"] in ("aborted", "failed")
    assert report["learning_readiness_passed"] is not True
    assert calls == []


@requires_torch
def test_r4_gate_only_b_proof_refuses(tmp_path, monkeypatch):
    calls = _sentinel_loader(monkeypatch)
    _write_parent_proof(tmp_path / "ev-b", "tiny-fit")
    report = _run_gate(tmp_path, monkeypatch, [str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert calls == []


@requires_torch
def test_r4_gate_a_plus_b_positive_passes_gate_and_stops_at_sentinel(
        tmp_path, monkeypatch):
    """The ONLY positive gate smoke: both valid final proofs pass the
    gate, and execution stops AT the source-loader sentinel — nothing is
    trained, no cache is opened, no curves are run."""
    calls = _sentinel_loader(monkeypatch)
    lr = _lr()
    spec_sig = lr.input_signature(lr.validate_spec(lr.ARM_CANDLES_EMA50))
    _write_parent_proof(tmp_path / "ev-a", "input",
                        spec_signature=spec_sig)
    _write_parent_proof(tmp_path / "ev-b", "tiny-fit",
                        spec_signature=spec_sig)
    # The intended cache manifest binds the proofs' cache identity
    # (manifest JSON read only — NOT a cache open).
    cache = tmp_path / "cache-dir"
    cache.mkdir()
    (cache / "manifest.json").write_text(
        json.dumps({"identity": "sha256:cache"}), encoding="utf-8")
    out = tmp_path / "gate-out"
    with pytest.raises(AssertionError, match="SENTINEL"):
        lr.run_curves_stage(
            source_run=str(tmp_path / "source"),
            array_cache_dir=str(cache), output_dir=str(out),
            device="cpu", seed=0,
            prior_evidence_search_paths=[str(tmp_path / "ev-a"),
                                         str(tmp_path / "ev-b")])
    assert len(calls) == 1  # gate PASSED and reached the source loader
    # No training / machinery artifacts were produced.
    assert not (out / "learning_curves.jsonl").exists()
    assert not (out / "learning_readiness.json").exists()


@requires_torch
def test_r4_gate_b_negative_finding_refuses(tmp_path, monkeypatch):
    calls = _sentinel_loader(monkeypatch)
    lr = _lr()
    spec_sig = lr.input_signature(lr.validate_spec(lr.ARM_CANDLES_EMA50))
    _write_parent_proof(tmp_path / "ev-a", "input",
                        spec_signature=spec_sig)
    b_child = _valid_child_report("tiny-fit", passed=False)
    _write_parent_proof(tmp_path / "ev-b", "tiny-fit",
                        spec_signature=spec_sig, child_report=b_child,
                        learning_readiness_passed=False)
    report = _run_gate(tmp_path, monkeypatch,
                       [str(tmp_path / "ev-a"), str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert "ACCEPTED" in json.dumps(report["gate"]["reasons"]) or \
        "accepted" in json.dumps(report).lower()
    assert calls == []


@requires_torch
def test_r4_gate_b_inconclusive_refuses(tmp_path, monkeypatch):
    calls = _sentinel_loader(monkeypatch)
    lr = _lr()
    spec_sig = lr.input_signature(lr.validate_spec(lr.ARM_CANDLES_EMA50))
    _write_parent_proof(tmp_path / "ev-a", "input",
                        spec_signature=spec_sig)
    _write_parent_proof(tmp_path / "ev-b", "tiny-fit",
                        spec_signature=spec_sig,
                        child_report=_valid_child_report(
                            "tiny-fit", passed=None, inconclusive=True),
                        learning_readiness_passed=None)
    report = _run_gate(tmp_path, monkeypatch,
                       [str(tmp_path / "ev-a"), str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert calls == []


@requires_torch
def test_r4_gate_control_below_original_criterion_refuses(tmp_path,
                                                          monkeypatch):
    """Each synthetic control's OWN criterion.met is checked: one control
    below the ORIGINAL criterion blocks C even when the real tiny-fit and
    the other control pass."""
    calls = _sentinel_loader(monkeypatch)
    lr = _lr()
    spec_sig = lr.input_signature(lr.validate_spec(lr.ARM_CANDLES_EMA50))
    _write_parent_proof(tmp_path / "ev-a", "input",
                        spec_signature=spec_sig)
    child = _valid_child_report("tiny-fit", passed=True)
    child["measurements"]["fits"][2]["criterion"]["met"] = False
    _write_parent_proof(tmp_path / "ev-b", "tiny-fit",
                        spec_signature=spec_sig, child_report=child)
    report = _run_gate(tmp_path, monkeypatch,
                       [str(tmp_path / "ev-a"), str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert "criterion" in json.dumps(report["gate"]["reasons"]).lower()
    assert calls == []


@requires_torch
@pytest.mark.parametrize("mutation", [
    {"arm": "other-arm"},
    {"seed": 1},
    {"spec_signature": "sha256:wrong"},
    {"identities": {"source_identity": {"candles_sha256": "sha256:OTHER"}}},
    {"identities": {"cache_identity": "sha256:wrong-cache"}},
    {"identities": {"normalization_identity": None}},
    {"finalization": {"work_completed": False}},
    {"finalization": {"child_report_state": "provisional"}},
    {"finalization_verified": {"on_disk_readback_matches": False}},
    {"exit_code": True},          # bool is NOT a real integer exit
    {"exit_code": "0"},           # string is NOT a real integer exit
    {"ema_ablation_auto_unlock": True},
    {"child_report": {"format": "wrong", "stage": "input",
                      "execution_status": "completed", "exit_code": 0,
                      "learning_readiness_passed": None,
                      "inconclusive": False,
                      "measurements": {"image_probe_coverage": {
                          "expected": 16, "geometric_probes_counted": 16,
                          "complete": True}}}},
    {"child_report": _DELETE},
    {"resources": _DELETE},
    {"probe_coverage": _DELETE},
])
def test_r4_gate_wrong_or_missing_fields_refuse(tmp_path, monkeypatch,
                                                mutation):
    """Wrong arm/seed/spec/source/cache/stats identity, missing
    finalization, malformed child evidence, bool/string exit codes and
    missing resource/coverage blocks are ALL refused before data work."""
    calls = _sentinel_loader(monkeypatch)
    lr = _lr()
    spec_sig = lr.input_signature(lr.validate_spec(lr.ARM_CANDLES_EMA50))
    overrides = dict(mutation)
    overrides.setdefault("spec_signature", spec_sig)
    _write_parent_proof(tmp_path / "ev-a", "input", **overrides)
    _write_parent_proof(tmp_path / "ev-b", "tiny-fit",
                        spec_signature=spec_sig)
    report = _run_gate(tmp_path, monkeypatch,
                       [str(tmp_path / "ev-a"), str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert report["learning_readiness_passed"] is not True
    assert calls == []  # refusal happened BEFORE any source load


@requires_torch
def test_r4_gate_malformed_partial_stale_and_contradictory_refuse(
        tmp_path, monkeypatch):
    calls = _sentinel_loader(monkeypatch)
    lr = _lr()
    spec_sig = lr.input_signature(lr.validate_spec(lr.ARM_CANDLES_EMA50))
    ev = tmp_path / "ev"
    ev.mkdir()
    # (1) a CORRUPT final-proof file is rejected (not silently ignored).
    _write_parent_proof(ev, "input", spec_signature=spec_sig)
    (ev / "learning_readiness.parent_final.json").write_text("{corrupt",
                                                             encoding="utf-8")
    _write_parent_proof(tmp_path / "ev-b", "tiny-fit",
                        spec_signature=spec_sig)
    report = _run_gate(tmp_path, monkeypatch, [str(ev), str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert calls == []
    # (2) a PARTIAL/child report (wrong format/filename) NEVER counts as
    #     a final proof: A-evidence dir holds only child/partial files.
    partial_dir = tmp_path / "ev-partial"
    partial_dir.mkdir()
    (partial_dir / "learning_readiness.json").write_text(
        json.dumps(_valid_child_report("input")), encoding="utf-8")
    (partial_dir / "learning_readiness.partial.json").write_text(
        json.dumps(_valid_child_report("input")), encoding="utf-8")
    report = _run_gate(tmp_path, monkeypatch,
                       [str(partial_dir), str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert calls == []
    # (3) a lookalike JSON with the CHILD format under the final NAME is
    #     rejected by the format check.
    lookalike = tmp_path / "ev-look"
    lookalike.mkdir()
    (lookalike / "learning_readiness.parent_final.json").write_text(
        json.dumps(_valid_child_report("input")), encoding="utf-8")
    report = _run_gate(tmp_path, monkeypatch,
                       [str(lookalike), str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert calls == []
    # (4) CONTRADICTORY final proofs for the same stage (one completed,
    #     one failed) are refused — failure evidence is never masked.
    contra = tmp_path / "ev-contra"
    contra.mkdir()
    _write_parent_proof(contra, "input", spec_signature=spec_sig)
    failed_proof = json.loads(
        (contra / "learning_readiness.parent_final.json").read_text())
    failed_proof["execution_status"] = "failed"
    failed_proof["exit_code"] = 2
    failed_proof["finalization"]["work_completed"] = False
    (contra / "nested").mkdir()
    (contra / "nested" / "learning_readiness.parent_final.json").write_text(
        json.dumps(failed_proof), encoding="utf-8")
    report = _run_gate(tmp_path, monkeypatch,
                       [str(contra), str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert calls == []
    # (5) two DISTINCT completed final proofs for one stage => ambiguous,
    #     refused.
    amb = tmp_path / "ev-amb"
    _write_parent_proof(amb / "run1", "input", spec_signature=spec_sig)
    _write_parent_proof(amb / "run2", "input", spec_signature=spec_sig,
                        identities={"source_run": "/other/source"})
    report = _run_gate(tmp_path, monkeypatch, [str(amb),
                                               str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert calls == []


@requires_torch
def test_r4_gate_pre_existing_terminal_failure_not_masked(tmp_path,
                                                          monkeypatch):
    """A pre-existing TERMINAL FAILURE inside the embedded child evidence
    (failed stage report) blocks C even when the parent wrapper looks
    completed."""
    calls = _sentinel_loader(monkeypatch)
    lr = _lr()
    spec_sig = lr.input_signature(lr.validate_spec(lr.ARM_CANDLES_EMA50))
    failed_child = _valid_child_report("input")
    failed_child["execution_status"] = "failed"
    failed_child["exit_code"] = 2
    _write_parent_proof(tmp_path / "ev-a", "input",
                        spec_signature=spec_sig, child_report=failed_child)
    _write_parent_proof(tmp_path / "ev-b", "tiny-fit",
                        spec_signature=spec_sig)
    report = _run_gate(tmp_path, monkeypatch,
                       [str(tmp_path / "ev-a"), str(tmp_path / "ev-b")])
    assert report["execution_status"] in ("aborted", "failed")
    assert calls == []


@requires_torch
def test_r4_gate_cli_worker_raise_path_refuses_with_partial(tmp_path,
                                                            monkeypatch):
    """The CLI worker path (on_gate='raise') refuses with a LearningReadinessError
    and a partial report — the same fail-closed contract as the report path."""
    calls = _sentinel_loader(monkeypatch)
    lr = _lr()
    out = tmp_path / "raise-out"
    with pytest.raises(lr.LearningReadinessError) as excinfo:
        lr.run_curves_stage(source_run=str(tmp_path / "no-source"),
                            array_cache_dir=str(tmp_path / "no-cache"),
                            output_dir=str(out), device="cpu", seed=0,
                            prior_evidence_search_paths=[],
                            on_gate="raise")
    assert "gate" in str(excinfo.value).lower() or \
        "evidence" in str(excinfo.value).lower()
    assert (out / "learning_readiness.partial.json").is_file()
    assert calls == []