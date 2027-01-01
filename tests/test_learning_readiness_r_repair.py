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
* R-S1 — GPU-report schema producer<->consumer: ONE binding parent path
  ``resources.observed.vram_limit_record`` (+ measurement
  ``resources.observed.vram_observed_snapshot``); the child path
  ``child_report.resources.vram_limit`` stays a separate preliminary
  scope. A CUDA-shaped synthetic child record (REAL installer + FAKE
  allocator => JSON metadata only, NO GPU allocation) run through the
  ACTUAL builder -> ACTUAL persistence/readback -> ACTUAL validator must
  be accepted; missing record / non-installed limiter / wrong device /
  contradictory cap / missing measurement are refused; cpu stays honest
  N/A. The positive A+B gate smoke stops at the intercepted source-loader
  sentinel and trains nothing.
* R-S2 — the final readback verifies the FULL binding JSON content
  (not a thin header whitelist): every single-field mutation of a saved
  completion (resource value, cap, each identity group, child
  measurement, coverage, verdict, terminal status, final-verification
  fields, added/removed mandatory field, bool/int swap, null-vs-missing)
  is refused, while unchanged real write/readback and presentation-only
  JSON formatting still verify. A real fake-child subprocess through the
  PUBLIC supervisor persistence path proves the wiring end to end.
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


# --------------------------------------------------------------------------
# LEARN-1R-S1 — GPU-report schema: ONE binding parent path producer<->consumer
# --------------------------------------------------------------------------
# The parent builder stores the child-reported installed limiter under
# ``resources.observed.vram_limit_record`` (+ measurement
# ``resources.observed.vram_observed_snapshot``). The consumer (the curves
# gate) MUST read that SAME binding path. The child path
# ``child_report.resources.vram_limit`` is a separate preliminary scope and is
# never mixed into the parent-schema check. No shadow path, no None-as-success.

def _fake_installed_vram(lr, cap_mib=4096.0):
    """REAL installer + REAL boundary check against the FAKE allocator.

    Produces a genuine CUDA-shaped ``vram_limit`` record (status installed,
    enforced True, OWN-process semantics) and a genuine observed snapshot
    (allocated/reserved + peaks). This is JSON metadata ONLY — no GPU is
    allocated and no real device is touched, so it is safe on the CPU host.
    """
    import torch
    fake = _FakeCuda(total_mib=8192)
    record = lr.install_vram_limit(cap_mib, torch.device("cuda:0"),
                                   torch_cuda=fake)
    snapshot = lr.check_vram_boundary(record, torch.device("cuda:0"),
                                      torch_cuda=fake)
    return record, snapshot


def _cuda_child_report(lr, stage="input", cap_mib=4096.0):
    """A valid synthetic child report, CUDA-shaped (device cuda:0) with a
    REAL installed limiter record + REAL observed snapshot in its OWN
    preliminary ``resources.vram_limit`` / ``resources.vram_observed`` scope."""
    child = _valid_child_report(stage,
                                passed=(True if stage == "tiny-fit" else None))
    child["device"] = "cuda:0"
    record, snapshot = _fake_installed_vram(lr, cap_mib)
    child["resources"] = {"vram_limit": record, "vram_observed": snapshot}
    return child


def _completed_result(pid=4242):
    return {"status": "completed", "exit_code": 0, "pid": pid,
            "child_killed": False,
            "started_utc": "2027-01-01T00:00:00+00:00",
            "finished_utc": "2027-01-01T00:00:01+00:00", "reason": None}


def _build_parent_final_body(mod, lr, child, *, device, cap_mib=4096.0,
                             spec_signature=None,
                             source_run="/synthetic/source"):
    """Run the ACTUAL parent builder over a synthetic child + result. Returns
    the parent-final dict (plus the on-disk verification marker the supervisor
    would stamp). No GPU, no source load — pure JSON metadata."""
    spec_signature = spec_signature or lr.input_signature(
        lr.validate_spec(lr.ARM_CANDLES_EMA50))
    body = mod._build_parent_final(
        child, _completed_result(), output_dir="/synthetic/out",
        max_wall_seconds=60.0, max_rss_mib=1024.0, max_vram_mib=cap_mib,
        max_output_bytes=10 * 1024 * 1024, output_bytes=100,
        source_run=source_run, spec_signature=spec_signature,
        arm="candles+ema50", seed=0, device=device, supervisor_pid=4321)
    body["finalization_verified"] = {
        "on_disk_readback_matches": True,
        "verified_path": "/synthetic/out/learning_readiness.parent_final.json",
        "verified_utc": "2027-01-01T00:00:02+00:00"}
    return body


def _validate_proof(lr, body, *, stage):
    return lr._validate_final_parent_proof(
        body, expected_stage=stage,
        expected_spec_signature=lr.input_signature(
            lr.validate_spec(lr.ARM_CANDLES_EMA50)),
        expected_seed=0, expected_arm="candles+ema50")


@requires_torch
def test_s1_builder_writes_single_binding_parent_path():
    """SCHEMA LOCK (producer side): the ACTUAL builder stores the limiter
    under ``resources.observed.vram_limit_record`` +
    ``resources.observed.vram_observed_snapshot`` and does NOT create a second
    top-level ``resources.vram_limit`` shadow path."""
    mod = _script_module()
    lr = _lr()
    child = _cuda_child_report(lr, "input")
    body = _build_parent_final_body(mod, lr, child, device="cuda:0")
    observed = body["resources"]["observed"]
    assert isinstance(observed["vram_limit_record"], dict)
    assert observed["vram_limit_record"]["status"] == "installed"
    assert isinstance(observed["vram_observed_snapshot"], dict)
    assert observed["vram_observed_snapshot"]["status"] == "ok"
    # no shadow path: the builder must not duplicate the limiter at the top
    # level of ``resources`` (the child keeps its own preliminary scope).
    assert "vram_limit" not in body["resources"]
    # the child's preliminary scope is preserved verbatim inside child_report
    assert body["child_report"]["resources"]["vram_limit"]["status"] == \
        "installed"


@requires_torch
def test_s1_producer_consumer_cuda_roundtrip_accepted(tmp_path):
    """RED->GREEN producer<->consumer: a CUDA-shaped synthetic child record is
    run through the ACTUAL builder -> ACTUAL final persistence/readback ->
    ACTUAL validator. On the CPU host this is JSON metadata only (no GPU
    allocation). The builder-produced completion MUST be accepted (the S1 bug
    rejected it as a 'missing GPU limiter')."""
    mod = _script_module()
    lr = _lr()
    out = tmp_path / "s1-roundtrip"
    out.mkdir()
    child = _cuda_child_report(lr, "input")
    command = [sys.executable, "-c", _CHILD_WRITER, str(out),
               json.dumps(child)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=60.0,
        max_rss_mib=1024.0, max_vram_mib=4096.0,
        max_output_bytes=10 * 1024 * 1024,
        source_run=str(tmp_path / "source"),
        spec_signature=child["spec_signature"], device="cuda:0")
    assert exit_code == 0
    assert sealed["execution_status"] == "completed"
    disk = json.loads(
        (out / "learning_readiness.parent_final.json").read_text())
    # the binding parent path is populated by the real builder ...
    assert disk["resources"]["observed"]["vram_limit_record"]["status"] == \
        "installed"
    # ... and the ACTUAL validator accepts the builder-produced proof.
    assert _validate_proof(lr, disk, stage="input") == []


@requires_torch
def test_s1_validator_accepts_binding_path_rejects_legacy_top_level():
    """The validator reads ONLY the binding ``observed`` path. A cuda proof
    carrying the limiter at the LEGACY/child-style top-level
    ``resources.vram_limit`` but WITHOUT the binding observed path is REFUSED
    (no shadow path, no None-as-success)."""
    lr = _lr()
    mod = _script_module()
    child = _cuda_child_report(lr, "input")
    body = _build_parent_final_body(mod, lr, child, device="cuda:0")
    # baseline: binding path present -> accepted
    assert _validate_proof(lr, body, stage="input") == []
    # move the limiter OFF the binding path to a legacy top-level key and
    # blank the observed binding path -> must be refused.
    tampered = json.loads(json.dumps(body))
    tampered["resources"]["vram_limit"] = tampered["resources"]["observed"][
        "vram_limit_record"]
    tampered["resources"]["observed"]["vram_limit_record"] = None
    problems = _validate_proof(lr, tampered, stage="input")
    assert problems  # refused — the observed binding path is missing


@requires_torch
@pytest.mark.parametrize("defect", [
    "missing_record",
    "not_installed",
    "wrong_device",
    "contradictory_status",
    "contradictory_cap",
    "missing_measurement",
    "measurement_missing_peak",
])
def test_s1_cuda_negative_cases_refused(defect):
    """S1 negative cases: each defect makes the cuda proof NON-acceptable.
    Missing/failed enforcement or a missing required GPU measurement is never
    a full GPU acceptance."""
    mod = _script_module()
    lr = _lr()
    child = _cuda_child_report(lr, "input")
    body = _build_parent_final_body(mod, lr, child, device="cuda:0")
    # The UNMUTATED body must be acceptable — otherwise the refusal below
    # would not be attributable to the single defect under test.
    pristine = json.loads(json.dumps(body))
    assert _validate_proof(lr, pristine, stage="input") == []
    observed = body["resources"]["observed"]
    if defect == "missing_record":
        observed["vram_limit_record"] = None
    elif defect == "not_installed":
        observed["vram_limit_record"]["status"] = "not_applicable"
        observed["vram_limit_record"]["enforced"] = False
    elif defect == "wrong_device":
        observed["vram_limit_record"]["resolved_device"] = "cpu"
        observed["vram_limit_record"]["requested_device"] = "cpu"
    elif defect == "contradictory_status":
        # status installed but enforcement not effective -> contradiction
        observed["vram_limit_record"]["enforced"] = False
    elif defect == "contradictory_cap":
        observed["vram_limit_record"]["cap_mib"] = 1.0  # != configured 4096
    elif defect == "missing_measurement":
        observed["vram_observed_snapshot"] = None
    elif defect == "measurement_missing_peak":
        observed["vram_observed_snapshot"].pop("peak_reserved_mib", None)
    problems = _validate_proof(lr, body, stage="input")
    assert problems, f"defect {defect!r} must be refused"
    # ... and refused FOR THE RIGHT REASON (not a generic catch-all).
    joined = " ".join(problems).lower()
    if defect == "missing_record":
        assert "vram_limit_record" in joined
    elif defect == "not_installed":
        assert "installed" in joined and "enforced" in joined
    elif defect == "wrong_device":
        assert "device" in joined
    elif defect == "contradictory_status":
        assert "enforced" in joined
    elif defect == "contradictory_cap":
        assert "cap" in joined
    elif defect == "missing_measurement":
        assert "vram_observed_snapshot" in joined
    elif defect == "measurement_missing_peak":
        assert "peak_reserved_mib" in joined


@requires_torch
def test_s1_cpu_stays_honest_na_and_rejects_fabricated_install():
    """CPU stays honest N/A: a cpu proof with an honest ``not_applicable``
    limiter record is accepted, but a cpu proof CLAIMING an installed GPU
    limiter is refused (fabricated GPU install)."""
    mod = _script_module()
    lr = _lr()
    import torch
    honest = lr.install_vram_limit(4096.0, torch.device("cpu"))
    assert honest["status"] == "not_applicable"
    child = _valid_child_report("input")
    child["device"] = "cpu"
    child["resources"] = {"vram_limit": honest}
    body = _build_parent_final_body(mod, lr, child, device="cpu")
    assert _validate_proof(lr, body, stage="input") == []
    # a cpu proof that fabricates an installed GPU limiter is refused
    fabricated = json.loads(json.dumps(body))
    fabricated["resources"]["observed"]["vram_limit_record"] = {
        "status": "installed", "enforced": True, "resolved_device": "cuda:0",
        "cap_mib": 4096.0, "semantics": "OWN-process torch GPU caching "
                                        "allocator ONLY"}
    assert _validate_proof(lr, fabricated, stage="input")


@requires_torch
def test_s1_cuda_gate_smoke_reaches_sentinel_never_trains(tmp_path,
                                                          monkeypatch):
    """Positive A+B gate smoke with BUILDER-PRODUCED CUDA proofs: the gate
    must ACCEPT them (reaching the intercepted source-loader sentinel) and
    must never train. On the unfixed validator the cuda proofs are rejected,
    so the sentinel is never reached."""
    calls = _sentinel_loader(monkeypatch)
    mod = _script_module()
    lr = _lr()
    spec_sig = lr.input_signature(lr.validate_spec(lr.ARM_CANDLES_EMA50))
    ev_a = tmp_path / "ev-a"
    ev_b = tmp_path / "ev-b"
    a_child = _cuda_child_report(lr, "input", cap_mib=4096.0)
    a_body = _build_parent_final_body(mod, lr, a_child, device="cuda:0",
                                      spec_signature=spec_sig,
                                      source_run="/synthetic/source")
    b_child = _cuda_child_report(lr, "tiny-fit", cap_mib=4096.0)
    b_body = _build_parent_final_body(mod, lr, b_child, device="cuda:0",
                                      spec_signature=spec_sig,
                                      source_run="/synthetic/source")
    for directory, proof in ((ev_a, a_body), (ev_b, b_body)):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "learning_readiness.parent_final.json").write_text(
            json.dumps(proof, indent=2, sort_keys=True), encoding="utf-8")
    cache = tmp_path / "cache-dir"
    cache.mkdir()
    (cache / "manifest.json").write_text(
        json.dumps({"identity": "sha256:cache"}), encoding="utf-8")
    out = tmp_path / "s1-gate-out"
    with pytest.raises(AssertionError, match="SENTINEL"):
        lr.run_curves_stage(
            source_run=str(tmp_path / "source"),
            array_cache_dir=str(cache), output_dir=str(out),
            device="cpu", seed=0,
            prior_evidence_search_paths=[str(ev_a), str(ev_b)])
    assert len(calls) == 1  # gate PASSED and reached the source loader
    assert not (out / "learning_curves.jsonl").exists()
    assert not (out / "learning_readiness.json").exists()


# --------------------------------------------------------------------------
# LEARN-1R-S2 — final readback verifies the FULL binding JSON content
# --------------------------------------------------------------------------

def _s2_parent_final(mod, lr, *, stage="input", device="cpu",
                     spec_signature=None):
    """A valid synthetic parent-final (cpu, resources empty => honest N/A)
    built by the ACTUAL builder, with all binding fields present."""
    child = _valid_child_report(stage,
                                passed=(True if stage == "tiny-fit" else None))
    child["device"] = device
    spec_signature = spec_signature or lr.input_signature(
        lr.validate_spec(lr.ARM_CANDLES_EMA50))
    body = mod._build_parent_final(
        child, _completed_result(), output_dir="/synthetic/out",
        max_wall_seconds=60.0, max_rss_mib=1024.0, max_vram_mib=4096.0,
        max_output_bytes=10 * 1024 * 1024, output_bytes=100,
        source_run="/synthetic/source", spec_signature=spec_signature,
        arm="candles+ema50", seed=0, device=device, supervisor_pid=4321)
    body["finalization_verified"] = {
        "on_disk_readback_matches": True,
        "verified_path": "/synthetic/out/learning_readiness.parent_final.json",
        "verified_utc": "2027-01-01T00:00:02+00:00"}
    return body


def _faithful_readback(body):
    """Mirror the writer's serialization so the readback is presentation-
    equivalent to what would land on disk."""
    return json.loads(json.dumps(body, indent=2, sort_keys=True, default=str))


@requires_torch
def test_s2_unchanged_readback_verifies():
    """The UNCHANGED real content verifies (guard against over-refusal)."""
    mod = _script_module()
    lr = _lr()
    body = _s2_parent_final(mod, lr)
    readback = _faithful_readback(body)
    assert mod._verify_final_readback(readback, body) is True


@requires_torch
def test_s2_presentation_only_formatting_still_verifies():
    """Key ORDER / whitespace are presentation, NOT semantics: a reordered,
    re-indented copy of the SAME content still verifies."""
    mod = _script_module()
    lr = _lr()
    body = _s2_parent_final(mod, lr)
    # rebuild with keys in a different insertion order + no sorting
    shuffled = json.loads(json.dumps(body))  # deep copy, same content
    reordered = {k: shuffled[k] for k in reversed(list(shuffled.keys()))}
    text = json.dumps(reordered, indent=4)  # different indentation, unsorted
    readback = json.loads(text)
    assert mod._verify_final_readback(readback, body) is True


_S2_MUTATIONS = [
    ("resource_value",
     lambda rb: rb["resources"]["observed"].__setitem__(
         "output_bytes_captured", 999999)),
    ("cap_configured_rss",
     lambda rb: rb["resources"]["configured_caps"].__setitem__(
         "max_rss_mib", 1.0)),
    ("cap_top_level_vram",
     lambda rb: rb["caps"].__setitem__("max_vram_mib", 1.0)),
    ("identity_source",
     lambda rb: rb["identities"]["source_identity"].__setitem__(
         "candles_sha256", "sha256:OTHER")),
    ("identity_cache",
     lambda rb: rb["identities"].__setitem__("cache_identity",
                                             "sha256:wrong-cache")),
    ("identity_normalization",
     lambda rb: rb["identities"].__setitem__("normalization_identity",
                                             "sha256:wrong-norm")),
    ("identity_source_run",
     lambda rb: rb["identities"].__setitem__("source_run", "/other/source")),
    ("child_measurement",
     lambda rb: rb["child_report"]["measurements"]["image_probe_coverage"]
     .__setitem__("geometric_probes_counted", 15)),
    ("probe_coverage",
     lambda rb: rb["probe_coverage"].__setitem__(
         "geometric_probes_counted", 15)),
    ("verdict_passed",
     lambda rb: rb.__setitem__("learning_readiness_passed", True)),
    ("verdict_inconclusive",
     lambda rb: rb.__setitem__("inconclusive", True)),
    ("terminal_status",
     lambda rb: rb.__setitem__("execution_status", "failed")),
    ("final_verification_field",
     lambda rb: rb["finalization_verified"].__setitem__(
         "on_disk_readback_matches", False)),
    ("added_mandatory_field",
     lambda rb: rb.__setitem__("unexpected_extra_field", "x")),
    ("removed_mandatory_field",
     lambda rb: rb.pop("caps")),
    ("bool_int_swap_work_completed",
     lambda rb: rb["finalization"].__setitem__("work_completed", 1)),
    ("bool_int_swap_ema_unlock",
     lambda rb: rb.__setitem__("ema_ablation_auto_unlock", 0)),
    ("null_vs_present_string",
     lambda rb: rb.__setitem__("child_report_note", None)),
    ("spec_signature_wrong",
     lambda rb: rb.__setitem__("spec_signature", "sha256:wrong")),
    ("exit_code_wrong",
     lambda rb: rb.__setitem__("exit_code", 1)),
]


@requires_torch
@pytest.mark.parametrize("name,mutate", _S2_MUTATIONS,
                         ids=[m[0] for m in _S2_MUTATIONS])
def test_s2_single_change_mutation_refused(name, mutate):
    """RED->GREEN: EACH single-field mutation of the saved completion is
    REFUSED by the full binding-content readback (the thin header whitelist
    accepted most of these)."""
    mod = _script_module()
    lr = _lr()
    body = _s2_parent_final(mod, lr)
    readback = _faithful_readback(body)
    mutated = json.loads(json.dumps(readback))  # deep copy
    mutate(mutated)
    assert mod._verify_final_readback(mutated, body) is False, \
        f"mutation {name!r} must be refused"


@requires_torch
def test_s2_real_subprocess_full_readback_via_public_path(tmp_path):
    """A small REAL fake-child subprocess through the PUBLIC supervisor
    persistence path: the saved on-disk completion has the SAME full binding
    content as the returned completion (not just a header whitelist)."""
    mod = _script_module()
    out = tmp_path / "s2-real"
    out.mkdir()
    child = _valid_child_report("input")
    command = [sys.executable, "-c", _CHILD_WRITER, str(out),
               json.dumps(child)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=60.0,
        max_rss_mib=1024.0, max_vram_mib=512.0,
        max_output_bytes=10 * 1024 * 1024,
        source_run=str(tmp_path / "source"),
        spec_signature=child["spec_signature"], device="cpu")
    assert exit_code == 0
    disk = json.loads(
        (out / "learning_readiness.parent_final.json").read_text())
    # full binding content verifies ...
    assert mod._verify_final_readback(disk, sealed) is True
    # ... and saved == returned at the WHOLE-CONTENT level (deep equality),
    # proving the readback is not a thin header check.
    assert json.dumps(disk, sort_keys=True, default=str) == \
        json.dumps(sealed, sort_keys=True, default=str)


@requires_torch
def test_s2_public_path_refuses_tampered_non_whitelist_field(tmp_path,
                                                             monkeypatch):
    """RED->GREEN through the PUBLIC persistence path: a tampered on-disk
    completion whose changed field is OUTSIDE the old thin header whitelist
    forces a NON-ZERO exit (no best-effort success, no fallback)."""
    mod = _script_module()
    out = tmp_path / "s2-tamper"
    out.mkdir()
    child = _valid_child_report("input")
    real_write = mod._write_report_atomic

    def corrupt_write(path, report):
        real_write(path, report)
        body = json.loads(Path(path).read_text())
        # tamper a field the ORIGINAL thin whitelist never inspects
        body["resources"]["configured_caps"]["max_rss_mib"] = 999999.0
        Path(path).write_text(json.dumps(body, sort_keys=True),
                              encoding="utf-8")

    monkeypatch.setattr(mod, "_write_report_atomic", corrupt_write)
    command = [sys.executable, "-c", _CHILD_WRITER, str(out),
               json.dumps(child)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=60.0,
        max_rss_mib=1024.0, max_output_bytes=10 * 1024 * 1024)
    # a tampered on-disk completion MUST force a non-zero exit
    assert exit_code != 0
    assert sealed["execution_status"] == "failed"
    assert sealed["learning_readiness_passed"] is not True
    assert sealed["ema_ablation_auto_unlock"] is False


# --------------------------------------------------------------------------
# A-DEVICE — indexless CUDA device resolution (A-DEVICE-1) + honest
# limiter-status reporting in the parent failure report (A-DEVICE-2)
#
# SYNTHETIC ONLY. The strict fake enforces the REAL installed-torch rule
# that the lenient _FakeCuda never did: torch.cuda.set_per_process_memory_fraction
# resolves its device argument WITHOUT optional=True, so an indexless
# torch.device('cuda') is rejected with
#   ValueError: Expected a torch.device with a specified index or an
#                integer, but got:cuda
# (rule verified against the installed torch source on this host; the same
# rule made the real learn1-input-corrected-20270101 attempt fail closed).
# NO real GPU, no market fit, no OOM stress here — a skip is never GPU
# acceptance and a fake is never a target-replay.
# --------------------------------------------------------------------------

class _StrictFakeCuda(_FakeCuda):
    """Fake cuda backend that ENFORCES the real device-index rule on every
    device-taking API and records each device argument; ``current_device()``
    returns a configurable MOCK index (never a hardware claim)."""

    def __init__(self, *, current_index=0,  # type: ignore[assignment]
                 current_device_error=None,
                 device_count=4, **kwargs):
        super().__init__(**kwargs)
        self._current_index = current_index
        self._current_device_error = current_device_error
        self._device_count = device_count
        self.current_device_calls = 0
        self.device_args = []

    def current_device(self):
        self.current_device_calls += 1
        self.calls.append("current_device")
        if self._current_device_error is not None:
            raise self._current_device_error
        return self._current_index

    def device_count(self):
        self.calls.append("device_count")
        return self._device_count

    def _strict_index_rule(self, api, device):
        # The installed-torch rule (device resolution WITHOUT optional=True):
        # an indexless cuda device is REJECTED exactly like the real API.
        bad = False
        if isinstance(device, str):
            bad = device == "cuda"
        elif getattr(device, "type", None) == "cuda" and \
                getattr(device, "index", None) is None:
            bad = True
        if bad:
            raise ValueError(
                "Expected a torch.device with a specified index or an "
                f"integer, but got:{device}")
        self.device_args.append((api, str(device)))

    def get_device_properties(self, device):
        self._strict_index_rule("get_device_properties", device)
        return super().get_device_properties(device)

    def set_per_process_memory_fraction(self, fraction, device):
        self._strict_index_rule("set_per_process_memory_fraction", device)
        return super().set_per_process_memory_fraction(fraction, device)

    def reset_peak_memory_stats(self, device):
        self._strict_index_rule("reset_peak_memory_stats", device)
        return super().reset_peak_memory_stats(device)

    def memory_reserved(self, device):
        self._strict_index_rule("memory_reserved", device)
        return super().memory_reserved(device)

    def memory_allocated(self, device):
        self._strict_index_rule("memory_allocated", device)
        return super().memory_allocated(device)

    def max_memory_reserved(self, device):
        self._strict_index_rule("max_memory_reserved", device)
        return super().max_memory_reserved(device)

    def max_memory_allocated(self, device):
        self._strict_index_rule("max_memory_allocated", device)
        return super().max_memory_allocated(device)


@requires_torch
def test_ad1_strict_fake_enforces_real_setter_index_rule():
    """Fake sanity lock: the strict fake rejects an indexless cuda device
    with the EXACT installed-torch ValueError (the original failure mode),
    while an indexed device passes the same rule."""
    import torch
    fake = _StrictFakeCuda()
    with pytest.raises(ValueError, match=(
            "Expected a torch.device with a specified index or an "
            "integer, but got:cuda")):
        fake.set_per_process_memory_fraction(0.5, torch.device("cuda"))
    fake.set_per_process_memory_fraction(0.5, torch.device("cuda:0"))
    assert ("set_per_process_memory_fraction", "cuda:0") in fake.device_args


@requires_torch
def test_ad1_indexless_cuda_resolved_to_current_mock_index():
    """A-DEVICE-1 at the REAL helper: with mock current index 2, an
    indexless 'cuda' request must reach the setter (and every further
    device-taking API) as explicit 'cuda:2'; the raw request and the
    resolved device are reported SEPARATELY and honestly."""
    import torch
    lr = _lr()
    fake = _StrictFakeCuda(total_mib=8192, current_index=2)
    record = lr.install_vram_limit(1024.0, torch.device("cuda"),
                                   torch_cuda=fake)
    assert record["status"] == "installed"
    assert record["enforced"] is True
    assert record["requested_device"] == "cuda"
    assert record["resolved_device"] == "cuda:2"
    setter_calls = [c for c in fake.calls
                    if isinstance(c, tuple)
                    and c[0] == "set_per_process_memory_fraction"]
    assert len(setter_calls) == 1
    assert setter_calls[0][2] == "cuda:2"
    # EVERY device-taking API of the INSTALLATION saw the indexed device
    # (consistency lock): properties, setter, peak reset, current counters.
    assert fake.device_args
    assert all(dev == "cuda:2" for _api, dev in fake.device_args)
    apis = {api for api, _dev in fake.device_args}
    assert {"get_device_properties",
            "set_per_process_memory_fraction",
            "reset_peak_memory_stats",
            "memory_reserved", "memory_allocated"} <= apis
    assert fake.current_device_calls == 1
    # The boundary check (peak/current counters) also uses the resolved
    # indexed device consistently.
    snapshot = lr.check_vram_boundary(record, torch.device("cuda"),
                                      torch_cuda=fake)
    assert snapshot["status"] == "ok"
    assert snapshot["device"] == "cuda:2"
    assert all(dev == "cuda:2" for _api, dev in fake.device_args)
    assert {"max_memory_reserved", "max_memory_allocated"} <= \
        {api for api, _dev in fake.device_args}


@requires_torch
def test_ad1_explicit_index_preserved_with_current_index_2():
    """An explicit index (cuda:1) is PRESERVED — never replaced by the
    current mock index 2 — and no GPU resolution is consulted for it."""
    import torch
    lr = _lr()
    fake = _StrictFakeCuda(total_mib=8192, current_index=2)
    record = lr.install_vram_limit(1024.0, torch.device("cuda:1"),
                                   torch_cuda=fake)
    assert record["status"] == "installed"
    assert record["requested_device"] == "cuda:1"
    assert record["resolved_device"] == "cuda:1"
    assert fake.current_device_calls == 0
    assert all(dev == "cuda:1" for _api, dev in fake.device_args)


@requires_torch
def test_ad1_cpu_never_calls_gpu_resolution():
    """The cpu path stays untouched/honest N/A: no backend call at all."""
    import torch
    lr = _lr()
    fake = _StrictFakeCuda(current_index=2)
    record = lr.install_vram_limit(4096.0, torch.device("cpu"),
                                   torch_cuda=fake)
    assert record["status"] == "not_applicable"
    assert record["requested_device"] == "cpu"
    assert record["resolved_device"] == "cpu"
    assert fake.calls == []
    assert fake.current_device_calls == 0
    assert fake.device_args == []


@requires_torch
def test_ad1_current_device_unavailable_or_invalid_fails_closed():
    """A missing/raising/non-int/negative/out-of-range current-device
    resolution FAILS CLOSED before any limiter work — no silent cpu/index-0
    fallback and no device API touched afterwards."""
    import torch
    lr = _lr()
    fake = _StrictFakeCuda(current_device_error=RuntimeError("backend down"))
    with pytest.raises(lr.LearningReadinessError, match="failing closed"):
        lr.install_vram_limit(1024.0, torch.device("cuda"),
                              torch_cuda=fake)
    assert fake.current_device_calls == 1
    assert fake.device_args == []
    for bad in (-1, 4, "2", None, True, 2.5):
        fake = _StrictFakeCuda(current_index=bad)
        with pytest.raises(lr.LearningReadinessError, match="failing closed"):
            lr.install_vram_limit(1024.0, torch.device("cuda"),
                                  torch_cuda=fake)
        assert fake.device_args == []
    # a backend without any current_device() support fails closed too
    class _NoResolution(_FakeCuda):
        pass
    with pytest.raises(lr.LearningReadinessError, match="failing closed"):
        lr.install_vram_limit(1024.0, torch.device("cuda"),
                              torch_cuda=_NoResolution())


@requires_torch
def test_ad1_setter_and_telemetry_errors_fail_closed_after_resolution():
    """The resolution happens FIRST; a REAL setter/telemetry failure on the
    resolved indexed device still fails closed (existing cap semantics
    unchanged, real device-API exceptions not swallowed)."""
    import torch
    lr = _lr()
    fake = _StrictFakeCuda(current_index=2,
                           set_fraction_error=OSError("install denied"))
    with pytest.raises(lr.LearningReadinessError,
                       match="failing closed BEFORE any stage"):
        lr.install_vram_limit(1024.0, torch.device("cuda"),
                              torch_cuda=fake)
    assert ("set_per_process_memory_fraction", "cuda:2") in fake.device_args
    fake = _StrictFakeCuda(current_index=2,
                           telemetry_error=RuntimeError("counters gone"))
    with pytest.raises(lr.LearningReadinessError, match="failing closed"):
        lr.install_vram_limit(1024.0, torch.device("cuda"),
                              torch_cuda=fake)
    assert all(dev == "cuda:2" for _api, dev in fake.device_args)


@requires_torch
def test_ad1_stage_installs_indexed_limit_before_source_work(
        tmp_path, monkeypatch):
    """Public request shape through the ACTUAL stage body: an indexless
    'cuda' request installs the limit as 'cuda:2' (mock current index)
    BEFORE the source/model/tensor work is reached (sentinel). Only the
    host's real-torch availability gate is bypassed here (CPU dev host);
    the stage's own strict resolution must do the indexing."""
    import torch
    lr = _lr()
    fake = _StrictFakeCuda(total_mib=8192, current_index=2)
    monkeypatch.setattr(lr, "_resolve_device_strict",
                        lambda device: torch.device("cuda"))

    def _source_provider():
        raise RuntimeError("sentinel: source load reached")

    with pytest.raises(RuntimeError, match="sentinel"):
        lr.run_input_stage(
            source_provider=_source_provider,
            array_cache_dir="/nonexistent-cache",
            output_dir=str(tmp_path / "ad1-stage-out"),
            device="cuda", seed=0, max_vram_mib=512.0,
            torch_cuda=fake)
    assert fake.current_device_calls >= 1
    setter_calls = [c for c in fake.calls
                    if isinstance(c, tuple)
                    and c[0] == "set_per_process_memory_fraction"]
    assert len(setter_calls) == 1
    assert setter_calls[0][2] == "cuda:2"
    assert all(dev == "cuda:2" for _api, dev in fake.device_args)


@requires_torch
def test_ad2_install_failure_before_child_report_not_claimed_installed(
        tmp_path):
    """A-DEVICE-2 REGRESSION for the original failed run's reporting
    defect: the child died during limiter installation and produced NO
    report — the parent must then say not_verified/missing, NEVER claim
    the limit was installed, and keep the real non-zero exit."""
    mod = _script_module()
    out = tmp_path / "ad2-fail"
    out.mkdir()
    command = [sys.executable, "-c",
               "import sys;"
               "sys.stderr.write('Expected a torch.device with a specified"
               " index or an integer, but got:cuda\\n');"
               "sys.exit(2)"]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=60.0,
        max_rss_mib=1024.0, max_vram_mib=512.0,
        max_output_bytes=10 * 1024 * 1024, device="cuda")
    assert exit_code != 0
    assert sealed["execution_status"] == "failed"
    assert sealed["learning_readiness_passed"] is not True
    assert sealed["ema_ablation_auto_unlock"] is False
    text = sealed["supervision"]["vram_enforcement"]
    assert "not_verified" in text
    assert "installed by the child" not in text
    # the authoritative resource fields stay honestly missing
    observed = sealed["resources"]["observed"]
    assert observed["vram_limit_record"] is None
    assert "vram_limit_record" in sealed["resources"]["missing_measurements"]


@requires_torch
def test_ad2_installed_child_record_shows_proven_status(tmp_path):
    """With a REAL child installation record, the parent status is
    evidence-derived ('verified_installed') and points at the record and
    the binding parent path — not a blanket claim."""
    mod = _script_module()
    lr = _lr()
    out = tmp_path / "ad2-ok"
    out.mkdir()
    child = _cuda_child_report(lr, "input")
    command = [sys.executable, "-c", _CHILD_WRITER, str(out),
               json.dumps(child)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=60.0,
        max_rss_mib=1024.0, max_vram_mib=4096.0,
        max_output_bytes=10 * 1024 * 1024, device="cuda:0")
    assert exit_code == 0
    text = sealed["supervision"]["vram_enforcement"]
    assert "verified_installed" in text
    assert "not_verified" not in text
    assert "cuda:0" in text
    assert "resources.observed.vram_limit_record" in text


@requires_torch
def test_ad2_cpu_stays_honest_na(tmp_path):
    """cpu stays honest N/A in the parent report — never an installed
    claim, never a measured zero."""
    mod = _script_module()
    out = tmp_path / "ad2-cpu"
    out.mkdir()
    child = _valid_child_report("input")
    command = [sys.executable, "-c", _CHILD_WRITER, str(out),
               json.dumps(child)]
    sealed, exit_code = mod.supervise_stage_command(
        command, output_dir=str(out), max_wall_seconds=60.0,
        max_rss_mib=1024.0, max_vram_mib=512.0,
        max_output_bytes=10 * 1024 * 1024, device="cpu")
    assert exit_code == 0
    text = sealed["supervision"]["vram_enforcement"]
    assert "not_applicable" in text
    assert "verified_installed" not in text
    assert "not_verified" not in text
