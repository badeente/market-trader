"""PERF-1G-R3 — the minimal, diagnosis-proven image-conversion fix.

The G-R2 real-GPU diagnosis (perf1g_r2_diagnose.json) PROVED that the tiny
legacy-vs-array parity deltas come EXCLUSIVELY from the IMAGE conversion
order/device:

* OLD array path: uint8 -> float32 -> /255 ON THE CPU, THEN ``.to(device)``
  -> differs from the legacy op by exactly one float32 ulp (5.96e-08).
* LEGACY path:      float32 built ON the requested device, /255 THERE.
* PROVEN fix:       transfer the RAW uint8 to the device FIRST, then cast
  to float32 and /255 ON THE DEVICE (diagnosis mode
  ``array_transfer_then_device_div``) -> BITWISE IDENTICAL to legacy.

These tests pin that contract WITHOUT loosening anything:

1. ORDER contract (CPU-runnable, deterministic): ``ArrayCache.batch_tensors``
   must transfer the RAW uint8 payload to the requested device BEFORE any
   float32 cast / /255 — recorded via a delegating tensor spy, so the test
   is a genuine RED-before/GREEN-after signal even on a CUDA-less host
   (the requested device is a ``meta`` stand-in: real torch executes every
   recorded op, no GPU needed, no mocked availability tricks).
2. Positive bit-for-bit parity: array batch images == legacy batch images
   (``torch.equal`` AND raw-byte equality) for the same rows on the device
   under test (cpu here; the cuda variant skips cleanly without a GPU and
   is NEVER reported as GPU proof).
3. Fail-closed negatives: corrupted image bytes and wrong row order STILL
   trip the pre-cast input comparison, and a single-ulp image perturbation
   STILL fails ``compare_stage1`` at the FIXED tolerance 0.0 — the exact
   magnitude of the pre-fix Befund must remain a hard failure, proving the
   gate was not widened to hide it.
4. Stored-cache immutability: the cached uint8 image bytes stay EXACTLY the
   legacy per-row image integers (payload untouched by the fix).

Synthetic fixtures only; no real dataset, no research fit, no G-R4 rerun.
"""
import importlib
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
import torch

from market_trader import perf1g_probe as g
from market_trader.cnn_v2_training import V2Cache, _batch_tensors, \
    _cohort_fingerprint
from market_trader.domain import Candle


def _mod():
    return importlib.import_module("market_trader.v2_array_cache")


_HAS_CUDA = bool(torch.cuda.is_available())
requires_cuda = pytest.mark.skipif(
    not _HAS_CUDA, reason="needs a CUDA/ROCm GPU (skipped is NOT GPU proof)")


# --------------------------------------------------------------------------
# Tiny synthetic fixtures (same universe family as PERF-1C/1F/1G tests)
# --------------------------------------------------------------------------

SPEC = dict(n_candles=8, horizon_bars=2, volume=False,
            ema_init="sma", normalization="train-only-zscore",
            price_scale="window-low-high-exact-rational",
            renderer_version="v2", reduction_version="v2",
            ema_periods=(50,))


def _utc(minutes):
    return datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)


def _candles(n=70, start=Decimal("100")):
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


def _pair(tmp_path):
    """Build BOTH paths over the SAME synthetic cohort (legacy V2Cache with
    populated render cache + the array/memmap cache)."""
    candles = _candles(70)
    train = [_Row(candles[i].close_time, float((i % 5) - 2) * 0.001)
             for i in range(49, 53)]
    validation = [_Row(candles[i].close_time, float((i % 5) - 2) * 0.001)
                  for i in range(53, 57)]
    legacy_dir = tmp_path / "r3-legacy-render"
    legacy = V2Cache(train + validation, candles, SPEC, train_count=len(train),
                     cache_dir=str(legacy_dir),
                     cache_key=_cohort_fingerprint(candles))
    for i in range(legacy.row_count):
        legacy.row(i)
    mod = _mod()
    array_dir = tmp_path / "r3-array"
    built = mod.build_array_cache(_Cohort(candles, train, validation), SPEC,
                                  str(array_dir), None)
    array = mod.open_array_cache(str(array_dir), built["identity"])
    return candles, legacy, array


def _assert_f32_identical(a, b, what):
    """EXACT float32 parity: tensor equality AND raw-byte equality."""
    assert torch.equal(a, b), what
    assert a.numpy().tobytes() == b.numpy().tobytes(), what


# --------------------------------------------------------------------------
# 1. ORDER contract: RAW uint8 transfer must PRECEDE cast+/255 off-CPU
# --------------------------------------------------------------------------

class _Recorder:
    """Records every spied method call in order:
    (method_name, source-tensor-dtype-at-call, repr-of-first-arg)."""

    def __init__(self):
        self.calls = []


class _SpyTensor:
    """Delegating wrapper around a REAL tensor; wraps tensor results so
    chained calls stay observable. All real work still executes."""

    def __init__(self, tensor, rec):
        object.__setattr__(self, "_t", tensor)
        object.__setattr__(self, "_rec", rec)

    def __getattr__(self, name):
        attr = getattr(object.__getattribute__(self, "_t"), name)
        rec = object.__getattribute__(self, "_rec")
        src_dtype = str(object.__getattribute__(self, "_t").dtype)
        if callable(attr):
            def wrapped(*args, **kwargs):
                target = args[0] if args else kwargs.get("dtype")
                rec.calls.append((name, src_dtype, repr(target)))
                result = attr(*args, **kwargs)
                if isinstance(result, torch.Tensor):
                    return _SpyTensor(result, rec)
                return result
            return wrapped
        return attr


def _spy_and_force_meta(monkeypatch):
    """Point v2_array_cache at a recording torch proxy and resolve EVERY
    device request to ``meta``. Meta tensors carry no data but execute the
    full op chain (cast, div_), so the recorded ORDER is the real code
    order — no GPU, no mocked cuda availability."""
    mod = _mod()
    rec = _Recorder()
    real_torch = torch

    class _SpyNamespace:
        def __getattr__(self, name):
            return getattr(real_torch, name)

        def from_numpy(self, arr):
            return _SpyTensor(real_torch.from_numpy(arr), rec)

    monkeypatch.setattr(mod, "torch", _SpyNamespace())
    monkeypatch.setattr(mod, "_resolve_device",
                        lambda device: torch.device("meta"))
    return mod, rec


def test_batch_tensors_transfers_raw_uint8_before_device_div(monkeypatch,
                                                             tmp_path):
    """The FIX contract: for a NON-cpu device request, ArrayCache must move
    the RAW uint8 payload to the device FIRST and only then cast to float32
    and divide by 255 ON the device (proven bit-identical to the legacy
    device-side op by G-R2). Pre-fix, the first device transfer carried
    ALREADY-DIVIDED float32 data — this assertion is RED before the fix."""
    _, _, array = _pair(tmp_path)
    mod, rec = _spy_and_force_meta(monkeypatch)
    array.batch_tensors([0, 1], device="whatever-non-cpu")

    transfers = [(i, c) for i, c in enumerate(rec.calls)
                 if c[2] == "device(type='meta')"]
    assert transfers, ("batch_tensors never transferred anything to the "
                       f"requested device; calls={rec.calls}")
    first_idx, first = transfers[0]
    assert first[0] == "to", rec.calls
    assert first[1] == "torch.uint8", (
        "PERF-1G-R3 contract violated: the first device transfer carried "
        f"{first[1]} instead of the RAW uint8 payload — the /255 must "
        f"happen ON the device; calls={rec.calls}")
    subsequent = rec.calls[first_idx + 1:]
    cast_calls = [c for c in subsequent
                  if c[0] == "to" and c[2] == "torch.float32"]
    div_calls = [c for c in subsequent if c[0] == "div_"
                 and c[2] == "255.0"]
    assert cast_calls, f"no float32 cast after the transfer; {rec.calls}"
    assert div_calls, f"no /255 after the transfer; {rec.calls}"
    # The cast that follows the RAW transfer must consume uint8 data:
    assert cast_calls[0][1] == "torch.uint8", rec.calls


# --------------------------------------------------------------------------
# 2. Positive bit-for-bit parity on the device under test
# --------------------------------------------------------------------------

@pytest.mark.parametrize("requests", [
    [0, 1, 2, 3],
    [3, 1, 3, 0],          # duplicate + reordered rows: order is exact
    [2],                   # single row
])
def test_cpu_batch_images_bit_identical_to_legacy(tmp_path, requests):
    _, legacy, array = _pair(tmp_path)
    li, ln, ly, lraw = _batch_tensors(legacy, requests, SPEC,
                                      with_raw_targets=True, device="cpu")
    ai, an, ay, araw = array.batch_tensors(requests, device="cpu",
                                           with_raw_targets=True)
    _assert_f32_identical(li, ai, f"images {requests}")
    if ln is not None:
        _assert_f32_identical(ln, an, f"numerics {requests}")
    _assert_f32_identical(ly, ay, f"targets {requests}")
    assert [x.hex() for x in lraw] == [x.hex() for x in araw]


@requires_cuda
def test_cuda_batch_images_bit_identical_to_legacy(tmp_path):
    """The REAL-GPU micronachweis hook (Parent runs this on the Nobara PC):
    on cuda, array batch images must equal legacy batch images BIT-FOR-BIT
    after the G-R3 fix (pre-fix this failed by exactly one float32 ulp)."""
    _, legacy, array = _pair(tmp_path)
    indices = [0, 1, 2, 3]
    li, _, ly, _ = _batch_tensors(legacy, indices, SPEC, device="cuda")
    ai, an, ay, _ = array.batch_tensors(indices, device="cuda")
    assert ai.device.type == "cuda"
    _assert_f32_identical(li.cpu(), ai.cpu(), "cuda images (moved home)")
    _assert_f32_identical(ly.cpu(), ay.cpu(), "cuda targets (moved home)")


# --------------------------------------------------------------------------
# 3. Fail-closed negatives: corruption / wrong order / 1-ulp MUST still trip
# --------------------------------------------------------------------------

def test_corrupted_image_bytes_still_trip_pre_cast_comparison(tmp_path):
    _, legacy, array = _pair(tmp_path)
    images, _, _ = array.read_batch([0, 1, 2])
    left = {"images_u8": np.asarray(images), "targets": [0.1, 0.2, 0.3],
            "numerics": None}
    clean = g.compare_raw_payloads_before_cast(left, left)
    assert clean["all_inputs_identical_before_cast"] is True
    # Deliberately corrupt ONE stored byte of the image payload:
    corrupted = np.asarray(images).copy()
    flat = corrupted.reshape(-1)
    flat[0] = (int(flat[0]) + 1) % 256
    right = {"images_u8": corrupted, "targets": [0.1, 0.2, 0.3],
             "numerics": None}
    bad = g.compare_raw_payloads_before_cast(left, right)
    assert bad["image_bytes_identical"] is False
    assert bad["all_inputs_identical_before_cast"] is False


def test_wrong_row_order_still_trip_pre_cast_comparison(tmp_path):
    _, legacy, array = _pair(tmp_path)
    images, _, _ = array.read_batch([0, 1, 2])
    left = {"images_u8": np.asarray(images), "targets": [0.1, 0.2, 0.3],
            "numerics": None}
    swapped = np.asarray(images)[[1, 0, 2]].copy()
    right = {"images_u8": swapped, "targets": [0.1, 0.2, 0.3],
             "numerics": None}
    bad = g.compare_raw_payloads_before_cast(left, right)
    assert bad["image_bytes_identical"] is False
    assert bad["all_inputs_identical_before_cast"] is False


def _fake_rec(batch, backend, loss=0.5):
    return {"backend": backend, "loss": loss,
            "timing": {"total_seconds": 0.0},
            "_batch": batch, "_delta": {}}


def test_single_ulp_image_perturbation_still_fails_exact_gate(tmp_path):
    """The pre-fix Befund magnitude (one float32 ulp == 5.96e-08) must REMAIN
    a hard parity failure at the FIXED tolerance 0.0 — the gate was not
    widened to hide the old divergence."""
    _, legacy, array = _pair(tmp_path)
    indices = [0, 1, 2]
    lb = _batch_tensors(legacy, indices, SPEC, with_raw_targets=True,
                        device="cpu")
    ab = array.batch_tensors(indices, device="cpu", with_raw_targets=True)
    baseline = g.compare_stage1(_fake_rec(lb, "legacy"),
                                _fake_rec(ab, "array"),
                                g.DEFAULT_PARITY_TOLERANCE)
    assert baseline["passed"] is True, baseline["problems"]

    perturbed = list(ab)
    imgs = ab[0].clone()
    imgs[0, 0, 0, 0] += np.float32(5.960464477539063e-08)  # ONE ulp
    perturbed[0] = imgs
    failed = g.compare_stage1(_fake_rec(lb, "legacy"),
                              _fake_rec(tuple(perturbed), "array"),
                              g.DEFAULT_PARITY_TOLERANCE)
    assert failed["passed"] is False
    assert failed["tolerance"] == 0.0
    assert any("images" in p for p in failed["problems"])


def test_parity_tolerance_is_still_exact_zero():
    assert g.DEFAULT_PARITY_TOLERANCE == 0.0


# --------------------------------------------------------------------------
# 4. Stored cache bytes untouched by the fix
# --------------------------------------------------------------------------

def test_stored_uint8_payload_equals_legacy_row_integers(tmp_path):
    """The fix changes ONLY the conversion order — the STORED uint8 payload
    must stay exactly the legacy per-row image integers."""
    _, legacy, array = _pair(tmp_path)
    images, _, _ = array.read_batch(list(range(legacy.row_count)))
    for i in range(legacy.row_count):
        image_flat, _, _target = legacy.row(i)
        assert tuple(int(v) for v in images[i].reshape(-1).tolist()) \
            == tuple(int(v) for v in image_flat)
