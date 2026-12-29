"""PERF-1C batch-parity tests: array path vs the LEGACY path — EXACT.

The core acceptance of the compact array/memmap cache: on identical inputs
the array path must produce BIT-IDENTICAL batches versus the legacy path
(``cnn_v2_training._batch_tensors`` and ``performance_probe.build_batch``):

* identical image bytes (uint8 RGB CHW == the legacy image_flat ints),
* identical numeric raw values + raw targets (float64 == the legacy Python
  floats, compared bit-for-bit via ``float.hex()``),
* identical float32 batch values + order after the /255 + float32 conversion
  (compared with ``torch.equal`` AND raw-byte equality — no tolerance).

Every fixture is hand-built and tiny (8 rows on 70 synthetic candles); no
real dataset, no real research fit, no full-cohort build. The cuda-gated
test SKIPS cleanly where no CUDA/ROCm GPU exists (this server has none) and
is never reported as GPU proof.
"""
import hashlib
import importlib
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
import torch

from market_trader import performance_probe as probe
from market_trader.cnn_v2_training import (
    V2Cache, _batch_tensors, _chunk_indices, _cohort_fingerprint,
)
from market_trader.domain import Candle

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"

_HAS_CUDA = bool(torch.cuda.is_available())
requires_cuda = pytest.mark.skipif(
    not _HAS_CUDA, reason="needs a CUDA/ROCm GPU (skipped is NOT GPU proof)")


def _mod():
    """Import the module UNDER TEST inside the test body (clean RED signal
    while the module is missing; keeps this file collectable)."""
    return importlib.import_module("market_trader.v2_array_cache")


# --------------------------------------------------------------------------
# Tiny synthetic fixtures (identical universe to the PERF-1A/B probes)
# --------------------------------------------------------------------------

SPEC_BASE = dict(n_candles=8, horizon_bars=2, volume=False,
                 ema_init="sma", normalization="train-only-zscore",
                 price_scale="window-low-high-exact-rational",
                 renderer_version="v2", reduction_version="v2")
ARMS = {
    "candles": {**SPEC_BASE, "ema_periods": ()},
    "candles+ema50": {**SPEC_BASE, "ema_periods": (50,)},
    "multi-ema(20,50)": {**SPEC_BASE, "ema_periods": (20, 50)},
}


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


def _bundle(candles=None):
    candles = candles if candles is not None else _candles(70)
    train = [_Row(candles[i].close_time, float((i % 5) - 2) * 0.001)
             for i in range(49, 53)]
    validation = [_Row(candles[i].close_time, float((i % 5) - 2) * 0.001)
                  for i in range(53, 57)]
    return candles, train, validation


def _pair(tmp_path, spec, name):
    """Build BOTH paths over the SAME synthetic cohort:
    legacy V2Cache (with its on-disk pickle render cache POPULATED, i.e. the
    true warm-path source) and the new array/memmap cache."""
    candles, train, validation = _bundle()
    legacy_dir = tmp_path / f"{name}-legacy-render"
    legacy = V2Cache(train + validation, candles, spec, train_count=len(train),
                     cache_dir=str(legacy_dir),
                     cache_key=_cohort_fingerprint(candles))
    for i in range(legacy.row_count):
        legacy.row(i)  # populate the synthetic historical render cache
    mod = _mod()
    array_dir = tmp_path / f"{name}-array"
    built = mod.build_array_cache(_Cohort(candles, train, validation), spec,
                                  str(array_dir), None)
    array = mod.open_array_cache(str(array_dir), built["identity"])
    return candles, legacy, array


def _assert_f32_identical(a, b, what):
    """EXACT float32 parity: tensor equality AND raw-byte equality."""
    assert torch.equal(a, b), what
    assert a.numpy().tobytes() == b.numpy().tobytes(), what


def _assert_raw_identical(raw_a, raw_b, what):
    assert len(raw_a) == len(raw_b), what
    assert [x.hex() for x in raw_a] == [x.hex() for x in raw_b], what


# --------------------------------------------------------------------------
# 1. Chunked parity (including the PARTIAL final chunk) — both arms
# --------------------------------------------------------------------------

@pytest.mark.parametrize("arm", sorted(ARMS))
def test_chunked_batch_parity_exact_vs_legacy_batch_tensors(tmp_path, arm):
    spec = ARMS[arm]
    candles, legacy, array = _pair(tmp_path, spec, arm.replace("+", "_"))
    indices = list(range(legacy.row_count))
    chunks = [list(c) for c in _chunk_indices(indices, 3)]  # 3,3,2 -> partial
    assert len(chunks) == 3 and len(chunks[-1]) == 2

    for chunk in chunks:
        li, ln, ly, lraw = _batch_tensors(legacy, chunk, spec,
                                          with_raw_targets=True, device="cpu")
        ai, an, ay, araw = array.batch_tensors(chunk, device="cpu",
                                               with_raw_targets=True)
        _assert_f32_identical(li, ai, f"{arm}: images chunk {chunk}")
        if ln is None:
            assert an is None
        else:
            _assert_f32_identical(ln, an, f"{arm}: numerics chunk {chunk}")
        _assert_f32_identical(ly, ay, f"{arm}: targets chunk {chunk}")
        _assert_raw_identical(lraw, araw, f"{arm}: raw targets chunk {chunk}")


# --------------------------------------------------------------------------
# 2. Single-row, reordered and duplicate-index batches — order is exact
# --------------------------------------------------------------------------

@pytest.mark.parametrize("arm", sorted(ARMS))
def test_order_sensitive_batch_parity_exact(tmp_path, arm):
    spec = ARMS[arm]
    _, legacy, array = _pair(tmp_path, spec, f"order-{arm}")
    for request in ([7], [5, 1, 5, 7], [0, 0, 0], [3, 2, 1, 0]):
        li, ln, ly, lraw = _batch_tensors(legacy, request, spec,
                                          with_raw_targets=True, device="cpu")
        ai, an, ay, araw = array.batch_tensors(request, device="cpu",
                                               with_raw_targets=True)
        _assert_f32_identical(li, ai, f"{arm}: images {request}")
        if ln is not None:
            _assert_f32_identical(ln, an, f"{arm}: numerics {request}")
        _assert_f32_identical(ly, ay, f"{arm}: targets {request}")
        _assert_raw_identical(lraw, araw, f"{arm}: raw {request}")


# --------------------------------------------------------------------------
# 3. Raw payload parity: image bytes, numeric float64, raw float64 targets
# --------------------------------------------------------------------------

@pytest.mark.parametrize("arm", sorted(ARMS))
def test_raw_payload_parity_vs_legacy_row_inputs(tmp_path, arm):
    spec = ARMS[arm]
    from market_trader.cnn_v2 import derive_architecture
    candles, legacy, array = _pair(tmp_path, spec, f"raw-{arm}")
    images, numeric, raw = array.read_batch(list(range(legacy.row_count)))
    numeric_dim = derive_architecture(spec)["numeric_input_dim"]
    for i in range(legacy.row_count):
        image_flat, num_vec, target = legacy.row(i)
        # image bytes: uint8 RGB CHW == legacy image_flat ints
        assert tuple(int(v) for v in images[i].reshape(-1).tolist()) \
            == tuple(image_flat)
        # numeric raw values: float64 == legacy Python floats, bit-exact
        got = tuple(float(v) for v in numeric[i]) if numeric is not None else ()
        assert len(got) == numeric_dim == len(num_vec)
        for g, e in zip(got, num_vec):
            assert g == float(e) and g.hex() == float(e).hex()
        # raw targets: float64 == legacy Python float, bit-exact
        assert raw[i] == float(target)
        assert raw[i].hex() == float(target).hex()


# --------------------------------------------------------------------------
# 4. Parity versus the performance-probe reference conversion (build_batch)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("arm", sorted(ARMS))
def test_parity_vs_performance_probe_build_batch(tmp_path, arm):
    spec = ARMS[arm]
    candles, legacy, array = _pair(tmp_path, spec, f"probe-{arm}")
    indices = list(range(legacy.row_count))
    triples = [legacy.row(i) for i in indices]
    ref_images, ref_numerics, ref_targets, ref_raw = probe.build_batch(
        triples, spec, "cpu")
    ai, an, ay, araw = array.batch_tensors(indices, device="cpu",
                                           with_raw_targets=True)
    _assert_f32_identical(ref_images, ai, f"{arm}: probe images")
    if ref_numerics is None:
        assert an is None
    else:
        _assert_f32_identical(ref_numerics, an, f"{arm}: probe numerics")
    _assert_f32_identical(ref_targets, ay, f"{arm}: probe targets")
    _assert_raw_identical(ref_raw, araw, f"{arm}: probe raw targets")
    # Partial batch too (probe-style trailing chunk):
    part = indices[-2:]
    rp = probe.build_batch([legacy.row(i) for i in part], spec, "cpu")
    ap = array.batch_tensors(part, device="cpu", with_raw_targets=True)
    _assert_f32_identical(rp[0], ap[0], f"{arm}: probe partial images")
    _assert_f32_identical(rp[2], ap[2], f"{arm}: probe partial targets")
    _assert_raw_identical(rp[3], ap[3], f"{arm}: probe partial raw")


# --------------------------------------------------------------------------
# 5. Whole-cohort single-batch parity (one read_batch == one legacy batch)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("arm", sorted(ARMS))
def test_whole_cohort_batch_parity_exact(tmp_path, arm):
    spec = ARMS[arm]
    candles, legacy, array = _pair(tmp_path, spec, f"whole-{arm}")
    indices = list(range(legacy.row_count))
    li, ln, ly, lraw = _batch_tensors(legacy, indices, spec,
                                      with_raw_targets=True, device="cpu")
    ai, an, ay, araw = array.batch_tensors(indices, device="cpu",
                                           with_raw_targets=True)
    _assert_f32_identical(li, ai, f"{arm}: whole images")
    if ln is not None:
        _assert_f32_identical(ln, an, f"{arm}: whole numerics")
    _assert_f32_identical(ly, ay, f"{arm}: whole targets")
    _assert_raw_identical(lraw, araw, f"{arm}: whole raw")
    # The array payloads themselves are bit-identical to the legacy pickle
    # entries they replace (same underlying research inputs).
    for i in indices:
        image_flat, num_vec, target = legacy.row(i)
        assert array.manifest["row_order"][i]["payload_sha256"]
        assert tuple(int(v) for v in
                     array.read_batch([i])[0][0].reshape(-1).tolist()) \
            == tuple(image_flat)
        if num_vec:
            got = tuple(float(v) for v in array.read_batch([i])[1][0])
            assert [g.hex() for g in got] == [float(e).hex() for e in num_vec]
        assert array.read_batch([i])[2][0].hex() == float(target).hex()


# --------------------------------------------------------------------------
# 6. v1-protection: frozen v1 modules untouched by the parity flow
# --------------------------------------------------------------------------

FROZEN_V1 = ["image_neural.py", "image_neural_seeded.py",
             "image_training_data.py", "baseline.py", "image_pixels_v1.py"]


def _v1_hashes():
    out = {}
    for name in FROZEN_V1:
        p = SRC / "market_trader" / name
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_frozen_v1_modules_unchanged_after_parity_flow(tmp_path):
    before = _v1_hashes()
    for arm in sorted(ARMS):
        _pair(tmp_path / arm.replace("+", "_"), ARMS[arm], f"guard-{arm}")
    assert _v1_hashes() == before


# --------------------------------------------------------------------------
# 7. GPU separation: device-placement parity SKIPS cleanly without a GPU
# --------------------------------------------------------------------------

@requires_cuda
def test_cuda_batch_parity_when_gpu_present(tmp_path):
    # Separated GPU test: SKIPPED (not passed, not proof) where no GPU exists.
    spec = ARMS["candles+ema50"]
    _, legacy, array = _pair(tmp_path, spec, "cuda")
    indices = [0, 1, 2]
    li, ln, ly, _lraw = _batch_tensors(legacy, indices, spec, device="cuda")
    ai, an, ay, _araw = array.batch_tensors(indices, device="cuda")
    assert ai.device.type == "cuda" and an.device.type == "cuda"
    assert ay.device.type == "cuda"
    assert torch.equal(li.cpu(), ai.cpu())
    assert torch.equal(ln.cpu(), an.cpu())
    assert torch.equal(ly.cpu(), ay.cpu())