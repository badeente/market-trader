"""PERF-1C compact array/memmap cache contract tests (RED-first, synthetic only).

These tests exercise `market_trader.v2_array_cache` WITHOUT any real dataset,
real research fit, GPU hardware, or full-cohort build. Every fixture is
hand-built and tiny (8 rows on 70 synthetic candles). The cuda-gated test
SKIPS cleanly where no CUDA/ROCm GPU exists (this server has none) and is
never reported as GPU proof.

Mandatory coverage (PERF-1C contract):
  * bytes/shapes/dtypes/row+split binding correct;
  * zero numeric dim handled WITHOUT an invalid zero-byte memmap;
  * multi-EMA dimension handled exactly;
  * partial (sub-batch-size) / reordered / duplicate-index batches;
  * a changed INNER candle despite identical boundary/first/last values is
    DETECTED (not same-identity);
  * wrong recipe rejected; corrupt payload rejected;
  * size/symlink/permission errors fail closed;
  * an interrupted build / disk-full publishes NO valid (readable-as-complete)
    cache;
  * reuse with unchanged inputs proven; code/recipe/data changes invalidate;
  * read-only mappings, bounded batch materialization;
  * v1-protection (frozen v1 modules + referenced v2 modules untouched);
  * no auto-start on import.
"""
import hashlib
import importlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
import torch

from market_trader.cnn_v2_training import (
    V2Cache, _cohort_fingerprint, _ema_vector,
)
from market_trader.domain import Candle

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"

_HAS_CUDA = bool(torch.cuda.is_available())
requires_cuda = pytest.mark.skipif(
    not _HAS_CUDA, reason="needs a CUDA/ROCm GPU (skipped is NOT GPU proof)")


def _mod():
    """Import the module UNDER TEST inside the test body so the file stays
    collectable while the module is missing (clean per-test RED signal)."""
    return importlib.import_module("market_trader.v2_array_cache")


# --------------------------------------------------------------------------
# Tiny synthetic fixtures (no real data, no real fits) — mirrored from the
# PERF-1A/B probe test fixtures so the row universe is identical.
# --------------------------------------------------------------------------

SPEC_BASE = dict(n_candles=8, horizon_bars=2, volume=False,
                 ema_init="sma", normalization="train-only-zscore",
                 price_scale="window-low-high-exact-rational",
                 renderer_version="v2", reduction_version="v2")
ARM_CANDLES = {**SPEC_BASE, "ema_periods": ()}
ARM_EMA50 = {**SPEC_BASE, "ema_periods": (50,)}
ARM_MULTI_EMA = {**SPEC_BASE, "ema_periods": (20, 50)}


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


def _row_at(candles, i):
    return _Row(candles[i].close_time, float((i % 5) - 2) * 0.001)


def _bundle(candles=None, n_train=4, n_val=4):
    """8 eligible rows (positions 49..56 -> >= 50 causal candles each)."""
    candles = candles if candles is not None else _candles(70)
    train = [_row_at(candles, i) for i in range(49, 49 + n_train)]
    validation = [_row_at(candles, i) for i in range(49 + n_train, 49 + n_train + n_val)]
    return candles, train, validation


def _mutate_inner_candle(candles, index, delta=Decimal("0.25")):
    """Change ONE inner candle's close (times, length, first/last candle and
    every other candle stay identical). OHLC validity is preserved: the new
    close stays within [open, high] because open = close-0.5 and
    high = close+0.5 in the fixture."""
    out = list(candles)
    c = out[index]
    out[index] = Candle(
        instrument=c.instrument, interval=c.interval,
        open_time=c.open_time, close_time=c.close_time, available_at=c.available_at,
        open=c.open, high=c.high, low=c.low,
        close=c.close + delta, volume=c.volume)
    return tuple(out)


def _build(mod, out_dir, spec, candles, train, validation, budget=None,
           min_history=None):
    src = _Cohort(candles, train, validation)
    return mod.build_array_cache(src, spec, str(out_dir), budget,
                                 min_history=min_history)


def _open(mod, out_dir, identity):
    return mod.open_array_cache(str(out_dir), identity)


def _dir_files(path):
    return sorted(p.name for p in Path(path).iterdir())


# --------------------------------------------------------------------------
# 1. Roundtrip: payload bytes / shapes / dtypes / row+split binding
# --------------------------------------------------------------------------

def test_roundtrip_payload_bytes_shapes_dtypes_and_row_binding(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    spec = ARM_CANDLES
    out = tmp_path / "cache-a"
    result = _build(mod, out, spec, candles, train, validation)
    identity = result["identity"]
    assert isinstance(identity, str) and identity.startswith("sha256:")

    cache = _open(mod, out, identity)
    assert cache.row_count == 8
    assert cache.train_count == 4
    assert cache.identity == identity

    images, numeric, raw = cache.read_batch(list(range(8)))
    assert isinstance(images, torch.Tensor)
    assert images.dtype == torch.uint8
    assert tuple(images.shape) == (8, 3, 192, 192)
    assert images.device.type == "cpu"
    assert numeric is None  # EMA-free arm: no numeric payload
    assert len(raw) == 8

    # Byte-for-byte equality against the legacy row inputs, in cache order.
    legacy = V2Cache(train + validation, candles, spec, train_count=4,
                     cache_dir=str(tmp_path / "legacy-render"),
                     cache_key=_cohort_fingerprint(candles))
    for i in range(8):
        image_flat, num_vec, target = legacy.row(i)
        assert tuple(int(v) for v in images[i].reshape(-1)) == tuple(image_flat)
        assert num_vec == ()
        assert raw[i] == float(target)
        assert raw[i].hex() == float(target).hex()

    # Split binding: validation block follows the train block.
    val_images, _, val_raw = cache.read_batch([4, 5, 6, 7])
    assert torch.equal(val_images, images[4:8])
    assert val_raw == raw[4:8]


def test_manifest_records_full_identity(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    out = tmp_path / "cache-m"
    result = _build(mod, out, ARM_EMA50, candles, train, validation)
    manifest = result["manifest"]

    assert manifest["format"] == mod.ARRAY_CACHE_FORMAT
    assert manifest["status"] == "complete"
    assert manifest["spec"] == ARM_EMA50
    assert manifest["spec_signature"].startswith("sha256:")
    arch = manifest["architecture"]
    assert arch["input_shape"] == [3, 192, 192]
    assert arch["numeric_input_dim"] == 1
    splits = manifest["splits"]
    assert splits["train"] == 4 and splits["validation"] == 4
    assert splits["total"] == 8 and splits["excluded"] == 0
    assert splits["min_history"] == 50
    # Row order + per-row identity (NOT length/first/last alone).
    order = manifest["row_order"]
    assert [e["index"] for e in order] == list(range(8))
    assert [e["split"] for e in order] == ["train"] * 4 + ["validation"] * 4
    assert [e["decision_at"] for e in order] == [
        r.decision_at.isoformat() for r in train + validation]
    # target_hex binds the EXACT raw float64 target bits (round-trips):
    for entry, row in zip(order, train + validation):
        parsed = float.fromhex(entry["target_hex"])
        assert parsed == float(row.target_return)
        assert parsed.hex() == float(row.target_return).hex()
    assert all(len(e["payload_sha256"]) == 64 for e in order)
    # Payload sizes/checksums/dtypes/shapes.
    payloads = manifest["payloads"]
    assert payloads["images"]["dtype"] == "uint8"
    assert payloads["images"]["shape"] == [8, 3, 192, 192]
    assert payloads["images"]["bytes"] == 8 * 3 * 192 * 192
    assert len(payloads["images"]["sha256"]) == 64
    assert payloads["numeric"]["dtype"] == "float64-little-endian"
    assert payloads["numeric"]["shape"] == [8, 1]
    assert payloads["numeric"]["bytes"] == 8 * 8
    assert payloads["targets"]["dtype"] == "float64-little-endian"
    assert payloads["targets"]["shape"] == [8]
    # Transformation/code versions + provenance policy.
    assert manifest["code"]["version"] == mod.ARRAY_CACHE_FORMAT
    assert len(manifest["code"]["source_sha256"]) == 64
    assert "pickle" in json.dumps(manifest["provenance"])  # documents the policy
    # Identity binds everything above: tampering with any field breaks it.
    assert manifest["identity"].startswith("sha256:")


# --------------------------------------------------------------------------
# 2. Zero numeric dimension: explicit manifest shape, NO zero-byte memmap
# --------------------------------------------------------------------------

def test_zero_numeric_dim_recorded_without_zero_byte_memmap(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    out = tmp_path / "cache-zero"
    result = _build(mod, out, ARM_CANDLES, candles, train, validation)
    manifest = result["manifest"]
    assert manifest["payloads"]["numeric"]["file"] is None
    assert manifest["payloads"]["numeric"]["dim"] == 0
    assert manifest["payloads"]["numeric"]["shape"] == [8, 0]
    assert not (Path(out) / "numeric.bin").exists()

    cache = _open(mod, out, result["identity"])
    images, numeric, raw = cache.read_batch([0, 1])
    assert numeric is None
    assert images.shape == (2, 3, 192, 192)
    assert len(raw) == 2
    images_f32, numerics_f32, targets, raw_targets = cache.batch_tensors(
        [0, 1], with_raw_targets=True)
    assert numerics_f32 is None  # mirrors the legacy EMA-free behaviour
    assert raw_targets == raw[:2]


# --------------------------------------------------------------------------
# 3. Multi-EMA dimension handled exactly (float64 little-endian payloads)
# --------------------------------------------------------------------------

def test_multi_ema_numeric_payload_exact(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    spec = ARM_MULTI_EMA
    out = tmp_path / "cache-multi"
    result = _build(mod, out, spec, candles, train, validation)
    cache = _open(mod, out, result["identity"])
    manifest = result["manifest"]
    assert manifest["payloads"]["numeric"]["shape"] == [8, 2]
    assert manifest["payloads"]["numeric"]["bytes"] == 8 * 2 * 8

    # 2026-12 semantic correction: the numeric payload is TRAIN-ONLY
    # Z-SCORED per the spec field normalization="train-only-zscore". The
    # expectation is therefore the RAW EMA vector passed through the stats
    # fitted INDEPENDENTLY here over the eligible TRAIN rows (decision A
    # keeps every bundle row eligible at the shared threshold).
    from market_trader.cnn_v2_training import fit_numeric_zscore
    zscore = fit_numeric_zscore(candles, train, (20, 50))
    _, numeric, _ = cache.read_batch(list(range(8)))
    assert numeric is not None
    assert numeric.dtype == torch.float64
    assert tuple(numeric.shape) == (8, 2)
    for i, row in enumerate(train + validation):
        raw = _ema_vector(candles, (20, 50), row.decision_at)
        expected = zscore.apply(raw)
        got = tuple(float(v) for v in numeric[i])
        assert len(got) == 2
        for g, e in zip(got, expected):
            assert g == e and g.hex() == float(e).hex()


# --------------------------------------------------------------------------
# 4. Reuse with unchanged inputs is proven (deterministic identity)
# --------------------------------------------------------------------------

def test_reuse_with_unchanged_inputs_proven(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    spec = ARM_EMA50
    out_a = tmp_path / "cache-a"
    out_b = tmp_path / "cache-b"
    ra = _build(mod, out_a, spec, candles, train, validation)
    rb = _build(mod, out_b, spec, candles, train,validation)
    assert ra["identity"] == rb["identity"]

    ca = _open(mod, out_a, ra["identity"])
    cb = _open(mod, out_b, rb["identity"])
    idx = [3, 0, 1]
    ia, na, ta_raw = ca.read_batch(idx)
    ib, nb, tb_raw = cb.read_batch(idx)
    assert torch.equal(ia, ib)
    assert torch.equal(na, nb)
    assert [x.hex() for x in ta_raw] == [x.hex() for x in tb_raw]
    # Re-opening the SAME directory repeatedly is stable too.
    ca2 = _open(mod, out_a, ra["identity"])
    i2, n2, r2 = ca2.read_batch(idx)
    assert torch.equal(ia, i2) and torch.equal(na, n2)
    assert ta_raw == r2


# --------------------------------------------------------------------------
# 5. Changed INNER candle detected despite identical weak (boundary) identity
# --------------------------------------------------------------------------

def test_changed_inner_candle_detected_not_same_identity(tmp_path):
    mod = _mod()
    base = _candles(70)
    mutated = _mutate_inner_candle(base, 52)
    # Weak identity (length + first/last candle) is IDENTICAL:
    assert _cohort_fingerprint(base) == _cohort_fingerprint(mutated)
    assert len(base) == len(mutated)
    assert base[0] == mutated[0] and base[-1] == mutated[-1]

    candles, train, validation = _bundle(base)
    out_a = tmp_path / "cache-base"
    out_b = tmp_path / "cache-mut"
    # EMA arm: the mutated close also changes the numeric payload, so BOTH
    # payload families prove the inner change is bound into the identity.
    ra = _build(mod, out_a, ARM_EMA50, candles, train, validation)
    rb = _build(mod, out_b, ARM_EMA50, mutated, train, validation)
    # Full identity DIFFERS although shape/length/boundaries match:
    assert ra["identity"] != rb["identity"]
    # Wrong-data-at-same-shape is rejected at open:
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out_b, ra["identity"])
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out_a, rb["identity"])
    # ...while each cache still opens with ITS OWN identity:
    assert _open(mod, out_a, ra["identity"]).row_count == 8
    assert _open(mod, out_b, rb["identity"]).row_count == 8


# --------------------------------------------------------------------------
# 6. Wrong recipe / tampered manifest rejected
# --------------------------------------------------------------------------

def test_wrong_recipe_and_tampered_manifest_rejected(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    out_candles = tmp_path / "cache-c"
    out_ema = tmp_path / "cache-e"
    rc = _build(mod, out_candles, ARM_CANDLES, candles, train, validation)
    re_ = _build(mod, out_ema, ARM_EMA50, candles, train, validation)
    # Wrong recipe (different spec, same shape family):
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out_candles, re_["identity"])
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out_ema, rc["identity"])
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out_candles, "sha256:" + "0" * 64)
    # Tampered manifest (field edited without resealing the identity):
    manifest_path = Path(out_candles) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["splits"]["train"] = 5
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True),
                             encoding="utf-8")
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out_candles, rc["identity"])
    # Missing identity field entirely:
    del manifest["identity"]
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True),
                             encoding="utf-8")
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out_candles, rc["identity"])


# --------------------------------------------------------------------------
# 7. Corrupt payload rejected (same-size byte flip AND truncation)
# --------------------------------------------------------------------------

def test_corrupt_payload_rejected(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    out = tmp_path / "cache-corrupt"
    result = _build(mod, out, ARM_EMA50, candles, train, validation)
    identity = result["identity"]

    images_path = Path(out) / "images.bin"
    original = images_path.read_bytes()
    flipped = bytearray(original)
    flipped[len(flipped) // 2] ^= 0xFF  # same size, different bytes
    images_path.write_bytes(bytes(flipped))
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out, identity)
    images_path.write_bytes(original)  # restore

    targets_path = Path(out) / "targets.bin"
    intact = targets_path.read_bytes()
    targets_path.write_bytes(intact[: len(intact) // 2])  # truncated
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out, identity)
    targets_path.write_bytes(intact)  # restore

    # After restoring, the cache opens again and reads exact payloads:
    cache = _open(mod, out, identity)
    assert cache.row_count == 8


# --------------------------------------------------------------------------
# 8. Symlink / size / missing artifacts fail closed
# --------------------------------------------------------------------------

def test_symlink_payload_and_symlink_dir_rejected(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    out = tmp_path / "cache-sym"
    result = _build(mod, out, ARM_CANDLES, candles, train, validation)
    identity = result["identity"]

    decoy = tmp_path / "decoy.bin"
    decoy.write_bytes(b"\x00" * 1024)
    images_path = Path(out) / "images.bin"
    real_images = tmp_path / "real-images.bin"
    images_path.rename(real_images)
    os.symlink(str(real_images), str(images_path))
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out, identity)
    images_path.unlink()
    real_images.rename(images_path)

    # A symlinked cache DIRECTORY is refused outright:
    link = tmp_path / "cache-sym-link"
    os.symlink(str(out), str(link))
    with pytest.raises(mod.ArrayCacheError):
        mod.open_array_cache(str(link), identity)

    # Missing manifest (incomplete directory) is refused:
    empty = tmp_path / "empty-dir"
    empty.mkdir()
    with pytest.raises(mod.ArrayCacheError):
        mod.open_array_cache(str(empty), identity)
    # Non-directory path is refused:
    with pytest.raises(mod.ArrayCacheError):
        mod.open_array_cache(str(decoy), identity)


def test_permission_error_fails_closed(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    out = tmp_path / "cache-perm"
    result = _build(mod, out, ARM_CANDLES, candles, train, validation)
    identity = result["identity"]
    manifest_path = Path(out) / "manifest.json"
    os.chmod(manifest_path, 0o000)
    try:
        with pytest.raises(mod.ArrayCacheError):
            _open(mod, out, identity)
    finally:
        os.chmod(manifest_path, 0o600)
    # Unreadable payload file also fails closed:
    images_path = Path(out) / "images.bin"
    os.chmod(images_path, 0o000)
    try:
        with pytest.raises(mod.ArrayCacheError):
            _open(mod, out, identity)
    finally:
        os.chmod(images_path, 0o600)
    assert _open(mod, out, identity).row_count == 8


# --------------------------------------------------------------------------
# 9. Budget validation happens BEFORE any disk write; enforcement aborts
# --------------------------------------------------------------------------

def test_budget_validated_before_writing_and_enforced(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    # Invalid budgets: rejected before the output directory is created.
    for bad in ({"max_rows": True}, {"max_rows": 0}, {"max_rows": -3},
                {"max_output_bytes": 0}, {"unknown": 1}, "not-a-dict", 7):
        out = tmp_path / f"bad-{abs(hash(str(bad)))}"
        with pytest.raises(mod.ArrayCacheError):
            _build(mod, out, ARM_CANDLES, candles, train, validation,
                   budget=bad)
        assert not Path(out).exists() or _dir_files(out) == []
    # Row-count cap below the eligible count: aborts, writes nothing.
    out_rows = tmp_path / "cap-rows"
    with pytest.raises(mod.ArrayCacheError):
        _build(mod, out_rows, ARM_CANDLES, candles, train, validation,
               budget={"max_rows": 4})
    assert not (Path(out_rows) / "manifest.json").exists()
    # Output-size cap: aborts mid-stream, publishes NO manifest, cleans up.
    out_bytes = tmp_path / "cap-bytes"
    with pytest.raises(mod.ArrayCacheError):
        _build(mod, out_bytes, ARM_EMA50, candles, train, validation,
               budget={"max_output_bytes": 1024})
    assert not (Path(out_bytes) / "manifest.json").exists()
    assert _dir_files(out_bytes) == []
    # Sanity: a generous budget builds fine.
    out_ok = tmp_path / "cap-ok"
    result = _build(mod, out_ok, ARM_CANDLES, candles, train, validation,
                    budget={"max_rows": 100, "max_output_bytes": 10 * 1024 * 1024})
    assert _open(mod, out_ok, result["identity"]).row_count == 8


# --------------------------------------------------------------------------
# 10. Interrupted build publishes NO readable-as-complete cache
# --------------------------------------------------------------------------

def test_interrupted_build_publishes_no_complete_cache(tmp_path, monkeypatch):
    mod = _mod()
    candles, train, validation = _bundle()
    real_publish = mod._atomic_publish

    # Variant A: crash exactly at manifest publication.
    out_a = tmp_path / "interrupt-manifest"

    def fail_manifest(tmp, final):
        if str(final).endswith("manifest.json"):
            raise OSError(28, "No space left on device")
        return real_publish(tmp, final)

    monkeypatch.setattr(mod, "_atomic_publish", fail_manifest)
    with pytest.raises(mod.ArrayCacheError):
        _build(mod, out_a, ARM_EMA50, candles, train, validation)
    monkeypatch.setattr(mod, "_atomic_publish", real_publish)
    assert not (Path(out_a) / "manifest.json").exists()
    assert not [n for n in _dir_files(out_a) if n.endswith(".tmp")]
    with pytest.raises(mod.ArrayCacheError):
        mod.open_array_cache(str(out_a), "sha256:" + "0" * 64)
    # The aborted directory is empty -> a fresh build into it succeeds:
    assert _dir_files(out_a) == []
    ok = _build(mod, out_a, ARM_EMA50, candles, train, validation)
    assert _open(mod, out_a, ok["identity"]).row_count == 8

    # Variant B: crash while publishing a mid-stream payload.
    out_b = tmp_path / "interrupt-payload"

    def fail_numeric(tmp, final):
        if str(final).endswith("numeric.bin"):
            raise OSError(28, "No space left on device")
        return real_publish(tmp, final)

    monkeypatch.setattr(mod, "_atomic_publish", fail_numeric)
    with pytest.raises(mod.ArrayCacheError):
        _build(mod, out_b, ARM_EMA50, candles, train, validation)
    monkeypatch.setattr(mod, "_atomic_publish", real_publish)
    assert not (Path(out_b) / "manifest.json").exists()
    assert _dir_files(out_b) == []
    with pytest.raises(mod.ArrayCacheError):
        mod.open_array_cache(str(out_b), "sha256:" + "0" * 64)


# --------------------------------------------------------------------------
# 11. Partial / reordered / duplicate batches; index validation; empty batch
# --------------------------------------------------------------------------

def test_partial_reordered_duplicate_and_empty_batches(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    out = tmp_path / "cache-orders"
    result = _build(mod, out, ARM_EMA50, candles, train, validation)
    cache = _open(mod, out, result["identity"])
    full_images, full_numeric, full_raw = cache.read_batch(list(range(8)))

    # Single row (far smaller than any batch size):
    one_img, one_num, one_raw = cache.read_batch([6])
    assert torch.equal(one_img[0], full_images[6])
    assert torch.equal(one_num[0], full_numeric[6])
    assert one_raw[0].hex() == full_raw[6].hex()
    # Reordered + duplicate request order is honoured EXACTLY:
    req = [5, 1, 5, 7]
    r_img, r_num, r_raw = cache.read_batch(req)
    assert tuple(r_img.shape) == (4, 3, 192, 192)
    for k, i in enumerate(req):
        assert torch.equal(r_img[k], full_images[i])
        assert torch.equal(r_num[k], full_numeric[i])
        assert r_raw[k].hex() == full_raw[i].hex()
    # batch_tensors mirrors the same requested order:
    bi, bn, bt, br = cache.batch_tensors(req, with_raw_targets=True)
    assert torch.equal(bi[2], bi[0])  # duplicate rows identical
    assert br == r_raw
    # Empty batch: well-formed empties, never an error:
    e_img, e_num, e_raw = cache.read_batch([])
    assert tuple(e_img.shape) == (0, 3, 192, 192)
    assert tuple(e_num.shape) == (0, 1)
    assert e_raw == []
    eb = cache.batch_tensors([])
    assert tuple(eb[0].shape) == (0, 3, 192, 192)
    assert tuple(eb[1].shape) == (0, 1)
    assert eb[3] is None
    # Index validation fails closed:
    for bad in ([8], [-1], [0, 99]):
        with pytest.raises(IndexError):
            cache.read_batch(bad)
    for bad in ([True], [1.5], ["0"], [None]):
        with pytest.raises(TypeError):
            cache.read_batch(bad)
    with pytest.raises((TypeError, ValueError)):
        cache.read_batch("abc")


# --------------------------------------------------------------------------
# 12. Arrays are READ-ONLY mappings; batches are bounded materializations
# --------------------------------------------------------------------------

def test_read_only_mappings_and_bounded_materialization(tmp_path):
    mod = _mod()
    candles, train, validation = _bundle()
    out = tmp_path / "cache-ro"
    result = _build(mod, out, ARM_EMA50, candles, train, validation)
    cache = _open(mod, out, result["identity"])
    # White-box: the underlying payloads are np.memmap objects opened 'r'.
    for name in ("_images", "_numeric", "_targets"):
        mapping = getattr(cache, name)
        assert isinstance(mapping, np.memmap), name
        position = (0, 0, 0, 0) if name == "_images" else 0
        with pytest.raises(ValueError):
            mapping[position] = 7  # noqa: assignment to a read-only mapping
    # A small batch materializes ONLY that batch (shapes, not the cohort):
    small = cache.read_batch([2, 3])
    assert tuple(small[0].shape) == (2, 3, 192, 192)
    assert not isinstance(small[0], np.memmap)  # copied, writable batch copy


# --------------------------------------------------------------------------
# 13. No auto-start / no side effects on import
# --------------------------------------------------------------------------

def test_import_has_no_side_effects(tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", "import market_trader.v2_array_cache"],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------
# 14. v1-protection + referenced v2 modules untouched by this package
# --------------------------------------------------------------------------

FROZEN_V1 = ["image_neural.py", "image_neural_seeded.py",
             "image_training_data.py", "baseline.py", "image_pixels_v1.py"]
REFERENCED_V2 = ["cnn_v2_training.py", "performance_probe.py",
                 "image_pixels_v2.py", "numeric_input.py",
                 "chart_images_v2.py", "cnn_v2.py", "cnn_v2_model.py",
                 "image_spec.py"]


def _hashes(names):
    out = {}
    for name in names:
        p = SRC / "market_trader" / name
        out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def test_frozen_v1_and_referenced_modules_unchanged_after_flow(tmp_path):
    before = _hashes(FROZEN_V1 + REFERENCED_V2)
    mod = _mod()
    candles, train, validation = _bundle()
    out = tmp_path / "cache-v1guard"
    result = _build(mod, out, ARM_EMA50, candles, train, validation)
    cache = _open(mod, out, result["identity"])
    cache.read_batch([0, 1, 2])
    cache.batch_tensors([0, 1], with_raw_targets=True)
    # Attempt a corrupt read too — still no writes anywhere near the sources:
    images_path = Path(out) / "images.bin"
    data = images_path.read_bytes()
    images_path.write_bytes(data[:-8] + b"\x00\x00\x00\x00\x00\x00\x00\x00")
    with pytest.raises(mod.ArrayCacheError):
        _open(mod, out, result["identity"])
    assert _hashes(FROZEN_V1 + REFERENCED_V2) == before


# --------------------------------------------------------------------------
# 15. GPU separation: cuda placement test SKIPS cleanly without a GPU
# --------------------------------------------------------------------------

@requires_cuda
def test_cuda_device_placement_when_gpu_present(tmp_path):
    # Separated GPU test: SKIPPED (not passed, not proof) where no GPU exists.
    mod = _mod()
    candles, train, validation = _bundle()
    out = tmp_path / "cache-cuda"
    result = _build(mod, out, ARM_CANDLES, candles, train, validation)
    cache = _open(mod, out, result["identity"])
    images, numerics, targets, raw = cache.batch_tensors([0, 1], device="cuda",
                                                         with_raw_targets=True)
    assert images.device.type == "cuda"
    assert targets.device.type == "cuda"
    cpu_images = cache.batch_tensors([0, 1])[0]
    assert torch.equal(images.cpu(), cpu_images)