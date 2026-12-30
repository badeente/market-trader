"""PERF-1A/B bounded performance measurement for the Serie-1 v2 pipeline.

MEASUREMENT ONLY — this module never optimizes anything and never modifies
the researched pipeline. It measures where time/resources go in the input /
training pipeline (warm cache-read path, cold render path, compute-only
inference lower bound) so a future optimization gets a measured, viable
resource budget. Acceleration must NOT change the research question or the
consumed data; this tool therefore only READS existing artifacts and writes
exclusively into a NEW private output directory.

PERF-1E measurement-tool fixes (2026-12): real GPU-event timing with boundary
synchronization, genuine GPU-evidence collection so `completed` is reachable
WITH proof yet fail-closed without it, setup costs reported in their own
section, and a bounded diagnostic profiler for ``fit_numeric_zscore``.

Report format: ``market-trader.serie1-performance.v2`` (see :func:`init_report`;
v1 reports stay valid on disk and are never rewritten — the format is versioned).

Safety properties enforced here:

* strict fail-closed validation of every cap/count (bool-as-int rejected,
  non-finite/negative rejected, unknown enums rejected);
* a requested-but-unavailable GPU ERRORs at :func:`resolve_device` — it is
  never silently downgraded to CPU, and a missing GPU measurement is never
  reported as a zero-second success (:func:`seal_report`);
* GPU evidence is COLLECTED FROM REAL EXECUTION (:func:`collect_gpu_evidence`:
  device/runtime identity, event-timed operation count, OWN peak allocated vs
  reserved memory with the torch-allocator scope named) — mocked events,
  ``cuda_available=True`` or a skipped run are never accepted as proof, and a
  cuda request without complete evidence seals `failed` with a NON-ZERO exit
  code;
* the warm path uses a STRICTLY read-only legacy adapter (:class:
  ``ReadOnlyRenderCache``): on cache miss or invalid entry it ABORTS and
  never runs ``V2Cache.row``'s writing render-fallback against the
  historical cache;
* old cache/result files are read-only; output goes only to a new private
  directory; foreign/symlink/oversize artifacts are rejected
  (:func:`verify_source_artifact`);
* measurement runs under :func:`supervise` with a hard wall limit, RSS cap
  and captured child PID; on overrun ONLY the supervisor's own child
  process group is stopped, the abort is documented, no auto-retries;
* no auto-start on import; nothing here runs a real measurement by itself.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import platform
import resource
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import torch

from market_trader.cnn_v2 import derive_architecture
from market_trader.cnn_v2_model import CnnV2Model
from market_trader.cnn_v2_training import (
    V2Cache, _causal_history_count, _chunk_indices, _cohort_fingerprint,
    fit_numeric_zscore, v2_row_input,
)
from market_trader.chart_images_v2 import _consumed, render_candles
from market_trader.image_pixels_v2 import _decode, tensor_values
from market_trader.image_spec import input_signature, validate_spec

REPORT_FORMAT = "market-trader.serie1-performance.v2"
# Historical format identifiers — earlier reports on disk keep THEIR format
# and are never rewritten; new reports carry the versioned format above.
SUPERSEDED_REPORT_FORMATS = ("market-trader.serie1-performance.v1",)

# Documented, stable exit code for a cuda request sealed WITHOUT genuine GPU
# evidence (fail-closed; never 0, never a silent CPU fallback).
EXIT_CODE_MISSING_GPU_EVIDENCE = 4

# Bounded diagnostic subset for the fit_numeric_zscore cost profile (PERF-1E):
# diagnostics measure COST only; their stats are discarded and must NEVER be
# used as full training statistics in real runs or caches.
DEFAULT_DIAGNOSTIC_SUBSET_ROWS = 32
MAX_DIAGNOSTIC_SUBSET_ROWS = 256
DEFAULT_ZSCORE_STOP_THRESHOLD_SECONDS = 900.0

# Arm specs mirrored EXACTLY from scripts/serie1_ablation.py (_spec base).
# Read-only duplication: the runner owns the semantics; this module must not
# drift from them, so the signatures below are cross-checked at load time.
_SPEC_BASE = dict(n_candles=8, horizon_bars=2, volume=False,
                 ema_init="sma", normalization="train-only-zscore",
                 price_scale="window-low-high-exact-rational",
                 renderer_version="v2", reduction_version="v2")
ARMS = {
    "candles": {**_SPEC_BASE, "ema_periods": ()},
    "candles+ema50": {**_SPEC_BASE, "ema_periods": (50,)},
}

MODES = ("warm", "cold", "compute-only")
BACKENDS_AVAILABLE = ("legacy",)   # 'array' comes only after PERF-1C
DEVICES = ("cpu", "cuda")

# Technical defaults for the later commissioned measurement (small on
# purpose; NO default execution over the whole cohort exists anywhere).
DEFAULT_SAMPLE_COUNT = 128
DEFAULT_BATCH_SIZE = 32
DEFAULT_WARMUP_BATCHES = 1
DEFAULT_REPEATS = 3

MAX_SAMPLE_COUNT = 4096          # refuse absurd samples up front
_MAX_ENTRY_BYTES = 64 * 1024 * 1024   # sanity bound per historical pickle


class ProbeError(ValueError):
    """Fail-closed validation/resolution error (never a silent fallback)."""


class WarmCacheMissError(ProbeError):
    """Historical warm-cache entry missing or invalid: ABORT, never re-render."""


@dataclass(frozen=True)
class ProbeRequest:
    source_run: str
    output_dir: str
    arm: str
    model_seed: int
    mode: str
    backend: str
    device: str
    max_wall_seconds: float
    max_rss_mib: float
    max_vram_mib: float
    max_output_mib: float
    sample_count: int = DEFAULT_SAMPLE_COUNT
    batch_size: int = DEFAULT_BATCH_SIZE
    warmup_batches: int = DEFAULT_WARMUP_BATCHES
    repeats: int = DEFAULT_REPEATS


def _reject_bool_int(value, name):
    if isinstance(value, bool):
        raise ProbeError(f"{name}: bool is not accepted as an integer")
    return value


def _require_positive_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProbeError(f"{name}: expected a positive finite number")
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise ProbeError(f"{name}: expected a positive finite number, got {value!r}")
    return float(value)


def _require_positive_int(value, name, *, maximum=None):
    _reject_bool_int(value, name)
    if not isinstance(value, int):
        raise ProbeError(f"{name}: expected an int")
    if value < 1:
        raise ProbeError(f"{name}: expected a positive int, got {value!r}")
    if maximum is not None and value > maximum:
        raise ProbeError(f"{name}: {value} exceeds the allowed maximum {maximum}")
    return value


def validate_probe_request(**kwargs) -> ProbeRequest:
    """Validate EVERY probe argument, fail-closed; create nothing on disk."""
    required = ("source_run", "output_dir", "arm", "model_seed", "mode",
                "backend", "device", "max_wall_seconds", "max_rss_mib",
                "max_vram_mib", "max_output_mib")
    missing = [name for name in required if kwargs.get(name) is None]
    if missing:
        raise ProbeError(f"missing required arguments: {', '.join(missing)}")
    unknown = set(kwargs) - {f.name for f in ProbeRequest.__dataclass_fields__.values()}
    if unknown:
        raise ProbeError(f"unknown arguments: {', '.join(sorted(unknown))}")

    for name in ("source_run", "output_dir"):
        value = kwargs[name]
        if not isinstance(value, str) or not value.strip():
            raise ProbeError(f"{name}: expected a non-empty string path")
    arm = kwargs["arm"]
    if arm not in ARMS:
        raise ProbeError(f"arm: expected one of {sorted(ARMS)}, got {arm!r}")
    mode = kwargs["mode"]
    if mode not in MODES:
        raise ProbeError(f"mode: expected one of {list(MODES)}, got {mode!r}")
    backend = kwargs["backend"]
    if backend not in BACKENDS_AVAILABLE:
        raise ProbeError(
            f"backend: only {list(BACKENDS_AVAILABLE)} is available now "
            f"('array' arrives only after the PERF-1C measurement decision), "
            f"got {backend!r}")
    device = kwargs["device"]
    if device not in DEVICES:
        raise ProbeError(f"device: expected one of {list(DEVICES)}, got {device!r}")

    model_seed = _reject_bool_int(kwargs["model_seed"], "model_seed")
    if not isinstance(model_seed, int) or model_seed < 0:
        raise ProbeError(f"model_seed: expected a non-negative int, got {model_seed!r}")

    sample_count = _require_positive_int(kwargs.get("sample_count", DEFAULT_SAMPLE_COUNT),
                                         "sample_count", maximum=MAX_SAMPLE_COUNT)
    if sample_count % 2 != 0 or sample_count < 4:
        raise ProbeError(
            f"sample_count: must be EVEN and >= 4 (equal halves across both "
            f"splits), got {sample_count!r}")
    batch_size = _require_positive_int(kwargs.get("batch_size", DEFAULT_BATCH_SIZE),
                                       "batch_size")
    warmup = kwargs.get("warmup_batches", DEFAULT_WARMUP_BATCHES)
    _reject_bool_int(warmup, "warmup_batches")
    if not isinstance(warmup, int) or warmup < 0:
        raise ProbeError(f"warmup_batches: expected an int >= 0, got {warmup!r}")
    repeats = _require_positive_int(kwargs.get("repeats", DEFAULT_REPEATS), "repeats")

    return ProbeRequest(
        source_run=kwargs["source_run"], output_dir=kwargs["output_dir"],
        arm=arm, model_seed=int(model_seed), mode=mode, backend=backend,
        device=device,
        max_wall_seconds=_require_positive_number(kwargs["max_wall_seconds"],
                                                  "max_wall_seconds"),
        max_rss_mib=_require_positive_number(kwargs["max_rss_mib"], "max_rss_mib"),
        max_vram_mib=_require_positive_number(kwargs["max_vram_mib"], "max_vram_mib"),
        max_output_mib=_require_positive_number(kwargs["max_output_mib"],
                                                "max_output_mib"),
        sample_count=sample_count, batch_size=batch_size,
        warmup_batches=warmup, repeats=repeats)


def resolve_device(request: ProbeRequest) -> torch.device:
    """Resolve the requested device or ERROR — never a silent CPU fallback."""
    if request.device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise ProbeError(
            "device: cuda requested but torch.cuda.is_available() is False; "
            "refusing to silently fall back to CPU (a skipped/absent GPU is "
            "never a measurement)")
    return torch.device("cuda")


# ---------------------------------------------------------------------------
# PERF-1E timing correctness: monotonic CPU walltime + REAL GPU-event timing
# ---------------------------------------------------------------------------

def sync_device(device):
    """Synchronize at a MEASUREMENT BOUNDARY only.

    On CUDA/ROCm this drains the device queue so a reported span includes the
    tail of the GPU's OWN work. It is NEVER called per-row inside the
    production path — only around measurement boundaries (span enter/exit,
    warmup completion, end-to-end close).
    """
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


class SpanTimer:
    """Walltime span with the correct clock for the resolved device.

    * CPU: ``time.monotonic`` — strictly monotonic, never wall-clock jumps.
    * CUDA/ROCm: a pair of real ``torch.cuda.Event`` objects recorded around
      the span PLUS ``torch.cuda.synchronize`` at the span boundary, so the
      elapsed milliseconds include the tail of the GPU's own queued work.
      Events are created per SPAN (measurement boundary), not per row.

    Used as a context manager; ``span.seconds`` is available after exit.
    """

    def __init__(self, device):
        self._device = torch.device(device) if isinstance(device, str) else device
        self._gpu = self._device.type == "cuda"
        self.seconds = 0.0  # filled by __exit__; only read AFTER the span ends
        self._start_event = None
        self._end_event = None
        self._t0 = None
        if self._gpu:
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        self._t0 = time.monotonic()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._gpu:
            self._end_event.record()
            # Boundary synchronization: the span ends only after the GPU's
            # own work up to the end event has completed.
            torch.cuda.synchronize(self._device)
            self.seconds = self._start_event.elapsed_time(self._end_event) / 1000.0
        else:
            self.seconds = time.monotonic() - self._t0
        return False

    @property
    def timing_method(self) -> str:
        return ("cuda_events_with_boundary_synchronize" if self._gpu
                else "time.monotonic (strictly monotonic CPU walltime)")


# ---------------------------------------------------------------------------
# Fixed deterministic sample (PERF-1A contract)
# ---------------------------------------------------------------------------

_SELECTION_RULE = ("even-floor distribution over each split's decision-time "
                   "ordered eligible rows, endpoints included, integer floor, "
                   "equal halves per split, no duplicates, no backfill")


@dataclass
class SampleSelection:
    entries: list
    indices: list          # global cache-order indices (train block first)
    digest: str
    per_split: int
    rule: str = _SELECTION_RULE


def select_sample(train, validation, sample_count: int) -> SampleSelection:
    """Deterministic fixed sample: even count (>=4), equal halves per split,
    evenly distributed positions including endpoints, ordered by split then
    decision time. Rejects splits that are too small (no duplicates/backfill).
    """
    if isinstance(sample_count, bool) or not isinstance(sample_count, int) \
            or sample_count < 4 or sample_count % 2 != 0:
        raise ProbeError(f"sample_count: even int >= 4 required, got {sample_count!r}")
    per_split = sample_count // 2
    train = sorted(list(train), key=lambda r: r.decision_at)
    validation = sorted(list(validation), key=lambda r: r.decision_at)
    if len(train) < per_split or len(validation) < per_split:
        raise ProbeError(
            f"sample selection needs >= {per_split} eligible rows per split; "
            f"got train={len(train)} validation={len(validation)} — refusing "
            "duplicates or silent backfill")

    def positions(n):
        return [(k * (n - 1)) // (per_split - 1) for k in range(per_split)]

    entries = []
    for split, rows in (("train", train), ("validation", validation)):
        n = len(rows)
        seen = set()
        for pos in positions(n):
            if pos in seen:
                raise ProbeError("sample selection produced a duplicate position")
            seen.add(pos)
            row = rows[pos]
            entries.append({
                "split": split, "position": pos,
                "global_index": pos if split == "train" else len(train) + pos,
                "decision_at": row.decision_at.isoformat(),
                "row_id": f"{split}:{pos}:{row.decision_at.isoformat()}",
            })
    canonical = json.dumps({"rule": _SELECTION_RULE, "entries": entries},
                           sort_keys=True, separators=(",", ":"))
    digest = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    indices = [e["global_index"] for e in entries]
    return SampleSelection(entries=entries, indices=indices, digest=digest,
                           per_split=per_split)


def partition_batches(indices, size: int):
    """Consecutive chunks of at most ``size`` INCLUDING the partial batch —
    identical partitioning to the legacy ``_chunk_indices``."""
    return [list(chunk) for chunk in _chunk_indices(list(indices), size)]


def phase_counters(*, batch_size: int, partitions_per_repeat: int,
                   warmup_batches: int, repeats: int) -> dict:
    """Exact requested-vs-measured counting; warmup NEVER counts as measured.

    ``requested_examples`` is one full pass over the partitioned sample
    (batch_size * partitions); warmup batches are reported separately and
    excluded from every measured counter, even on abort.
    """
    return {
        "batch_size": int(batch_size),
        "partitions_per_repeat": int(partitions_per_repeat),
        "repeats": int(repeats),
        "warmup_batches": int(warmup_batches),
        "warmup_examples": int(warmup_batches) * int(batch_size),
        "requested_examples": int(batch_size) * int(partitions_per_repeat),
        "measured_batches": int(repeats) * int(partitions_per_repeat),
        "measured_examples": int(repeats) * int(partitions_per_repeat) * int(batch_size),
    }


# ---------------------------------------------------------------------------
# Strictly read-only warm adapter over the HISTORICAL render cache
# ---------------------------------------------------------------------------

class ReadOnlyRenderCache:
    """STRICTLY read-only view over an existing V2Cache disk cache.

    Reads the per-row pickle via the cache's own stable key derivation,
    validates the entry structure, and COUNTS every read/deserialization.
    On a miss or invalid entry it raises :class:`WarmCacheMissError` and
    ABORTS — it never calls ``V2Cache.row`` (whose fallback would RENDER and
    WRITE against the historical cache) and never writes anything itself.
    """

    def __init__(self, cache: V2Cache, *, max_entry_bytes: int = _MAX_ENTRY_BYTES):
        if cache._disk_dir is None:
            raise ProbeError("warm probe requires an existing on-disk render cache")
        self._cache = cache
        self._max_entry_bytes = int(max_entry_bytes)
        self.counters = {"hits": 0, "misses": 0, "files_read": 0,
                         "bytes_read": 0, "deserializations": 0}

    def get(self, i: int):
        cache = self._cache
        if not 0 <= i < cache.row_count:
            raise IndexError(f"warm probe row {i} out of range")
        path = cache._disk_path(i)
        try:
            info = os.lstat(path)
        except OSError:
            self.counters["misses"] += 1
            raise WarmCacheMissError(f"warm cache miss: {path} does not exist")
        if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
            self.counters["misses"] += 1
            raise WarmCacheMissError(f"warm cache entry is not a regular file: {path}")
        if info.st_size > self._max_entry_bytes:
            self.counters["misses"] += 1
            raise WarmCacheMissError(f"warm cache entry oversize: {path}")
        with open(path, "rb") as fh:
            payload = fh.read()
        self.counters["files_read"] += 1
        self.counters["bytes_read"] += len(payload)
        try:
            data = pickle.loads(payload)
            image_flat, numeric, target = data["input"]
        except Exception as exc:
            self.counters["misses"] += 1
            raise WarmCacheMissError(f"warm cache entry corrupt: {path}") from exc
        self.counters["deserializations"] += 1
        arch = derive_architecture(cache._spec)
        channels, height, width = arch["input_shape"]
        if len(image_flat) != channels * height * width:
            self.counters["misses"] += 1
            raise WarmCacheMissError(f"warm cache entry shape mismatch: {path}")
        if len(numeric) != arch["numeric_input_dim"]:
            self.counters["misses"] += 1
            raise WarmCacheMissError(f"warm cache entry numeric dim mismatch: {path}")
        self.counters["hits"] += 1
        return tuple(image_flat), tuple(numeric), float(target)


# ---------------------------------------------------------------------------
# Batch construction — EXACT parity with the legacy CPU conversion path
# ---------------------------------------------------------------------------

def build_batch(triples, spec: dict, device):
    """Materialize ONE mini-batch with EXACTLY the legacy conversion steps:
    per-row ``torch.tensor(...).div_(255.0)`` on the device, float32 images,
    float32 targets, raw Python-float labels retained. Identical inputs give
    bit-identical outputs to ``cnn_v2_training._batch_tensors`` (contract:
    exact equality for unchanged CPU conversion, not a loose tolerance).
    """
    spec = validate_spec(spec)
    device = torch.device(device) if isinstance(device, str) else device
    arch = derive_architecture(spec)
    channels, height, width = arch["input_shape"]
    numeric_dim = arch["numeric_input_dim"]
    triples = list(triples)
    images = torch.empty((len(triples), channels, height, width),
                         dtype=torch.float32, device=device)
    numerics = (torch.empty((len(triples), numeric_dim), dtype=torch.float32,
                            device=device) if numeric_dim else None)
    targets = torch.empty(len(triples), dtype=torch.float32, device=device)
    raw_targets = []
    for k, (image_flat, numeric, target) in enumerate(triples):
        images[k] = torch.tensor(image_flat, dtype=torch.float32,
                                 device=device).div_(255.0) \
            .reshape(channels, height, width)
        if numeric_dim:
            if len(numeric) != numeric_dim:
                raise ValueError("numeric EMA dimension disagrees with spec")
            numerics[k] = torch.tensor(numeric, dtype=torch.float32, device=device)
        elif numeric:
            raise ValueError("unexpected numeric input for an EMA-free spec")
        targets[k] = torch.tensor(target, dtype=torch.float32, device=device)
        raw_targets.append(float(target))
    return images, numerics, targets, raw_targets


def v2_row_input_equivalent(row, candles, spec: dict):
    """The legacy cold-path row input, reused UNMODIFIED for measurement."""
    return v2_row_input(row, candles, spec)


# ---------------------------------------------------------------------------
# Measurement modes
# ---------------------------------------------------------------------------

def measure_warm(cache: V2Cache, indices, spec: dict, *, batch_size: int,
                 device="cpu", model=None) -> dict:
    """WARM measurement: historical cache read -> deserialize -> CPU batch ->
    host-to-device -> (optional frozen-model forward) -> result. STRICTLY
    read-only: the adapter aborts on any miss; nothing is ever written back.

    PERF-1E timing: every span uses :class:`SpanTimer` — monotonic CPU
    walltime on CPU, real CUDA events + boundary synchronization on
    GPU/ROCm (no per-row synchronizations). Inference runs under
    ``torch.no_grad()`` and is reported SEPARATELY from any forward/backward
    /optimizer cost; when NO model is supplied the forward component is
    marked NOT-APPLICABLE instead of being reported as a near-zero second.
    """
    device = torch.device(device) if isinstance(device, str) else device
    adapter = ReadOnlyRenderCache(cache)
    partitions = partition_batches(indices, batch_size)
    latencies = []
    t_read = t_batch = 0.0
    t_forward = None  # None == not applicable (no model supplied)
    predictions = []
    timing_methods = set()
    timed_operations = 0
    measured_object_devices = set()
    started = time.monotonic()
    for idxs in partitions:
        t_b0 = time.monotonic()
        with SpanTimer(device) as span:
            triples = [adapter.get(i) for i in idxs]
        t_read += span.seconds
        timing_methods.add(span.timing_method)
        timed_operations += 1
        with SpanTimer(device) as span:
            images, numerics, targets, raw = build_batch(triples, spec, device)
        t_batch += span.seconds
        timing_methods.add(span.timing_method)
        timed_operations += 1
        measured_object_devices.add(str(images.device))
        measured_object_devices.add(str(targets.device))
        if numerics is not None:
            measured_object_devices.add(str(numerics.device))
        if model is not None:
            with SpanTimer(device) as span:
                with torch.no_grad():
                    predictions.append(model(images, numerics))
            t_forward = (t_forward or 0.0) + span.seconds
            timing_methods.add(span.timing_method)
            timed_operations += 1
        sync_device(device)  # measurement boundary: include the device tail
        latencies.append(time.monotonic() - t_b0)
    sync_device(device)  # boundary: end-to-end includes the GPU's own tail
    end_to_end = time.monotonic() - started
    return {
        "mode": "warm",
        "kind": "warm_pipeline_read_only",
        "counters": {
            "cache_hits": adapter.counters["hits"],
            "cache_misses": adapter.counters["misses"],
            "files_read": adapter.counters["files_read"],
            "bytes_read": adapter.counters["bytes_read"],
            "deserializations": adapter.counters["deserializations"],
            "transfers_host_to_device": len(partitions),
        },
        "batch_latencies_seconds": latencies,
        "component_seconds": {
            "cache_read_deserialize": {"total_seconds": t_read,
                                       "method": "SpanTimer around strict "
                                       "read-only pickle read+validate per batch"},
            "batch_assembly": {"total_seconds": t_batch,
                               "method": "SpanTimer around legacy-exact tensor "
                               "conversion/div_(255)/device placement"},
            "frozen_forward_inference": {
                "total_seconds": t_forward,
                "applicable": model is not None,
                "method": ("SpanTimer + torch.no_grad around the frozen-model "
                           "forward" if model is not None else
                           "NOT-APPLICABLE: no model supplied; forward time is "
                           "NEVER reported as a near-zero second of negligible "
                           "model cost"),
            },
        },
        "timing_methods": sorted(timing_methods),
        "inference_context": "torch.no_grad()" if model is not None else None,
        "timed_operations": timed_operations,
        "measured_object_devices": sorted(measured_object_devices),
        "end_to_end_seconds": end_to_end,
        "prediction_count": len(predictions),
        "sample_indices": list(indices),
    }


def _array_conversion(raw: bytes, width: int, height: int) -> tuple:
    """Decode-stage output -> flattened CHW ints (mirrors tensor_values'
    optional-numpy conversion exactly; verified against tensor_values)."""
    try:
        import numpy as np
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
        flat = rgb.transpose(2, 0, 1).ravel().tolist()
        return tuple(int(v) for v in flat)
    except ImportError:  # pragma: no cover - numpy present in ap3 venv
        result = [0] * (3 * height * width)
        stride = width * 3
        for c in range(3):
            base = c * height * width
            for y in range(height):
                line = y * stride + c
                for x in range(width):
                    result[base + y * width + x] = raw[line + x * 3]
        return tuple(result)


def measure_cold_rows(candles, rows, spec: dict, *, min_history: int,
                      output_dir=None, persist: bool = True) -> dict:
    """COLD measurement on the probe's OWN rows/cache: history/window check,
    causal window, EMA, rasterization+PNG encode, PNG decode, array
    conversion and persistent write are timed SEPARATELY, each with a
    documented method. Writes only into ``output_dir`` (a NEW private dir);
    the source candles/rows are never modified.
    """
    spec = validate_spec(spec)
    arch = derive_architecture(spec)
    _, height, width = arch["input_shape"]
    periods = tuple(spec.get("ema_periods", ()))
    components = {
        "eligibility_history": {"total_seconds": 0.0, "applicable": True,
                                "method": "perf_counter around "
                                "_causal_history_count >= min_history per row"},
        "causal_window": {"total_seconds": 0.0, "applicable": True,
                          "method": "perf_counter around chart_images_v2."
                          "_consumed causal gate per row"},
        "rasterize_png_encode": {"total_seconds": 0.0, "applicable": True,
                                 "method": "perf_counter around render_candles "
                                 "(raster + stored-block PNG encode) per row"},
        "png_decode": {"total_seconds": 0.0, "applicable": True,
                       "method": "perf_counter around image_pixels_v2._decode "
                       "stored-block parse per row"},
        "array_conversion": {"total_seconds": 0.0, "applicable": True,
                             "method": "perf_counter around decode->CHW int "
                             "conversion (verified equal to tensor_values)"},
        "ema": {"total_seconds": 0.0, "applicable": bool(periods),
                "method": "perf_counter around numeric_input ema vector at the "
                "decision candle per row (0/not-applicable for the EMA-free arm)"},
        "persistent_write": {"total_seconds": 0.0,
                             "applicable": bool(persist and output_dir),
                             "method": "perf_counter around atomic pickle write "
                             "into the probe's OWN new cache dir"},
    }
    written = 0
    parity_checked = False
    out = None
    if persist and output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=False)
        os.chmod(out, 0o700)
    rows = list(rows)
    for row in rows:
        # Fail-closed BEFORE any heavy work: an ineligible row never enters a
        # cold measurement (shared Serie-1 eligibility, decision A). Timed as
        # its own component (history/window check).
        t_e0 = time.perf_counter()
        eligible = _causal_history_count(candles, row.decision_at) >= min_history
        t_e1 = time.perf_counter()
        components["eligibility_history"]["total_seconds"] += t_e1 - t_e0
        if not eligible:
            raise ProbeError(f"ineligible row reached cold measurement: "
                             f"{row.decision_at.isoformat()}")
        t0 = time.perf_counter()
        window = _consumed(candles, row.decision_at)
        t1 = time.perf_counter()
        png = render_candles(candles, spec=spec, decision_at=row.decision_at)
        t2 = time.perf_counter()
        raw = _decode(png, width, height)
        t3 = time.perf_counter()
        converted = _array_conversion(raw, width, height)
        t4 = time.perf_counter()
        if not parity_checked:
            # Guard: the separated conversion must equal the real fused path.
            if converted != tensor_values(png, spec=spec):
                raise ProbeError("cold array-conversion mirror diverges from "
                                 "tensor_values; refusing to report it")
            parity_checked = True
        numeric = ()
        if periods:
            from market_trader.cnn_v2_training import _ema_vector
            t5 = time.perf_counter()
            numeric = _ema_vector(candles, periods, row.decision_at)
            t6 = time.perf_counter()
            components["ema"]["total_seconds"] += t6 - t5
        if out is not None:
            t7 = time.perf_counter()
            path = out / f"{hashlib.sha256(row.decision_at.isoformat().encode()).hexdigest()}.pkl"
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            with open(tmp, "wb") as fh:
                pickle.dump({"input": (converted, numeric, float(row.target_return))},
                            fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
            t8 = time.perf_counter()
            components["persistent_write"]["total_seconds"] += t8 - t7
            written += 1
        components["causal_window"]["total_seconds"] += t1 - t0
        components["rasterize_png_encode"]["total_seconds"] += t2 - t1
        components["png_decode"]["total_seconds"] += t3 - t2
        components["array_conversion"]["total_seconds"] += t4 - t3
    return {
        "mode": "cold",
        "kind": "cold_render_components",
        "row_count": len(list(rows)),
        "component_seconds": components,
        "written_entries": written,
        "output_dir": str(output_dir) if (persist and output_dir) else None,
    }


@torch.no_grad()
def measure_compute_only(model: CnnV2Model, batches, *, repeats: int,
                         warmup_batches: int) -> dict:
    """COMPUTE-ONLY: repeatedly evaluate PRE-BUILT identical batches with the
    same FROZEN model state. NO optimizer step ever runs — this is an
    inference LOWER BOUND, not a full training-epoch time. Warmup batches are
    executed AND SYNCHRONIZED to completion BEFORE any measured span starts,
    and are excluded from every measured counter. Per-batch spans use real
    CUDA events + boundary synchronization on GPU/ROCm; CPU uses monotonic
    walltime. No per-row synchronizations are added anywhere.
    """
    batches = list(batches)
    if not batches:
        raise ProbeError("compute-only requires at least one pre-built batch")
    batch_sizes = [int(b[0].shape[0]) for b in batches]
    if len(set(batch_sizes)) != 1:
        raise ProbeError("compute-only requires identical batch sizes")
    device = batches[0][0].device
    before = _state_checksum(model)
    for _ in range(int(warmup_batches)):
        for images, numerics, _targets, _raw in batches:
            model(images, numerics)
    # Warmup COMPLETE (device drained) before the first measured span:
    sync_device(device)
    latencies = []
    timing_methods = set()
    started = time.monotonic()
    for _ in range(int(repeats)):
        for images, numerics, _targets, _raw in batches:
            with SpanTimer(device) as span:
                model(images, numerics)
            latencies.append(span.seconds)
            timing_methods.add(span.timing_method)
    sync_device(device)  # boundary: end-to-end includes the GPU's own tail
    end_to_end = time.monotonic() - started
    if _state_checksum(model) != before:
        raise ProbeError("compute-only model state changed; it must stay frozen")
    return {
        "mode": "compute-only",
        "kind": "inference_lower_bound",
        "is_training_step": False,
        "inference_context": "torch.no_grad()",
        "counters": phase_counters(batch_size=batch_sizes[0],
                                   partitions_per_repeat=len(batches),
                                   warmup_batches=warmup_batches,
                                   repeats=repeats),
        "batch_latencies_seconds": latencies,
        "timing_methods": sorted(timing_methods),
        "timed_operations": len(latencies),
        "measured_object_devices": sorted({str(b[0].device) for b in batches}
                                          | {str(next(model.parameters()).device)}),
        "end_to_end_seconds": end_to_end,
        "model_state_unchanged": True,
    }


def _state_checksum(model) -> str:
    digest = hashlib.sha256()
    for name, param in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(param.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Eligibility recount + results.json header discrepancy (KNOWN ISSUE surfacing)
# ---------------------------------------------------------------------------

def recount_eligibility(candles, train, validation, *, min_history: int) -> dict:
    """Independently recount ELIGIBLE rows (close_time <= decision_at with at
    least ``min_history`` causal candles). The probe NEVER trusts the
    results.json header counts."""
    train_ok = sum(1 for r in train
                   if _causal_history_count(candles, r.decision_at) >= min_history)
    val_ok = sum(1 for r in validation
                 if _causal_history_count(candles, r.decision_at) >= min_history)
    return {"train": train_ok, "validation": val_ok,
            "total": train_ok + val_ok}


def describe_cohort_discrepancy(header_counts: dict, recount: dict) -> dict:
    """Report BOTH the stored header counts and the independent recount plus
    the delta — the known Serie-1 issue is surfaced, never silently fixed."""
    header = {"train": int(header_counts["train"]),
              "validation": int(header_counts["validation"])}
    recounted = {"train": int(recount["train"]),
                 "validation": int(recount["validation"])}
    return {
        "header": header,
        "recount": dict(recount),
        "recount_split": recounted,
        "agrees": header == recounted,
        "delta_train": recounted["train"] - header["train"],
        "delta_validation": recounted["validation"] - header["validation"],
        "note": ("results.json cohort header stores RAW split counts; the fit "
                 "actually consumed the ELIGIBLE subset after min_history "
                 "filtering. Artifacts are frozen — this discrepancy is "
                 "reported, not repaired."),
    }


# ---------------------------------------------------------------------------
# Supervisor: hard limits, captured child PID, own-children-only teardown
# ---------------------------------------------------------------------------

def _child_rss_mib(pid: int):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        return None
    return None


def supervise(command, *, max_wall_seconds: float, max_rss_mib: float,
              poll_interval: float = 0.1, observer=None,
              observer_required: bool = False) -> dict:
    """Run ``command`` as a child in its OWN process group with a hard wall
    limit and an RSS cap. On overrun, stop ONLY this supervisor's own child
    process group (never anything else on the host), document the abort, and
    never auto-retry. Returns the documented supervision result.

    §H-M optional, behaviour-neutral observer hook: ``observer`` may be a
    callable ``observer(pid, proc)`` OR an object exposing
    ``child_spawned(pid)`` (the §H-M1 telemetry-sampler protocol) — called
    ONCE immediately after the child is spawned, so a diagnosis layer can
    watch the CAPTURED OWN child pid. An optional ``pre_kill(reason)``
    attribute (callable or method) is invoked immediately BEFORE the SIGKILL
    of the own child group as a best-effort LAST-moment snapshot. The hooks
    MUST be quick; observer failures NEVER alter enforcement — they are
    contained, reported via ``observer_error``, and the hard limits, cap
    checks and teardown behave EXACTLY as without an observer.

    §H-MR2 opt-in MANDATORY-observer contract (keyword-only,
    DEFAULT ``observer_required=False`` => behaviour-neutral for EVERY
    existing caller): with ``observer_required=True`` the observer MUST
    expose ``poll_failure()`` returning ``None`` or a reason string — a
    NON-BLOCKING, PURELY IN-MEMORY fatal-status probe (NO I/O, never
    waiting on a sampler I/O lock). Every supervisor tick checks it AFTER
    the hard wall/RSS cap checks, so a CAP violation always stays the
    PRIMARY abort reason. On a telemetry failure ONLY the own child is
    stopped, the reason is secured in the result (``telemetry_failure``),
    and there is NO auto-retry. A PID-binding (spawn-hook) failure in
    mandatory mode aborts the own running job immediately (kill priority —
    no other diagnostic work first). Without an observer / without
    mandatory mode the previous behaviour and return contracts are
    UNCHANGED (an extra ``telemetry_failure`` key appears ONLY in
    mandatory mode).
    """
    max_wall_seconds = float(max_wall_seconds)
    max_rss_mib = float(max_rss_mib)
    if not math.isfinite(max_wall_seconds) or max_wall_seconds <= 0:
        raise ProbeError("supervise: max_wall_seconds must be positive finite")
    if not math.isfinite(max_rss_mib) or max_rss_mib <= 0:
        raise ProbeError("supervise: max_rss_mib must be positive finite")
    if observer_required:
        if observer is None:
            raise ProbeError(
                "supervise: observer_required=True mandates an observer "
                "(mandatory H-diagnosis telemetry); refusing to start a "
                "child without it — fail closed, NO child start (§H-MR2)")
        if not callable(getattr(observer, "poll_failure", None)):
            raise ProbeError(
                "supervise: observer_required=True requires a non-blocking, "
                "in-memory poll_failure() on the observer (§H-MR2)")
    started = datetime.now(timezone.utc).isoformat()
    t_start = time.monotonic()
    proc = subprocess.Popen(list(command), start_new_session=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    pid = proc.pid
    observer_error = None
    telemetry_failure = None

    def _note_observer_error(where, exc):
        nonlocal observer_error
        msg = f"{where} observer: {type(exc).__name__}: {exc}"
        observer_error = msg if observer_error is None else \
            f"{observer_error}; {msg}"

    def _close_pipes():
        # Reap OUR child only; stdout/stderr pipes are always closed.
        for pipe in (getattr(proc, "stdout", None),
                     getattr(proc, "stderr", None)):
            try:
                if pipe is not None:
                    pipe.close()
            except AttributeError:
                pass

    def _poll_observer_failure():
        """§H-MR2: NON-BLOCKING, in-memory poll of the mandatory observer.
        An exception from poll_failure() is ITSELF a documented failure
        (fail closed), never a silent pass."""
        hook = getattr(observer, "poll_failure", None)
        if not callable(hook):
            return "observer exposes no callable poll_failure()"
        try:
            value = hook()
        except Exception as exc:
            return f"poll_failure raised: {type(exc).__name__}: {exc}"
        return None if value is None else str(value)

    if observer is not None:
        try:
            spawn_hook = getattr(observer, "child_spawned", None)
            if callable(spawn_hook):
                spawn_hook(int(pid))
            else:
                observer(int(pid), proc)
        except Exception as exc:
            if observer_required:
                # §H-MR2: a PID-binding failure in MANDATORY mode aborts
                # the OWN running job immediately — kill priority (nothing
                # blocking/diagnostic first), documented, no auto-retry.
                telemetry_failure = (
                    f"child PID binding failed: {type(exc).__name__}: {exc}")
                try:
                    os.killpg(proc.pid, 9)
                except ProcessLookupError:
                    pass
                rc = proc.wait()
                _close_pipes()
                return {
                    "status": "aborted",
                    "reason": (f"aborted: mandatory telemetry failure "
                               f"({telemetry_failure}); own child stopped, "
                               "no auto-retry"),
                    "exit_code": int(rc),
                    "pid": int(pid),
                    "child_killed": True,
                    "started_utc": started,
                    "finished_utc": datetime.now(timezone.utc).isoformat(),
                    "observer_error": telemetry_failure,
                    "telemetry_failure": telemetry_failure,
                }
            _note_observer_error("spawn", exc)

    def _pre_kill_snapshot(reason):
        if observer_required:
            # §H-MR1 KILL PRIORITY: in the mandatory-diagnosis path NOTHING
            # that can block/delay (diagnostic callbacks, sampler locks,
            # thread joins, /proc reads, flush/fsync) sits between the
            # detected violation and the SIGKILL of the OWN child group.
            return
        if observer is None:
            return
        hook = getattr(observer, "pre_kill", None)
        if not callable(hook):
            return
        try:
            hook(reason)
        except Exception as exc:  # contained: the kill proceeds regardless
            _note_observer_error("pre_kill", exc)

    deadline = t_start + max_wall_seconds
    status, reason, killed = "completed", None, False
    try:
        while True:
            remaining = deadline - time.monotonic()
            try:
                rc = proc.wait(timeout=min(poll_interval, max(remaining, 0.001)))
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    killed = True
                    reason = (f"aborted: hard wall-clock limit exceeded "
                              f"({max_wall_seconds}s)")
                    _pre_kill_snapshot(reason)
                    try:
                        os.killpg(proc.pid, 9)
                    except ProcessLookupError:
                        pass
                    rc = proc.wait()
                    if observer_required:
                        # §H-MR2: POST-kill bookkeeping ONLY — the cap
                        # reason above stays PRIMARY; a telemetry fault is
                        # reported ADDITIONALLY, never overwriting it.
                        failure = _poll_observer_failure()
                        if failure is not None and \
                                telemetry_failure is None:
                            telemetry_failure = failure
                    break
                rss = _child_rss_mib(pid)
                if rss is not None and rss > max_rss_mib:
                    killed = True
                    reason = (f"aborted: child RSS {rss:.1f} MiB exceeded the "
                              f"cap {max_rss_mib:.1f} MiB")
                    _pre_kill_snapshot(reason)
                    try:
                        os.killpg(proc.pid, 9)
                    except ProcessLookupError:
                        pass
                    rc = proc.wait()
                    if observer_required:
                        # §H-MR2: POST-kill bookkeeping ONLY — the cap
                        # reason above stays PRIMARY; a telemetry fault is
                        # reported ADDITIONALLY, never overwriting it.
                        failure = _poll_observer_failure()
                        if failure is not None and \
                                telemetry_failure is None:
                            telemetry_failure = failure
                    break
                if observer_required:
                    # §H-MR2: checked in EVERY tick AFTER the hard cap
                    # checks — the cap reason, if any, stays primary.
                    failure = _poll_observer_failure()
                    if failure is not None:
                        killed = True
                        telemetry_failure = failure
                        reason = (f"aborted: mandatory telemetry failure "
                                  f"({failure}); own child stopped, "
                                  "no auto-retry")
                        try:
                            os.killpg(proc.pid, 9)
                        except ProcessLookupError:
                            pass
                        rc = proc.wait()
                        break
    finally:
        _close_pipes()
    if killed:
        status = "aborted"
    elif rc != 0:
        status = "failed"
        reason = f"child exit code {rc}"
    else:
        status = "completed"
        reason = None
    if observer_required and status == "completed":
        # §H-MR2: child-exit 0 alone is NOT enough — re-check the
        # mandatory diagnosis once more after the child exit (the deeper
        # telemetry FINALIZATION re-check happens in the job/CLI layer).
        failure = _poll_observer_failure()
        if failure is not None:
            status = "aborted"
            telemetry_failure = failure
            reason = (f"aborted: mandatory telemetry failure detected after "
                      f"child exit ({failure}); child-exit 0 alone is NOT "
                      "a success (§H-MR2)")
    result = {
        "status": status,
        "reason": reason,
        "exit_code": int(rc),
        "pid": int(pid),
        "child_killed": bool(killed),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    if observer is not None:
        result["observer_error"] = observer_error
    if observer_required:
        result["telemetry_failure"] = telemetry_failure
    return result


# ---------------------------------------------------------------------------
# Source identity checks (fail-closed; never load arbitrary foreign pickles)
# ---------------------------------------------------------------------------

def verify_source_artifact(path, *, max_bytes: int) -> dict:
    """Verify one source artifact: must exist, be a REGULAR file (no
    symlinks), owned by the current user, and within ``max_bytes``. Weak old
    cache keys are not provenance; anything unconfirmed fails closed."""
    path = Path(path)
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise ProbeError(f"source artifact missing/unreadable: {path}") from exc
    if stat.S_ISLNK(info.st_mode):
        raise ProbeError(f"source artifact is a symlink (refused): {path}")
    if not stat.S_ISREG(info.st_mode):
        raise ProbeError(f"source artifact is not a regular file: {path}")
    if info.st_uid != os.getuid():
        raise ProbeError(f"source artifact not owned by the current user: {path}")
    if info.st_size > max_bytes:
        raise ProbeError(f"source artifact exceeds allowed size: {path} "
                         f"({info.st_size} > {max_bytes})")
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(),
            "size": info.st_size}


# ---------------------------------------------------------------------------
# PERF-1E genuine GPU evidence (fixes the prior GPU-evidence gap): collected
# FROM REAL EXECUTION on a real GPU, validated fail-closed. Mocked events,
# cuda_available=True, or a skipped run are NEVER accepted as proof.
# ---------------------------------------------------------------------------

def collect_gpu_evidence(device, *, model=None, tensors=(),
                         device_strings=(), timed_operations: int = 0) -> dict:
    """Collect GENUINE GPU evidence from real execution on a real GPU.

    Records: the resolved device + its identity/runtime, the devices of the
    supplied model parameters and tensors (each must actually BE a cuda
    device — a CPU sneak-over fails closed), the count of correctly-timed
    operations (spans measured with real CUDA events + boundary sync), and
    THIS PROCESS's own peak memory from the torch caching allocator
    (allocated vs reserved, namespaced scope named explicitly). Foreign
    processes'/driver-wide VRAM usage is never reported as own consumption.

    Raises :class:`ProbeError` when no CUDA/ROCm device is present — a
    missing GPU is refused/skipped, NEVER silently replaced by CPU numbers.
    """
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type != "cuda":
        raise ProbeError(
            f"collect_gpu_evidence: a CUDA/ROCm device is required, got {dev}; "
            "CPU measurements carry NO GPU evidence (never fabricated)")
    if not torch.cuda.is_available():
        raise ProbeError(
            "collect_gpu_evidence: cuda requested but torch.cuda.is_available() "
            "is False; refusing to collect 'evidence' without a GPU (no silent "
            "CPU fallback, no mocked proof)")
    torch.cuda.synchronize(dev)
    props = torch.cuda.get_device_properties(dev)
    assignments = []
    if model is not None:
        param = next(model.parameters(), None)
        assignments.append({"object": "model",
                            "device": str(param.device) if param is not None
                                      else None})
    for k, tensor in enumerate(tensors):
        tensor = torch.as_tensor(tensor) if not isinstance(tensor, torch.Tensor) \
            else tensor
        assignments.append({"object": f"tensor[{k}]",
                            "device": str(tensor.device)})
    for k, device_string in enumerate(device_strings):
        # Devices of objects that REALLY existed during the measured phase
        # (e.g. the model / batch tensors built inside the measurement).
        assignments.append({"object": f"measured_object[{k}]",
                            "device": str(device_string)})
    return {
        "collected": True,
        "resolved_device": str(dev),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "device_name": getattr(props, "name", None),
        "device_total_memory_mib": round(props.total_memory / (1024 * 1024), 1),
        "runtime": {
            "torch": torch.__version__,
            "cuda": getattr(torch.version, "cuda", None),
            "hip": getattr(torch.version, "hip", None),
        },
        "observed_device_assignments": assignments,
        "event_timed_operations": int(timed_operations),
        "timing_method": "real torch.cuda.Event pairs with synchronize at "
                         "measurement boundaries (SpanTimer)",
        "peak_allocated_mib": round(
            torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 3),
        "peak_reserved_mib": round(
            torch.cuda.max_memory_reserved(dev) / (1024 * 1024), 3),
        "memory_scope": (
            "OWN-process torch caching-allocator counters ONLY "
            "(torch.cuda.max_memory_allocated / max_memory_reserved for the "
            "resolved device, baseline reset at run start): 'allocated' = "
            "bytes of live tensors THIS process requested, 'reserved' = "
            "bytes held by THIS process's allocator cache. Driver-wide VRAM "
            "or OTHER processes' usage is NOT own consumption and is never "
            "reported here."),
    }


def validate_gpu_evidence(evidence) -> list:
    """Fail-closed completeness check of collected GPU evidence. Returns the
    list of problems; an EMPTY list means genuine, complete proof. Anything
    mocked, empty, CPU-tainted or missing is rejected."""
    issues = []
    if not isinstance(evidence, dict) or not evidence.get("collected"):
        return ["gpu evidence was never collected from real execution "
                "(skipped/mocked runs are NOT proof)"]
    resolved = str(evidence.get("resolved_device", ""))
    if not resolved.startswith("cuda"):
        issues.append(f"resolved device is not a cuda device: {resolved!r}")
    if not evidence.get("torch_cuda_available"):
        issues.append("torch.cuda.is_available() was False at collection time")
    ops = evidence.get("event_timed_operations")
    if isinstance(ops, bool) or not isinstance(ops, int) or ops < 1:
        issues.append("no correctly-timed GPU operations were measured "
                      "(event-timed operation count must be >= 1)")
    for key in ("peak_allocated_mib", "peak_reserved_mib"):
        value = evidence.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) < 0:
            issues.append(f"{key} missing/non-finite/negative")
    if not any("peak_" in issue for issue in issues):
        try:
            if float(evidence["peak_reserved_mib"]) < \
                    float(evidence["peak_allocated_mib"]):
                issues.append("peak_reserved_mib < peak_allocated_mib "
                              "(allocator counters inconsistent)")
        except (KeyError, TypeError, ValueError):
            pass
    scope = str(evidence.get("memory_scope", "")).lower()
    if "own" not in scope or "allocator" not in scope:
        issues.append("memory scope does not name the OWN-process torch "
                      "allocator measurement scope")
    for assignment in evidence.get("observed_device_assignments", []):
        device_str = str(assignment.get("device") or "")
        if not device_str.startswith("cuda"):
            issues.append(f"observed object {assignment.get('object')!r} is "
                          f"not on a cuda device: {device_str!r} (a CPU "
                          "sneak-over is never GPU proof)")
    return issues


def reset_gpu_peak_baseline(device):
    """Reset THIS process's allocator peak counters so a later reading
    reflects the measured phase only (own-process scope)."""
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)


# ---------------------------------------------------------------------------
# PERF-1E bounded diagnostic profile of fit_numeric_zscore cost.
# DIAGNOSTIC ONLY: the subset stats are DISCARDED and must NEVER be used as
# full training statistics in real runs or caches.
# ---------------------------------------------------------------------------

def profile_fit_numeric_zscore(candles, train_rows, periods, *, spec=None,
                               subset_size: int = DEFAULT_DIAGNOSTIC_SUBSET_ROWS,
                               stop_threshold_seconds: float =
                               DEFAULT_ZSCORE_STOP_THRESHOLD_SECONDS) -> dict:
    """BOUNDED diagnostic measurement of the ``fit_numeric_zscore`` cost.

    ``fit_numeric_zscore`` calls ``_ema_vector`` once per TRAIN row, and each
    call recomputes the causal history/EMA from scratch — a plausible setup
    cost. This profiler runs the REAL fit on at most ``subset_size``
    deterministic, evenly distributed TRAIN rows (endpoints included),
    measures monotonic walltime, reports the per-row cost and a LINEAR
    extrapolation to the full cohort, and states a verdict. If the
    extrapolation exceeds ``stop_threshold_seconds`` the verdict is to STOP
    and present the finding — never to blindly start a full-cohort fit.

    The subset's fitted stats are DISCARDED here (``stats_discarded=True``);
    they are cost diagnostics and must never enter real runs or caches.
    """
    if isinstance(subset_size, bool) or not isinstance(subset_size, int) \
            or subset_size < 1 or subset_size > MAX_DIAGNOSTIC_SUBSET_ROWS:
        raise ProbeError(
            f"subset_size: expected an int in [1, {MAX_DIAGNOSTIC_SUBSET_ROWS}], "
            f"got {subset_size!r}")
    if not math.isfinite(stop_threshold_seconds) or stop_threshold_seconds <= 0:
        raise ProbeError("stop_threshold_seconds: positive finite required")
    periods = tuple(int(p) for p in periods)
    rows = list(train_rows)
    if not periods:
        return {"applicable": False,
                "reason": "EMA-free arm: nothing to fit, nothing to profile"}
    if not rows:
        raise ProbeError("profiling needs a non-empty eligible TRAIN row set")
    n = min(subset_size, len(rows))
    ordered = sorted(rows, key=lambda r: r.decision_at)
    if n == 1:
        positions = [0]
    else:
        positions = [(k * (len(ordered) - 1)) // (n - 1) for k in range(n)]
    subset = [ordered[p] for p in positions]
    started = time.monotonic()
    stats = fit_numeric_zscore(candles, subset, periods, spec=spec)
    elapsed = time.monotonic() - started
    del stats  # DISCARDED: diagnostic cost only, never training stats
    per_row = elapsed / n
    extrapolated = per_row * len(ordered)
    tenable = extrapolated <= stop_threshold_seconds
    return {
        "applicable": True,
        "diagnostic_only": True,
        "stats_discarded": True,
        "note": "cost diagnostic on a bounded subset; the subset stats are "
                "discarded and MUST NOT be used as full training statistics "
                "in real runs or caches",
        "subset_rows": n,
        "full_cohort_train_rows": len(ordered),
        "subset_wall_seconds": elapsed,
        "seconds_per_train_row": per_row,
        "extrapolated_full_fit_seconds_linear": extrapolated,
        "stop_threshold_seconds": stop_threshold_seconds,
        "verdict": ("tenable_within_threshold_but_still_diagnostic"
                    if tenable else
                    "STOP_and_present_finding_do_not_start_blind_full_fit"),
    }


# ---------------------------------------------------------------------------
# Versioned report: market-trader.serie1-performance.v2
# ---------------------------------------------------------------------------

@dataclass
class SourceBundle:
    """Everything a measurement consumes, injected so synthetic verification
    never touches real data. The real loader (below) rebuilds it from a
    verified source run; tests inject hand-built bundles."""
    candles: tuple
    train: list
    validation: list
    spec_signature: str
    header_counts: dict
    identities: dict = field(default_factory=dict)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_state() -> dict:
    repo_root = str(Path(__file__).resolve().parents[2])
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10,
                                cwd=repo_root).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"],
                                    capture_output=True, text=True, timeout=10,
                                    cwd=repo_root).stdout.strip())
        return {"commit": commit or None, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def init_report(request: ProbeRequest) -> dict:
    """Skeleton of the versioned report with EVERY contractual section.
    'measured' and 'projected' stay explicitly separate throughout."""
    mem_available_mib = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    mem_available_mib = round(int(line.split()[1]) / 1024.0, 1)
                    break
    except OSError:
        pass
    disk = shutil.disk_usage(request.output_dir if os.path.isdir(request.output_dir)
                             else os.path.sep)
    return {
        "format": REPORT_FORMAT,
        "status": "pending",
        "exit_code": None,
        "reason": None,
        "started_utc": _utc_now(),
        "finished_utc": None,
        "provenance": {
            "git": _git_state(),
            "arm": request.arm,
            "spec_signature": input_signature(ARMS[request.arm]),
            "mode": request.mode,
            "backend": request.backend,
            "model_seed": request.model_seed,
            "source_identities": None,
            "sample_manifest": None,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "rocm": getattr(torch.version, "hip", None),
            "cuda_available": bool(torch.cuda.is_available()),
            "device_requested": request.device,
            "device_resolved": None,
            "threads": torch.get_num_threads(),
            "platform": platform.platform(),
        },
        "budget": {
            "max_wall_seconds": request.max_wall_seconds,
            "max_rss_mib": request.max_rss_mib,
            "max_vram_mib": request.max_vram_mib,
            "max_output_mib": request.max_output_mib,
            "effective_caps": {"wall": request.max_wall_seconds,
                               "rss_mib": request.max_rss_mib,
                               "vram_mib": request.max_vram_mib,
                               "output_mib": request.max_output_mib},
        },
        "counts": {"requested": {"sample_count": request.sample_count,
                                 "batch_size": request.batch_size,
                                 "warmup_batches": request.warmup_batches,
                                 "repeats": request.repeats},
                   "measured": None},
        "timings": None,
        "io_counters": None,
        # PERF-1E: setup costs get their OWN section — source verification /
        # hashes, eligibility, train-only normalization-stats fit, cache
        # build/open/verify and model construction stay inside the hard total
        # budget but are NEVER folded into an alleged warm-epoch time.
        "setup": {
            "phases": {},
            "total_seconds": None,
            "note": "setup phases are measured separately from the warm/"
                    "measured path; they count against the hard total budget "
                    "but must not disappear into a warm-epoch time",
        },
        "resources": {
            "initial_free_memory_mib": mem_available_mib,
            "initial_free_disk_bytes": disk.free,
            "peak_rss_mib": None,
            "gpu_peak_mib": None,
            "gpu_measurement": "unavailable",
            "output_bytes": None,
        },
        "measured": None,
        "projected": {"assumptions": [
            "no projection is asserted before a measurement completes; the "
            "sections stay explicitly separate at all times",
        ], "estimates": {}},
        "bottlenecks": [],
        "cohort_discrepancy": None,
        "diagnostics": {"fit_numeric_zscore_profile": None},
        "gpu_evidence": {
            "requested_device": request.device,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "collected": False,
            "problems": None,
            "note": ("a skipped/absent GPU measurement is never reported as a "
                     "zero-second success; skipped is NOT GPU proof; 'completed' "
                     "is reachable ONLY with genuine collected evidence"),
        },
    }


def rank_bottlenecks(component_seconds: dict) -> list:
    """Ranked proven bottlenecks from MEASURED component times only. Accepts
    either ``{name: seconds}`` or ``{name: {"total_seconds": s, ...}}``."""
    items = []
    for name, value in component_seconds.items():
        if isinstance(value, dict):
            if not value.get("applicable", True):
                continue
            seconds = float(value["total_seconds"])
        else:
            seconds = float(value)
        items.append((name, seconds))
    total = sum(seconds for _name, seconds in items) or 1.0
    ranked = [{"component": name, "seconds": seconds, "share": seconds / total}
              for name, seconds in sorted(items, key=lambda kv: -kv[1])]
    return ranked


_CANDIDATE_MAP = (
    ("deserial", "PERF-1C compact array/memmap cache with contiguous CPU "
                 "batches (replaces the per-row pickle re-read)"),
    ("disk", "PERF-1C compact array/memmap cache with contiguous CPU batches"),
    ("read", "PERF-1C compact array/memmap cache with contiguous CPU batches"),
    ("raster", "direct pixel path without the PNG roundtrip (follow-up "
               "candidate, needs its own audit)"),
    ("png", "direct pixel path without the PNG roundtrip (follow-up candidate)"),
    ("forward", "batch-level host-to-device transfer bundling (PERF-1C step 2)"),
    ("compute", "batch-level host-to-device transfer bundling"),
)


def next_change_decision(ranked: list) -> dict:
    """DECIDE exactly ONE next change from the ranked measured bottlenecks —
    no pre-fixed two-hour promise, no GPU-utilization quota."""
    if not ranked:
        return {"candidate": None,
                "rationale": "no measured component times; nothing decided"}
    top = ranked[0]
    rationale = (f"largest measured component '{top['component']}' at "
                 f"{top['seconds']:.3f}s ({top['share']:.1%} of measured "
                 f"component time)")
    for needle, candidate in _CANDIDATE_MAP:
        if needle in top["component"].lower():
            return {"candidate": candidate, "rationale": rationale}
    return {"candidate": "review the measured spread before choosing; no "
                         "change implied by this run alone",
            "rationale": rationale}


def seal_report(report: dict, *, status: str, exit_code: int, reason) -> dict:
    """Seal the report; ENFORCE that a cuda request can ONLY be sealed
    'completed' when GENUINE GPU evidence was collected from real execution
    (no false GPU acceptance, no fake 0.0, no mocked proof). A missing or
    incomplete proof downgrades to 'failed' with a CONSISTENT NON-ZERO exit
    code (EXIT_CODE_MISSING_GPU_EVIDENCE), never exit 0 at status=failed."""
    if status not in ("completed", "aborted", "failed", "skipped"):
        raise ProbeError(f"seal_report: unknown status {status!r}")
    ru_maxrss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":  # pragma: no cover - Linux server
        ru_maxrss_kib *= 1024
    report["resources"]["peak_rss_mib"] = round(ru_maxrss_kib / 1024.0, 1)
    if report["environment"]["device_requested"] == "cuda":
        evidence = report.get("gpu_evidence") or {}
        problems = validate_gpu_evidence(evidence)
        # Cross-check against the LIVE runtime state of THIS process: an
        # evidence blob claiming real collection while the environment says
        # no CUDA/ROCm runtime exists is fabricated/mocked -> rejected.
        if evidence.get("collected") and \
                not report["environment"].get("cuda_available"):
            problems.append("evidence claims real collection but this "
                            "process reports cuda_available=False "
                            "(fabricated/mocked proof is never accepted)")
        if report["environment"].get("device_resolved") is None and \
                evidence.get("collected"):
            problems.append("no resolved device was recorded for a collected "
                            "evidence blob (inconsistent report)")
        evidence["problems"] = problems
        measured_ok = (report["resources"].get("gpu_measurement") == "measured"
                       and not problems)
        if not measured_ok:
            if status == "completed":
                status = "failed"
            gpu_note = ("gpu measurement lacks genuine collected evidence "
                        f"(problems: {'; '.join(problems) or 'not measured'}): "
                        "refusing to accept without GPU proof (never a "
                        "zero-second success; mocked/skipped is NOT proof)")
            reason = f"{reason}; {gpu_note}" if reason else gpu_note
            # Consistent NON-ZERO exit code whenever proof is missing:
            if exit_code == 0:
                exit_code = EXIT_CODE_MISSING_GPU_EVIDENCE
            elif exit_code < 0:
                exit_code = EXIT_CODE_MISSING_GPU_EVIDENCE
    report["status"] = status
    report["exit_code"] = int(exit_code)
    report["reason"] = reason
    report["finished_utc"] = _utc_now()
    return report


def _median(values):
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


# ---------------------------------------------------------------------------
# Real source loader (used only by the commissioned real run; fail-closed)
# ---------------------------------------------------------------------------

class _LoadedRow:
    __slots__ = ("decision_at", "target_return")

    def __init__(self, decision_at, target_return):
        self.decision_at = decision_at
        self.target_return = target_return


def load_source_bundle(source_run, arm: str, *, min_history: int = 50) -> SourceBundle:
    """Rebuild the source bundle from a VERIFIED Serie-1 run directory:
    results.json (format-checked), cohort/training-data.json rows and the
    development dataset (checksum-verified via storage.load_dataset). Every
    artifact is identity-checked; anything unconfirmed fails closed. Dev-only:
    candles reaching the reserved 2025 window abort the load."""
    from decimal import Decimal

    from market_trader.reference import _TEST
    from market_trader.storage import load_dataset
    from market_trader.training_data import OPEN_TRAINING_DATA_FORMAT

    root = Path(source_run)
    if not root.is_dir() or root.is_symlink():
        raise ProbeError(f"source run must be a real directory: {root}")
    results_path = root / "results.json"
    verify_source_artifact(results_path, max_bytes=16 * 1024 * 1024)
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if results.get("format") != "market-trader.serie1-results.v1":
        raise ProbeError("results.json: unsupported format (fail-closed)")
    training_path = root / "cohort" / "training-data.json"
    verify_source_artifact(training_path, max_bytes=256 * 1024 * 1024)
    training = json.loads(training_path.read_text(encoding="utf-8"))
    if training.get("format") != OPEN_TRAINING_DATA_FORMAT:
        raise ProbeError("training-data.json: unsupported format (fail-closed)")
    dev_path = root / "cohort" / "development-dataset.json"
    verify_source_artifact(dev_path, max_bytes=4 * 1024 * 1024 * 1024)
    stored = load_dataset(dev_path)
    candles = tuple(stored.dataset.candles)
    if any(candle.close_time >= _TEST for candle in candles):
        raise ProbeError("reserved 2025 candles reached the development window")

    def rows_of(split):
        return [_LoadedRow(datetime.fromisoformat(item["decision_at"]),
                           float(Decimal(str(item["target_return"]))))
                for item in training["splits"][split]]

    train = rows_of("train")
    validation = rows_of("validation")
    if training["splits"].get("test"):
        raise ProbeError("test split must remain empty (2025 holdout)")
    spec = ARMS[arm]
    sig = input_signature(spec)
    recorded = {row.get("spec_signature") for row in results.get("results", [])
                if row.get("arm") == arm}
    if recorded and recorded != {sig}:
        raise ProbeError(f"arm {arm!r} spec signature disagrees with results.json")
    identities = {
        "results.json": verify_source_artifact(results_path, max_bytes=16 * 1024 * 1024)["sha256"],
        "training-data.json": verify_source_artifact(training_path, max_bytes=256 * 1024 * 1024)["sha256"],
        "development-dataset.json": stored.manifest.artifact_id,
    }
    return SourceBundle(candles=candles, train=train, validation=validation,
                        spec_signature=sig,
                        header_counts={"train": int(results["cohort"]["train"]),
                                       "validation": int(results["cohort"]["validation"])},
                        identities=identities)


def _warm_cache_for(source: SourceBundle, request: ProbeRequest,
                    eligible_train: list, eligible_val: list):
    """Build the LAZY historical cache view for the warm mode over the SAME
    eligible rows (same order) the historical cache was built from, so the
    stable per-row disk keys reconcile. Constructing a V2Cache never writes;
    only the read-only adapter reads, and it aborts on any miss instead of
    falling back to a writing render."""
    root = Path(request.source_run)
    cache_dir = root / "render-cache" / request.arm
    if not cache_dir.is_dir():
        raise ProbeError(f"historical render cache missing: {cache_dir}")
    return V2Cache(eligible_train + eligible_val, source.candles,
                   ARMS[request.arm], train_count=len(eligible_train),
                   cache_dir=str(cache_dir),
                   cache_key=_cohort_fingerprint(source.candles))


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_probe(request: ProbeRequest, *, source_provider=None,
              warm_cache_provider=None, output_root=None) -> dict:
    """Execute ONE bounded probe and write performance.json into the request's
    NEW private output directory. Providers allow synthetic verification
    without real data; the default providers load the verified source run.

    Returns the sealed report. Aborts (cache miss, budget, identity failure)
    are DOCUMENTED in the report with status/reason/exit code — never retried
    and never reported as success.
    """
    report = init_report(request)
    exit_code = 0
    status = "completed"
    reason = None
    try:
        device = resolve_device(request)
        report["environment"]["device_resolved"] = str(device)
        if device.type == "cuda":
            # OWN-process allocator baseline: later peak readings reflect the
            # measured phase of THIS process only — never foreign VRAM.
            reset_gpu_peak_baseline(device)
        # ---- SETUP PHASES (PERF-1E): timed SEPARATELY from the measured
        # path; they count against the hard total budget (the supervisor's
        # wall limit covers the whole child) but never disappear into an
        # alleged warm-epoch time.
        setup_phases = report["setup"]["phases"]
        t_setup_start = time.monotonic()
        t0 = time.monotonic()
        source = source_provider() if source_provider else \
            load_source_bundle(request.source_run, request.arm)
        report["provenance"]["source_identities"] = source.identities
        spec = ARMS[request.arm]
        if source.spec_signature != input_signature(spec):
            raise ProbeError("source spec signature disagrees with the arm spec")
        setup_phases["source_verification_and_hashes"] = {
            "seconds": time.monotonic() - t0,
            "method": "verified source-run load: artifact identity checks + "
                      "sha256 digests (verify_source_artifact / storage manifest)",
        }
        t0 = time.monotonic()
        min_history = max((int(p) for p in spec.get("ema_periods", ())), default=0)
        min_history = max(min_history, 50)  # shared Serie-1 threshold
        recount = recount_eligibility(source.candles, source.train,
                                      source.validation, min_history=min_history)
        report["cohort_discrepancy"] = describe_cohort_discrepancy(
            source.header_counts, recount)
        eligible_train = [r for r in sorted(source.train, key=lambda r: r.decision_at)
                          if _causal_history_count(source.candles, r.decision_at) >= min_history]
        eligible_val = [r for r in sorted(source.validation, key=lambda r: r.decision_at)
                        if _causal_history_count(source.candles, r.decision_at) >= min_history]
        setup_phases["eligibility_recount_and_filter"] = {
            "seconds": time.monotonic() - t0,
            "method": "independent eligibility recount + causal-history filter "
                      "over the full cohort",
        }
        # Bounded DIAGNOSTIC profile of the train-only normalization-stats fit
        # (cost visibility only; subset stats are discarded inside the
        # profiler and must NEVER become training stats).
        t0 = time.monotonic()
        periods = tuple(int(p) for p in spec.get("ema_periods", ()))
        try:
            profile = profile_fit_numeric_zscore(
                source.candles, eligible_train, periods, spec=spec)
        except ValueError as exc:
            profile = {"applicable": False,
                       "reason": f"diagnostic fit refused (fail-closed): {exc}"}
        profile["phase_wall_seconds"] = time.monotonic() - t0
        report["diagnostics"]["fit_numeric_zscore_profile"] = profile
        setup_phases["normalization_stats_fit_diagnostic"] = {
            "seconds": profile["phase_wall_seconds"],
            "method": "BOUNDED diagnostic subset fit of the train-only "
                      "z-score stats; stats DISCARDED, never training stats "
                      "(see diagnostics.fit_numeric_zscore_profile)",
            "diagnostic_only": True,
        }
        selection = select_sample(eligible_train, eligible_val, request.sample_count)
        report["provenance"]["sample_manifest"] = {
            "selection_rule": selection.rule, "digest": selection.digest,
            "per_split": selection.per_split, "entries": selection.entries,
        }
        partitions = partition_batches(selection.indices, request.batch_size)

        output_dir = Path(request.output_dir)
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ProbeError("output dir must be NEW and empty (private): "
                             f"{output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(output_dir, 0o700)

        if request.mode == "warm":
            t0 = time.monotonic()
            cache = warm_cache_provider() if warm_cache_provider else \
                _warm_cache_for(source, request, eligible_train, eligible_val)
            setup_phases["cache_open_and_verify"] = {
                "seconds": time.monotonic() - t0,
                "method": "historical render-cache view construction + strict "
                          "read-only adapter validation during the measured read",
            }
            result = measure_warm(cache, selection.indices, spec,
                                  batch_size=request.batch_size, device=device,
                                  model=None)
            measured = {
                "kind": result["kind"],
                "values": {"end_to_end_seconds": result["end_to_end_seconds"],
                           "batch_latencies_seconds": result["batch_latencies_seconds"],
                           "median_batch_latency_seconds": _median(result["batch_latencies_seconds"]),
                           "spread_batch_latency_seconds": (
                               max(result["batch_latencies_seconds"])
                               - min(result["batch_latencies_seconds"]))
                               if result["batch_latencies_seconds"] else None,
                           "samples_per_second": (
                               len(selection.indices) / result["end_to_end_seconds"])
                               if result["end_to_end_seconds"] > 0 else None,
                           "component_seconds": result["component_seconds"]},
            }
            report["io_counters"] = result["counters"]
            report["bottlenecks"] = rank_bottlenecks(result["component_seconds"])
        elif request.mode == "cold":
            rows = [eligible_train[e["position"]] if e["split"] == "train"
                    else eligible_val[e["position"]] for e in selection.entries]
            result = measure_cold_rows(source.candles, rows, spec,
                                       min_history=min_history,
                                       output_dir=output_dir / "cold-cache")
            measured = {
                "kind": result["kind"],
                "values": {"component_seconds": result["component_seconds"],
                           "row_count": result["row_count"],
                           "end_to_end_seconds": sum(
                               c["total_seconds"]
                               for c in result["component_seconds"].values()
                               if c.get("applicable", True))},
            }
            report["io_counters"] = {"written_entries": result["written_entries"]}
            report["bottlenecks"] = rank_bottlenecks(result["component_seconds"])
        else:  # compute-only
            rows = [eligible_train[e["position"]] if e["split"] == "train"
                    else eligible_val[e["position"]] for e in selection.entries]
            t0 = time.monotonic()
            model = CnnV2Model(spec, seed=request.model_seed).to(device)
            setup_phases["model_construction"] = {
                "seconds": time.monotonic() - t0,
                "method": "CnnV2Model construction + placement on the resolved "
                          "device (throwaway state; never a checkpoint)",
            }
            triples = [v2_row_input_equivalent(row, source.candles, spec)
                       for row in rows]
            batches = [build_batch(triples[start:start + request.batch_size],
                                   spec, device)
                       for start in range(0, len(triples), request.batch_size)]
            result = measure_compute_only(model, batches,
                                          repeats=request.repeats,
                                          warmup_batches=request.warmup_batches)
            del model  # discardable throwaway state; never a checkpoint
            measured = {
                "kind": result["kind"],
                "is_training_step": result["is_training_step"],
                "values": {"end_to_end_seconds": result["end_to_end_seconds"],
                           "batch_latencies_seconds": result["batch_latencies_seconds"],
                           "median_batch_latency_seconds": _median(result["batch_latencies_seconds"]),
                           "model_state_unchanged": result["model_state_unchanged"]},
            }
            report["io_counters"] = result["counters"]
            report["bottlenecks"] = [{
                "component": "frozen_forward_inference",
                "seconds": result["end_to_end_seconds"], "share": 1.0}]
        report["measured"] = measured
        # ---- PERF-1E GPU EVIDENCE ----------------------------------------
        # Collected ONLY on a resolved cuda device, from the REAL measured
        # execution (devices actually observed + event-timed operation count +
        # OWN-process allocator peaks). Anything missing/mocked/CPU-tainted
        # stays a problem list; seal_report then keeps the run fail-closed
        # ('failed' + NON-ZERO exit code). 'completed' is reachable exactly
        # when this evidence is genuine and complete.
        if device.type == "cuda":
            try:
                evidence = collect_gpu_evidence(
                    device,
                    device_strings=result.get("measured_object_devices", []),
                    timed_operations=int(result.get("timed_operations", 0)))
            except ProbeError as exc:
                evidence = {"collected": False, "collection_error": str(exc)}
            report["gpu_evidence"].update(evidence)
            problems = validate_gpu_evidence(report["gpu_evidence"])
            report["gpu_evidence"]["problems"] = problems
            if not problems:
                report["resources"]["gpu_measurement"] = "measured"
                report["resources"]["gpu_peak_mib"] = \
                    evidence.get("peak_allocated_mib")
        if request.mode == "compute-only":
            measured_batches = request.repeats * len(partitions)
            measured_examples = request.repeats * len(selection.indices)
        else:
            measured_batches = len(partitions)
            measured_examples = len(selection.indices)
        report["counts"]["measured"] = {
            "batches": len(partitions),
            "examples": len(selection.indices),
            "measured_batches": measured_batches,
            "measured_examples": measured_examples,
            "repeats": request.repeats,
            "warmup_batches": request.warmup_batches,
            "batch_size": request.batch_size,
        }
        # Flat contractual counters (requested vs actually-measured, warmup
        # values, exact counts even on abort):
        report["counts"]["measured_batches"] = measured_batches
        report["counts"]["measured_examples"] = measured_examples
        report["counts"]["warmup_batches"] = request.warmup_batches
        report["counts"]["batch_size"] = request.batch_size
        report["counts"]["repeats"] = request.repeats
        report["timings"] = {
            "end_to_end_seconds": measured["values"].get("end_to_end_seconds"),
            "median_batch_latency_seconds": measured["values"].get(
                "median_batch_latency_seconds"),
            "spread_batch_latency_seconds": measured["values"].get(
                "spread_batch_latency_seconds"),
            "samples_per_second": measured["values"].get("samples_per_second"),
        }
        # PROJECTION: explicitly separate; accounts for one-time setup, warm
        # training epochs, validation passes and seed reuse. Never presented
        # as measured throughput; small samples are not proof of totals.
        per_batch = _median(measured["values"].get("batch_latencies_seconds") or [])
        epoch_batches = max(1, math.ceil(recount["train"] / request.batch_size))
        report["projected"] = {
            "assumptions": [
                "projection only; NOT measured throughput",
                f"per-batch input cost median {per_batch}s applied to "
                f"{epoch_batches} train batches/epoch",
                "one-time cache setup accounted once, then reused across seeds",
                "validation passes and additional seeds scale linearly with "
                "the measured per-batch cost",
                "small-sample measurement is not proof of cohort totals",
            ],
            "estimates": {
                "input_seconds_per_epoch_projected": (
                    per_batch * epoch_batches if per_batch else None),
                "epochs_accounted": 30,
                "seeds_accounted": 3,
            },
        }
        if report["bottlenecks"]:
            report["next_change_decision"] = next_change_decision(report["bottlenecks"])
        # Setup total (whatever phases completed before an abort stay visible):
        report["setup"]["total_seconds"] = round(
            sum(float(p.get("seconds", 0.0))
                for p in report["setup"]["phases"].values()), 6)
        # Actual output size vs the effective cap.
        out_bytes = sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file())
        report["resources"]["output_bytes"] = out_bytes
        if out_bytes > request.max_output_mib * 1024 * 1024:
            status = "aborted"
            reason = (f"output grew past the cap: {out_bytes} bytes > "
                      f"{request.max_output_mib} MiB")
        performance_path = output_dir / "performance.json"
        tmp = performance_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(report, indent=2, sort_keys=True,
                                  default=str) + "\n", encoding="utf-8")
        os.replace(tmp, performance_path)
    except ProbeError as exc:
        status, reason, exit_code = "failed", str(exc), 2
    except Exception as exc:  # documented technical failure, never a retry
        status, reason, exit_code = "failed", f"{type(exc).__name__}: {exc}", 1
    # Setup total stays consistent even on abort/failure (phases completed
    # before the failure remain visible and are summed):
    report["setup"]["total_seconds"] = round(
        sum(float(p.get("seconds", 0.0))
            for p in report["setup"]["phases"].values()), 6)
    seal_report(report, status=status, exit_code=exit_code, reason=reason)
    # Best-effort final write of the sealed report (the pre-seal copy above
    # keeps the audit trail even if sealing itself fails).
    try:
        output_dir = Path(request.output_dir)
        if output_dir.is_dir():
            performance_path = output_dir / "performance.json"
            tmp = performance_path.with_suffix(f".{os.getpid()}.sealed.tmp")
            tmp.write_text(json.dumps(report, indent=2, sort_keys=True,
                                      default=str) + "\n", encoding="utf-8")
            os.replace(tmp, performance_path)
    except OSError:
        pass
    return report
