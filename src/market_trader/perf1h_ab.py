"""PERF-1H — the REAL whole-epoch Legacy-vs-Array A/B harness (H1–H3).

Authoritative contract: ``PERF1H_EXECUTION_PLAN.md`` (Andreas/Discord
1587852519919329315). This module implements:

* H1 (§2): the real runner — ONE actual ``fit_v2_model`` call per backend
  plus the existing ``v2_evaluate`` finalization, in the fixed order
  Legacy → Array. NO second trainer, NO array time derived as
  ``legacy - input + array`` (the historical projection helper
  ``scripts/serie1_whole_epoch_ab.py`` stays exactly that: a helper).
  Existing G-S mechanisms are REUSED, not rebuilt: ``WarmLegacyRenderCache``
  (strictly read-only legacy input), independent cache-trust verification,
  device/GPU-evidence machinery and hard process limits. Cache miss /
  wrong source / wrong semantics => ERROR (fail closed); there is NO
  render/write fallback and NO auto-build anywhere.
* H2 (§3): fixed calibration (per backend: 1 unmeasured warmup on
  disposable copies + 4 measured warm training steps at evenly distributed
  canonical batch positions + 2 measured short validation batches incl. the
  PARTIAL last batch) and the numerical budget gate (both backends summed,
  the trainer's EXTRA final validation AND the prediction/metric pass
  budgeted explicitly, 50% reserve on the projected remaining work, fixed
  60 s finalization, elapsed-with-setup subtracted ONCE). Insufficient
  remaining budget REFUSES the start (aborted, non-zero exit); the gate
  numbers are persisted BEFORE any failure.
* H3 (§4): private report ``perf1h_ab.json`` (format
  ``market-trader.serie1-perf1h-ab.v1``) in a NEW output directory — never
  a historical update. ``h_acceptance_passed`` is true ONLY for a full
  ``paired-epoch`` run with both backends REALLY measured through the
  existing trainer, complete finalization/reload, a passing exact-parity
  contract (tolerance stays 0.0), genuine GPU evidence, unchanged
  sources/reference caches and held caps. ``calibrate-only`` completing is
  expressly NOT an H acceptance; a CPU/mock run is never GPU acceptance.

Side-effect-free on import: nothing starts, builds, measures or writes
until :func:`run_ab` is called explicitly with a validated request.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import stat
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from market_trader import perf1g_probe as g
from market_trader import performance_probe as probe
from market_trader.cnn_v2_model import CnnV2Model
from market_trader.cnn_v2_training import (
    NUMERIC_SEMANTIC_VERSION, NumericZScoreStats, _batch_tensors,
    _chunk_indices, _is_array_cache, _is_legacy_cache, _require_backend,
    fit_v2_model, v2_evaluate, v2_metrics,
    INPUT_BACKEND_ARRAY, INPUT_BACKEND_LEGACY,
)
from market_trader.image_spec import input_signature
from market_trader.performance_probe import (
    ARMS, EXIT_CODE_MISSING_GPU_EVIDENCE, ProbeError, SourceBundle, SpanTimer,
    sync_device, validate_gpu_evidence,
)
from market_trader.v2_array_cache import (
    ArrayCacheError, open_array_cache, verify_cache_trust,
)

# Internal re-exports kept importable for the harness/tests.
_tensor_map_checksum = g._tensor_map_checksum

# ---------------------------------------------------------------------------
# Fixed contract constants (PERF1H_EXECUTION_PLAN.md §1–§4)
# ---------------------------------------------------------------------------

REPORT_FORMAT = "market-trader.serie1-perf1h-ab.v1"
REPORT_FILE = "perf1h_ab.json"

MODES = ("calibrate-only", "paired-epoch")

# §1 fixed recipe: accepted ONLY with these exact values.
FIXED_ARM = "candles+ema50"
FIXED_SEED = 0
FIXED_BATCH_SIZE = 32
FIXED_EPOCHS = 1          # exactly ONE full training epoch per backend
BACKEND_ORDER = (INPUT_BACKEND_LEGACY, INPUT_BACKEND_ARRAY)  # Legacy → Array

# §1 known cohort (runtime recount MUST confirm; deviation => stop).
KNOWN_COHORT_TRAIN_ROWS = 18496
KNOWN_COHORT_VALIDATION_ROWS = 6192

# §3 fixed calibration shape (identical for BOTH modes).
CALIB_WARMUP_STEPS = 1    # unmeasured, on DISPOSABLE model/optimizer copies
CALIB_TRAIN_STEPS = 4     # measured warm training steps per backend
CALIB_VAL_BATCHES = 2     # first FULL + last ACTUAL (partial) validation batch

# §3 budget policy: 50% reserve on the projected remaining work + fixed 60 s
# for checkpoint/reload/export/report finalization. NEVER zero, never raised.
RESERVE_FRACTION = 0.5
FINALIZATION_SECONDS = 60.0
# Validation passes budgeted per backend beyond the epochal one: the
# trainer's EXTRA final validation AND the subsequent prediction/metric
# pass (counted explicitly; more passes on the actual path => count more).
VALIDATION_PASSES_PER_BACKEND = 3

# §4 parity tolerance stays EXACTLY 0.0 — no loosening knob exists for H.
PARITY_TOLERANCE_DEFAULT = 0.0
PARITY_TOLERANCE = PARITY_TOLERANCE_DEFAULT

# §H-M1: durable phase markers + OWN-child memory telemetry (DIAGNOSIS ONLY —
# the hard cap enforcement in the supervisor stays RSS/VmHWM-based and is
# NEVER replaced, relaxed or blocked by these reads).
PROGRESS_FILE = "progress.json"
MEMORY_TRACE_FILE = "memory.jsonl"
PROGRESS_FORMAT = "market-trader.perf1h-progress.v1"
TELEMETRY_SUB_BUDGET_BYTES = 8 * 1024 * 1024  # fixed; INSIDE the total cap
TELEMETRY_SAMPLE_INTERVAL_SECONDS = 1.0       # /proc/<pid>/status cadence
TELEMETRY_ROLLUP_INTERVAL_SECONDS = 5.0       # smaps_rollup cadence (if any)
_UNAVAILABLE = "unavailable"

# §H0: mode-specific GPU-evidence phases + the DOCUMENTED span-counting rule.
EVIDENCE_PHASE_CALIBRATION = "calibration"
EVIDENCE_PHASE_PAIRED_EPOCH = "paired_epoch"
EVENT_SPAN_COUNTING_RULE = (
    "event_timed_operations counts ACTUALLY-COMPLETED measurement spans "
    "ONLY: one start/end torch.cuda.Event pair recorded around executed "
    "work (SpanTimer / PhaseRecorder boundary synchronization) is ONE "
    "completed span = ONE event-timed operation. Nested sub-spans each "
    "count individually. Requested step counts, warmup steps, projections "
    "and constants NEVER contribute; unrun work is never fabricated.")

# Documented, stable exit codes (mirror perf1g_probe; never 0 at a
# non-completed status).
EXIT_COMPLETED = g.EXIT_COMPLETED              # 0
EXIT_TECHNICAL_FAILURE = g.EXIT_TECHNICAL_FAILURE  # 1
EXIT_VALIDATION = g.EXIT_VALIDATION            # 2
EXIT_STOPPED = g.EXIT_STOPPED                  # 3


class BudgetGateRefused(ProbeError):
    """The remaining budget cannot cover the projected rest work + reserve
    + finalization: REFUSE the start (aborted, non-zero exit; no automatic
    extra budgets, no retries)."""


class MandatoryDiagnosisError(ProbeError):
    """§H-MR2: the MANDATORY H-diagnosis telemetry failed (journal
    write/sub-budget error, sampler fault, ...). In the mandatory path
    this is a DOCUMENTED, fail-closed abort — never an ignored ``False``,
    never a silent continuation to a finished epoch, never a green seal."""


class CalibrationEvidenceMissing(ProbeError):
    """§H0.2 ordering: in ``paired-epoch`` mode the CALIBRATION GPU evidence
    must be validated FIRST; missing/inconsistent calibration evidence is a
    hard stop BEFORE the budget gate and BEFORE any epoch starts — later
    epochs may NEVER be referenced to bypass it."""


# ---------------------------------------------------------------------------
# Request validation (fail-closed; fixed recipe enforced; no unbounded
# defaults; creating NOTHING on disk)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Perf1hRequest:
    source_run: str
    legacy_render_cache: str
    array_cache_dir: str
    output_dir: str
    mode: str
    device: str
    arm: str
    seed: int
    batch_size: int
    epochs: int
    min_history: int
    expected_train_rows: int
    expected_validation_rows: int
    max_wall_seconds: float
    max_rss_mib: float
    max_vram_mib: float
    max_output_bytes: int


def _require_fixed(value, expected, name):
    if isinstance(value, bool) or value != expected:
        raise ProbeError(
            f"{name}: PERF-1H accepts ONLY the fixed commissioned value "
            f"{expected!r} (got {value!r}); silently changing scope/rezept "
            "is refused (PERF1H_EXECUTION_PLAN.md §1)")
    return value


def validate_ab_request(**kwargs) -> Perf1hRequest:
    """Validate EVERY harness argument fail-closed; create nothing."""
    required = ("source_run", "legacy_render_cache", "array_cache_dir",
                "output_dir", "mode", "device", "arm", "seed",
                "batch_size", "epochs", "min_history",
                "expected_train_rows", "expected_validation_rows",
                "max_wall_seconds", "max_rss_mib", "max_vram_mib",
                "max_output_bytes")
    missing = [name for name in required if kwargs.get(name) is None]
    if missing:
        raise ProbeError(f"missing required arguments: {', '.join(missing)}")
    unknown = set(kwargs) - {f.name for f in Perf1hRequest.__dataclass_fields__.values()}
    if unknown:
        raise ProbeError(f"unknown arguments: {', '.join(sorted(unknown))}")
    # NOTE: a parity-tolerance override is deliberately NOT an accepted
    # argument — the tolerance is fixed at 0.0 and is never loosened.

    for name in ("source_run", "legacy_render_cache", "array_cache_dir",
                 "output_dir"):
        value = kwargs[name]
        if not isinstance(value, str) or not value.strip():
            raise ProbeError(f"{name}: expected a non-empty string path")

    mode = kwargs["mode"]
    if mode not in MODES:
        raise ProbeError(f"mode: expected one of {list(MODES)}, got "
                         f"{mode!r} (MANDATORY; no implicit default run)")
    device = kwargs["device"]
    if device not in ("cpu", "cuda"):
        raise ProbeError(f"device: expected 'cpu' or 'cuda', got {device!r}")

    _require_fixed(kwargs["arm"], FIXED_ARM, "arm")
    seed = kwargs["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ProbeError(f"seed: expected a non-negative int, got {seed!r}")
    _require_fixed(seed, FIXED_SEED, "seed")
    _require_fixed(kwargs["batch_size"], FIXED_BATCH_SIZE, "batch_size")
    _require_fixed(kwargs["epochs"], FIXED_EPOCHS, "epochs")

    min_history = kwargs["min_history"]
    if isinstance(min_history, bool) or not isinstance(min_history, int) \
            or min_history < 0:
        raise ProbeError(f"min_history: expected a non-negative int, got "
                         f"{min_history!r}")
    for name in ("expected_train_rows", "expected_validation_rows"):
        value = kwargs[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ProbeError(f"{name}: expected a positive int, got "
                             f"{value!r}")

    def _pos_number(value, name):
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(float(value)) or float(value) <= 0:
            raise ProbeError(f"{name}: expected a positive finite number, "
                             f"got {value!r}")
        return float(value)

    max_output = kwargs["max_output_bytes"]
    if isinstance(max_output, bool) or not isinstance(max_output, int) \
            or max_output < 1:
        raise ProbeError(f"max_output_bytes: expected a positive int, got "
                         f"{max_output!r}")

    return Perf1hRequest(
        source_run=kwargs["source_run"],
        legacy_render_cache=kwargs["legacy_render_cache"],
        array_cache_dir=kwargs["array_cache_dir"],
        output_dir=kwargs["output_dir"],
        mode=mode, device=device, arm=kwargs["arm"], seed=int(seed),
        batch_size=int(kwargs["batch_size"]), epochs=int(kwargs["epochs"]),
        min_history=int(min_history),
        expected_train_rows=int(kwargs["expected_train_rows"]),
        expected_validation_rows=int(kwargs["expected_validation_rows"]),
        max_wall_seconds=_pos_number(kwargs["max_wall_seconds"],
                                     "max_wall_seconds"),
        max_rss_mib=_pos_number(kwargs["max_rss_mib"], "max_rss_mib"),
        max_vram_mib=_pos_number(kwargs["max_vram_mib"], "max_vram_mib"),
        max_output_bytes=int(max_output))


def resolve_device(device: str) -> torch.device:
    """Resolve the REQUESTED device or ERROR — never a silent CPU fallback
    (reuses the verified G mechanism)."""
    return g.resolve_device(device)


# ---------------------------------------------------------------------------
# Cohort confirmation + calibration selection (pure functions, §1/§3)
# ---------------------------------------------------------------------------

def confirm_cohort_counts(*, eligible_train, eligible_val,
                          expected_train_rows, expected_validation_rows,
                          batch_size) -> dict:
    """Runtime recount MUST confirm the expected cohort; on ANY deviation
    STOP — never silently adapt scope/rezept (§1)."""
    train_n, val_n = len(list(eligible_train)), len(list(eligible_val))
    if train_n != expected_train_rows or val_n != expected_validation_rows:
        raise ProbeError(
            f"cohort recount DEVIATES from the commissioned expectation "
            f"(train {train_n} != {expected_train_rows}, validation {val_n} "
            f"!= {expected_validation_rows}): STOP — the run must not "
            "silently adapt scope/rezept (PERF1H_EXECUTION_PLAN.md §1)")
    train_chunks = [list(c) for c in
                    _chunk_indices(range(train_n), batch_size)]
    val_chunks = [list(c) for c in
                  _chunk_indices(range(val_n), batch_size)]
    return {
        "confirmed": True,
        "eligible_train": train_n,
        "eligible_validation": val_n,
        "train_batches": len(train_chunks),
        "validation_chunks": len(val_chunks),
        "last_validation_chunk_rows": len(val_chunks[-1]) if val_chunks else 0,
        "expected_train_rows": expected_train_rows,
        "expected_validation_rows": expected_validation_rows,
        "batch_size": batch_size,
    }


def select_calibration_selection(*, train_count: int, validation_count: int,
                                 batch_size: int) -> dict:
    """Deterministic calibration selection (§3.3/§3.4), saved BEFORE any
    execution and IDENTICAL for both backends:

    * four evenly distributed FULL train-batch positions from the canonical
      batch list (endpoints included, integer floor),
    * two measured validation batches: the FIRST FULL and the LAST ACTUAL
      (possibly PARTIAL) chunk of the canonical validation list.

    Too-small cohorts fail closed (no silent adaptation). Pure function of
    the counts — reproducible row/batch IDs.
    """
    if batch_size < 1:
        raise ProbeError("selection: batch_size must be >= 1")
    train_chunks = [list(c) for c in
                    _chunk_indices(range(train_count), batch_size)]
    val_chunks = [list(c) for c in
                  _chunk_indices(range(validation_count), batch_size)]
    if len(train_chunks) < CALIB_TRAIN_STEPS:
        raise ProbeError(
            f"selection: need >= {CALIB_TRAIN_STEPS} full train batches for "
            f"the calibrated 4-step measurement, only {len(train_chunks)} "
            f"exist — refusing (no silent adaptation)")
    if len(val_chunks) < CALIB_VAL_BATCHES:
        raise ProbeError(
            f"selection: need >= {CALIB_VAL_BATCHES} validation chunks "
            f"(first FULL + last ACTUAL/PARTIAL), only {len(val_chunks)} "
            f"exist — refusing")
    positions = g._even_positions(len(train_chunks), CALIB_TRAIN_STEPS)
    # Validation positions are GLOBAL cache positions (train block first,
    # then validation) — the same coordinate system _batch_tensors and the
    # persisted prediction records use.
    val_global_chunks = [
        [train_count + i for i in c] for c in val_chunks]
    first_chunk = val_global_chunks[0]
    last_chunk = val_global_chunks[-1]
    if len(first_chunk) != batch_size:
        raise ProbeError("selection: the first validation chunk is not a "
                         "FULL batch — refusing")
    return {
        "train_batch_positions": positions,
        "train_batch_row_indices": [train_chunks[p] for p in positions],
        "validation_first_chunk_indices": first_chunk,
        "validation_last_chunk_indices": last_chunk,
        "validation_first_chunk_rows": len(first_chunk),
        "validation_last_chunk_rows": len(last_chunk),
        "last_chunk_partial": len(last_chunk) < batch_size,
        "position_semantics": ("global cache positions (train block first, "
                               "then validation)"),
        "selection_rule": (
            "four evenly distributed full train-batch positions from the "
            "canonical batch list (endpoints included, integer floor); "
            "validation: first FULL + last ACTUAL chunk; SAME selection for "
            "both backends; IDs saved BEFORE execution"),
    }


# ---------------------------------------------------------------------------
# Phase measurement: monotone wall time with GPU synchronization at phase
# boundaries; GPU-event spans reported SEPARATELY (never summed into the
# CPU span); NO per-row synchronizations (§2).
# ---------------------------------------------------------------------------

_PHASES = ("train_epoch", "validation_epoch", "checkpoint_restore",
           "final_validation")
_EPOCHAL_PHASES = ("train_epoch", "validation_epoch")


class PhaseRecorder:
    """Measuring-only observer conforming to the §2 callback contract
    ``observer(phase, event, epoch_index)`` with events ``start|end``.

    * Wall time is MONOTONE with device synchronization at every phase
      boundary (start AND end) — on CUDA/ROCm real ``torch.cuda.Event``
      pairs are additionally reported SEPARATELY as ``gpu_event_seconds``
      (never summed into the monotone span, never per-row).
    * Malformed sequences (end without start, duplicate start, unknown
      phase, wrong epoch_index shape) RAISE — the observer contract fails
      closed. The recorder only MEASURES: it changes no weights, RNG,
      order or logic (errors inside it abort the fit by propagation).
    """

    def __init__(self, device):
        self.device = torch.device(device) if isinstance(device, str) \
            else device
        self._gpu = (self.device.type == "cuda"
                     and torch.cuda.is_available())
        self._open: dict = {}
        self.spans: list = []

    def __call__(self, phase, event, epoch_index):
        if phase not in _PHASES:
            raise ValueError(f"phase recorder: unknown phase {phase!r} "
                             f"(allowed: {_PHASES})")
        if event not in ("start", "end"):
            raise ValueError(f"phase recorder: unknown event {event!r}")
        if phase in _EPOCHAL_PHASES:
            if isinstance(epoch_index, bool) or not isinstance(
                    epoch_index, int) or epoch_index < 0:
                raise ValueError(
                    f"phase recorder: epochal phase {phase!r} requires a "
                    f"0-based int epoch_index, got {epoch_index!r}")
        elif epoch_index is not None:
            raise ValueError(
                f"phase recorder: non-epochal phase {phase!r} requires "
                f"epoch_index=None, got {epoch_index!r}")
        # Measurement boundary: synchronize BEFORE reading the clock so a
        # span includes the device's own queued tail (boundary-only sync).
        sync_device(self.device)
        now = time.monotonic()
        key = (phase, epoch_index)
        if event == "start":
            if key in self._open:
                raise ValueError(f"phase recorder: duplicate start for "
                                 f"{key!r}")
            start_event = None
            if self._gpu:
                start_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
            self._open[key] = {"start_t": now, "start_event": start_event,
                               "phase": phase, "epoch_index": epoch_index}
            return
        if key not in self._open:
            raise ValueError(f"phase recorder: end without start for "
                             f"{key!r}")
        opened = self._open.pop(key)
        end_event = None
        if self._gpu:
            end_event = torch.cuda.Event(enable_timing=True)
            end_event.record()
            torch.cuda.synchronize(self.device)
            gpu_seconds = (opened["start_event"].elapsed_time(end_event)
                           / 1000.0)
            timing_method = ("time.monotonic wall span with boundary "
                             "synchronize; separate CUDA-event span "
                             "(reported separately, never summed in)")
        else:
            gpu_seconds = None
            timing_method = ("time.monotonic strictly-monotonic CPU walltime "
                             "with device synchronize at phase boundaries")
        self.spans.append({
            "phase": phase,
            "epoch_index": epoch_index,
            "start_t": opened["start_t"],
            "end_t": now,
            "seconds": max(now - opened["start_t"], 0.0),
            "gpu_event_seconds": gpu_seconds,
            "timing_method": timing_method,
        })

    def span_records(self) -> list:
        return [dict(span) for span in self.spans]

    def primary_epoch_seconds(self) -> float | None:
        """The PRIMARY epoch time: training plus EXACTLY the epochal
        validation (§2) — never the extra final passes."""
        epochal = [s["seconds"] for s in self.spans
                   if s["phase"] in _EPOCHAL_PHASES]
        return sum(epochal) if epochal else None


# ---------------------------------------------------------------------------
# §H-M1 — durable phase markers + OWN-child memory telemetry
#
# DIAGNOSIS/EVIDENCE layer ONLY: nothing here changes caps, tolerances, the
# recipe, the trainer, RNG, phase-order or measurement semantics. The hard
# RSS cap enforcement in the supervisor stays VmHWM-based, unchanged and
# authoritative; these markers/traces help LOCALIZE a future abort, never
# replace or block enforcement.
# ---------------------------------------------------------------------------

_STATUS_MEM_FIELDS = (
    ("VmRSS:", "vm_rss_kib"),
    ("VmHWM:", "vm_hwm_kib"),
    ("RssAnon:", "rss_anon_kib"),
    ("RssFile:", "rss_file_kib"),
    ("RssShmem:", "rss_shmem_kib"),
)
_SMAPS_FIELDS = (
    ("Rss:", "Rss"),
    ("Pss:", "Pss"),
    ("Anonymous:", "Anonymous"),
    ("File:", "File"),
)


def _parse_kib_field(stripped: str, prefix: str):
    """Parse 'Prefix:\t <int> kB' — ANY missing/inconsistent value yields the
    explicit 'unavailable' marker, NEVER a fabricated 0."""
    if not stripped.startswith(prefix):
        return None
    parts = stripped.split()
    try:
        value = int(parts[1])
    except (IndexError, ValueError):
        return _UNAVAILABLE
    return value if value >= 0 else _UNAVAILABLE


def parse_proc_status_memory(text: str) -> dict:
    """Parse the §H-M1 memory fields of /proc/<pid>/status. Current RSS
    (VmRSS) and high-water RSS (VmHWM) stay SEPARATE keys; anon/file/shmem
    shares are stored under their own names; every missing or inconsistent
    field is 'unavailable' (never 0, never derived from an RSS difference)."""
    out: dict = {key: _UNAVAILABLE for _, key in _STATUS_MEM_FIELDS}
    out["state"] = _UNAVAILABLE
    for line in str(text).splitlines():
        stripped = line.strip()
        for prefix, key in _STATUS_MEM_FIELDS:
            parsed = _parse_kib_field(stripped, prefix)
            if parsed is not None:
                out[key] = parsed
        if stripped.startswith("State:"):
            parts = stripped.split()
            if len(parts) >= 2 and parts[1]:
                out["state"] = parts[1]
    return out


def parse_smaps_rollup_fields(text: str) -> dict:
    """Parse /proc/<pid>/smaps_rollup: present RSS/PSS/Anonymous/File shares
    are stored under their ACTUAL field names; anything missing/unreadable is
    'unavailable' — Anonymous is NEVER derived from an RSS difference."""
    out: dict = {name: _UNAVAILABLE for _, name in _SMAPS_FIELDS}
    for line in str(text).splitlines():
        stripped = line.strip()
        for prefix, name in _SMAPS_FIELDS:
            parsed = _parse_kib_field(stripped, prefix)
            if parsed is not None:
                out[name] = parsed
    return out


def parse_meminfo_available_kib(text: str):
    """Host MemAvailable in KiB, or 'unavailable' (never 0)."""
    for line in str(text).splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            try:
                value = int(parts[1])
            except (IndexError, ValueError):
                return _UNAVAILABLE
            return value if value >= 0 else _UNAVAILABLE
    return _UNAVAILABLE


def telemetry_sub_budget(max_output_bytes: int) -> int:
    """The FIXED 8 MiB telemetry sub-budget, clamped INTO (never above) the
    existing total output cap — no cap is ever raised here."""
    if (isinstance(max_output_bytes, bool)
            or not isinstance(max_output_bytes, int)
            or max_output_bytes < 1):
        raise ProbeError(
            "telemetry sub-budget: max_output_bytes must be a positive int")
    return min(TELEMETRY_SUB_BUDGET_BYTES, int(max_output_bytes))


def _sanitize_progress_detail(value, depth: int = 0):
    """Bound detail payloads: NO tensors/models/raw data ever enter the
    progress file — exotic objects become placeholders, strings are capped."""
    if depth > 3:
        return "<depth-limit omitted>"
    if isinstance(value, torch.Tensor):
        return f"<{type(value).__name__} omitted>"
    if isinstance(value, np.ndarray):
        return "<ndarray omitted>"
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return "<non-finite omitted>"
        return value
    if isinstance(value, str):
        return value[:200]
    if isinstance(value, dict):
        return {str(k)[:64]: _sanitize_progress_detail(v, depth + 1)
                for k, v in list(value.items())[:32]}
    if isinstance(value, (list, tuple)):
        return [_sanitize_progress_detail(v, depth + 1)
                for v in list(value)[:32]]
    return f"<{type(value).__name__} omitted>"


def _read_stat_identity(proc_root: str, pid: int):
    """(state, starttime_ticks) of /proc/<pid>/stat, or None when unreadable.
    Starttime identity EXCLUDES PID reuse; foreign processes are never
    queried and process names are never searched."""
    try:
        with open(f"{proc_root}/{int(pid)}/stat", "r",
                  encoding="utf-8", errors="replace") as fh:
            line = fh.readline()
    except (OSError, ValueError):
        return None
    try:
        rest = line[line.rindex(")") + 2:].split()
        return rest[0], int(rest[19])
    except (ValueError, IndexError):
        return None


class ProgressJournal:
    """Atomic, FLUSHED progress markers in the OWN private run directory.

    Each :meth:`mark` rewrites ``progress.json`` atomically (tmp + fsync +
    os.replace) so a SIGKILL of the child can never destroy the LAST DURABLE
    state. Vocabulary is exactly ``started|completed|failed``; only ACTUALLY
    REACHED work is marked (no batch counts guessed from elapsed time).
    Write/budget errors stop the journal VISIBLY fail-closed (errors list +
    active=False) — they never raise into the run and never fabricate
    success. This COMPOSES with (does not replace) the PhaseRecorder: it is
    a persistence side-channel, never a measurement path.
    """

    def __init__(self, output_dir, *, mode=None, device=None, pid=None,
                 budget_bytes=TELEMETRY_SUB_BUDGET_BYTES,
                 history_limit: int = 64):
        self.dir = Path(output_dir)
        self.path = self.dir / PROGRESS_FILE
        self.mode = mode
        self.device = device
        self.pid = int(os.getpid()) if pid is None else int(pid)
        self.budget_bytes = int(budget_bytes)
        self.history_limit = int(history_limit)
        self._seq = 0
        self.active = True
        self.errors: list = []
        self.stopped_reason = None
        self.completed_phases: list = []
        self.history: list = []
        self._lock = threading.Lock()
        ident = _read_stat_identity("/proc", self.pid)
        self.starttime_ticks = ident[1] if ident else None

    def mark(self, phase, event, *, backend=None, detail=None) -> bool:
        if event not in ("started", "completed", "failed"):
            raise ValueError(
                f"progress journal: event must be started|completed|failed, "
                f"got {event!r}")
        with self._lock:
            if not self.active:
                return False
            seq = self._seq + 1
            record = {
                "sequence": seq,
                "phase": str(phase),
                "event": event,
                "backend": backend,
                "detail": _sanitize_progress_detail(detail if detail
                                                    is not None else {}),
                "monotonic": round(time.monotonic(), 6),
                "utc": probe._utc_now(),
            }
            if event == "completed" and str(phase) not in \
                    self.completed_phases:
                self.completed_phases.append(str(phase))
            self.history.append(record)
            payload = {
                "format": PROGRESS_FORMAT,
                "package": "PERF-1H",
                "sequence": seq,
                "updated_monotonic": record["monotonic"],
                "updated_utc": record["utc"],
                "child_pid": self.pid,
                "child_process_starttime_ticks": self.starttime_ticks,
                "mode": self.mode,
                "device": str(self.device) if self.device is not None
                else None,
                "latest": record,
                "completed_phases": list(self.completed_phases),
                "history": list(self.history[-self.history_limit:]),
                "telemetry": {
                    "active": True,
                    "errors": list(self.errors),
                    "note": ("durable phase markers; evidence/diagnosis aid "
                             "— hard cap enforcement is unchanged elsewhere"),
                },
            }
            text = json.dumps(payload, indent=1, sort_keys=True) + "\n"
            size = len(text.encode("utf-8"))
            if size > self.budget_bytes:
                self.active = False
                self.stopped_reason = "budget_exhausted"
                self.errors.append(
                    f"telemetry sub-budget exceeded ({size} > "
                    f"{self.budget_bytes} bytes); journal STOPPED fail-closed"
                    " — output caps were NOT raised")
                self.history.pop()
                return False
            tmp = self.path.with_name(
                f"{self.path.name}.{self.pid}.{seq}.tmp")
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                try:
                    os.chmod(self.dir, 0o700)
                except OSError:
                    pass
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write(text)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, self.path)
            except OSError as exc:
                self.active = False
                self.stopped_reason = "write_error"
                self.errors.append(
                    f"progress write failed: {type(exc).__name__}: {exc}")
                self.history.pop()
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return False
            self._seq = seq
            return True

    def fault(self):
        """§H-MR2 in-memory probe of the journal's OWN fatal status:
        ``None`` (healthy) or a reason string. Plain attribute reads, NO
        blocking I/O; a write/sub-budget stop IS a fault here (the H
        mandatory path must never end on an ignored ``False``)."""
        reason = self.stopped_reason
        if reason in ("budget_exhausted", "write_error"):
            detail = "; ".join(str(e) for e in self.errors) or "no detail"
            return f"progress journal stopped ({reason}): {detail}"
        return None

    def summary(self) -> dict:
        with self._lock:
            return {
                "active": self.active,
                "errors": list(self.errors),
                "stopped_reason": self.stopped_reason,
                "sequence": self._seq,
                "progress_file": str(self.path),
                "budget_bytes": self.budget_bytes,
                "completed_phases": list(self.completed_phases),
                "note": ("durable phase markers only — diagnosis/evidence "
                         "aid; the supervisor's RSS/VmHWM cap enforcement "
                         "is unchanged and authoritative"),
            }


def read_progress_snapshot(output_dir) -> dict:
    """Read the LAST DURABLE progress state. Missing/broken markers are
    reported as 'missing'/'broken' — NEVER as measured facts."""
    path = Path(output_dir) / PROGRESS_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"state": "missing", "progress_file": str(path)}
    except OSError as exc:
        return {"state": "broken", "progress_file": str(path),
                "error": f"{type(exc).__name__}: {exc}"}
    try:
        payload = json.loads(text)
    except ValueError:
        return {"state": "broken", "progress_file": str(path),
                "error": "invalid JSON in progress.json"}
    if not isinstance(payload, dict) or \
            payload.get("format") != PROGRESS_FORMAT:
        return {"state": "broken", "progress_file": str(path),
                "error": "unexpected progress.json schema"}
    payload["state"] = "ok"
    return payload


class MemoryTelemetrySampler:
    """Supervisor-side sampler for the CAPTURED OWN child PID ONLY (§H-M1).

    While the child lives: every ``status_interval`` second append a
    ``memory.jsonl`` line with monotonic/UTC time, the last durable progress
    seq/phase, VmRSS/VmHWM/RssAnon/RssFile/RssShmem from /proc/<pid>/status
    and the host MemAvailable; every ``rollup_interval`` seconds ALSO read
    /proc/<pid>/smaps_rollup WHEN AVAILABLE AND READABLE, storing the
    present Rss/Pss/Anonymous/File shares under their actual field names
    (missing/unreadable => 'unavailable', never 0, never derived). PID reuse
    is excluded via starttime identity; no process-name search, no foreign
    processes. Lines are FLUSHED so a child SIGKILL cannot destroy them.
    A fixed sub-budget (clamped into the total output cap) and write errors
    stop sampling VISIBLY fail-closed — caps are never raised and the
    supervisor's enforcement is never delayed or replaced.
    """

    def __init__(self, output_dir, *,
                 budget_bytes=TELEMETRY_SUB_BUDGET_BYTES,
                 status_interval=TELEMETRY_SAMPLE_INTERVAL_SECONDS,
                 rollup_interval=TELEMETRY_ROLLUP_INTERVAL_SECONDS,
                 proc_root="/proc", meminfo_path="/proc/meminfo",
                 progress_dir=None):
        self.dir = Path(output_dir)
        self.trace_path = self.dir / MEMORY_TRACE_FILE
        # Progress hints may live in a DIFFERENT directory than the staged
        # trace (production: the child enforces a NEW-and-empty guard on the
        # run dir, so the supervisor stages memory.jsonl outside it and
        # relocates the evidence in afterwards). Default: same directory.
        self.progress_dir_given = progress_dir is not None
        self.progress_path = (Path(progress_dir) / PROGRESS_FILE
                              if progress_dir is not None
                              else self.dir / PROGRESS_FILE)
        if not (isinstance(budget_bytes, int) and not isinstance(budget_bytes, bool)
                and budget_bytes >= 1):
            raise ProbeError("telemetry sampler: budget_bytes must be >= 1")
        self.budget_bytes = int(budget_bytes)
        self.status_interval = float(status_interval)
        self.rollup_interval = float(rollup_interval)
        self.proc_root = str(proc_root)
        self.meminfo_path = str(meminfo_path)
        self.pid = None
        self.starttime_ticks = None
        self.active = False
        self.stopped_reason = None
        self.errors: list = []
        self.lines = 0
        self.bytes_written = 0
        self.max_vm_rss_kib = None
        self.max_vm_hwm_kib = None
        self.last_record = None
        self._stop = threading.Event()
        self._thread = None
        self._frozen = False
        self._lock = threading.Lock()
        self.cleanup_disrupted = False

    @property
    def thread(self):
        """The sampler's worker thread (None until ``child_spawned`` with a
        started thread). It ENDS WITH THE JOB: ``shutdown()`` stops+joins
        it, so no background thread/process survives the run."""
        return self._thread

    # -- lifecycle ---------------------------------------------------------
    def child_spawned(self, pid, *, start_thread: bool = True):
        """Bind to the CAPTURED OWN child pid (identity: starttime ticks)."""
        with self._lock:
            self.pid = int(pid)
            ident = _read_stat_identity(self.proc_root, self.pid)
            self.starttime_ticks = ident[1] if ident else None
            self.active = True
            self.stopped_reason = None
            self._frozen = False
        if start_thread and self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name=f"perf1h-memtrace-{int(pid)}",
                daemon=True)
            self._thread.start()
        return self

    def shutdown(self, timeout: float = 5.0, *,
                 lock_timeout: float | None = None):
        """End the sampler WITH THE JOB: stop + join the thread; no
        background thread/process remains afterwards. §H-MR1: the join AND
        the final lock acquisition are BOUNDED — after an expired
        join-timeout we NEVER wait unboundedly on the same I/O lock that
        diagnostic reads/writes hold; a disrupted cleanup is flagged
        honestly (``cleanup_disrupted``) instead of blocking finalization.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        wait = timeout if lock_timeout is None else float(lock_timeout)
        acquired = self._lock.acquire(timeout=max(wait, 0.0))
        if not acquired:
            # Bounded fallback: report the capture gap/disrupted cleanup
            # honestly; never block unboundedly on the I/O lock.
            self.cleanup_disrupted = True
            self.active = False
            if self.stopped_reason is None:
                self.stopped_reason = "cleanup_disrupted_io_lock_busy"
            return
        try:
            if self.stopped_reason is None:
                self.stopped_reason = "supervisor_stopped"
            self.active = False
        finally:
            self._lock.release()

    def relocate_trace(self, final_dir):
        """Move the flushed STAGED trace into the FINAL private run dir AFTER
        the job ended (production stages memory.jsonl OUTSIDE the run dir
        because the supervised child enforces a NEW-and-empty guard there).
        Contained, best-effort evidence handling: NEVER overwrites anything
        already present at the destination, NEVER raises into the caller and
        reports every outcome honestly (``moved``/``error``/``staged``)."""
        self.shutdown()
        result = {"moved": False, "error": None, "staged": str(self.trace_path)}
        try:
            dst_dir = Path(final_dir)
            dst = dst_dir / MEMORY_TRACE_FILE
            if not self.trace_path.exists():
                result["note"] = "no staged trace was produced for this run"
                return result
            if dst.exists():
                result["error"] = (
                    f"refusing to overwrite existing {dst}; the staged copy "
                    f"is kept at {self.trace_path}")
                return result
            dst_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(dst_dir, 0o700)
            except OSError:
                pass
            shutil.move(str(self.trace_path), str(dst))
            self.trace_path = dst
            result.update(moved=True, final=str(dst))
        except OSError as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    def pre_kill(self, reason):
        """Best-effort LAST POSSIBLE snapshot at a cap hit — taken WITHOUT
        delaying the immediate termination of the own child process group:
        NO thread join, NO waiting beyond one lock acquisition (the
        enforcement decision was already made by the supervisor's unchanged
        cap check; this is one quick /proc read + one flushed line). The
        worker thread is FROZEN afterwards so THIS record deterministically
        remains the trace's last sampled entry.

        §H-MR1: this synchronous, lock-acquiring snapshot is NEVER invoked
        in the MANDATORY-diagnosis path — ``performance_probe.supervise``
        with ``observer_required=True`` skips the ``pre_kill`` hook
        entirely (KILL PRIORITY: nothing blocking may sit between the
        detected cap violation and the SIGKILL of the own child group).
        It remains available ONLY for legacy, non-mandatory observers."""
        self._stop.set()
        with self._lock:
            self._frozen = True
            if not self.active or self.pid is None:
                return None
            record = self._build_status_record()
            record["pre_kill"] = str(reason)
            emitted = self._emit_locked(record)
            return record if emitted else None

    def poll_failure(self):
        """§H-MR2 mandatory-observer contract: NON-BLOCKING, PURELY
        IN-MEMORY fatal-status probe. Returns ``None`` (healthy) or a
        reason string. Performs NO I/O and NEVER waits on the sampler
        I/O lock (``self._lock``) — plain attribute reads only — so it is
        safe to call in EVERY supervisor tick between a detected violation
        and the SIGKILL. Scope discipline (§H-MR2): write/sub-budget
        faults and an unexpected worker-thread death ARE fatal; a normal
        child exit / PID-loss terminal ('child_gone',
        'pid_identity_changed'), missing OPTIONAL smaps_rollup/PSS fields
        (which stay 'unavailable') and a clean post-job shutdown are NOT
        telemetry defects and never produce a synthetic fatal."""
        reason = self.stopped_reason
        if reason in ("budget_exhausted", "write_error"):
            detail = "; ".join(str(e) for e in self.errors) or "no detail"
            return f"sampler stopped fail-closed ({reason}): {detail}"
        thread = self._thread
        if (thread is not None and reason is None and self.active
                and not thread.is_alive()):
            return ("sampler worker thread stopped unexpectedly while "
                    "sampling was still active")
        if self.cleanup_disrupted:
            return ("sampler cleanup was DISRUPTED: the sampler I/O lock "
                    "stayed busy past the bounded finalization timeout — "
                    "a capture gap, reported honestly, never hidden")
        return None

    # -- sampling ----------------------------------------------------------
    def _run(self):
        last_rollup = float("-inf")
        while not self._stop.is_set():
            with self._lock:
                if self._frozen or not self.active or self.pid is None:
                    return
                ident = _read_stat_identity(self.proc_root, self.pid)
            if ident is None or ident[0].startswith("Z"):
                self._finish_terminal("child_gone")
                return
            if (self.starttime_ticks is not None
                    and ident[1] != self.starttime_ticks):
                self._finish_terminal("pid_identity_changed")
                return
            self.sample_once(kind="status")
            with self._lock:
                if not self.active:
                    return
            now = time.monotonic()
            if now - last_rollup >= self.rollup_interval:
                self.sample_once(kind="smaps_rollup")
                last_rollup = time.monotonic()
                with self._lock:
                    if not self.active:
                        return
            self._stop.wait(self.status_interval)

    def _finish_terminal(self, reason):
        with self._lock:
            record = {"event": reason, "kind": "terminal",
                      "t_monotonic": round(time.monotonic(), 6),
                      "utc": probe._utc_now(), "pid": self.pid,
                      "pid_starttime_ticks": self.starttime_ticks}
            self._emit_locked(record)
            self.stopped_reason = reason
            self.active = False

    def sample_once(self, *, kind: str = "status"):
        """One synchronous sample (used by the thread, by pre_kill-style
        diagnosis and by tests). Returns the emitted record or None when
        sampling is stopped/blocked (fail-closed, never a silent 0)."""
        with self._lock:
            if self._frozen or not self.active or self.pid is None:
                return None
            ident = _read_stat_identity(self.proc_root, self.pid)
            if ident is None or ident[0].startswith("Z"):
                self.stopped_reason = "child_gone"
                self.active = False
                record = {"event": "child_gone", "kind": "terminal",
                          "t_monotonic": round(time.monotonic(), 6),
                          "utc": probe._utc_now(), "pid": self.pid,
                          "pid_starttime_ticks": self.starttime_ticks}
                self._emit_locked(record)
                return record
            if (self.starttime_ticks is not None
                    and ident[1] != self.starttime_ticks):
                self.stopped_reason = "pid_identity_changed"
                self.active = False
                record = {"event": "pid_identity_changed", "kind": "terminal",
                          "t_monotonic": round(time.monotonic(), 6),
                          "utc": probe._utc_now(), "pid": self.pid,
                          "pid_starttime_ticks": self.starttime_ticks}
                self._emit_locked(record)
                return record
            if kind == "smaps_rollup":
                record = self._build_rollup_record()
            else:
                record = self._build_status_record()
            emitted = self._emit_locked(record)
            return record if emitted else None

    def _read_text(self, path) -> str | None:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read()
        except OSError:
            return None

    def _build_status_record(self) -> dict:
        status_text = self._read_text(
            f"{self.proc_root}/{self.pid}/status")
        mem = parse_proc_status_memory(status_text or "")
        meminfo = self._read_text(self.meminfo_path)
        host_available = parse_meminfo_available_kib(meminfo or "")
        progress = read_progress_snapshot(self.progress_path.parent)
        if progress.get("state") == "ok":
            latest = progress.get("latest") or {}
            hint = {"progress_state": "ok",
                    "progress_sequence": progress.get("sequence"),
                    "progress_phase": latest.get("phase"),
                    "progress_backend": latest.get("backend")}
        else:
            hint = {"progress_state": progress.get("state", "missing"),
                    "progress_sequence": None, "progress_phase": None,
                    "progress_backend": None}
        record = {
            "event": "sample", "kind": "status",
            "t_monotonic": round(time.monotonic(), 6),
            "utc": probe._utc_now(),
            "pid": self.pid,
            "pid_starttime_ticks": self.starttime_ticks,
            "source": f"{self.proc_root}/{self.pid}/status",
            **mem,
            "host_mem_available_kib": host_available,
            **hint,
        }
        for key, attr in (("vm_rss_kib", "max_vm_rss_kib"),
                          ("vm_hwm_kib", "max_vm_hwm_kib")):
            value = record.get(key)
            if isinstance(value, int):
                current = getattr(self, attr)
                if current is None or value > current:
                    setattr(self, attr, value)
        return record

    def _build_rollup_record(self) -> dict:
        smaps_text = self._read_text(
            f"{self.proc_root}/{self.pid}/smaps_rollup")
        if smaps_text is None:
            fields = {name: _UNAVAILABLE for _, name in _SMAPS_FIELDS}
            rollup_status = "unavailable"
            reason = "smaps_rollup missing or unreadable (no root required)"
        else:
            fields = parse_smaps_rollup_fields(smaps_text)
            rollup_status = "ok"
            reason = None
        return {
            "event": "sample", "kind": "smaps_rollup",
            "rollup_status": rollup_status, "reason": reason,
            "t_monotonic": round(time.monotonic(), 6),
            "utc": probe._utc_now(),
            "pid": self.pid,
            "pid_starttime_ticks": self.starttime_ticks,
            "source": f"{self.proc_root}/{self.pid}/smaps_rollup",
            **fields,
        }

    def _emit_locked(self, record) -> bool:
        """Append ONE flushed JSONL line under the fixed sub-budget; budget
        or write errors stop sampling VISIBLY fail-closed (caps NEVER raised,
        enforcement NEVER delayed). Caller holds self._lock."""
        line = json.dumps(record, sort_keys=True) + "\n"
        size = len(line.encode("utf-8"))
        if self.bytes_written + size > self.budget_bytes:
            self.active = False
            self.stopped_reason = "budget_exhausted"
            self.errors.append(
                f"telemetry sub-budget exhausted ({self.bytes_written} + "
                f"{size} > {self.budget_bytes} bytes); sampling STOPPED "
                "fail-closed — output caps were NOT raised")
            return False
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.trace_path, "a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
        except OSError as exc:
            self.active = False
            self.stopped_reason = "write_error"
            self.errors.append(
                f"memory trace write failed: {type(exc).__name__}: {exc}")
            return False
        self.bytes_written += size
        self.lines += 1
        self.last_record = record
        return True

    def summary(self, *, lock_timeout: float | None = None) -> dict:
        """Snapshot of the sampler state. §H-MR1: the lock acquisition is
        BOUNDED — after an expired join/finalize timeout we never wait
        unboundedly on the same I/O lock; a busy lock yields an honest
        ``summary_unavailable`` placeholder instead of blocking."""
        wait = 5.0 if lock_timeout is None else float(lock_timeout)
        acquired = self._lock.acquire(timeout=max(wait, 0.0))
        if not acquired:
            return {
                "active": self.active,
                "stopped_reason": self.stopped_reason,
                "pid": self.pid,
                "pid_starttime_ticks": self.starttime_ticks,
                "lines": self.lines,
                "bytes_written": self.bytes_written,
                "budget_bytes": self.budget_bytes,
                "errors": list(self.errors),
                "max_vm_rss_kib": self.max_vm_rss_kib,
                "max_vm_hwm_kib": self.max_vm_hwm_kib,
                "last_record": self.last_record,
                "status_interval_seconds": self.status_interval,
                "rollup_interval_seconds": self.rollup_interval,
                "trace_file": str(self.trace_path),
                "cleanup_disrupted": self.cleanup_disrupted,
                "summary_unavailable": True,
                "note": ("the sampler I/O lock stayed busy past the bounded "
                         "timeout — this summary is a PARTIAL view; the "
                         "capture gap is reported honestly, never hidden"),
            }
        try:
            return {
                "active": self.active,
                "stopped_reason": self.stopped_reason,
                "pid": self.pid,
                "pid_starttime_ticks": self.starttime_ticks,
                "lines": self.lines,
                "bytes_written": self.bytes_written,
                "budget_bytes": self.budget_bytes,
                "errors": list(self.errors),
                "max_vm_rss_kib": self.max_vm_rss_kib,
                "max_vm_hwm_kib": self.max_vm_hwm_kib,
                "last_record": self.last_record,
                "status_interval_seconds": self.status_interval,
                "rollup_interval_seconds": self.rollup_interval,
                "trace_file": str(self.trace_path),
                "cleanup_disrupted": self.cleanup_disrupted,
                "note": ("diagnosis only — the supervisor's hard RSS cap "
                         "(VmHWM-based, unchanged) decided any abort; "
                         "missing readings stay 'unavailable', never 0"),
            }
        finally:
            self._lock.release()


class DurablePhaseObserver:
    """§H-M1: COMPOSES the EXISTING measuring observer (normally the
    PhaseRecorder) WITH durable persistence — it does NOT replace it.

    Delegation happens FIRST, so measurement boundaries, synchronization,
    RNG, updates, backend order and trainer semantics — including callback
    ERROR behaviour — are byte-for-byte unchanged. Markers are written AFTER
    the measured callback and only for events the inner observer ACCEPTED
    (only actually-reached work). Journal/storage failures are contained in
    this diagnosis layer (the journal records them visibly); they are never
    propagated into the trainer path — UNLESS ``fail_closed=True`` (§H-MR2
    MANDATORY-diagnosis opt-in): there a journal refusal/exception raises
    the DOCUMENTED :class:`MandatoryDiagnosisError` and aborts the fit, so
    a lost diagnosis can NEVER sneak through an ignored ``False`` into a
    finished epoch. The default ``fail_closed=False`` preserves the exact
    previous containment behaviour for every non-mandatory caller."""

    def __init__(self, inner, journal, *, backend=None,
                 fail_closed: bool = False):
        self._inner = inner
        self._journal = journal
        self._backend = backend
        self._fail_closed = bool(fail_closed)

    def __call__(self, phase, event, epoch_index):
        self._inner(phase, event, epoch_index)  # errors propagate unchanged
        if self._journal is None:
            return
        try:
            emitted = self._journal.mark(
                phase, "started" if event == "start" else "completed",
                backend=self._backend,
                detail={"epoch_index": epoch_index})
        except Exception as exc:
            if self._fail_closed:
                raise MandatoryDiagnosisError(
                    f"durable progress journal RAISED during "
                    f"{phase}/{event}: {type(exc).__name__}: {exc} — the "
                    "MANDATORY H-diagnosis aborts the fit fail-closed "
                    "(§H-MR2); never an ignored error") from exc
            # Telemetry must NEVER alter trainer semantics; the journal (or
            # a broken stand-in) records its own failures visibly.
            return
        if emitted is False and self._fail_closed:
            raise MandatoryDiagnosisError(
                f"durable progress journal STOPPED (write/sub-budget "
                f"fault) during {phase}/{event} — the MANDATORY "
                "H-diagnosis aborts the fit fail-closed (§H-MR2); a lost "
                "diagnosis is never silently continued to a finished "
                "epoch")


# ---------------------------------------------------------------------------
# Reused G-S measurement pieces (thin wrappers; nothing rebuilt)
# ---------------------------------------------------------------------------

def measure_train_step(cache, backend, indices, spec, device, common,
                       warmup_steps=0, live=None):
    """ONE real measured warm training step on a DISPOSABLE model (the G
    Stage-1 machinery, reused verbatim). Used ONLY for calibration; the
    measurement feeds the budget gate, never the compared epoch state."""
    return g._measure_single_step(cache, backend, indices, spec, device,
                                  common, warmup_steps, live=live)


def measure_validation_batch(cache, backend, indices, spec, device, model,
                             batch_size) -> dict:
    """ONE measured SHORT validation batch: fixed-order mini-batches under
    ``no_grad``, NO optimizer updates (§3.4). Chunk sizes recorded so the
    PARTIAL last batch is explicit evidence. Completed measurement spans and
    the device assignments of the EXECUTED model / USED tensors are captured
    HERE (before any disposable state is discarded) — §H0.1."""
    chunks = [list(c) for c in _chunk_indices(indices, batch_size)]
    squared_sum = 0.0
    param = next(model.parameters(), None)
    device_assignments = {
        "model": str(param.device) if param is not None else None,
        "resolved": str(device),
    }
    completed_spans = 0
    with SpanTimer(device) as timer:
        completed_spans += 1  # one start/end span boundary pair completed
        with torch.no_grad():
            for idxs in chunks:
                x, numeric, y, _ = _batch_tensors(cache, idxs, spec,
                                                  device=device,
                                                  backend=backend)
                device_assignments.setdefault("batch_images", str(x.device))
                if numeric is not None:
                    device_assignments.setdefault("batch_numerics",
                                                 str(numeric.device))
                device_assignments.setdefault("batch_targets", str(y.device))
                squared_sum += float(((model(x, numeric) - y) ** 2).sum())
    mse = squared_sum / max(len(list(indices)), 1)
    if not math.isfinite(mse):
        raise ProbeError(f"calibration: {backend} validation MSE is not "
                         f"finite ({mse})")
    return {
        "rows": len(list(indices)),
        "chunk_sizes": [len(c) for c in chunks],
        "partial_last_batch": bool(chunks and len(chunks[-1]) < batch_size),
        "validation_mse": mse,
        "seconds": timer.seconds,
        "timing_method": timer.timing_method,
        "no_grad_no_optimizer_updates": True,
        "completed_measurement_spans": completed_spans,
        "device_assignments": device_assignments,
    }


def open_warm_legacy_for_h(render_cache_dir, source, rows, *, train_count,
                           spec):
    """Open the PRE-BUILT legacy render cache STRICTLY read-only under the
    WARM contract (reuses ``perf1g_probe.open_warm_legacy_render_cache``
    with the commission's explicit path). Any miss/incompleteness raises —
    never re-render, never write, never auto-build."""
    # The G opener only reads ``request.legacy_render_cache``; a minimal
    # namespace carrying EXACTLY the commissioned path binds H to the same
    # verified mechanism without faking a full G request.
    shim = SimpleNamespace(legacy_render_cache=str(render_cache_dir))
    return g.open_warm_legacy_render_cache(shim, source, rows,
                                           train_count=train_count, spec=spec)


def open_verified_array_cache_for_h(array_cache_dir):
    """Open the PRE-BUILT array cache STRICTLY read-only by its manifest
    identity (reuses the G open discipline). Missing/incompatible caches are
    hard ERRORS — NO auto-build, NO legacy fallback."""
    arm_dir = Path(array_cache_dir)
    if not arm_dir.is_dir():
        raise ProbeError(
            f"array cache MISSING: {arm_dir} (backend=array requires a "
            f"pre-built cache; refusing to fall back to legacy or to build "
            f"automatically — run scripts/serie1_array_cache_build.py as a "
            f"separate budgeted step)")
    identity = g._read_manifest_identity(arm_dir)
    try:
        return open_array_cache(str(arm_dir), identity)
    except ArrayCacheError as exc:
        raise ProbeError(
            f"array cache REJECTED ({arm_dir}): {type(exc).__name__}: {exc}"
            " — stale/wrong cache, no silent legacy fallback") from exc


# ---------------------------------------------------------------------------
# ONE real backend epoch through the EXISTING trainer (§2/H1)
# ---------------------------------------------------------------------------

def run_backend_epoch(cache, backend, spec, device, *, seed=FIXED_SEED,
                      batch_size=FIXED_BATCH_SIZE, epochs=FIXED_EPOCHS,
                      train_rows=None, validation_rows=None,
                      phase_observer=None, progress_journal=None,
                      journal_fail_closed=False) -> dict:
    """Run ONE backend's full epoch(es) through the EXISTING
    ``fit_v2_model`` (the ONLY trainer; no second trainer, no projection)
    plus the existing ``v2_evaluate`` finalization. Returns the public
    record PLUS retained internal keys (``_final_state``/``_model``) used
    for the parity contract and GPU-evidence collection — the internal keys
    never enter the JSON report."""
    backend = _require_backend(backend)
    if backend not in BACKEND_ORDER:
        raise ProbeError(f"backend: expected one of {BACKEND_ORDER}, got "
                         f"{backend!r}")
    device = torch.device(device) if isinstance(device, str) else device
    if backend == INPUT_BACKEND_ARRAY:
        if not _is_array_cache(cache):
            raise ProbeError("backend='array' requires an opened ArrayCache")
        train = list(range(cache.train_count))
        validation = list(range(cache.train_count, cache.row_count))
    else:
        if not _is_legacy_cache(cache):
            raise ProbeError("backend='legacy' requires a V2Cache-shaped "
                             "cache")
        train = list(cache.train_rows()) if train_rows is None \
            else list(train_rows)
        validation = list(cache.validation_rows()) if validation_rows is None \
            else list(validation_rows)
    if validation_rows is not None:
        validation = list(validation_rows)

    # Initial-weight digest proof (§3.5): the trainer-seeded construction is
    # byte-identical per backend; capture the digest BEFORE the fit.
    initial_model = CnnV2Model(spec, seed=int(seed)).to(device)
    initial_checksum = _tensor_map_checksum(initial_model.state_dict())
    del initial_model

    recorder = PhaseRecorder(device)
    # §H-M1: the EXISTING measuring observer is COMPOSED with persistence —
    # never replaced; with progress_journal=None the path is byte-identical.
    measured = phase_observer if phase_observer is not None else recorder
    if progress_journal is not None:
        observer = DurablePhaseObserver(measured, progress_journal,
                                        backend=backend,
                                        fail_closed=journal_fail_closed)
    else:
        observer = measured
    model, info = fit_v2_model(
        cache, train, validation, spec, seed=int(seed), epochs=int(epochs),
        batch_size=int(batch_size), device=device, backend=backend,
        phase_observer=observer)
    final_state = {k: v.detach().clone()
                   for k, v in model.state_dict().items()}
    final_checksum = _tensor_map_checksum(final_state)
    points = v2_evaluate(model, cache, validation, spec,
                         batch_size=int(batch_size), device=device,
                         backend=backend)
    metrics = v2_metrics(points)
    sync_device(device)
    # §H0.1: device assignments of the EXECUTED model / used tensors,
    # captured while the executed state still exists (GPU-evidence source).
    param = next(model.parameters(), None)
    first_tensor = next(iter(final_state.values()), None)
    device_assignments = {
        "model": str(param.device) if param is not None else None,
        "resolved": str(device),
    }
    if first_tensor is not None:
        device_assignments["final_state_sample"] = str(first_tensor.device)
    primary = recorder.primary_epoch_seconds()
    if primary is None or not math.isfinite(primary) or primary <= 0.0:
        raise ProbeError(f"{backend}: measured primary epoch wall time is "
                         f"missing/non-positive ({primary!r}); a missing "
                         "measurement is NEVER substituted as zero cost")
    return {
        "backend": backend,
        "completion": "completed",
        "epochs_run": int(info["epochs_run"]),
        "measurement_kind": "real_fit_v2_model",
        "trainer": "market_trader.cnn_v2_training.fit_v2_model (existing)",
        "finalization": "market_trader.cnn_v2_training.v2_evaluate (existing)",
        "initial_state_checksum": initial_checksum,
        "final_state_checksum": final_checksum,
        "primary_epoch_wall_seconds": primary,
        "device_assignments": device_assignments,
        "phase_spans": [
            {k: v for k, v in span.items() if k not in ("start_t",)}
            for span in recorder.span_records()],
        "training_info": info,
        "predictions": [
            {"position": j, "predicted_hex": float(p["predicted"]).hex(),
             "actual_hex": float(p["actual"]).hex(),
             "predicted": p["predicted"], "actual": p["actual"]}
            for j, p in enumerate(points)],
        "metrics": metrics,
        "_final_state": final_state,
        "_model": model,
    }


# ---------------------------------------------------------------------------
# Fixed parity contract (§4): tolerance stays EXACTLY 0.0
# ---------------------------------------------------------------------------

def compare_epoch_parity(legacy_rec: dict, array_rec: dict) -> dict:
    """The PRE-FIXED parity contract: exact initial weights/inputs/raw
    targets; final model weights AND chronologically ordered predictions
    bit-identical across both paths; selection-MSE and raw-target/tensor MSE
    EACH compared backend-crosswise exactly under the SAME definition — the
    two different MSE definitions are never conflated. Tolerance stays
    0.0; no automatic loosening. Maximal errors per parameter/prediction/
    metric AND affected IDs are stored EVEN ON FAILURE."""
    tolerance = PARITY_TOLERANCE
    problems = []

    initial_equal = bool(
        legacy_rec["initial_state_checksum"] == array_rec["initial_state_checksum"])
    if not initial_equal:
        problems.append("parity: initial weight checksums differ across "
                        "backends (exact-initial-weights contract broken)")

    # Final model weights: max abs error per parameter (bit-identity at 0.0).
    weight_errors = {}
    l_state, a_state = legacy_rec["_final_state"], array_rec["_final_state"]
    for key in sorted(set(l_state) | set(a_state)):
        lv, av = l_state.get(key), a_state.get(key)
        if lv is None or av is None:
            problems.append(f"parity(weight): parameter {key!r} missing on "
                            "one backend")
            continue
        err = g._max_abs_err(lv, av)
        weight_errors[key] = err
        if not (err <= tolerance):
            problems.append(f"parity(weight): parameter {key!r} max abs "
                            f"error {err} exceeds the fixed tolerance "
                            f"{tolerance}")
    max_weight_error = max(weight_errors.values()) if weight_errors else 0.0

    # Chronologically ordered predictions (validation order) + raw targets.
    lp, ap = legacy_rec["predictions"], array_rec["predictions"]
    ordered_equal = len(lp) == len(ap)
    pred_errors = {}
    if not ordered_equal:
        problems.append(f"parity(predictions): point counts differ "
                        f"({len(lp)} vs {len(ap)}) — chronological order/"
                        "coverage contract broken")
        ordered_equal = False
    for j in range(min(len(lp), len(ap))):
        l_point, a_point = lp[j], ap[j]
        p_err = abs(float(l_point["predicted"]) - float(a_point["predicted"]))
        t_err = abs(float(l_point["actual"]) - float(a_point["actual"]))
        bits_equal = (l_point["predicted_hex"] == a_point["predicted_hex"]
                      and l_point["actual_hex"] == a_point["actual_hex"])
        if not bits_equal:
            ordered_equal = False
            pred_errors[j] = {"predicted_abs_diff": p_err,
                              "actual_abs_diff": t_err,
                              "global_position": l_point.get("position", j)}
            if len(pred_errors) <= 20:
                problems.append(
                    f"parity(prediction[position={j}]): bits differ "
                    f"(predicted |Δ|={p_err}, actual |Δ|={t_err}) — "
                    f"exceeds tolerance {tolerance}")
    if len(problems) > 40:
        problems = problems[:40] + [f"... {len(problems) - 40} further "
                                    "prediction divergences (truncated)"]

    # The TWO different MSE definitions, each compared backend-crosswise
    # EXACTLY — never conflated with each other (§4).
    sel_l = float(legacy_rec["metrics"]["validation_mse"])
    sel_a = float(array_rec["metrics"]["validation_mse"])
    sel_diff = abs(sel_l - sel_a)
    selection_mse = {
        "definition": ("v2_metrics selection-MSE: mean squared error over "
                       "raw python-float prediction points in validation "
                       "order (B8 primary)"),
        "legacy": sel_l, "array": sel_a, "abs_diff": sel_diff,
        "equal_within_tolerance": bool(sel_diff <= tolerance),
    }
    if not (sel_diff <= tolerance):
        problems.append(f"parity(selection-MSE): legacy {sel_l!r} vs array "
                        f"{sel_a!r} (|Δ|={sel_diff}) exceeds tolerance "
                        f"{tolerance}")
    fin_l = float(legacy_rec["training_info"]["final_validation_mse"])
    fin_a = float(array_rec["training_info"]["final_validation_mse"])
    fin_diff = abs(fin_l - fin_a)
    final_mse = {
        "definition": ("trainer tensor-reduced final_validation_mse "
                       "(cnn_v2_training._mse_over sum-of-squares/count)"),
        "legacy": fin_l, "array": fin_a, "abs_diff": fin_diff,
        "equal_within_tolerance": bool(fin_diff <= tolerance),
    }
    if not (fin_diff <= tolerance):
        problems.append(f"parity(final-validation-MSE, tensor definition): "
                        f"legacy {fin_l!r} vs array {fin_a!r} (|Δ|"
                        f"={fin_diff}) exceeds tolerance {tolerance}")

    return {
        "tolerance": tolerance,
        "tolerance_note": ("FIXED BEFORE the run at 0.0 (EXACT); no "
                           "automatic loosening after a failure (§4)"),
        "initial_state_checksums_equal": initial_equal,
        "final_weight_max_abs_error_by_parameter": weight_errors,
        "final_weight_max_abs_error": max_weight_error,
        "predictions_chronologically_ordered_equal": bool(ordered_equal),
        "prediction_divergence_details": pred_errors,
        "selection_mse": selection_mse,
        "final_validation_mse_tensor_definition": final_mse,
        "passed": not problems,
        "problems": problems,
    }


# ---------------------------------------------------------------------------
# Private artifact persistence + reload verification (§4; NO arbitrary
# python-object deserialization — raw tensor bytes + checksummed manifest)
# ---------------------------------------------------------------------------

def persist_private_artifacts(output_dir, *, records, zscore_manifest,
                              spec_signature) -> dict:
    """Privately secure the initial/final model states (raw bytes + sha256
    manifest), the train-only preprocessing stats and the chronologically
    ordered final validation predictions with raw targets + checksums.
    Deterministic, atomic, inside the NEW private output dir only."""
    out = Path(output_dir)
    states_root = out / "private" / "states"
    preds_root = out / "private" / "predictions"
    states_root.mkdir(parents=True, exist_ok=True)
    preds_root.mkdir(parents=True, exist_ok=True)
    proof = {"format": REPORT_FORMAT, "states": {}, "predictions": {}}

    for backend, rec in records.items():
        state_dir = states_root / backend
        state_dir.mkdir(parents=True, exist_ok=True)
        state = rec["_final_state"]
        entries = []
        digest = hashlib.sha256()
        for name in sorted(state):
            tensor = state[name].detach().cpu().contiguous()
            arr = np.asarray(tensor.numpy() if tensor.dtype != torch.bfloat16
                             else tensor.float().numpy())
            blob = arr.tobytes()
            file_name = f"{name.replace('.', '_')}.bin"
            tmp = state_dir / f"{file_name}.{os.getpid()}.tmp"
            tmp.write_bytes(blob)
            os.replace(tmp, state_dir / file_name)
            entries.append({
                "name": name, "file": file_name,
                "shape": list(arr.shape), "dtype": str(arr.dtype),
                "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(),
            })
            digest.update(name.encode("utf-8"))
            digest.update(blob)
        manifest = {
            "format": "market-trader.perf1h-private-state.v1",
            "backend": backend,
            "spec_signature": spec_signature,
            "initial_state_checksum": rec["initial_state_checksum"],
            "final_state_checksum": rec["final_state_checksum"],
            "state_digest_sha256": digest.hexdigest(),
            "parameters": entries,
        }
        manifest_path = state_dir / "manifest.json"
        tmp = manifest_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
        os.replace(tmp, manifest_path)
        proof["states"][backend] = {
            "parameters": len(entries),
            "manifest": str(manifest_path),
            "final_state_checksum": rec["final_state_checksum"],
        }

        preds = rec["predictions"]
        pred_blob = json.dumps(preds, indent=2, sort_keys=True) + "\n"
        pred_path = preds_root / f"{backend}.json"
        tmp = pred_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(pred_blob, encoding="utf-8")
        os.replace(tmp, pred_path)
        proof["predictions"][backend] = {
            "points": len(preds),
            "file": str(pred_path),
            "sha256": hashlib.sha256(pred_blob.encode("utf-8")).hexdigest(),
        }

    prep_path = out / "private" / "train_only_preprocessing.json"
    tmp = prep_path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(
        {"format": "market-trader.perf1h-train-stats.v1",
         "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
         "spec_signature": spec_signature,
         "numeric_normalization": zscore_manifest},
        indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, prep_path)
    proof["train_only_preprocessing"] = str(prep_path)
    return proof


def _load_state_from_manifest(state_dir: Path) -> dict:
    """Load a persisted state STRICTLY via its checksummed manifest: raw
    bytes only (NO arbitrary python-object deserialization). Any checksum
    mismatch raises — fail closed."""
    manifest_path = state_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "market-trader.perf1h-private-state.v1":
        raise ProbeError(f"private state manifest format unexpected: "
                         f"{manifest_path}")
    state = {}
    for entry in manifest["parameters"]:
        path = state_dir / entry["file"]
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
            raise ProbeError(f"private state file irregular: {path}")
        blob = path.read_bytes()
        if len(blob) != entry["bytes"]:
            raise ProbeError(f"private state file size mismatch: {path}")
        if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
            raise ProbeError(
                f"private state file CHECKSUM MISMATCH (corrupt/tampered): "
                f"{path} — failing closed, never a silent pass")
        arr = np.frombuffer(blob, dtype=np.dtype(entry["dtype"]))
        arr = arr.reshape(entry["shape"])
        state[entry["name"]] = torch.from_numpy(arr.copy())
    return state


def verify_final_state_reload(output_dir, *, records, caches, spec, device,
                              validation_positions) -> dict:
    """Reload each persisted FINAL state with the PERSISTED TRAIN stats and
    verify the chronologically ordered predictions on the commissioned
    calibration validation batches bit-exactly (§4). Errors are reported;
    no new model computation with foreign/refit validation stats."""
    device = torch.device(device) if isinstance(device, str) else device
    out = Path(output_dir)
    states_root = out / "private" / "states"
    positions = list(validation_positions)
    per_backend = {}
    problems = []
    for backend, rec in records.items():
        state = _load_state_from_manifest(states_root / backend)
        checksum = _tensor_map_checksum(state)
        if checksum != rec["final_state_checksum"]:
            raise ProbeError(f"reload({backend}): reloaded state checksum "
                             f"{checksum} != recorded {rec['final_state_checksum']}")
        model = CnnV2Model(spec, seed=int(FIXED_SEED)).to(device)
        model.load_state_dict(state)
        model.eval()
        cache = caches[backend]
        train_count = int(getattr(cache, "train_count", 0))
        row_count = int(getattr(cache, "row_count", 0))
        # Re-score with the RECORDED batch split (the very chunking
        # v2_evaluate used): identical batch shapes => bit-identical
        # predictions on identical weights. Comparisons happen ONLY at the
        # commissioned calibration positions.
        rec_batch_size = int(rec["training_info"]["batch_size"])
        commissioned = set(positions)
        mismatches = []
        scored = 0
        scored_positions = set()
        with torch.no_grad():
            for chunk in _chunk_indices(range(train_count, row_count),
                                        rec_batch_size):
                x, numeric, _y, raw = _batch_tensors(
                    cache, chunk, spec, with_raw_targets=True, device=device,
                    backend=backend)
                preds = model(x, numeric)
                for k, global_idx in enumerate(chunk):
                    if global_idx not in commissioned:
                        continue
                    rel = global_idx - train_count
                    if not 0 <= rel < len(rec["predictions"]):
                        raise ProbeError(
                            f"reload({backend}): calibration position "
                            f"{global_idx} is outside the recorded validation "
                            "predictions — refusing")
                    point = rec["predictions"][rel]
                    p_err = abs(float(preds[k]) - float(point["predicted"]))
                    t_ok = (float(raw[k]).hex() == point["actual_hex"])
                    scored += 1
                    scored_positions.add(global_idx)
                    if not (p_err <= PARITY_TOLERANCE) or not t_ok:
                        mismatches.append({
                            "position": global_idx,
                            "predicted_abs_diff": p_err,
                            "raw_target_bits_equal": bool(t_ok)})
        missing = sorted(commissioned - scored_positions)
        if missing:
            problems.append(
                f"reload({backend}): {len(missing)} commissioned positions "
                "were never re-scored")
        per_backend[backend] = {
            "reloaded_checksum_matches": True,
            "scored_points": scored,
            "mismatches": mismatches[:20],
            "mismatch_count": len(mismatches),
        }
        if mismatches:
            problems.append(
                f"reload({backend}): {len(mismatches)} prediction/target "
                f"mismatches on the persisted-STATS reload check")
    return {"verified": not problems, "problems": problems,
            "per_backend": per_backend,
            "method": ("checksummed raw-byte state reload (no arbitrary "
                       "pickle); predictions re-scored on the persisted "
                       "TRAIN-stats inputs at the commissioned calibration "
                       "validation positions")}


# ---------------------------------------------------------------------------
# Budget gate (§3): pure function; JSON-safe; persists numbers/assumptions/
# consumption/reserve/verdict BEFORE any failure.
# ---------------------------------------------------------------------------

def evaluate_paired_epoch_budget(*, elapsed_wall_seconds,
                                 wall_limit_seconds, per_backend_bases,
                                 train_batches_per_backend,
                                 validation_chunk_count, backends,
                                 validation_passes_per_backend=
                                 VALIDATION_PASSES_PER_BACKEND,
                                 reserve_fraction=RESERVE_FRACTION,
                                 finalization_seconds=FINALIZATION_SECONDS):
    """Conservative remaining-cost projection vs the REMAINING wall budget.

    * Per backend: max measured warm train-step x the ACTUAL full train
      batch count + max measured validation batch x validation chunks x the
      explicitly counted evaluation passes (PARTIAL batches counted as
      FULL — conservative).
    * Rest costs summed over BOTH backends, PLUS a 50% safety reserve on
      the projected remaining work, PLUS a fixed 60 s for
      checkpoint/reload/export/report finalization.
    * Elapsed total time INCLUDING setup and calibration is subtracted
      ONCE from the hard wall limit. Missing/non-finite/negative times are
      NEVER substituted as zero cost / go.
    """
    def _valid_positive(value):
        return (isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value)) and float(value) > 0.0)

    problems = []
    elapsed_ok = (isinstance(elapsed_wall_seconds, (int, float))
                  and not isinstance(elapsed_wall_seconds, bool)
                  and math.isfinite(float(elapsed_wall_seconds))
                  and float(elapsed_wall_seconds) >= 0.0)
    if not elapsed_ok:
        problems.append(f"elapsed wall time is missing/invalid "
                        f"({elapsed_wall_seconds!r}); a negative or missing "
                        "elapsed time is NEVER treated as a go")
    limit_ok = _valid_positive(wall_limit_seconds)
    if not limit_ok:
        problems.append(f"job wall limit is missing/invalid "
                        f"({wall_limit_seconds!r})")
    elapsed_value = float(elapsed_wall_seconds) if elapsed_ok else None
    limit_value = float(wall_limit_seconds) if limit_ok else None
    remaining_budget = (limit_value - elapsed_value
                        if (elapsed_ok and limit_ok) else None)

    counts_ok = True
    for name, value in (("train_batches_per_backend",
                        train_batches_per_backend),
                        ("validation_chunk_count", validation_chunk_count),
                        ("validation_passes_per_backend",
                         validation_passes_per_backend)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            problems.append(f"{name} is missing/invalid ({value!r}); "
                            "refusing to project an unknown scope")
            counts_ok = False

    per_backend_projection = {}
    work_total = 0.0
    bases_ok = True
    for backend in backends:
        base = (per_backend_bases or {}).get(backend) or {}
        train_base = base.get("max_train_step_seconds")
        val_base = base.get("max_validation_batch_seconds")
        if not _valid_positive(train_base) or not _valid_positive(val_base):
            bases_ok = False
            per_backend_projection[backend] = None
            problems.append(
                f"missing/invalid measured warm basis for backend "
                f"{backend!r} (train={train_base!r}, "
                f"val={val_base!r}); a missing estimate basis is NEVER "
                "substituted as zero cost")
            continue
        if not counts_ok:
            per_backend_projection[backend] = None
            continue
        cost = (float(train_base) * train_batches_per_backend
                + float(val_base) * validation_chunk_count
                * validation_passes_per_backend)
        work_total += cost
        per_backend_projection[backend] = round(cost, 6)

    projection_known = bool(counts_ok and bases_ok)
    reserve = (reserve_fraction * work_total) if projection_known else None
    required = (work_total + reserve + float(finalization_seconds)
                if projection_known else None)
    fits = bool(projection_known and required is not None
                and remaining_budget is not None and remaining_budget >= 0.0
                and required <= remaining_budget)
    if not fits and not problems and required is not None \
            and remaining_budget is not None:
        problems.append(
            f"remaining work projects to {required:.3f}s (work "
            f"{work_total:.3f}s + {reserve_fraction:.0%} reserve "
            f"{reserve:.3f}s + finalization {finalization_seconds:.1f}s), "
            f"which does NOT fit the remaining budget {remaining_budget:.3f}"
            f"s (limit {limit_value:.3f}s minus elapsed-with-setup "
            f"{elapsed_value:.3f}s) — refusing the start")

    return {
        "gate": "paired-epoch-rest-work-vs-remaining-budget",
        "package": "PERF-1H",
        "backends_budgeted": list(backends),
        "per_backend_projection_seconds": per_backend_projection,
        "projected_remaining_work_seconds": round(work_total, 6)
        if projection_known else None,
        "reserve_fraction": reserve_fraction,
        "reserve_seconds": round(reserve, 6) if projection_known else None,
        "finalization_seconds": float(finalization_seconds),
        "counted_evaluation_passes_per_backend": validation_passes_per_backend,
        "evaluation_pass_note": ("epochal validation + the trainer's EXTRA "
                                 "final validation + the prediction/metric "
                                 "pass; partial batches counted as FULL "
                                 "(conservative); more passes on the actual "
                                 "path are counted explicitly"),
        "budget": {
            "job_wall_limit_seconds": limit_value,
            "elapsed_wall_seconds_including_setup_and_calibration":
                elapsed_value,
            "remaining_budget_seconds": (round(remaining_budget, 6)
                                         if remaining_budget is not None
                                         else None),
            "note": ("elapsed is ONE monotonic span from job start covering "
                     "setup+calibration; subtracted ONCE from the hard wall "
                     "limit — never double-counted"),
        },
        "remaining_budget_seconds": (round(remaining_budget, 6)
                                     if remaining_budget is not None
                                     else None),
        "required_seconds": round(required, 6)
        if required is not None else None,
        "fits_remaining_budget": fits,
        "stage_epochs_allowed": fits,
        "problems": problems,
        "hard_caps_note": ("this gate does NOT modify the hard supervisor "
                           "wall limit or the RSS/VRAM/output caps; those "
                           "stay enforced fail-closed elsewhere"),
    }


# ---------------------------------------------------------------------------
# Report (init / acceptance determination / seal / write) — §4
# ---------------------------------------------------------------------------

def init_ab_report(request: Perf1hRequest) -> dict:
    spec = ARMS[request.arm]
    return {
        "format": REPORT_FORMAT,
        "package": "PERF-1H",
        "status": "pending",
        "exit_code": None,
        "reason": None,
        "started_utc": probe._utc_now(),
        "finished_utc": None,
        "mode": request.mode,
        "h_acceptance_passed": False,
        "h_acceptance": {"passed": False, "reasons": ["run not sealed yet"]},
        "kind": ("REAL whole-epoch Legacy-vs-Array A/B through the EXISTING "
                 "trainer (fit_v2_model once per backend + v2_evaluate "
                 "finalization); NOT the historical projection helper"),
        "is_projection_helper": False,
        "provenance": {
            "git": probe._git_state(),
            "arm": request.arm,
            "spec_signature": input_signature(spec),
            "seed": request.seed,
            "batch_size": request.batch_size,
            "epochs_per_backend": request.epochs,
            "backend_order": list(BACKEND_ORDER),
            "source_identities": None,
            "array_cache_identity": None,
            "legacy_render_cache": request.legacy_render_cache,
            "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
            "parity_tolerance": PARITY_TOLERANCE,
        },
        "measurement_contract": {
            "runner": ("market_trader.perf1h_ab.run_ab — real fit_v2_model "
                       "once per backend, sequential Legacy → Array, never "
                       "parallel; NO second trainer; array time is NEVER "
                       "derived as legacy-minus-input-plus-array"),
            "cache_state": "warm",
            "legacy_input": ("PRE-BUILT render cache consumed STRICTLY "
                             "read-only (WarmLegacyRenderCache over "
                             "ReadOnlyRenderCache); RAW entries normalized "
                             "EXACTLY ONCE at egress with the source-fitted "
                             "eligible-TRAIN stats"),
            "array_input": ("verified NORMALIZED memmap cache "
                            "(open_array_cache + NON-CIRCULAR "
                            "verify_cache_trust)"),
            "failure_policy": ("cache miss / wrong source / wrong semantics "
                               "=> ERROR (fail closed); NO render/write "
                               "fallback, NO auto-build"),
            "application_warm_vs_os_file_cache": (
                "'warm' denotes the APPLICATION-level caches (pre-built "
                "render pickle entries / array memmaps) consumed read-only. "
                "It says NOTHING about the operating system's file/page "
                "cache. NO system-wide cache clearing was performed."),
            "system_wide_cache_clearing_performed": False,
            "calibration_shape": {
                "warmup_steps_per_backend": CALIB_WARMUP_STEPS,
                "measured_train_steps_per_backend": CALIB_TRAIN_STEPS,
                "measured_validation_batches_per_backend": CALIB_VAL_BATCHES,
                "disposable_copies_only": True,
                "same_initial_state_for_every_epoch_run": True,
            },
            "epoch_time_definition": ("PRIMARY epoch time = training + "
                                      "EXACTLY the epochal validation; the "
                                      "trainer's EXTRA final validation, "
                                      "best-state restore, prediction "
                                      "export/reload, setup and report I/O "
                                      "are reported separately; the TOTAL "
                                      "job wall time additionally in full"),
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
        "caps": {
            "limits": {
                "max_wall_seconds": request.max_wall_seconds,
                "max_rss_mib": request.max_rss_mib,
                "max_vram_mib": request.max_vram_mib,
                "max_output_bytes": request.max_output_bytes,
            },
            "hits": [],
            "enforcement": ("checked fail-closed at every boundary; ANY "
                            "violation stops with a NON-ZERO exit; wall/RSS "
                            "also hard-enforced by the supervised child"),
        },
        "setup": {"phases": {}, "total_seconds": None},
        "calibration": {
            "selection": None,
            "selection_saved_before_execution": False,
            "backends": {b: {"completion": "not_started"} for b in BACKEND_ORDER},
            "initial_state_integrity": None,
            "total_seconds": None,
            "note": ("warmup + calibration fully DISCARDED; every epoch run "
                     "restores the SAME saved initial model, a fresh Adam "
                     "and the same RNG state (trainer-seeded construction); "
                     "calibration/legacy updates can NEVER reach the array "
                     "run; projections stay separate from measured epoch "
                     "times"),
        },
        "budget_gates": [],
        "backends": {
            b: {"completion": "not_started", "epochs_run": None,
                "measurement_kind": None,
                "primary_epoch_wall_seconds": None,
                "predictions_recorded": None, "reload_verified": None,
                "phase_spans": None, "error": None}
            for b in BACKEND_ORDER
        },
        "parity": None,
        "speedup": None,
        "projections": None,
        "execution_accounting": {},
        "legacy_cache_counters": None,
        "gpu_evidence": {
            "requested_device": request.device,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "collected": False,
            "collection_status": "never_attempted",
            "collection_error": None,
            "collections": [],
            "problems": None,
            "counting_rule": EVENT_SPAN_COUNTING_RULE,
            "phases": {
                EVIDENCE_PHASE_CALIBRATION: _fresh_evidence_slot(
                    EVIDENCE_PHASE_CALIBRATION),
                EVIDENCE_PHASE_PAIRED_EPOCH: _fresh_evidence_slot(
                    EVIDENCE_PHASE_PAIRED_EPOCH),
            },
            "note": ("a skipped/absent GPU measurement is never reported "
                     "as a zero-second success; skipped is NOT GPU proof; "
                     "'completed' on a cuda request requires GENUINE "
                     "mode-specific collected evidence (§H0: calibration "
                     "and paired_epoch are split, each with its own "
                     "backend/op counts, devices, timing method, status "
                     "and error cause)"),
        },
        "resources": {
            "peak_rss_mib": None, "gpu_peak_mib": None,
            "gpu_measurement": "unavailable", "output_bytes": None,
        },
        "totals": {
            "setup_total_seconds": None,
            "calibration_total_seconds": None,
            "finalization_seconds": None,
            "total_job_wall_seconds": None,
            "separation_note": ("setup / calibration / measured epoch times "
                                "/ finalization are reported SEPARATELY; the "
                                "TOTAL job wall time is additionally "
                                "reported in full"),
        },
        "execution": {
            "phases_completed": [],
            "partially_executed": False,
            "supervisor_abort": False,
            "primary_error": None,
            "note": ("work already executed is PRESERVED even on abort; a "
                     "partial execution is never marked as a success"),
        },
    }


def determine_h_acceptance(report: dict) -> tuple[bool, list]:
    """THE unique acceptance gate (§4): ``h_acceptance_passed`` true ONLY
    for a full ``paired-epoch`` with both backends REALLY measured through
    the existing trainer, complete finalization/reload, a passing exact
    parity contract, genuine GPU evidence, unchanged sources/reference
    caches and held caps. Returns ``(passed, reasons)``."""
    reasons = []
    mode = report.get("mode")
    if mode != "paired-epoch":
        reasons.append(
            f"mode {mode!r}: calibrate-only / calibration alone is NEVER an "
            "H acceptance (§4)")
    backends = report.get("backends") or {}
    for backend in BACKEND_ORDER:
        rec = backends.get(backend) or {}
        completion = rec.get("completion")
        if completion != "completed":
            reasons.append(f"backend {backend!r} not fully completed "
                           f"(completion={completion!r}) — partial abort / "
                           "skipped backend is no H acceptance")
            continue
        if rec.get("epochs_run") != FIXED_EPOCHS:
            reasons.append(f"backend {backend!r}: expected exactly "
                           f"{FIXED_EPOCHS} measured epoch(s)")
        if rec.get("measurement_kind") != "real_fit_v2_model":
            reasons.append(f"backend {backend!r}: not a REAL "
                           "fit_v2_model measurement (projection/skip can "
                           "never pass H)")
        if not rec.get("predictions_recorded"):
            reasons.append(f"backend {backend!r}: missing final validation "
                           "prognoses")
        if rec.get("reload_verified") is not True:
            reasons.append(f"backend {backend!r}: final-state reload "
                           "verification missing/failed")
    parity = report.get("parity") or {}
    if not parity.get("passed"):
        reasons.append("parity contract not passed")
    elif parity.get("tolerance") != PARITY_TOLERANCE:
        reasons.append("parity tolerance deviates from the fixed 0.0")
    env = report.get("environment") or {}
    if env.get("device_requested") != "cuda":
        reasons.append(
            "device is not cuda: a CPU/mock measurement is NEVER GPU "
            "acceptance and is never emitted as one")
    else:
        geo = report.get("gpu_evidence") or {}
        if geo.get("phases"):
            evidence_problems = _mode_evidence_problems(report)
        else:
            evidence_problems = validate_gpu_evidence(geo)
            if not geo.get("collected"):
                evidence_problems.append("not collected")
        if evidence_problems:
            reasons.append("genuine MODE-SPECIFIC GPU evidence missing/"
                           "invalid: " + "; ".join(evidence_problems))
    caps = (report.get("caps") or {}).get("hits") or []
    if caps:
        reasons.append("caps violated (see caps.hits)")
    # §H-MR2: an EXPLICIT ``diagnosis_complete=False`` blocks acceptance —
    # a successful training alone is NEVER an H acceptance when its
    # mandated diagnosis evidence is missing/failed. Reports WITHOUT the
    # key keep their previous behaviour (backwards compatible fixtures).
    if report.get("diagnosis_complete") is False:
        reasons.append(
            "mandatory diagnosis incomplete (diagnosis_complete=false): "
            "the commissioned H-diagnosis telemetry is missing/failed — "
            "no H acceptance without it (§H-MR2)")
    integrity = report.get("source_integrity")
    if integrity is not None and not integrity.get("unchanged", False):
        reasons.append("sources/reference caches changed during the run")
    return (not reasons), reasons


def seal_ab_report(report: dict, *, status: str, exit_code: int, reason,
                   t_start: float) -> dict:
    """Seal with consistent status/exit code. A cuda request can ONLY be
    sealed 'completed' with GENUINE collected GPU evidence (downgrade +
    documented NON-ZERO code otherwise — never exit 0 at a non-completed
    status). Sets ``h_acceptance_passed`` from the unique acceptance gate;
    preserves whatever proofs/work already exist."""
    if status not in ("completed", "aborted", "failed", "skipped"):
        raise ProbeError(f"seal_ab_report: unknown status {status!r}")
    # §H-MR2 seal gate: a report explicitly carrying
    # ``diagnosis_complete=False`` can NEVER be sealed 'completed' —
    # re-checked mandatory diagnosis decides the seal, not the child's
    # exit code. Reports WITHOUT the key keep their previous behaviour
    # (backwards compatible for every non-H caller/fixture).
    diagnosis_gate = (status == "completed"
                      and report.get("diagnosis_complete") is False)
    if diagnosis_gate:
        status = "failed"
        note = ("mandatory diagnosis incomplete at seal time "
                "(diagnosis_complete=false): a completed child/job exit "
                "alone is NEVER an H success (§H-MR2)")
        reason = f"{reason}; {note}" if reason else note
        if exit_code is None or exit_code <= 0:
            exit_code = EXIT_TECHNICAL_FAILURE
    report["resources"]["peak_rss_mib"] = round(g._current_rss_mib(), 1)
    execution = report.get("execution") or {}
    if status != "completed" and execution.get("phases_completed"):
        execution["partially_executed"] = True
    if execution.get("primary_error") is None and reason:
        execution["primary_error"] = str(reason)
    if report["environment"]["device_requested"] == "cuda":
        geo = report.get("gpu_evidence") or {}
        if geo.get("phases"):
            # Phase slots are the source of truth (§H0): a blanket
            # collected=true is NOT sufficient; every mode-required phase
            # must carry complete, genuine, correctly labelled evidence.
            problems = _mode_evidence_problems(report)
            if any((geo["phases"].get(p) or {}).get("collected")
                   for p in geo["phases"]) \
                    and not report["environment"].get("cuda_available"):
                problems.append(
                    "phase evidence claims real collection but this process "
                    "reports cuda_available=False (fabricated/mocked proof "
                    "is never accepted)")
            measured_ok = not problems
        else:
            problems = validate_gpu_evidence(geo)
            if geo.get("collected") and \
                    not report["environment"].get("cuda_available"):
                problems.append("evidence claims real collection but this "
                                "process reports cuda_available=False "
                                "(fabricated/mocked proof is never accepted)")
            measured_ok = bool(geo.get("collected")) and not problems
        geo["problems"] = problems
        if not measured_ok:
            if status == "completed":
                status = "failed"
            note = ("gpu measurement lacks genuine MODE-SPECIFIC collected "
                    f"evidence (problems: {'; '.join(problems) or 'not collected'})")
            reason = f"{reason}; {note}" if reason else note
            if exit_code is None or exit_code <= 0:
                exit_code = EXIT_CODE_MISSING_GPU_EVIDENCE
            report["resources"]["gpu_measurement"] = "unavailable"
        else:
            report["resources"]["gpu_measurement"] = "measured"
            report["resources"]["gpu_peak_mib"] = \
                geo.get("peak_reserved_mib")
    report["status"] = status
    report["exit_code"] = int(exit_code)
    report["reason"] = reason
    report["finished_utc"] = probe._utc_now()
    passed, acceptance_reasons = determine_h_acceptance(report)
    if diagnosis_gate and passed:
        passed = False
        acceptance_reasons = [
            *acceptance_reasons,
            "mandatory diagnosis incomplete (diagnosis_complete=false): "
            "no H acceptance without the commissioned diagnosis evidence "
            "(§H-MR2)"]
    report["h_acceptance_passed"] = passed
    report["h_acceptance"] = {"passed": passed, "reasons": acceptance_reasons}
    report["totals"]["total_job_wall_seconds"] = round(
        time.monotonic() - t_start, 6)
    return report


def _public_view(report: dict) -> dict:
    """Strip internal ('_'-prefixed) keys recursively for serialization."""
    if isinstance(report, dict):
        return {k: _public_view(v) for k, v in report.items()
                if not k.startswith("_")}
    if isinstance(report, list):
        return [_public_view(v) for v in report]
    return report


# ---------------------------------------------------------------------------
# §H0 — MODE-SPECIFIC GPU EVIDENCE (calibration vs paired_epoch split)
# ---------------------------------------------------------------------------

def _fresh_evidence_slot(phase: str) -> dict:
    """A per-phase evidence slot: its OWN backend/op counts, devices,
    timing method, collection status and error cause. Never shared between
    phases; never labelled with another phase's name."""
    return {
        "collected_from_phase": phase,
        "collection_status": "not_started",
        "collected": False,
        "error": None,
        "backends": {},
        "event_timed_operations": 0,
        "timing_method": None,
        "evidence": None,
        "counting_rule": EVENT_SPAN_COUNTING_RULE,
    }


def completed_epoch_span_count(records: dict) -> int:
    """Count ACTUALLY-COMPLETED epoch measurement spans (one start/end
    Event pair = one span) over the EXECUTED records ONLY — never from
    requested step counts or constants (§H0.1 counting rule)."""
    return sum(len(r.get("phase_spans") or []) for r in records.values())


def _collect_phase_evidence(report: dict, device, phase: str, *,
                            timed_operations: int, backends: dict,
                            model=None, tensors=(), device_strings=()) -> dict:
    """Collect ONE phase's genuine GPU evidence via the REUSED probe
    machinery and store it in that phase's own slot. A genuine collection
    error is DOCUMENTED with its cause; existing partial facts are kept."""
    slot = report["gpu_evidence"]["phases"].setdefault(
        phase, _fresh_evidence_slot(phase))
    slot["collected_from_phase"] = phase
    slot["backends"] = backends
    slot["event_timed_operations"] = int(timed_operations)
    if device is None or device.type != "cuda":
        slot["collection_status"] = "not_applicable_cpu_request"
        return slot
    if not torch.cuda.is_available():
        slot["collection_status"] = "collection_failed"
        slot["error"] = (f"torch.cuda.is_available() was False at collection "
                         f"time (phase={phase})")
        return slot
    try:
        evidence = probe.collect_gpu_evidence(
            device, model=model, tensors=tensors,
            device_strings=device_strings,
            timed_operations=int(timed_operations))
    except Exception as exc:  # documented cause; NEVER masks the primary
        slot["collection_status"] = "collection_failed"
        slot["error"] = f"phase={phase}: {type(exc).__name__}: {exc}"
        return slot
    evidence["collected_from_phase"] = phase
    slot["evidence"] = evidence
    slot["timing_method"] = evidence.get("timing_method")
    slot["collected"] = True
    slot["collection_status"] = "collected"
    slot["error"] = None
    return slot


def _validate_evidence_slot(slot: dict, expected_phase: str) -> list:
    """Fail-closed completeness check of ONE phase slot: the slot must be
    collected, correctly labelled with ITS OWN expected phase (calibration
    evidence may NEVER stand in for paired_epoch evidence and vice versa),
    carry >=1 COMPLETED event-timed operation, and its embedded evidence
    must pass the generic validator. A blanket collected=true is NOT
    sufficient."""
    problems = []
    if not isinstance(slot, dict):
        return [f"{expected_phase}: evidence slot missing"]
    phase = slot.get("collected_from_phase")
    if phase != expected_phase:
        problems.append(f"{expected_phase}: evidence mislabelled "
                        f"collected_from_phase={phase!r}")
    if not slot.get("collected"):
        problems.append(f"{expected_phase}: evidence not collected "
                        f"(status={slot.get('collection_status')!r}, "
                        f"error={slot.get('error')!r})")
        return problems
    ops = slot.get("event_timed_operations")
    if isinstance(ops, bool) or not isinstance(ops, int) or ops < 1:
        problems.append(f"{expected_phase}: no COMPLETED event-timed "
                        "measurement span captured (count must be >= 1; "
                        "positive backend counters alone are NOT evidence)")
    evidence = slot.get("evidence")
    if not isinstance(evidence, dict) or not evidence.get("collected"):
        problems.append(f"{expected_phase}: collected flag without a real "
                        "evidence payload (fabricated/mocked proof is never "
                        "accepted)")
    else:
        problems.extend(f"{expected_phase}: {p}"
                        for p in validate_gpu_evidence(evidence))
    return problems


def require_valid_calibration_evidence(report: dict, device) -> None:
    """§H0.2 ORDERING: in ``paired-epoch`` mode the CALIBRATION evidence is
    validated FIRST — before the remaining-budget gate and BEFORE any epoch
    starts. Missing/inconsistent calibration evidence raises
    :class:`CalibrationEvidenceMissing`; later epochs may NEVER be referenced
    to bypass it. On a cpu-resolved device there is no GPU evidence to
    validate (nothing is fabricated)."""
    if device is None or device.type != "cuda":
        return
    slot = report["gpu_evidence"]["phases"][EVIDENCE_PHASE_CALIBRATION]
    problems = _validate_evidence_slot(slot, EVIDENCE_PHASE_CALIBRATION)
    if problems:
        raise CalibrationEvidenceMissing(
            "calibration GPU evidence missing/invalid BEFORE the budget "
            "gate and any epoch start: " + "; ".join(problems))


def _required_evidence_phases(mode) -> tuple:
    """§H0 mode contract: calibrate-only REQUIRES valid calibration-phase
    evidence; paired-epoch requires BOTH calibration AND executed-epoch
    evidence (good calibration evidence never replaces the epoch checks)."""
    if mode == "paired-epoch":
        return (EVIDENCE_PHASE_CALIBRATION, EVIDENCE_PHASE_PAIRED_EPOCH)
    return (EVIDENCE_PHASE_CALIBRATION,)


def _collect_calibration_phase_evidence(report: dict, device, calib_facts: dict,
                                        *, model=None, tensors=()) -> None:
    """Publish the CALIBRATION-phase evidence slot from the facts captured
    DURING calibration (§H0.1): per-backend completed-span counts, the
    device assignments of the EXECUTED model / USED tensors, warmup kept
    separate, and — on a cuda request — the genuine probe evidence built
    from the RETAINED EXECUTED disposable model/tensors (never a newly
    constructed unused model). Idempotent: a slot already collected by the
    in-loop publication is not re-collected."""
    slot = report["gpu_evidence"]["phases"][EVIDENCE_PHASE_CALIBRATION]
    if slot.get("collection_status") == "collected":
        return
    per_backend = {}
    total_ops = 0
    device_strings = []
    for backend in BACKEND_ORDER:
        facts = calib_facts.get(backend)
        if not facts:
            per_backend[backend] = {
                "status": "not_started", "event_timed_operations": 0,
                "device_assignments": {}, "error": None,
                "warmup_steps_unmeasured": 0}
            continue
        spans = int(facts.get("completed_event_spans") or 0)
        per_backend[backend] = {
            "status": facts.get("completion", "not_started"),
            "event_timed_operations": spans,
            "device_assignments": dict(facts.get("device_assignments") or {}),
            "error": facts.get("error"),
            "warmup_steps_unmeasured": int(
                facts.get("warmup_steps_unmeasured") or 0),
        }
        total_ops += spans
        device_strings.extend(str(v) for v in
                              (facts.get("device_assignments") or {}).values()
                              if v)
    _collect_phase_evidence(
        report, device, EVIDENCE_PHASE_CALIBRATION,
        timed_operations=total_ops, backends=per_backend,
        model=model, tensors=tensors, device_strings=device_strings)
    # Mirror the aggregate onto the legacy flat keys for compatibility.
    geo = report["gpu_evidence"]
    geo["collected"] = bool(slot.get("collected"))
    geo["collection_status"] = slot.get("collection_status")
    geo["collection_error"] = slot.get("error")
    if slot.get("evidence"):
        geo.setdefault("collections", []).append(slot["evidence"])


def _publish_paired_epoch_evidence(report: dict, device, records: dict) -> None:
    """Publish the PAIRED_EPOCH-phase evidence slot from the EXECUTED epoch
    records ONLY (§H0.1): per-backend completed phase-span counts (one
    start/end Event pair = one span), the executed models'/tensors' device
    assignments, and not_started markers for backends whose epochs never
    ran — missing work is NEVER fabricated. On a cuda request the genuine
    probe evidence is built from the last EXECUTED model."""
    per_backend = {}
    for backend in BACKEND_ORDER:
        rec = records.get(backend)
        if rec is None:
            per_backend[backend] = {
                "status": "not_started", "event_timed_operations": 0,
                "device_assignments": {}, "error": None}
            continue
        per_backend[backend] = {
            "status": rec.get("completion", "completed"),
            "event_timed_operations": len(rec.get("phase_spans") or []),
            "device_assignments": dict(rec.get("device_assignments") or {}),
            "error": rec.get("error"),
        }
    device_strings = []
    for rec in records.values():
        device_strings.extend(str(v) for v in
                              (rec.get("device_assignments") or {}).values()
                              if v)
    models = [r.get("_model") for r in records.values()
              if r.get("_model") is not None]
    _collect_phase_evidence(
        report, device, EVIDENCE_PHASE_PAIRED_EPOCH,
        timed_operations=completed_epoch_span_count(records),
        backends=per_backend,
        model=models[-1] if models else None,
        device_strings=device_strings)
    geo = report["gpu_evidence"]
    slot = geo["phases"][EVIDENCE_PHASE_PAIRED_EPOCH]
    if slot.get("collected"):
        geo["collected"] = True
        geo["collection_status"] = "collected"
        if slot.get("evidence"):
            geo.setdefault("collections", []).append(slot["evidence"])


def _mode_evidence_problems(report: dict) -> list:
    """Mode-specific completeness problems: calibrate-only requires VALID
    calibration evidence; paired-epoch requires BOTH valid calibration AND
    valid executed-epoch evidence (good calibration evidence never replaces
    the epoch/parity/reload checks)."""
    geo = report.get("gpu_evidence") or {}
    phases = geo.get("phases") or {}
    problems = []
    for phase in _required_evidence_phases(report.get("mode")):
        problems.extend(_validate_evidence_slot(phases.get(phase) or {},
                                                phase))
    return problems


def _write_report(report: dict, output_dir: Path,
                  request: Perf1hRequest) -> dict:
    """Serialize + enforce the output-byte cap BEFORE writing; atomic
    publish into the NEW private directory; NEVER overwrite an existing
    report (historical reports stay untouched)."""
    path = output_dir / REPORT_FILE
    if path.exists():
        raise OSError(f"refusing to overwrite an existing report: {path} "
                      "(historical reports are never rewritten)")
    payload = _public_view(report)
    text = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    size = len(text.encode("utf-8"))
    if size > request.max_output_bytes:
        report["status"] = "aborted"
        report["exit_code"] = EXIT_STOPPED
        report["reason"] = (f"{report['reason']}; output grew past the cap: "
                            f"{size} bytes > {request.max_output_bytes}")
        report["caps"]["hits"].append({
            "cap": "max_output_bytes", "phase": "report_write",
            "observed": size, "limit": request.max_output_bytes})
        compact = json.dumps(
            {"format": REPORT_FORMAT, "status": report["status"],
             "exit_code": report["exit_code"], "reason": report["reason"],
             "h_acceptance_passed": report["h_acceptance_passed"]},
            indent=2, sort_keys=True) + "\n"
        if len(compact.encode("utf-8")) > request.max_output_bytes:
            report["reason"] += "; even a compact notice exceeds the cap"
            report["resources"]["output_bytes"] = 0
            return report
        text = compact
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(output_dir, 0o700)
    except OSError:
        pass
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    report["resources"]["output_bytes"] = len(text.encode("utf-8"))
    return report


def _collect_gpu_evidence_for_h(report: dict, device, records: dict, *,
                                phase: str) -> None:
    """DEPRECATED §H0 shim — the old collector counted ONLY epoch
    ``phase_spans`` and mislabelled calibrate-only runs as
    ``collected_from_phase='paired_epoch'`` (timed_ops=0 => validate flags
    'event_timed operation count must be >= 1' => seal downgrades a valid
    calibration run to exit 4). Replaced by the mode-specific publishers
    :func:`_collect_calibration_phase_evidence` and
    :func:`_publish_paired_epoch_evidence`; kept importable so external
    callers fail loudly instead of silently re-introducing the bug."""
    raise ProbeError(
        "_collect_gpu_evidence_for_h was REMOVED by the §H0 repair: use "
        "_collect_calibration_phase_evidence / _publish_paired_epoch_evidence "
        "(mode-specific evidence); the old collector undercounted "
        "calibrate-only calibration spans and mislabelled phases")


# ---------------------------------------------------------------------------
# Orchestrator (§2–§4)
# ---------------------------------------------------------------------------

def _load_default_source(request: Perf1hRequest) -> SourceBundle:
    spec = ARMS[request.arm]
    source = probe.load_source_bundle(request.source_run, request.arm)
    if source.spec_signature != input_signature(spec):
        raise ProbeError("source spec signature disagrees with the arm spec")
    return source


def run_ab(request: Perf1hRequest, *, source_provider=None,
           array_cache_provider=None) -> dict:
    """Execute the commissioned A/B and write ``perf1h_ab.json`` into the
    request's NEW private output directory. Providers allow synthetic
    verification without real data. Returns the sealed report. Every
    failure mode (gate, cap, cache, identity, parity) is DOCUMENTED with
    status/reason/exit code — never retried, never a silent fallback,
    never exit 0 at a non-completed status."""
    report = init_ab_report(request)
    t_start = time.monotonic()
    status, exit_code, reason = "failed", EXIT_TECHNICAL_FAILURE, None
    watcher = None
    device = None
    output_dir = Path(request.output_dir)
    output_ready = False
    records: dict = {}
    caches: dict = {}
    warm_adapter = None
    # §H-M1: durable phase-marker journal (DIAGNOSIS/EVIDENCE side-channel
    # ONLY — composed with the measuring observers, never replacing them).
    # §H-MR2: for the H harness this telemetry is MANDATORY, not
    # best-effort: a failed initialization aborts the job fail-closed and
    # a write/sub-budget fault is RECORDED (never an ignored ``False``)
    # and enforced at documented phase points + before any success seal.
    journal = None
    _journal_init_error = None
    mark_faults: list = []

    def _mark(phase, event, *, backend=None, detail=None):
        if journal is None:
            return False
        try:
            emitted = journal.mark(phase, event, backend=backend,
                                   detail=detail)
        except Exception as exc:
            if not mark_faults:
                mark_faults.append(
                    f"journal mark RAISED at {phase}/{event}: "
                    f"{type(exc).__name__}: {exc}")
            return False
        if emitted is False and not journal.active and not mark_faults:
            mark_faults.append(
                f"journal mark REFUSED at {phase}/{event} (journal "
                f"stopped: {journal.stopped_reason})")
        return bool(emitted)

    def _require_telemetry(point):
        """§H-MR2 documented phase-point check of the MANDATORY diagnosis
        telemetry: a journal fault raises the DOCUMENTED
        :class:`MandatoryDiagnosisError` — the job aborts instead of
        silently continuing toward a finished epoch. A missing marker
        during legitimate Python bootstrap is NOT checked here (only
        actual journal faults are), so bootstrap never false-positives."""
        if journal is None:
            raise MandatoryDiagnosisError(
                f"mandatory diagnosis journal unavailable at {point} "
                f"({_journal_init_error or 'unknown'})")
        if mark_faults:
            raise MandatoryDiagnosisError(
                f"mandatory diagnosis telemetry FAILED at {point}: "
                + "; ".join(mark_faults[:3])
                + " — fail closed (§H-MR2)")
        fault = journal.fault()
        if fault is not None:
            raise MandatoryDiagnosisError(
                f"mandatory diagnosis telemetry FAILED at {point}: {fault}"
                " — fail closed (§H-MR2)")

    # §H0.1: per-backend calibration facts, captured DURING calibration
    # (completed measurement spans + device assignments of the EXECUTED
    # model / USED tensors) BEFORE the disposable states are discarded.
    calib_facts: dict = {}
    # Retained references to the LAST EXECUTED disposable calibration
    # model/tensors — used ONLY for calibration-phase evidence collection,
    # then released (never a newly constructed unused model).
    last_calib_model = None
    last_calib_tensors: tuple = ()
    try:
        if output_dir.exists() and (not output_dir.is_dir()
                                    or any(output_dir.iterdir())):
            raise ProbeError("output dir must be NEW and empty (private): "
                             f"{output_dir}")
        output_ready = True
        device = resolve_device(request.device)
        report["environment"]["device_resolved"] = str(device)
        if device.type == "cuda" and torch.cuda.is_available():
            probe.reset_gpu_peak_baseline(device)
        watcher = g.CapWatcher(request, t_start)
        spec = ARMS[request.arm]
        phases = report["setup"]["phases"]

        # ---- §H-M1/§H-MR2: OPEN the MANDATORY durable-journal ----------
        # Diagnosis/evidence side-channel ONLY, inside THIS run's own
        # private directory; composed with (never replacing) the measuring
        # observers. §H-MR2: initialization is FAIL-CLOSED — a failed
        # journal/staging init aborts the job with a NON-ZERO exit instead
        # of continuing best-effort without its mandated diagnosis.
        try:
            journal = ProgressJournal(
                output_dir, mode=request.mode, device=str(device),
                budget_bytes=telemetry_sub_budget(request.max_output_bytes))
        except Exception as exc:
            journal = None
            _journal_init_error = f"{type(exc).__name__}: {exc}"
            raise MandatoryDiagnosisError(
                f"MANDATORY diagnosis telemetry (progress journal) FAILED "
                f"to initialize: {_journal_init_error} — the H job aborts "
                "fail closed (§H-MR2); it never continues best-effort "
                "without its commissioned diagnosis evidence") from exc
        _mark("setup_source_and_cohort", "started",
              detail={"mode": request.mode, "device": str(device)})
        _require_telemetry("journal_init")

        # ---- SETUP: source + eligibility recount + cohort confirmation ----
        t0 = time.monotonic()
        source = source_provider() if source_provider is not None \
            else _load_default_source(request)
        report["provenance"]["source_identities"] = source.identities
        if source.spec_signature != input_signature(spec):
            raise ProbeError("source spec signature disagrees with the arm "
                             "spec")
        phases["source_verification_and_hashes"] = {
            "seconds": time.monotonic() - t0,
            "method": "verified source-run load (artifact identities + "
                      "sha256) or injected synthetic provider"}
        t0 = time.monotonic()
        min_history = max(request.min_history,
                          max((int(p) for p in
                               spec.get("ema_periods", ())), default=0))
        eligible_train, eligible_val = g._eligible_rows(source, min_history)
        rows = eligible_train + eligible_val
        cohort = confirm_cohort_counts(
            eligible_train=eligible_train, eligible_val=eligible_val,
            expected_train_rows=request.expected_train_rows,
            expected_validation_rows=request.expected_validation_rows,
            batch_size=request.batch_size)
        phases["eligibility_recount_and_cohort_confirmation"] = {
            **cohort, "seconds": time.monotonic() - t0,
            "min_history": min_history}
        watcher.check("setup:cohort")
        _mark("setup_source_and_cohort", "completed",
              detail={"eligible_train": len(eligible_train),
                      "eligible_validation": len(eligible_val)})

        # ---- SETUP: legacy warm cache (STRICTLY read-only) ----------------
        t0 = time.monotonic()
        _mark("setup_legacy_warm_cache_stats", "started")
        warm_adapter, inner, zscore, warm_proof = open_warm_legacy_for_h(
            request.legacy_render_cache, source, rows,
            train_count=len(eligible_train), spec=spec)
        phases["legacy_render_cache_open_preflight_and_stats_fit"] = {
            **warm_proof, "seconds": time.monotonic() - t0}
        caches[INPUT_BACKEND_LEGACY] = warm_adapter
        _mark("setup_legacy_warm_cache_stats", "completed")

        # ---- SETUP: array cache open + NON-CIRCULAR trust + crossbind -----
        t0 = time.monotonic()
        _mark("setup_array_cache_trust_crossbind", "started")
        array_cache = array_cache_provider() if array_cache_provider is not \
            None else open_verified_array_cache_for_h(request.array_cache_dir)
        trust = verify_cache_trust(array_cache, inner, spec,
                                   min_history=min_history)
        report["provenance"]["array_cache_identity"] = \
            getattr(array_cache, "identity", None)
        phases["array_cache_open_and_trust_verification"] = {
            "seconds": time.monotonic() - t0,
            "method": "open_array_cache (strict read-only, PERF-1F numeric "
                      "semantics gate) + verify_cache_trust NON-CIRCULARLY "
                      "against the verified source; NO auto-build, NO "
                      "fallback",
            "trust_verified": bool(trust.get("verified")),
            "trust_checks": trust.get("checks")}
        t0 = time.monotonic()
        crossbind = g.crossbind_legacy_stats_to_array_manifest(
            zscore, array_cache)
        phases["stats_crossbind_legacy_to_array_manifest"] = {
            "seconds": time.monotonic() - t0, **crossbind}
        caches[INPUT_BACKEND_ARRAY] = array_cache
        _mark("setup_array_cache_trust_crossbind", "completed",
              detail={"trust_verified": bool(trust.get("verified"))})
        watcher.check("setup:caches")

        # ---- Calibration selection: IDs saved BEFORE any execution --------
        selection = select_calibration_selection(
            train_count=len(eligible_train),
            validation_count=len(eligible_val),
            batch_size=request.batch_size)
        report["calibration"]["selection"] = selection
        report["calibration"]["selection_saved_before_execution"] = True

        # ---- Single-pass normalization audit (NO rendering) ---------------
        t0 = time.monotonic()
        audit_indices = sorted(
            set(i for chunk in selection["train_batch_row_indices"]
                for i in chunk)
            | set(selection["validation_first_chunk_indices"])
            | set(selection["validation_last_chunk_indices"]))
        audit = g.audit_legacy_numerics_single_pass(
            warm_adapter, source=source, rows=rows, spec=spec,
            indices=audit_indices)
        phases["normalization_audit_single_pass"] = {
            "seconds": time.monotonic() - t0,
            "audited_rows": audit["audited_rows"],
            "passed": audit["passed"]}
        report["normalization_audit"] = audit
        if not audit["passed"]:
            raise ProbeError(
                "single-pass normalization/source audit FAILED: "
                + "; ".join(audit["problems"]))

        # ---- Shared identical initial state (trainer-identical build) -----
        common = g.CommonInitialState(spec, request.seed, device)

        # ---- CALIBRATION (identical for BOTH modes, §3) -------------------
        t_cal = time.monotonic()
        for backend in BACKEND_ORDER:
            cache = caches[backend]
            live = report["calibration"]["backends"][backend]
            _mark(f"calibration:{backend}", "started", backend=backend)
            facts = calib_facts.setdefault(backend, {
                "completion": "in_progress",
                "warmup_steps_unmeasured": CALIB_WARMUP_STEPS,
                "completed_event_spans": 0,
                "device_assignments": {},
                "error": None,
            })
            try:
                # (2) one UNMEASURED warmup on DISPOSABLE copies — warmup is
                # reported SEPARATELY and NEVER substitutes for measured
                # calibration steps (§H0.1).
                warm_indices = selection["train_batch_row_indices"][0]
                g._warmup_disposable(common, cache, backend, warm_indices,
                                     spec, device, CALIB_WARMUP_STEPS)
                # (3) four MEASURED warm training steps (disposable models).
                measured_steps = []
                for pos, idxs in zip(selection["train_batch_positions"],
                                     selection["train_batch_row_indices"]):
                    rec = measure_train_step(cache, backend, idxs, spec,
                                             device, common,
                                             warmup_steps=0)
                    measured_steps.append({
                        "batch_position": pos,
                        "row_indices": list(idxs),
                        "row_decision_at_ids": [
                            rows[i].decision_at.isoformat() for i in idxs],
                        "step_total_seconds": rec["timing"]["total_seconds"],
                        "timing_method": rec["timing"].get("timing_method"),
                    })
                    # §H0.1: capture COMPLETED measurement spans + the device
                    # assignments of the EXECUTED model / USED tensors HERE,
                    # BEFORE the disposable state below is discarded.
                    facts["completed_event_spans"] += int(
                        rec.get("event_timed_spans") or 0)
                    for key, dev in (rec.get("devices") or {}).items():
                        if dev:
                            facts["device_assignments"][f"{key}@train:{pos}"] \
                                = str(dev)
                    last_calib_model = rec.get("_model")
                    last_calib_tensors = tuple(
                        t for t in (rec.get("_batch") or ())
                        if isinstance(t, torch.Tensor))
                    del rec  # disposable: calibration never enters the
                    # compared measurement state
                max_train = max(float(s["step_total_seconds"])
                                for s in measured_steps)
                # (4) two MEASURED short validation batches (disposable
                # model; no_grad; no optimizer updates).
                val_model, _ = common.fresh_model_and_optimizer()
                val_batches = []
                for which, idxs in (
                        ("first_full",
                         selection["validation_first_chunk_indices"]),
                        ("last_actual",
                         selection["validation_last_chunk_indices"])):
                    m = measure_validation_batch(
                        cache, backend, idxs, spec, device, val_model,
                        request.batch_size)
                    m["which"] = which
                    m["sample_ids"] = [rows[i].decision_at.isoformat()
                                       for i in idxs]
                    val_batches.append(m)
                    # §H0.1: capture the batch's completed spans + device
                    # assignments of the EXECUTED model / USED tensors.
                    facts["completed_event_spans"] += int(
                        m.get("completed_measurement_spans") or 0)
                    for key, dev in (m.get("device_assignments") or {}).items():
                        if dev:
                            facts["device_assignments"][f"{key}@val:{which}"] \
                                = str(dev)
                del val_model
                max_val = max(float(b["seconds"]) for b in val_batches)
                facts["completion"] = "completed"
                live.update({
                    "completion": "completed",
                    "warmup_steps_executed": CALIB_WARMUP_STEPS,
                    "measured_train_steps": measured_steps,
                    "measured_validation_batches": val_batches,
                    "max_train_step_seconds": max_train,
                    "max_validation_batch_seconds": max_val,
                })
                # (5) calibration fully discarded; the saved initial state
                # must be INTACT (no calibration update may leak).
                post = _tensor_map_checksum(common.saved_state)
                if post != common.initial_checksum:
                    raise ProbeError(
                        f"calibration({backend}): the saved initial state "
                        "changed during calibration — refusing (leak)")
                _mark(f"calibration:{backend}", "completed", backend=backend)
            except Exception as exc:
                facts["completion"] = "failed"
                facts["error"] = f"{type(exc).__name__}: {exc}"
                live["completion"] = "failed"
                live["error"] = f"{type(exc).__name__}: {exc}"
                _mark(f"calibration:{backend}", "failed", backend=backend,
                      detail={"error": f"{type(exc).__name__}: {exc}"})
                raise
        # §H0.1/H0.2: publish the CALIBRATION-phase evidence from the work
        # that ACTUALLY RAN (completed spans + executed-model/tensor device
        # assignments) — labelled 'calibration', NEVER as paired_epoch —
        # then RELEASE the retained disposable references.
        _collect_calibration_phase_evidence(report, device, calib_facts,
                                            model=last_calib_model,
                                            tensors=last_calib_tensors)
        last_calib_model = None
        last_calib_tensors = ()
        report["calibration"]["initial_state_integrity"] = {
            "initial_checksum": common.initial_checksum,
            "verified_after_calibration": True,
            "rng_policy": ("the trainer-seeded construction "
                           "(torch.manual_seed(seed) inside CnnV2Model) "
                           "guarantees an identical RNG start per backend; "
                           "calibration RNG consumption cannot leak"),
        }
        report["calibration"]["total_seconds"] = round(
            time.monotonic() - t_cal, 6)
        report["totals"]["calibration_total_seconds"] = \
            report["calibration"]["total_seconds"]
        report["execution"]["phases_completed"].append("calibration")
        watcher.check("calibration")
        watcher.check_vram("calibration", device)

        # ---- §H0.2 ORDERING (paired-epoch) --------------------------------
        # Validate the CALIBRATION evidence FIRST — before the remaining
        # budget gate and BEFORE any epoch starts. Missing/inconsistent
        # calibration evidence is NEVER bypassed by referencing later
        # epochs (the pre-backend-2 re-check gate below stays intact).
        if request.mode == "paired-epoch":
            require_valid_calibration_evidence(report, device)

        # ---- BUDGET GATE before the full epochs (§3) ----------------------
        bases = {b: {"max_train_step_seconds":
                         report["calibration"]["backends"][b]
                         ["max_train_step_seconds"],
                     "max_validation_batch_seconds":
                         report["calibration"]["backends"][b]
                         ["max_validation_batch_seconds"]}
                 for b in BACKEND_ORDER}
        _mark("budget_gate_1", "started")
        gate1 = evaluate_paired_epoch_budget(
            elapsed_wall_seconds=time.monotonic() - t_start,
            wall_limit_seconds=request.max_wall_seconds,
            per_backend_bases=bases,
            train_batches_per_backend=cohort["train_batches"],
            validation_chunk_count=cohort["validation_chunks"],
            backends=BACKEND_ORDER)
        report["budget_gates"].append(gate1)
        report["execution"]["phases_completed"].append("budget_gate_1")
        _mark("budget_gate_1", "completed",
              detail={"fits_remaining_budget": bool(
                  gate1["fits_remaining_budget"])})

        # ---- §H0.4: name PROJECTIONS separately from measurements --------
        # The per-backend budget projection INCLUDES THREE evaluation passes
        # (epochal validation + the trainer's EXTRA final validation + the
        # prediction/metric pass). The PRIMARY-epoch projection is training
        # + EXACTLY ONE epochal validation. Both are PROJECTIONS — never
        # measured epoch times; the historical ~8x figure is NOT a measured
        # speedup.
        report["projections"] = {
            "is_projection": True,
            "measured": False,
            "three_eval_passes_projection_seconds":
                gate1["per_backend_projection_seconds"],
            "evaluation_passes_counted_per_backend":
                VALIDATION_PASSES_PER_BACKEND,
            "primary_epoch_projection_definition": (
                "training + EXACTLY ONE epochal validation (NOT the extra "
                "final validation, NOT the prediction/metric pass)"),
            "primary_epoch_projection_seconds": {
                b: round(bases[b]["max_train_step_seconds"]
                         * cohort["train_batches"]
                         + bases[b]["max_validation_batch_seconds"]
                         * cohort["validation_chunks"], 6)
                for b in BACKEND_ORDER},
            "speedup_note": (
                "These figures are conservative backend-work PROJECTIONS "
                "with three evaluation passes; they are NOT measured "
                "primary epoch times, and the historical ~8x ratio derived "
                "from them is NOT a measured speedup. A measured speedup "
                "exists ONLY after a completed paired-epoch run with two "
                "REAL measured primary epoch wall times (report.speedup)."),
        }

        if request.mode == "calibrate-only":
            # Stop after the FULL calibration/budget report; 'completed'
            # means calibration ONLY — NEVER an H acceptance (§3).
            report["reason"] = ("calibrate-only: calibration + budget "
                                "report complete; stopped BEFORE the full "
                                "epochs by contract — this is NOT an H "
                                "acceptance")
            status, exit_code = "completed", EXIT_COMPLETED
        else:
            if not gate1["fits_remaining_budget"]:
                raise BudgetGateRefused(
                    "budget gate REFUSED the start of the full epochs: "
                    + "; ".join(gate1["problems"]))
            # ---- PAIRED EPOCHS: Legacy → Array, real trainer -------------
            train_rows = eligible_train
            validation_rows = eligible_val
            val_positions = list(
                selection["validation_first_chunk_indices"]
                + selection["validation_last_chunk_indices"])
            for bi, backend in enumerate(BACKEND_ORDER):
                if bi == 1:
                    # Re-check with the ACTUAL remaining time before the
                    # SECOND backend; budget ONLY its remaining scope (§3).
                    gate2 = evaluate_paired_epoch_budget(
                        elapsed_wall_seconds=time.monotonic() - t_start,
                        wall_limit_seconds=request.max_wall_seconds,
                        per_backend_bases={backend: bases[backend]},
                        train_batches_per_backend=cohort["train_batches"],
                        validation_chunk_count=cohort["validation_chunks"],
                        backends=(backend,))
                    report["budget_gates"].append(gate2)
                    report["execution"]["phases_completed"].append(
                        "budget_gate_2")
                    if not gate2["fits_remaining_budget"]:
                        raise BudgetGateRefused(
                            f"budget gate REFUSED the second backend "
                            f"({backend}): " + "; ".join(gate2["problems"]))
                live = report["backends"][backend]
                watcher.check(f"pre_epoch:{backend}")
                # §H-MR2: documented phase-point check BEFORE the epoch —
                # a telemetry fault aborts here instead of silently running
                # the epoch without its mandated diagnosis evidence.
                _require_telemetry(f"pre_epoch:{backend}")
                _mark(f"epoch:{backend}", "started", backend=backend)
                try:
                    rec = run_backend_epoch(
                        caches[backend], backend, spec, device,
                        seed=request.seed, batch_size=request.batch_size,
                        epochs=request.epochs, train_rows=train_rows,
                        validation_rows=validation_rows,
                        progress_journal=journal,
                        journal_fail_closed=True)
                except Exception as exc:
                    live["completion"] = "failed"
                    live["error"] = f"{type(exc).__name__}: {exc}"
                    report["execution"]["partially_executed"] = True
                    _mark(f"epoch:{backend}", "failed", backend=backend,
                          detail={"error": f"{type(exc).__name__}: {exc}"})
                    raise
                records[backend] = rec
                live.update({
                    "completion": "completed",
                    "epochs_run": rec["epochs_run"],
                    "measurement_kind": rec["measurement_kind"],
                    "primary_epoch_wall_seconds":
                        rec["primary_epoch_wall_seconds"],
                    "phase_spans": rec["phase_spans"],
                    "predictions_recorded": len(rec["predictions"]),
                    "training_info_public": {
                        k: v for k, v in rec["training_info"].items()
                        if k != "numeric_normalization"},
                })
                report["execution"]["phases_completed"].append(
                    f"epoch:{backend}")
                _mark(f"epoch:{backend}", "completed", backend=backend,
                      detail={"epochs_run": rec["epochs_run"],
                              "primary_epoch_wall_seconds": round(
                                  float(rec["primary_epoch_wall_seconds"]), 6)})
                watcher.check(f"epoch:{backend}")
                watcher.check_vram(f"epoch:{backend}", device)

            # ---- Parity contract (fixed; tolerance 0.0) -------------------
            _mark("parity_check", "started")
            parity = compare_epoch_parity(records[INPUT_BACKEND_LEGACY],
                                          records[INPUT_BACKEND_ARRAY])
            report["parity"] = parity
            report["execution"]["phases_completed"].append("parity")
            _mark("parity_check", "completed" if parity["passed"] else "failed",
                  detail={"passed": bool(parity["passed"]),
                          "tolerance": PARITY_TOLERANCE})

            # ---- Private artifacts + reload verification (§4) -------------
            _mark("checkpoint_reload", "started")
            zstats = warm_adapter.numeric_zscore_stats()
            zmanifest = zstats.to_manifest() if zstats is not None else None
            proof = persist_private_artifacts(
                output_dir, records=records, zscore_manifest=zmanifest,
                spec_signature=input_signature(spec))
            report["private_artifacts"] = proof
            reload_result = verify_final_state_reload(
                output_dir, records=records, caches=caches, spec=spec,
                device=device, validation_positions=val_positions)
            for backend in BACKEND_ORDER:
                report["backends"][backend]["reload_verified"] = bool(
                    reload_result["verified"]
                    and reload_result["per_backend"].get(backend, {})
                    .get("mismatch_count", 1) == 0)
            report["reload_verification"] = reload_result
            report["execution"]["phases_completed"].append("reload")
            if not reload_result["verified"]:
                _mark("checkpoint_reload", "failed",
                      detail={"error": "final-state reload FAILED"})
                raise ProbeError("final-state reload verification FAILED: "
                                 + "; ".join(reload_result["problems"]))
            _mark("checkpoint_reload", "completed",
                  detail={"verified": True})

            # ---- Speedup from the TWO MEASURED epoch times (§4) -----------
            legacy_t = records[INPUT_BACKEND_LEGACY][
                "primary_epoch_wall_seconds"]
            array_t = records[INPUT_BACKEND_ARRAY][
                "primary_epoch_wall_seconds"]
            report["speedup"] = {
                "basis": "measured_primary_epoch_wall_times",
                "legacy_primary_epoch_wall_seconds": legacy_t,
                "array_primary_epoch_wall_seconds": array_t,
                "speedup_ratio": (legacy_t / array_t
                                  if array_t > 0 else None),
                "array_faster_observed": bool(array_t < legacy_t),
                "note": ("A/B pair WITHOUT secured streuung or model-quality "
                         "statement; an absent gain is a VALID measurement "
                         "result, never a reason for cosmetic values / "
                         "auto-retries; no follow-up series is started "
                         "automatically"),
            }
            report["execution_accounting"] = {
                "rows_executed_legacy_train": cohort["eligible_train"],
                "batches_executed_legacy_train": cohort["train_batches"],
                "rows_executed_array_train": cohort["eligible_train"],
                "batches_executed_array_train": cohort["train_batches"],
                "validation_rows_scored_per_backend":
                    cohort["eligible_validation"],
                "extra_evaluation_passes_per_backend":
                    VALIDATION_PASSES_PER_BACKEND - 1,
                "epochs_executed_per_backend": FIXED_EPOCHS,
            }
            report["legacy_cache_counters"] = warm_adapter.counters
            report["execution"]["phases_completed"].append("finalization")

            if not parity["passed"]:
                raise g.ProbeStopGate(
                    ["parity contract FAILED (tolerance stays 0.0; no "
                     "automatic loosening): "
                     + "; ".join(parity["problems"][:10])])
            status, exit_code = "completed", EXIT_COMPLETED
    except BudgetGateRefused as exc:
        status, exit_code = "aborted", EXIT_STOPPED
        reason = str(exc)
    except g.ProbeCapExceeded as exc:
        status, exit_code = "aborted", EXIT_STOPPED
        reason = str(exc)
        if watcher is not None:
            report["caps"]["hits"].extend(watcher.hits)
    except g.ProbeStopGate as exc:
        # A fired gate (parity / device surprise / projection) stops with
        # the documented NON-ZERO code — preserved work stays in the report.
        status, exit_code = "failed", EXIT_STOPPED
        reason = f"stopped at gate: {exc}"
    except MandatoryDiagnosisError as exc:
        # §H-MR2: a MANDATORY-diagnosis failure is a documented NON-ZERO
        # failure — never retried, never silently continued. An EARLIER
        # cap violation (clause above) keeps its status/reason: the cap
        # cause is NEVER overwritten by a later diagnosis error.
        status, exit_code = "failed", EXIT_TECHNICAL_FAILURE
        reason = str(exc)
    except probe.ProbeError as exc:
        status, exit_code = "failed", EXIT_VALIDATION
        reason = str(exc)
    except (ArrayCacheError, ValueError, OSError) as exc:
        status, exit_code = "failed", EXIT_VALIDATION
        reason = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # documented technical failure, never retried
        status, exit_code = "failed", EXIT_TECHNICAL_FAILURE
        reason = f"{type(exc).__name__}: {exc}"

    # Preserve whatever ran (§H0/G-R1): MODE-SPECIFIC GPU evidence from the
    # ACTUALLY EXECUTED work — calibration facts (even partial ones from a
    # mid-measurement abort) and paired-epoch records — counters and timing
    # separation survive failure paths; missing work is NEVER fabricated.
    if device is not None:
        _collect_calibration_phase_evidence(
            report, device, calib_facts,
            model=last_calib_model, tensors=last_calib_tensors)
        last_calib_model = None
        last_calib_tensors = ()
        if records:
            _publish_paired_epoch_evidence(report, device, records)
    if warm_adapter is not None and report["legacy_cache_counters"] is None:
        report["legacy_cache_counters"] = warm_adapter.counters
    real_phases = {k: v for k, v in report["setup"]["phases"].items()
                   if isinstance(v, dict)}
    if real_phases:
        report["totals"]["setup_total_seconds"] = round(
            sum(float(p.get("seconds", 0.0)) for p in real_phases.values()),
            6)
    # §H-M1: surface the durable-journal state in the sealed report
    # (diagnosis/evidence reference ONLY — enforcement data lives elsewhere).
    if journal is not None:
        report["progress_telemetry"] = journal.summary()
    else:
        report["progress_telemetry"] = {
            "active": False,
            "stopped_reason": "journal_not_initialized",
            "sequence": 0,
            "budget_bytes": TELEMETRY_SUB_BUDGET_BYTES,
            "completed_phases": [],
            "errors": [_journal_init_error or "unknown journal init error"],
            "note": ("durable phase markers were NOT available for this run; "
                     "this is reported honestly, never fabricated"),
        }
    # §H-MR2: RE-CHECK the mandatory diagnosis AFTER the work ended and
    # BEFORE sealing success — a completed child/job exit alone is NOT
    # enough. A write/sub-budget/finalization fault recognized only here
    # must never leave a green H report. Any EARLIER abort cause (cap /
    # gate) stays PRIMARY and is never overwritten: the diagnosis finding
    # is reported ADDITIONALLY in ``diagnosis_problems``.
    diagnosis_problems = list(mark_faults)
    if journal is None:
        diagnosis_problems.append(
            _journal_init_error or "progress journal never initialized")
    else:
        journal_fault = journal.fault()
        if journal_fault is not None:
            diagnosis_problems.append(journal_fault)
        if output_ready:
            snap = read_progress_snapshot(output_dir)
            if snap.get("state") != "ok":
                diagnosis_problems.append(
                    f"durable progress evidence unreadable/missing at seal "
                    f"time (state={snap.get('state')!r})")
    report["diagnosis_complete"] = not diagnosis_problems
    report["diagnosis_problems"] = diagnosis_problems
    if diagnosis_problems and status == "completed":
        status = "failed"
        exit_code = EXIT_TECHNICAL_FAILURE
        note = ("mandatory diagnosis incomplete (§H-MR2): "
                + "; ".join(diagnosis_problems))
        reason = f"{reason}; {note}" if reason else note
    t_finalize = time.monotonic()
    seal_ab_report(report, status=status, exit_code=exit_code, reason=reason,
                   t_start=t_start)
    report["totals"]["finalization_seconds"] = round(
        time.monotonic() - t_finalize, 6)
    if output_ready:
        _mark("export_report", "started")
        try:
            _write_report(report, output_dir, request)
            _mark("export_report", "completed")
        except OSError as exc:
            report["reason"] = (f"{report['reason']}; report write failed: "
                                f"{exc}")
            _mark("export_report", "failed",
                  detail={"error": f"{type(exc).__name__}: {exc}"})
    report["_report_path"] = str(output_dir / REPORT_FILE)
    return report
