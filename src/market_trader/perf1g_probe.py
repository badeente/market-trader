"""PERF-1G bounded REAL-training PROBE harness (de-risk stage before PERF-1H).

MEASUREMENT ONLY — this module never optimizes anything, never modifies the
researched pipeline and never runs a full-epoch comparison (PERF-1H is a
separate, later, approved step). It validates that BOTH input backends of
the EXISTING trainer —

* ``legacy``: the lazy :class:`~market_trader.cnn_v2_training.V2Cache`
  render path with the corrected train-only z-score egress, and
* ``array``: the compact :class:`~market_trader.v2_array_cache.ArrayCache`
  read path (opened + trust-verified NON-CIRCULARLY against the source),

produce SANE REAL GPU/CPU training steps (forward + backward + optimizer
step) with separated timing, device observations and OWN-process peak
memory, and that the two paths agree WITHIN A FIXED TOLERANCE decided
BEFORE the run.

Staged, fail-fast execution:

* STAGE 1 — ONE real training step PER backend on a fixed, deterministic
  set of selected train indices (default batch size 32), both backends
  starting from BYTE-IDENTICAL initial weights + a FRESH optimizer + the
  SAME RNG state. Recorded SEPARATED per backend: input-assembly, forward,
  backward, optimizer and total times; resolved device + observed
  model/tensor devices; OWN-process peak allocated vs reserved MiB (torch
  caching-allocator scope named; foreign VRAM never reported). Cross-backend
  parity: batch tensors (bit-exact by the PERF-1C/1F contract) and the
  resulting weight delta, within ``parity_tolerance`` (fixed BEFORE the
  run; default 0.0). GATES: parity error, cap violation, device surprise
  or an INFEASIBLE OUTSTANDING-SCOPE projection (PERF-1G-S1: the still-
  outstanding bounded work — both backends x remaining fixed train
  batches + short partial-batch validation + warmup + finalization +
  pre-set reserve — conservatively projected against the REMAINING wall
  budget after subtracting actually-elapsed setup+Stage-1 wall time)
  => STOP with a NON-ZERO exit; Stage 2 is NEVER reached. A FULL-epoch
  linear extrapolation is kept ONLY as a separate, clearly-labelled
  NON-ABORT diagnostic (a full epoch keeps its own H budget, PERF-1H).
* STAGE 2 (only if Stage 1 passes) — at most FOUR fixed training steps per
  backend (sequential, mirroring the trainer's mini-batch order) + a SHORT
  fixed validation pass INCLUDING a PARTIAL (uneven) last batch, measured
  SEPARATELY from training.

Identical-state rule (why the parity signal is meaningful): every compared
measurement is constructed EXACTLY the way ``cnn_v2_training.fit_v2_model``
constructs it — ``CnnV2Model(spec, seed=seed)`` (the model seeds the global
torch RNG itself, so identical (spec, seed) builds are byte-identical) +
``torch.optim.Adam(model.parameters(), lr=_LEARNING_RATE)`` +
``torch.nn.MSELoss()`` — driven by the SAME seed. The saved initial state
is restored (belt-and-braces ``load_state_dict`` of cloned tensors on top
of the seeded construction), a FRESH optimizer is created and the captured
RNG state is restored before EACH compared measurement. Warmup happens
ONLY on disposable ``copy.deepcopy`` model/optimizer copies that are
discarded; warmup updates NEVER enter the comparison state, and nothing
carries from one backend into the other.

Caps (command-line arguments, fixed BEFORE the run, enforced fail-closed):
``max_wall_seconds``, ``max_rss_mib``, ``max_vram_mib``,
``max_output_bytes``. Exceeding ANY cap stops the probe with a NON-ZERO
exit; the probe never continues past a violation. Wall/RSS are also
hard-enforced externally by the supervised child pattern of
``scripts/serie1_perf1g_probe.py`` (which reuses
``performance_probe.supervise``).

Cache handling: the array backend MUST ``open_array_cache`` +
``verify_cache_trust`` (NON-CIRCULAR, against the verified source) BEFORE
any training step, and stale/pre-correction raw-EMA caches are refused by
the PERF-1F numeric-semantics gate inside ``open_array_cache``. A
missing/incompatible cache is an ABORT — never a silent legacy fallback,
never an automatic build. The legacy backend consumes the source bundle
through the corrected ``V2Cache`` egress.

PERF-1G-S3 WARM MEASUREMENT CONTRACT (added): ``--cache-state warm`` plus
``--legacy-render-cache <dir>`` bind BOTH backends to their VERIFIED
caches for the fair warm-vs-warm reference that PERF-1H must use:

* legacy: the PRE-BUILT per-row render cache is opened STRICTLY
  read-only (:class:`WarmLegacyRenderCache`) — entries are read through
  the cache's own stable key derivation, validated, and the RAW pickle
  numerics are normalized EXACTLY ONCE with the eligible-TRAIN stats at
  egress (the corrected semantics; the old raw
  ``ReadOnlyRenderCache`` adapter is NEVER served as normalized input).
  A miss/wrong-source/tamper entry ABORTS: never a re-render, never a
  write fallback, never an auto-build.
* array: the verified NORMALIZED memmap cache (unchanged path:
  ``open_array_cache`` + NON-CIRCULAR ``verify_cache_trust``).
* ``--cache-adapter-check`` runs a SMALL commissioned selection check
  (bit-identical inputs across both warm paths incl. a short validation
  slice with a partial last batch) BEFORE any full epoch — no training
  steps, no epoch, no cache build.

Without the explicit warm contract the historical uncached diagnostic
behaviour is preserved and clearly labelled: its single-step epoch
extrapolation is NOT a measured epoch, NOT a warm-legacy prediction and
MUST NOT become PERF-1H's budget basis or speedup denominator.

Device: explicit ``--device`` (required). A cuda request while
``torch.cuda.is_available()`` is False RAISES — it is never silently
downgraded to CPU, and a skipped/absent GPU is never a measurement. On a
CUDA-less host the commissioned GPU run must cleanly SKIP (non-zero exit
at the CLI); CPU/host paths and the synthetic tests run everywhere.

Report: NEW versioned format ``market-trader.serie1-perf1g-probe.v1``
(see :data:`REPORT_FORMAT`). Historical reports on disk keep THEIR format
and are never rewritten; the output directory must be NEW and empty.

No auto-start on import: importing this module performs no I/O and starts
nothing; every action happens only inside an explicit
:func:`run_probe` call or the script's ``main()``.

Purely additive: the frozen v1 path, ``cnn_v2_training``,
``performance_probe`` and ``v2_array_cache`` are imported read-only and
never modified.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import resource
import stat
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import torch

from market_trader.cnn_v2_model import CnnV2Model
from market_trader.cnn_v2_training import (
    NUMERIC_SEMANTIC_VERSION, V2Cache, _batch_tensors, _causal_history_count,
    _chunk_indices, _cohort_fingerprint, _ema_vector, _LEARNING_RATE,
    fit_numeric_zscore,
    INPUT_BACKEND_ARRAY, INPUT_BACKEND_LEGACY,
)
from market_trader.image_spec import input_signature
from market_trader.performance_probe import (
    ARMS, EXIT_CODE_MISSING_GPU_EVIDENCE, ProbeError,
    ReadOnlyRenderCache, SourceBundle, SpanTimer, WarmCacheMissError,
    _git_state, _utc_now, collect_gpu_evidence, sync_device,
    reset_gpu_peak_baseline, validate_gpu_evidence,
)
from market_trader.v2_array_cache import (
    ArrayCacheError, MANIFEST_FILE, open_array_cache, verify_cache_trust,
)

REPORT_FORMAT = "market-trader.serie1-perf1g-probe.v1"

# PERF-1G-S3 small-selection adapter-check report (its OWN versioned format
# and file; the staged probe's report format/file stay unchanged):
ADAPTER_CHECK_REPORT_FORMAT = \
    "market-trader.serie1-perf1g-s3-adapter-check.v1"
ADAPTER_CHECK_REPORT_FILE = "perf1g_s3_adapter_check.json"

# Documented, stable exit codes for this probe (never exit 0 at a non-
# completed status):
EXIT_COMPLETED = 0        # both stages ran, all gates passed, report sealed
EXIT_TECHNICAL_FAILURE = 1  # unexpected exception (documented, no retry)
EXIT_VALIDATION = 2       # bad request / unavailable device / cache missing
                          # or REJECTED (incl. stale raw-EMA semantics)
EXIT_STOPPED = 3          # stage gate (parity / device surprise /
                          # infeasible outstanding-scope projection per
                          # PERF-1G-S1) or a cap violation -> STOP
# NOTE: a cuda run sealed WITHOUT genuine collected GPU evidence carries
# performance_probe.EXIT_CODE_MISSING_GPU_EVIDENCE (= 4), propagated by
# child AND supervisor — never replaced by 0.

DEFAULT_BATCH_SIZE = 32
DEFAULT_STAGE2_STEPS = 4          # contract: AT MOST four fixed steps
MAX_STAGE2_STEPS = 4
DEFAULT_WARMUP_STEPS = 1
MAX_WARMUP_STEPS = 4
# Parity tolerance FIXED BEFORE any real run. Default 0.0 (EXACT) because
# both backends apply byte-identical conversion steps and the same kernels
# on the same device (PERF-1C/PERF-1F contract: exact equality, not a loose
# tolerance). An override is only legitimate with a recorded justification
# and is bound into the report.
DEFAULT_PARITY_TOLERANCE = 0.0
MAX_BATCH_SIZE = 4096
DEFAULT_MIN_HISTORY = 50          # shared Serie-1 eligibility threshold

# PERF-1G-S1 outstanding-scope feasibility gate policy. These are PRE-SET
# conservative allowances (deliberate buffers), NOT measurements: they are
# always strictly positive so a MISSING estimate basis is never silently
# substituted as zero cost. The gate compares the conservatively-projected
# REMAINING bounded work + finalization + reserve against the REMAINING wall
# budget (= the EXISTING job wall limit minus actually-elapsed wall time
# including source/stats/cache setup). The hard supervisor wall limit and the
# RSS/VRAM/output caps are unrelated to these buffers and stay UNCHANGED.
MIN_SCOPE_RESERVE_SECONDS = 15.0
SCOPE_RESERVE_FRACTION = 0.05
MIN_FINALIZATION_ESTIMATE_SECONDS = 10.0
FINALIZATION_FRACTION = 0.02

# ---------------------------------------------------------------------------
# PERF-1G-S3 — explicit warm measurement contract constants
# ---------------------------------------------------------------------------

# The ONLY accepted explicit measurement contract. Anything else (including
# an unknown spelling) is refused fail-closed; ABSENT means the historical
# UNCACHED diagnostic mode, which is clearly labelled and may NEVER be used
# as PERF-1H's budget basis or speedup denominator.
CACHE_STATES = ("warm",)

# Sanity bound per historical pickle entry (mirrors performance_probe's
# _MAX_ENTRY_BYTES discipline: a render-cache entry is one rendered row).
WARM_MAX_ENTRY_BYTES = 64 * 1024 * 1024

# Bounds for the small commissioned adapter check (NO full epoch, NO big
# build): the check consumes at most these rows per split.
ADAPTER_CHECK_MAX_TRAIN_ROWS = 64
ADAPTER_CHECK_MAX_VALIDATION_ROWS = 64

# How many missing/partial preflight findings are listed verbatim in the
# abort message (the COUNT is always complete).
WARM_PREFLIGHT_REPORTED_FINDINGS = 20


# ---------------------------------------------------------------------------
# Request validation (fail-closed; mirrors performance_probe discipline)
# ---------------------------------------------------------------------------

def _reject_bool_int(value, name):
    if isinstance(value, bool):
        raise ProbeError(f"{name}: bool is not accepted as an integer")
    return value


def _require_positive_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProbeError(f"{name}: expected a positive finite number")
    if not math.isfinite(float(value)) or float(value) <= 0:
        raise ProbeError(f"{name}: expected a positive finite number, "
                         f"got {value!r}")
    return float(value)


def _require_positive_int(value, name, *, maximum=None):
    _reject_bool_int(value, name)
    if not isinstance(value, int):
        raise ProbeError(f"{name}: expected an int")
    if value < 1:
        raise ProbeError(f"{name}: expected a positive int, got {value!r}")
    if maximum is not None and value > maximum:
        raise ProbeError(f"{name}: {value} exceeds the allowed maximum "
                         f"{maximum}")
    return value


@dataclass(frozen=True)
class Perf1gRequest:
    source_run: str
    output_dir: str
    arm: str
    seed: int
    device: str
    array_cache_root: str
    batch_size: int
    stage2_steps: int
    warmup_steps: int
    parity_tolerance: float
    min_history: int
    stage2_validation_rows: int | None
    max_wall_seconds: float
    max_rss_mib: float
    max_vram_mib: float
    max_output_bytes: int
    # PERF-1G-S3 explicit measurement contract (all optional at the dataclass
    # level so historical callers keep working; validate_probe_request
    # enforces the combinations fail-closed):
    cache_state: str | None = None          # None | "warm"
    legacy_render_cache: str | None = None  # required iff cache_state=="warm"
    cache_adapter_check: bool = False       # run the small-selection check


def validate_probe_request(**kwargs) -> Perf1gRequest:
    """Validate EVERY probe argument fail-closed; create nothing on disk."""
    required = ("source_run", "output_dir", "arm", "seed", "device",
                "array_cache_root", "batch_size", "stage2_steps",
                "warmup_steps", "parity_tolerance", "min_history",
                "max_wall_seconds", "max_rss_mib", "max_vram_mib",
                "max_output_bytes")
    missing = [name for name in required if kwargs.get(name) is None]
    if missing:
        raise ProbeError(f"missing required arguments: {', '.join(missing)}")
    unknown = set(kwargs) - {f.name for f in Perf1gRequest.__dataclass_fields__.values()}
    if unknown:
        raise ProbeError(f"unknown arguments: {', '.join(sorted(unknown))}")

    for name in ("source_run", "output_dir", "array_cache_root"):
        value = kwargs[name]
        if not isinstance(value, str) or not value.strip():
            raise ProbeError(f"{name}: expected a non-empty string path")

    arm = kwargs["arm"]
    if arm not in ARMS:
        raise ProbeError(f"arm: expected one of {sorted(ARMS)}, got {arm!r}")
    device = kwargs["device"]
    if device not in ("cpu", "cuda"):
        raise ProbeError(f"device: expected 'cpu' or 'cuda', got {device!r}")

    seed = _reject_bool_int(kwargs["seed"], "seed")
    if not isinstance(seed, int) or seed < 0:
        raise ProbeError(f"seed: expected a non-negative int, got {seed!r}")

    batch_size = _require_positive_int(kwargs["batch_size"], "batch_size",
                                       maximum=MAX_BATCH_SIZE)
    stage2_steps = _require_positive_int(kwargs["stage2_steps"],
                                         "stage2_steps",
                                         maximum=MAX_STAGE2_STEPS)
    warmup = kwargs["warmup_steps"]
    _reject_bool_int(warmup, "warmup_steps")
    if not isinstance(warmup, int) or warmup < 0 or warmup > MAX_WARMUP_STEPS:
        raise ProbeError(f"warmup_steps: expected an int in [0, "
                         f"{MAX_WARMUP_STEPS}], got {warmup!r}")

    tolerance = kwargs["parity_tolerance"]
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) \
            or not math.isfinite(float(tolerance)) or float(tolerance) < 0:
        raise ProbeError("parity_tolerance: expected a non-negative finite "
                         f"number, got {tolerance!r}")

    min_history = _reject_bool_int(kwargs["min_history"], "min_history")
    if not isinstance(min_history, int) or min_history < 0:
        raise ProbeError(f"min_history: expected a non-negative int, got "
                         f"{min_history!r}")

    val_rows = kwargs.get("stage2_validation_rows")
    if val_rows is not None:
        val_rows = _require_positive_int(val_rows, "stage2_validation_rows")

    # ---- PERF-1G-S3 measurement-contract validation (fail-closed) --------
    cache_state = kwargs.get("cache_state")
    if cache_state is not None:
        if not isinstance(cache_state, str) or cache_state not in CACHE_STATES:
            raise ProbeError(
                f"cache_state: expected one of {CACHE_STATES} (or None for "
                f"the historical uncached diagnostic mode), got "
                f"{cache_state!r}")
    legacy_rc = kwargs.get("legacy_render_cache")
    if legacy_rc is not None and (
            not isinstance(legacy_rc, str) or not legacy_rc.strip()):
        raise ProbeError("legacy_render_cache: expected a non-empty string "
                         "path or None")
    adapter_check = kwargs.get("cache_adapter_check", False)
    if not isinstance(adapter_check, bool):
        raise ProbeError("cache_adapter_check: expected a bool")
    if cache_state == "warm":
        if legacy_rc is None:
            raise ProbeError(
                "cache_state 'warm' REQUIRES --legacy-render-cache <dir>: "
                "the warm contract binds the legacy backend to a PRE-BUILT, "
                "source-verified render cache; refusing to run warm against "
                "a re-rendering path (PERF-1G-S3)")
    elif legacy_rc is not None:
        raise ProbeError(
            "--legacy-render-cache requires --cache-state warm: selecting "
            "the legacy render cache WITHOUT the explicit warm measurement "
            "contract is refused (ambiguous measurement semantics, "
            "PERF-1G-S3)")
    elif adapter_check:
        raise ProbeError(
            "--cache-adapter-check requires --cache-state warm plus "
            "--legacy-render-cache <dir>: the adapter check verifies the "
            "WARM contract on a small commissioned selection; refusing an "
            "unbound check (PERF-1G-S3)")

    return Perf1gRequest(
        source_run=kwargs["source_run"], output_dir=kwargs["output_dir"],
        arm=arm, seed=int(seed), device=device,
        array_cache_root=kwargs["array_cache_root"],
        batch_size=batch_size, stage2_steps=stage2_steps,
        warmup_steps=int(warmup), parity_tolerance=float(tolerance),
        min_history=min_history, stage2_validation_rows=val_rows,
        max_wall_seconds=_require_positive_number(kwargs["max_wall_seconds"],
                                                  "max_wall_seconds"),
        max_rss_mib=_require_positive_number(kwargs["max_rss_mib"],
                                             "max_rss_mib"),
        max_vram_mib=_require_positive_number(kwargs["max_vram_mib"],
                                              "max_vram_mib"),
        max_output_bytes=_require_positive_int(kwargs["max_output_bytes"],
                                               "max_output_bytes"),
        cache_state=cache_state,
        legacy_render_cache=legacy_rc,
        cache_adapter_check=adapter_check,
    )


def resolve_device(device: str) -> torch.device:
    """Resolve the REQUESTED device or ERROR — never a silent CPU fallback.

    A cuda request while ``torch.cuda.is_available()`` is False raises
    :class:`ProbeError`; the caller must surface it as a clean SKIP with a
    NON-ZERO exit code, never as a CPU measurement.
    """
    if device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise ProbeError(
            "device: cuda requested but torch.cuda.is_available() is "
            "False; refusing to silently fall back to CPU (a skipped/"
            "absent GPU is never a measurement)")
    return torch.device("cuda")


# ---------------------------------------------------------------------------
# Caps: fixed BEFORE the run, enforced fail-closed at every boundary
# ---------------------------------------------------------------------------

class ProbeCapExceeded(ProbeError):
    """A hard cap was violated: STOP, non-zero exit, never continue."""

    def __init__(self, cap: str, detail: str):
        super().__init__(f"cap violated ({cap}): {detail}")
        self.cap = cap
        self.detail = detail


class ProbeStopGate(ProbeError):
    """A Stage-1/Stage-2 gate fired: parity / device surprise / projection."""

    def __init__(self, problems: list):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def _current_rss_mib() -> float:
    """OWN-process peak RSS in MiB (resource high-water mark)."""
    ru_maxrss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":  # pragma: no cover - Linux server
        ru_maxrss_kib *= 1024
    return ru_maxrss_kib / 1024.0


class CapWatcher:
    """Check the wall/RSS caps at measurement boundaries (fail-closed).

    VRAM and output-byte caps are checked where the respective quantities
    exist (after each stage on cuda; before the report write). Every check
    raises :class:`ProbeCapExceeded` — the caller seals an ``aborted``
    report with a NON-ZERO exit code and NEVER continues past a violation.
    """

    def __init__(self, request: Perf1gRequest, t_start: float):
        self.request = request
        self.t_start = t_start
        self.hits: list = []

    def check(self, phase: str):
        elapsed = time.monotonic() - self.t_start
        if elapsed > self.request.max_wall_seconds:
            self.hits.append({"cap": "max_wall_seconds", "phase": phase,
                              "observed": round(elapsed, 6),
                              "limit": self.request.max_wall_seconds})
            raise ProbeCapExceeded(
                "max_wall_seconds",
                f"{elapsed:.3f}s elapsed at '{phase}' exceeds the cap "
                f"{self.request.max_wall_seconds}s")
        rss = _current_rss_mib()
        if rss > self.request.max_rss_mib:
            self.hits.append({"cap": "max_rss_mib", "phase": phase,
                              "observed": round(rss, 3),
                              "limit": self.request.max_rss_mib})
            raise ProbeCapExceeded(
                "max_rss_mib",
                f"own-process RSS {rss:.1f} MiB at '{phase}' exceeds the "
                f"cap {self.request.max_rss_mib} MiB")

    def check_vram(self, phase: str, device: torch.device):
        if device.type != "cuda" or not torch.cuda.is_available():
            return  # VRAM cap is not applicable without a GPU device
        reserved = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
        if reserved > self.request.max_vram_mib:
            self.hits.append({"cap": "max_vram_mib", "phase": phase,
                              "observed": round(reserved, 3),
                              "limit": self.request.max_vram_mib})
            raise ProbeCapExceeded(
                "max_vram_mib",
                f"OWN-process peak reserved VRAM {reserved:.1f} MiB at "
                f"'{phase}' exceeds the cap {self.request.max_vram_mib} "
                f"MiB (own torch caching-allocator scope only)")


# ---------------------------------------------------------------------------
# Deterministic index selection (fixed BEFORE the run; pure functions)
# ---------------------------------------------------------------------------

def _even_positions(n: int, k: int) -> list:
    """k evenly distributed positions over n items, endpoints included,
    integer floor, no duplicates (same rule family as the PERF-1A/B
    sample selection). Requires n >= k."""
    if k > n:
        raise ProbeError(f"selection needs at least {k} rows, only {n} "
                         "eligible rows exist")
    if k == 1:
        return [0]
    return [(j * (n - 1)) // (k - 1) for j in range(k)]


def _eligible_rows(source: SourceBundle, min_history: int):
    """Eligible train/validation rows: causal-history filter (Andreas
    decision A) over the shared threshold, ordered by decision time (the
    SAME order the fit and the array-cache build consume)."""
    def ok(rows):
        return [r for r in sorted(rows, key=lambda r: r.decision_at)
                if _causal_history_count(source.candles, r.decision_at)
                >= min_history]
    return ok(source.train), ok(source.validation)


# ---------------------------------------------------------------------------
# Identical initial state + trainer-identical construction
# ---------------------------------------------------------------------------

def _tensor_map_checksum(mapping: dict) -> str:
    digest = hashlib.sha256()
    for name in sorted(mapping):
        value = mapping[name]
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _capture_rng_state(device: torch.device) -> dict:
    states = {"cpu": torch.get_rng_state()}
    if device.type == "cuda" and torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state(device)
    return states


def _restore_rng_state(states: dict, device: torch.device):
    torch.set_rng_state(states["cpu"])
    if device.type == "cuda" and "cuda" in states \
            and torch.cuda.is_available():
        torch.cuda.set_rng_state(states["cuda"], device)


class CommonInitialState:
    """The BYTE-IDENTICAL starting point of EVERY compared measurement.

    Construction mirrors ``cnn_v2_training.fit_v2_model`` EXACTLY (same
    ``CnnV2Model(spec, seed=seed)`` build — which seeds the global torch
    RNG itself — same fresh ``torch.optim.Adam(lr=_LEARNING_RATE)`` and
    same ``torch.nn.MSELoss()``), driven by the SAME seed. ``fresh``
    returns a model whose weights are loaded from the cloned saved state
    (double guarantee on top of the deterministic seeded construction),
    a FRESH optimizer, and the caller restores the captured RNG state.
    Warmup runs ONLY on disposable ``copy.deepcopy`` copies of this state
    and is discarded; it can NEVER bleed into a comparison measurement.
    """

    def __init__(self, spec: dict, seed: int, device: torch.device):
        self.spec = spec
        self.seed = int(seed)
        self.device = device
        self.template = CnnV2Model(spec, seed=self.seed).to(device)
        self.saved_state = {k: v.detach().clone()
                            for k, v in self.template.state_dict().items()}
        self.rng_states = _capture_rng_state(device)
        self.initial_checksum = _tensor_map_checksum(self.saved_state)

    def fresh_model_and_optimizer(self):
        """Fresh model (trainer-identical seeded construction + restored
        cloned initial weights) + FRESH Adam optimizer, exactly as the
        trainer builds them per fit."""
        model = CnnV2Model(self.spec, seed=self.seed).to(self.device)
        model.load_state_dict({k: v.detach().clone()
                               for k, v in self.saved_state.items()})
        optimizer = torch.optim.Adam(model.parameters(),
                                     lr=_LEARNING_RATE)
        return model, optimizer


def _warmup_disposable(common: CommonInitialState, cache, backend: str,
                       indices: list, spec: dict, device: torch.device,
                       steps: int):
    """Warmup ONLY on disposable model/optimizer copies (contract rule).

    The copies are trained on the first batch and DISCARDED; the saved
    initial state, the fresh optimizers and the RNG state of the compared
    measurements are untouched by warmup.
    """
    if steps <= 0:
        return
    warm_model, _ = common.fresh_model_and_optimizer()
    warm_model = copy.deepcopy(warm_model)
    warm_optimizer = torch.optim.Adam(warm_model.parameters(),
                                      lr=_LEARNING_RATE)
    loss_fn = torch.nn.MSELoss()
    x, numeric, y, _ = _batch_tensors(cache, indices, spec,
                                      device=device, backend=backend)
    for _ in range(steps):
        warm_optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(warm_model(x, numeric), y)
        loss.backward()
        warm_optimizer.step()
    del warm_model, warm_optimizer, loss_fn, x, numeric, y  # discarded


# ---------------------------------------------------------------------------
# One real training step, SEPARATED timings/devices/memory (PER backend)
# ---------------------------------------------------------------------------

def _own_peak_memory(device: torch.device) -> dict:
    """OWN-process peak allocated vs reserved MiB from THIS process's torch
    caching allocator (baseline reset before the measured phase). Foreign
    processes'/driver-wide VRAM is never own consumption."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {
            "peak_allocated_mib": None,
            "peak_reserved_mib": None,
            "scope": ("not applicable: no CUDA/ROCm device in this process; "
                      "no GPU allocator counters exist and none are "
                      "fabricated"),
        }
    return {
        "peak_allocated_mib": round(
            torch.cuda.max_memory_allocated(device) / (1024 * 1024), 3),
        "peak_reserved_mib": round(
            torch.cuda.max_memory_reserved(device) / (1024 * 1024), 3),
        "scope": ("OWN-process torch caching-allocator counters ONLY "
                  "(torch.cuda.max_memory_allocated / max_memory_reserved "
                  "for the resolved device, baseline reset before the "
                  "measured phase): 'allocated' = bytes of live tensors "
                  "THIS process requested, 'reserved' = bytes held by "
                  "THIS process's allocator cache. Driver-wide VRAM or "
                  "OTHER processes' usage is NOT own consumption."),
    }


def _device_assignments(model, batch) -> dict:
    images, numerics, targets, _raw = batch
    param = next(model.parameters(), None)
    out = {
        "model": str(param.device) if param is not None else None,
        "batch_images": str(images.device),
        "batch_numerics": (str(numerics.device) if numerics is not None
                           else None),
        "batch_targets": str(targets.device),
    }
    return out


def _device_problems(expected_type: str, assignments: dict) -> list:
    problems = []
    for name, dev_str in assignments.items():
        if not dev_str:
            problems.append(f"device surprise: {name} device unobserved")
        elif expected_type == "cuda" and not dev_str.startswith("cuda"):
            problems.append(f"device surprise: {name} is {dev_str!r}, not a "
                            "cuda device (a CPU sneak-over is never GPU "
                            "proof)")
        elif expected_type == "cpu" and dev_str.startswith("cuda"):
            problems.append(f"device surprise: {name} is {dev_str!r} on a "
                            "cpu-requested run")
    return problems


def _batch_digest(batch) -> dict:
    images, numerics, targets, raw = batch

    def _digest(tensor):
        if tensor is None:
            return None
        return hashlib.sha256(
            tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    return {
        "images_sha256": _digest(images),
        "numerics_sha256": _digest(numerics),
        "targets_sha256": _digest(targets),
        "raw_target_hex": ([float(v).hex() for v in raw] if raw else None),
    }


def _measure_single_step(cache, backend: str, indices: list, spec: dict,
                         device: torch.device, common: CommonInitialState,
                         warmup_steps: int, live: dict | None = None) -> dict:
    """ONE real training step (forward + backward + optimizer step) on ONE
    backend, from the restored byte-identical initial state. Warmup runs
    ONLY on disposable copies beforehand. Returns the report record PLUS
    the retained batch/post-state/delta for the parity comparison (the
    internal keys never enter the JSON report: only digests/errors do).

    G-R1: when ``live`` (a dict owned by the caller's report section) is
    given, the PUBLIC view of the record is published into it PROGRESSIVELY
    after every completed sub-step, so an abort MID-operation still
    preserves exactly what actually executed (substeps completed, partial
    timings) instead of losing the whole measurement."""
    _warmup_disposable(common, cache, backend, indices, spec, device,
                       warmup_steps)
    model, optimizer = common.fresh_model_and_optimizer()
    _restore_rng_state(common.rng_states, device)
    loss_fn = torch.nn.MSELoss()
    if device.type == "cuda" and torch.cuda.is_available():
        reset_gpu_peak_baseline(device)  # OWN-process peak scope per phase
    record = {"backend": backend, "timing": {}, "devices": {},
              "peak_memory": None, "loss": None,
              "initial_state_checksum": common.initial_checksum,
              "substeps_completed": [], "event_timed_spans": 0}

    def _publish(completion: str, error: str | None = None):
        if live is None:
            return
        snapshot = {k: v for k, v in record.items()
                    if not k.startswith("_")}
        snapshot["completion"] = completion
        if error is not None:
            snapshot["error"] = error
        live.clear()
        live.update(snapshot)

    _publish("started")
    done_timings: dict = {}
    record["timing"] = done_timings  # shared: publishes see partial spans
    try:
        with SpanTimer(device) as total_timer:
            with SpanTimer(device) as input_timer:
                batch = _batch_tensors(cache, indices, spec,
                                       with_raw_targets=True, device=device,
                                       backend=backend)
            done_timings["input_assembly_seconds"] = input_timer.seconds
            record["substeps_completed"].append("input_assembly")
            _publish("input_assembly_done")
            with SpanTimer(device) as forward_timer:
                optimizer.zero_grad(set_to_none=True)
                pred = model(batch[0], batch[1])
                loss = loss_fn(pred, batch[2])
            done_timings["forward_seconds"] = forward_timer.seconds
            record["substeps_completed"].append("forward")
            _publish("forward_done")
            with SpanTimer(device) as backward_timer:
                loss.backward()
            done_timings["backward_seconds"] = backward_timer.seconds
            record["substeps_completed"].append("backward")
            _publish("backward_done")
            with SpanTimer(device) as optimizer_timer:
                optimizer.step()
            done_timings["optimizer_seconds"] = optimizer_timer.seconds
            record["substeps_completed"].append("optimizer")
            _publish("optimizer_done")
        done_timings["total_seconds"] = total_timer.seconds
        done_timings["timing_method"] = total_timer.timing_method
    except Exception as exc:
        # G-R1: an abort MID-operation must not lose what DID execute —
        # publish the completed sub-spans/timings before the error surfaces.
        _publish("aborted_mid_operation",
                 error=f"{type(exc).__name__}: {exc}")
        raise
    record["event_timed_spans"] = sum(
        1 for k in record["timing"] if k.endswith("_seconds"))
    record["devices"] = _device_assignments(model, batch)
    record["devices"]["resolved"] = str(device)
    record["peak_memory"] = _own_peak_memory(device)
    loss_value = float(loss.detach())
    record["loss"] = loss_value
    post_state = {k: v.detach() for k, v in model.state_dict().items()}
    delta = {k: (post_state[k] - common.saved_state[k]).detach()
             for k in post_state}
    record["weight_delta_checksum"] = _tensor_map_checksum(delta)
    record["batch_digest"] = _batch_digest(batch)
    record["_batch"] = batch
    record["_delta"] = delta
    record["_post_state"] = post_state
    record["_model"] = model  # the EXECUTED model (GPU proof source, G-R1)
    _publish("completed")
    return record


# ---------------------------------------------------------------------------
# Parity comparison (FIXED tolerance decided BEFORE the run)
# ---------------------------------------------------------------------------

def _max_abs_err(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    diff = (a.detach().cpu() - b.detach().cpu()).abs()
    value = float(diff.max())
    return value if math.isfinite(value) else math.inf


def compare_stage1(legacy_rec: dict, array_rec: dict,
                   tolerance: float) -> dict:
    """Cross-backend parity of the PRODUCED BATCH TENSORS and the RESULTING
    WEIGHT DELTA, within the fixed tolerance decided before the run. Raw
    label bits must be hex-identical (provenance, not tolerance-bound)."""
    lb, ab = legacy_rec["_batch"], array_rec["_batch"]
    problems = []
    tensor_errors = {}
    for slot, name in ((0, "images"), (1, "numerics"), (2, "targets")):
        if (lb[slot] is None) != (ab[slot] is None):
            problems.append(f"parity: {name} presence differs across "
                            "backends")
            continue
        if lb[slot] is None:
            tensor_errors[name] = None
            continue
        err = _max_abs_err(lb[slot], ab[slot])
        tensor_errors[name] = err
        if not (err <= tolerance):
            problems.append(f"parity: {name} batch max abs error {err} "
                            f"exceeds the fixed tolerance {tolerance}")
    lraw = lb[3] or []
    araw = ab[3] or []
    raw_bits_equal = ([float(v).hex() for v in lraw]
                      == [float(v).hex() for v in araw])
    if not raw_bits_equal:
        problems.append("parity: raw target label bits differ across "
                        "backends (provenance mismatch)")
    delta_errors = {}
    for key in sorted(set(legacy_rec["_delta"]) | set(array_rec["_delta"])):
        ld = legacy_rec["_delta"].get(key)
        ad = array_rec["_delta"].get(key)
        if ld is None or ad is None:
            problems.append(f"parity: weight parameter {key!r} missing on "
                            "one backend")
            continue
        err = _max_abs_err(ld, ad)
        delta_errors[key] = err
        if not (err <= tolerance):
            problems.append(f"parity: weight delta {key!r} max abs error "
                            f"{err} exceeds the fixed tolerance {tolerance}")
    max_delta_error = max(delta_errors.values()) if delta_errors else 0.0
    max_tensor_error = max((v for v in tensor_errors.values()
                            if v is not None), default=0.0)
    # Sanity gates on the produced numbers themselves:
    for rec in (legacy_rec, array_rec):
        if not math.isfinite(float(rec["loss"])):
            problems.append(f"sanity: {rec['backend']} loss is not finite "
                            f"({rec['loss']})")
        for name, value in rec["timing"].items():
            if name.endswith("_seconds") and (
                    not math.isfinite(value) or value < 0):
                problems.append(f"sanity: {rec['backend']} timing {name} "
                                f"is not a finite non-negative number")
    return {
        "tolerance": tolerance,
        "tolerance_note": ("fixed BEFORE the run; default 0.0 (EXACT) per "
                           "the PERF-1C/1F byte-identical-conversion "
                           "contract; overrides are recorded here"),
        "batch_tensor_max_abs_error": {
            "images": tensor_errors.get("images"),
            "numerics": tensor_errors.get("numerics"),
            "targets": tensor_errors.get("targets"),
        },
        "batch_raw_target_bits_equal": raw_bits_equal,
        "weight_delta_max_abs_error_by_parameter": delta_errors,
        "weight_delta_max_abs_error": max_delta_error,
        "overall_max_abs_error": max(max_tensor_error, max_delta_error),
        "loss_legacy": legacy_rec["loss"],
        "loss_array": array_rec["loss"],
        "passed": not problems,
        "problems": problems,
    }


# ---------------------------------------------------------------------------
# PERF-1G-R2 — synthetic conversion / repeatability DIAGNOSTICS
# ---------------------------------------------------------------------------
# CPU-testable tooling that isolates the two open Befunde WITHOUT touching
# research semantics:
#   (1) the float32 /255 conversion-order difference (legacy divides ON the
#       requested device; the array path currently divides on CPU BEFORE the
#       transfer) — a conversion difference TO ISOLATE, not proof of ROCm
#       non-determinism and not proof of harmlessness;
#   (2) per-backend repeatability (same backend twice from byte-identical
#       state) so conversion differences can be evaluated SEPARATELY from
#       residual kernel/update deviations.
# These are MICRO-diagnoses on small synthetic fixtures: NOT an epoch
# comparison, NO extra seed sweep, NO full-cache build, NO real fit. Every
# result documents run counts, fixture/code identities, devices, the
# synchronization method and error magnitudes. Synthetic/CPU results are
# NEVER GPU proof.

CONVERSION_MODES = (
    "array_cpu_div_then_transfer",     # (a) CURRENT array path: cast+/255
                                       #     on CPU, THEN transfer
    "legacy_device_div",               # (b) LEGACY path: float32 built ON
                                       #     the requested device, /255 there
    "array_transfer_then_device_div",  # (c) bounded diagnosis: transfer RAW
                                       #     uint8 first, cast+/255 on device
)


def _resolve_diag_device(device):
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ProbeError(
            "conversion diagnosis: cuda requested but torch.cuda.is_available() "
            "is False; refusing a silent CPU fallback (a skipped/absent GPU "
            "is never a measurement)")
    return dev


def build_u8_rgb_fixture(n_rows: int, *, channels: int = 3, height: int = 2,
                         width: int = 2, salt: int = 0) -> np.ndarray:
    """Deterministic raw uint8 RGB fixture ``[N, C, H, W]`` in a FIXED order.

    Values follow ``(i * 73 + salt * 101) % 256`` over the flat index: 73 is
    odd (coprime with 256), so any fixture with >= 256 elements covers ALL
    byte values 0-255 INCLUDING the extremes 0 and 255 — deterministically,
    without an RNG. Same ``salt`` => byte-identical fixture.
    """
    if not isinstance(n_rows, int) or isinstance(n_rows, bool) or n_rows < 1:
        raise ProbeError("fixture n_rows: expected a positive int")
    total = n_rows * channels * height * width
    idx = np.arange(total, dtype=np.int64)
    values = ((idx * 73 + int(salt) * 101) % 256).astype(np.uint8)
    return values.reshape(n_rows, channels, height, width)


def fixture_identity(images_u8: np.ndarray) -> dict:
    """Digest + coverage facts of a raw uint8 fixture (identity binding for
    every diagnostic that consumes it)."""
    arr = np.asarray(images_u8)
    flat = arr.reshape(-1)
    covered = sorted(set(flat.tolist()))
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "n_elements": int(flat.size),
        "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
        "min_byte": int(flat.min()) if flat.size else None,
        "max_byte": int(flat.max()) if flat.size else None,
        "covers_all_bytes_0_255": bool(flat.size >= 256 and
                                       covered == list(range(256))),
        "extremes_present": bool(flat.size and 0 in covered and 255 in covered),
    }


def build_target_and_numeric_fixtures(n_rows: int, *, numeric_dim: int = 1,
                                      salt: int = 0):
    """Deterministic raw float64 targets + normalized numeric features for a
    fixture of ``n_rows`` rows (fixed order; compared BEFORE any cast)."""
    if not isinstance(n_rows, int) or isinstance(n_rows, bool) or n_rows < 1:
        raise ProbeError("fixture n_rows: expected a positive int")
    if numeric_dim < 0:
        raise ProbeError("numeric_dim must be >= 0")
    targets = [float((i * 37 + salt * 11) % 1000) / 1000.0 - 0.5
               for i in range(n_rows)]
    if numeric_dim:
        rows = np.arange(n_rows, dtype=np.float64)[:, None]
        cols = np.arange(numeric_dim, dtype=np.float64)[None, :]
        numerics = ((rows + 1.0) * (cols + 2.0) * 13.0 + salt * 7.0) \
            % 997.0 / 99.0 - 5.0
    else:
        numerics = None
    return targets, numerics


def build_full_coverage_fixture(*, channels: int = 3, height: int = 2,
                                width: int = 2, salt: int = 0) -> np.ndarray:
    """Smallest deterministic row count whose fixture covers ALL byte values
    0-255 (including the extremes); verified via :func:`fixture_identity`."""
    per_row = channels * height * width
    n_rows = max(1, -(-256 // per_row))  # ceil division
    fixture = build_u8_rgb_fixture(n_rows, channels=channels, height=height,
                                   width=width, salt=salt)
    identity = fixture_identity(fixture)
    if not identity["covers_all_bytes_0_255"]:
        raise ProbeError("full-coverage fixture failed its own coverage "
                         "check — refusing to hand back a partial fixture")
    return fixture


def compare_raw_payloads_before_cast(left: dict, right: dict) -> dict:
    """Compare image BYTES, raw targets and normalized numeric features
    BEFORE any float32 cast/transfer. EXACT equality only (no tolerance):
    inputs must be bit-identical for a conversion diagnosis to be meaningful.

    ``left``/``right`` dicts: ``images_u8`` (ndarray), ``targets`` (list of
    python floats), ``numerics`` (ndarray or None).
    """
    li = np.asarray(left["images_u8"])
    ri = np.asarray(right["images_u8"])
    image_bytes_equal = bool(li.shape == ri.shape and li.dtype == ri.dtype
                             and li.tobytes() == ri.tobytes())
    lt = [float(v).hex() for v in left["targets"]]
    rt = [float(v).hex() for v in right["targets"]]
    targets_bit_equal = lt == rt
    ln, rn = left.get("numerics"), right.get("numerics")
    if ln is None and rn is None:
        numerics_equal = True
    elif ln is None or rn is None:
        numerics_equal = False
    else:
        ln = np.asarray(ln)
        rn = np.asarray(rn)
        numerics_equal = bool(ln.shape == rn.shape and ln.dtype == rn.dtype
                              and ln.tobytes() == rn.tobytes())
    return {
        "image_bytes_identical": image_bytes_equal,
        "raw_targets_bit_identical": targets_bit_equal,
        "normalized_numerics_identical": numerics_equal,
        "all_inputs_identical_before_cast":
            image_bytes_equal and targets_bit_equal and numerics_equal,
        "comparison_stage": "before_float32_cast_and_transfer",
    }


def convert_u8_images(images_u8, *, mode: str, device):
    """Apply ONE conversion ORDER, holding raw bytes, float32 dtype and the
    /255 scale CONSTANT — only the order/device of cast+divide+transfer
    differs between modes. Returns a float32 tensor on the resolved device.

    * ``array_cpu_div_then_transfer``: uint8 -> float32 -> /255 on CPU,
      THEN transfer (the current ``ArrayCache.batch_tensors`` order).
    * ``legacy_device_div``: float32 built ON the requested device from the
      raw values, /255 applied THERE (the legacy ``_batch_tensors`` order).
    * ``array_transfer_then_device_div``: bounded diagnosis — RAW uint8
      transferred first, cast + /255 on the device.
    """
    if mode not in CONVERSION_MODES:
        raise ProbeError(f"unknown conversion mode {mode!r}; expected one of "
                         f"{CONVERSION_MODES}")
    arr = np.asarray(images_u8)
    if arr.dtype != np.uint8:
        raise ProbeError("convert_u8_images: raw fixture must be uint8")
    dev = _resolve_diag_device(device)
    shape_tail = arr.shape[1:]
    u8 = torch.from_numpy(arr.copy())
    if mode == "array_cpu_div_then_transfer":
        out = u8.to(torch.float32).div_(255.0)
        return out.to(dev)
    if mode == "legacy_device_div":
        flat = torch.tensor(u8.reshape(-1).tolist(), dtype=torch.float32,
                            device=dev).div_(255.0)
        return flat.reshape((-1,) + shape_tail)
    # array_transfer_then_device_div
    out = u8.to(dev).to(torch.float32).div_(255.0)
    return out


def diagnose_device_conversion(images_u8, *, device, repeats: int = 1):
    """MEASURE the three conversion orders SEPARATELY on the target device
    and report their pairwise deviations — the isolation hook for the
    float32 /255 conversion-order Befund. The Parent runs this on the real
    GPU (PC); on a CUDA-less host a cuda request REFUSES (ProbeError, clean
    skip) and a cpu run is explicitly labeled NON-GPU synthetic evidence.

    Nothing else changes simultaneously: same raw bytes, float32 dtype,
    /255 scale, fixed order; no normalization/AMP/model involvement. Each
    mode is synchronized at its measurement boundary (``sync_device``) so
    reported comparisons include the device's own queued work.
    """
    if not isinstance(repeats, int) or isinstance(repeats, bool) \
            or repeats < 1 or repeats > 8:
        raise ProbeError("diagnose_device_conversion: repeats must be an "
                         "int in [1, 8] (bounded micro-diagnosis)")
    dev = _resolve_diag_device(device)
    identity = fixture_identity(images_u8)
    per_mode = {}
    outputs = {}
    for mode in CONVERSION_MODES:
        runs = []
        for _ in range(repeats):
            sync_device(dev)
            t0 = time.monotonic()
            out = convert_u8_images(images_u8, mode=mode, device=dev)
            sync_device(dev)
            runs.append({
                "wall_seconds": time.monotonic() - t0,
                "output_sha256": hashlib.sha256(
                    out.detach().cpu().contiguous().numpy().tobytes()
                ).hexdigest(),
                "output_device": str(out.device),
                "output_dtype": str(out.dtype),
            })
        digests = {r["output_sha256"] for r in runs}
        per_mode[mode] = {
            "runs": runs,
            "repeat_bit_identical": len(digests) == 1,
            "synchronization": ("torch.cuda.synchronize at mode boundaries"
                                if dev.type == "cuda"
                                else "not applicable (cpu; monotonic wall)"),
        }
        outputs[mode] = convert_u8_images(images_u8, mode=mode, device=dev)
    pairwise = {}
    modes = list(CONVERSION_MODES)
    for i, ma in enumerate(modes):
        for mb in modes[i + 1:]:
            a, b = outputs[ma], outputs[mb]
            same_shape = a.shape == b.shape
            err = _max_abs_err(a, b) if same_shape else math.inf
            bitwise = bool(same_shape and torch.equal(a.cpu(), b.cpu()))
            pairwise[f"{ma}__vs__{mb}"] = {
                "max_abs_error": err,
                "bitwise_identical": bitwise,
            }
    return {
        "diagnostic": "perf1g-r2-device-conversion",
        "is_epoch_comparison": False,
        "triggers_seed_sweep": False,
        "builds_full_cache": False,
        "run_counts": {"modes": len(CONVERSION_MODES),
                       "repeats_per_mode": repeats,
                       "total_conversions": len(CONVERSION_MODES) * repeats
                       + len(CONVERSION_MODES)},
        "fixture_identity": identity,
        "code_identity": _git_state(),
        "device_requested": str(device),
        "device_resolved": str(dev),
        "gpu_proof": bool(dev.type == "cuda"),
        "synthetic_cpu_results_are_not_gpu_proof": dev.type != "cuda",
        "per_mode": per_mode,
        "pairwise_deviations": pairwise,
        "interpretation_note": (
            "pairwise deviations ISOLATE the conversion-order difference; "
            "residual kernel/update deviations must be evaluated SEPARATELY "
            "(see self_comparison_pair) — a tiny absolute deviation alone "
            "proves neither harmlessness nor GPU non-determinism"),
    }


def _one_repeatable_step(cache, backend: str, indices: list, spec: dict,
                         device: torch.device, common: CommonInitialState):
    """ONE forward+backward+optimizer step from the RESTORED byte-identical
    initial state, capturing input/prediction/loss/GRADIENT/UPDATE digests.
    Builds a FRESH model+optimizer and restores the captured RNG state —
    nothing carries in from any previous repetition or backend."""
    model, optimizer = common.fresh_model_and_optimizer()
    _restore_rng_state(common.rng_states, device)
    loss_fn = torch.nn.MSELoss()
    batch = _batch_tensors(cache, indices, spec, with_raw_targets=True,
                           device=device, backend=backend)
    input_digest = _batch_digest(batch)
    optimizer.zero_grad(set_to_none=True)
    pred = model(batch[0], batch[1])
    loss = loss_fn(pred, batch[2])
    pred_checksum = _tensor_map_checksum({"pred": pred.detach()})
    loss.backward()
    grad_checksum = _tensor_map_checksum(
        {name: p.grad.detach() for name, p in model.named_parameters()
         if p.grad is not None})
    pre_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizer.step()
    post_state = {k: v.detach() for k, v in model.state_dict().items()}
    update = {k: (post_state[k] - pre_state[k]).detach() for k in post_state}
    return {
        "input_digest": input_digest,
        "prediction_checksum": pred_checksum,
        "loss": float(loss.detach()),
        "gradient_checksum": grad_checksum,
        "update_checksum": _tensor_map_checksum(update),
        "initial_state_checksum": common.initial_checksum,
    }


def self_comparison_pair(cache, backend: str, indices: list, spec: dict,
                         device: torch.device, common: CommonInitialState):
    """Run ONE backend TWICE with the SAME pre-fixed batch, byte-identical
    initialization, a FRESH optimizer and restored RNG per repetition
    (Legacy<->Legacy / Array<->Array). Reports input-equality,
    predictions/loss, gradients and updates SEPARATELY. Weights and warmup
    updates NEVER carry between the two repetitions (each starts from
    ``common``'s cloned saved state + fresh Adam + restored RNG)."""
    first = _one_repeatable_step(cache, backend, indices, spec, device,
                                 common)
    second = _one_repeatable_step(cache, backend, indices, spec, device,
                                  common)
    return {
        "diagnostic": "perf1g-r2-self-comparison",
        "backend": backend,
        "repetitions": 2,
        "shared_pre_fixed_batch": True,
        "byte_identical_initialization":
            first["initial_state_checksum"] == second["initial_state_checksum"],
        "input_identical": first["input_digest"] == second["input_digest"],
        "prediction_identical":
            first["prediction_checksum"] == second["prediction_checksum"],
        "loss_abs_diff": abs(first["loss"] - second["loss"]),
        "gradients_identical":
            first["gradient_checksum"] == second["gradient_checksum"],
        "updates_identical":
            first["update_checksum"] == second["update_checksum"],
        "first": first,
        "second": second,
        "weights_or_warmup_carried_between_repetitions": False,
        "note": ("self-repeatability of ONE backend; compare this against "
                 "the Legacy-vs-Array cross-backend comparison SEPARATELY "
                 "so conversion differences and residual kernel/update "
                 "deviations are not conflated"),
    }


def compare_arm_reports(left: dict, right: dict, *, tolerance: float = 0.0):
    """Compare two self-comparison/arm reports FIELD-BY-FIELD SEPARATELY
    (inputs, predictions/loss, gradients, updates) within a stated
    tolerance (default 0.0 = EXACT; overrides are recorded, never silent).
    ``left``/right`` are the dicts returned by :func:`self_comparison_pair`
    or produced for the other backend."""
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) \
            or not math.isfinite(float(tolerance)) or tolerance < 0:
        raise ProbeError("compare_arm_reports: tolerance must be a "
                         "non-negative finite number")
    # Normalize: accept either a pair-report or a single-run dict.
    def _runs(report):
        if "first" in report and "second" in report:
            return [report["first"], report["second"]]
        return [report]
    lruns, rruns = _runs(left), _runs(right)
    def _cmp(key):
        errs = [abs(float(a[key]) - float(b[key]))
                for a, b in zip(lruns, rruns)
                if isinstance(a.get(key), (int, float))
                and not isinstance(a.get(key), bool)]
        return max(errs) if errs else None
    result = {
        "diagnostic": "perf1g-r2-arm-comparison",
        "tolerance": float(tolerance),
        "tolerance_overridden_from_exact": float(tolerance) != 0.0,
        "inputs_identical": all(a["input_digest"] == b["input_digest"]
                                for a, b in zip(lruns, rruns)),
        "prediction_checksums_identical": all(
            a["prediction_checksum"] == b["prediction_checksum"]
            for a, b in zip(lruns, rruns)),
        "gradient_checksums_identical": all(
            a["gradient_checksum"] == b["gradient_checksum"]
            for a, b in zip(lruns, rruns)),
        "update_checksums_identical": all(
            a["update_checksum"] == b["update_checksum"]
            for a, b in zip(lruns, rruns)),
        "loss_max_abs_diff": _cmp("loss"),
        "fields_compared_separately": True,
    }
    return result


# ---------------------------------------------------------------------------
# Cache open + NON-CIRCULAR trust verification (array backend)
# ---------------------------------------------------------------------------

def _read_manifest_identity(cache_dir: Path) -> str:
    manifest_path = cache_dir / MANIFEST_FILE
    if not manifest_path.is_file():
        raise ProbeError(f"array cache incomplete (no manifest): {cache_dir}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProbeError(f"array cache manifest unreadable: {cache_dir} "
                         f"({type(exc).__name__})") from exc
    identity = manifest.get("identity")
    if not isinstance(identity, str) or not identity:
        raise ProbeError(f"array cache manifest has no identity: "
                         f"{manifest_path}")
    # Cross-bind to the build-step record when present (ties the cache to
    # the commissioned build, not only to itself).
    build_report = cache_dir / "build_report.json"
    if build_report.is_file():
        try:
            recorded = json.loads(
                build_report.read_text(encoding="utf-8")).get("identity")
        except (OSError, ValueError):
            recorded = None
        if recorded is not None and recorded != identity:
            raise ProbeError(f"array cache identity disagrees with its "
                             f"build report ({cache_dir})")
    return identity


def open_verified_array_cache(request: Perf1gRequest):
    """Open the arm's PRE-BUILT array cache STRICTLY read-only and
    trust-verify it NON-CIRCULARLY. Missing/incompatible caches are hard
    ERRORS — NO automatic build, NO silent legacy fallback. Stale
    pre-correction raw-EMA manifests are rejected TECHNICALLY by the
    PERF-1F numeric-semantics gate inside ``open_array_cache``."""
    arm_dir = Path(request.array_cache_root) / request.arm.replace("+", "_")
    if not arm_dir.is_dir():
        raise ProbeError(
            f"array cache MISSING: {arm_dir} (backend=array requires a "
            f"pre-built cache under --array-cache-root/<arm>; refusing to "
            f"fall back to legacy or to build a cache automatically — run "
            f"scripts/serie1_array_cache_build.py as a separate budgeted "
            f"step)")
    identity = _read_manifest_identity(arm_dir)
    try:
        return open_array_cache(str(arm_dir), identity)
    except ArrayCacheError as exc:
        raise ProbeError(
            f"array cache REJECTED for arm {request.arm!r} ({arm_dir}): "
            f"{type(exc).__name__}: {exc} — stale/wrong cache, no silent "
            f"legacy fallback") from exc


# ---------------------------------------------------------------------------
# PERF-1G-S3 — WARM measurement contract: strictly read-only legacy render
# cache adapter + fail-closed preflight + single-pass normalization audit
# ---------------------------------------------------------------------------
# The fair PERF-1H reference is WARM-Legacy vs WARM-Array under the SAME
# current train-only z-score semantics. The legacy side therefore consumes
# EXISTING, source-verified render-cache entries (the pre-built per-row
# pickle cache) instead of the historical ``cache_dir=None`` re-render path:
#
# * ``WarmLegacyRenderCache`` wraps a ``V2Cache`` bound to the PRE-BUILT
#   cache directory and serves each row through ``ReadOnlyRenderCache`` —
#   the strictly read-only reader that ABORTS on any miss/invalid entry.
#   It NEVER calls ``V2Cache.row`` (whose miss fallback would RENDER and
#   WRITE) and never writes anything itself: ``renders``/``writes`` are
#   structurally zero and reported as counters.
# * The historical pickle entries hold the RAW ``(image, numeric, target)``
#   triple. The adapter applies the eligible-TRAIN z-score EXACTLY ONCE at
#   egress with stats fitted INDEPENDENTLY from the verified source (the
#   same corrected semantics ``V2Cache.row`` implements — the old RAW
#   ``ReadOnlyRenderCache`` output is never served as normalized input).
# * ``preflight_legacy_render_cache`` lstat-verifies EVERY commissioned
#   row's entry (exists, regular file, not a symlink, size-bounded) BEFORE
#   any measurement: incomplete coverage (missing / wrong source / stale
#   keys) is a hard ABORT — never a re-render, never a write fallback,
#   never an auto-build. Bounded preparation of a missing cache is a
#   SEPARATE decision, surfaced — not taken unilaterally.
# * ``audit_legacy_numerics_single_pass`` proves, on the commissioned
#   selection WITHOUT rendering: the stored numerics bit-match the EMA
#   vectors recomputed from the verified source (raw, source-consistent —
#   not pre-normalized, not wrong-source), the egress output bit-matches
#   ``stats.apply(stored)`` EXACTLY ONCE, and double application differs
#   (the double-normalization detector).

class WarmLegacyRenderCache:
    """STRICTLY READ-ONLY warm view over a PRE-BUILT legacy render cache.

    Duck-types as the legacy backend input of
    ``cnn_v2_training._batch_tensors`` (has ``row``, no ``batch_tensors``).
    Every served row is a validated RAW pickle entry read through
    ``ReadOnlyRenderCache`` (stable key derivation over cohort fingerprint
    + row position + decision time + target bits + spec signature), with
    the eligible-TRAIN z-score applied EXACTLY ONCE at egress. Any miss or
    invalid entry raises :class:`~market_trader.performance_probe
    .WarmCacheMissError` — the adapter NEVER renders, NEVER writes and
    NEVER auto-builds; ``counters`` make that observable in reports.
    """

    def __init__(self, inner: V2Cache, *, reader: ReadOnlyRenderCache,
                 zscore):
        self._inner = inner
        self._reader = reader
        self._zscore = zscore
        # Structurally zero: row() below has no render/write path at all.
        # Reported verbatim so a run can PROVE no re-render/no write occurred.
        self.renders = 0
        self.writes = 0

    # -- metadata delegation (cache-contract reporting / trust source) -----

    @property
    def row_count(self) -> int:
        return self._inner.row_count

    @property
    def train_count(self) -> int:
        return self._inner.train_count

    @property
    def excluded_count(self) -> int:
        return self._inner.excluded_count

    @property
    def counters(self) -> dict:
        out = dict(self._reader.counters)
        out["renders"] = self.renders
        out["writes"] = self.writes
        return out

    def numeric_zscore_stats(self):
        return self._zscore

    def train_rows(self):
        return self._inner.train_rows()

    def validation_rows(self):
        return self._inner.validation_rows()

    # -- row access: strict read + EXACTLY-ONCE normalization ---------------

    def row(self, i: int):
        """One row's MODEL-FACING input from the PRE-BUILT cache:
        ``(image_flat, numeric, target)`` with the numeric EMA vector
        train-only Z-SCORED exactly once. RAW entry missing/invalid =>
        :class:`WarmCacheMissError` (fail closed; no render, no write)."""
        image_flat, numeric, target = self._reader.get(i)
        if self._zscore is not None and numeric:
            return image_flat, self._zscore.apply(numeric), target
        return image_flat, numeric, target

    def read_raw_entry(self, i: int):
        """The VALIDATED RAW (pre-normalization) entry — the audit seam used
        by :func:`audit_legacy_numerics_single_pass` to prove the stored
        values are the source-consistent RAW producer output (never served
        as model-facing input; counted like any other strict read)."""
        return self._reader.get(i)


def preflight_legacy_render_cache(inner: V2Cache, *,
                                  max_findings: int = WARM_PREFLIGHT_REPORTED_FINDINGS) -> dict:
    """Fail-closed coverage preflight over EVERY commissioned row.

    lstat-verifies each row's derived entry path (exists, REGULAR file,
    not a symlink, size-bounded) WITHOUT deserializing or writing anything.
    Incomplete coverage — a missing entry, a wrong-source/stale-key cache,
    an oversize or irregular file — raises :class:`ProbeError` naming the
    bounded-preparation-is-a-separate-decision rule; it is never silently
    patched by re-rendering, writing or auto-building. Returns the coverage
    proof (expected/present counts, finding samples) for the report.
    """
    if inner._disk_dir is None:
        raise ProbeError("preflight requires a V2Cache bound to the "
                         "PRE-BUILT render-cache directory")
    root = Path(inner._disk_dir)
    if root.is_symlink() or not root.is_dir():
        raise ProbeError(
            f"legacy render cache MISSING or not a plain directory: {root} — "
            f"the warm contract requires a PRE-BUILT cache; bounded preparation "
            f"is a SEPARATE decision (never an automatic build / re-render)")
    findings = []
    present = 0
    expected = inner.row_count
    for i in range(expected):
        path = inner._disk_path(i)
        try:
            info = os.lstat(path)
        except OSError:
            findings.append({"index": i, "problem": "missing", "path": path})
            continue
        if stat.S_ISLNK(info.st_mode):
            findings.append({"index": i, "problem": "symlink", "path": path})
        elif not stat.S_ISREG(info.st_mode):
            findings.append({"index": i, "problem": "not-regular-file",
                             "path": path})
        elif info.st_size > WARM_MAX_ENTRY_BYTES:
            findings.append({"index": i, "problem": "oversize",
                             "path": path, "bytes": info.st_size})
        else:
            present += 1
    if findings:
        listed = findings[:max_findings]
        raise ProbeError(
            f"legacy render cache INCOMPLETE for the commissioned selection: "
            f"{len(findings)} of {expected} entries missing/invalid "
            f"(first {len(listed)}: {listed}) — failing closed: NO re-render, "
            f"NO write fallback, NO auto-build. A wrong-source/stale-key cache "
            f"looks exactly like this. Bounded preparation of a complete cache "
            f"is a SEPARATE decision (PERF-1G-S3); it is NOT taken here.")
    return {
        "cache_dir": str(root),
        "entries_expected": expected,
        "entries_present": present,
        "findings_total": 0,
        "method": ("lstat-only coverage sweep over the stable per-row key "
                   "derivation (cohort fingerprint + position + decision time "
                   "+ target bits + spec signature); no deserialization, no "
                   "writes"),
    }


def fit_legacy_train_stats(source, rows, train_count: int, spec: dict):
    """Fit the eligible-TRAIN z-score stats INDEPENDENTLY from the VERIFIED
    SOURCE (non-circular: never echoed from a cache manifest). Timed by the
    caller. Returns ``None`` for the EMA-free arm (nothing to normalize).
    Fails closed on an empty train set / degenerate feature / unsupported
    declared normalization mode (inside ``fit_numeric_zscore``)."""
    periods = tuple(int(p) for p in spec.get("ema_periods", ()))
    if not periods:
        return None
    return fit_numeric_zscore(source.candles, list(rows)[:train_count],
                              periods, spec=spec)


def open_warm_legacy_render_cache(request: Perf1gRequest, source, rows,
                                  *, train_count: int, spec: dict):
    """Open the PRE-BUILT legacy render cache STRICTLY read-only under the
    WARM measurement contract and preflight FULL coverage.

    Sequence (each step timed/separated by the caller via the returned
    proof): directory discipline -> inner key-bound V2Cache view -> full
    lstat coverage preflight (fail closed) -> eager eligible-TRAIN stats
    fit from the verified source -> strictly read-only adapter. Raises
    :class:`ProbeError`/``WarmCacheMissError`` on ANY incompleteness —
    never re-renders, never writes, never auto-builds.
    """
    t_open = time.monotonic()
    if not request.legacy_render_cache:
        raise ProbeError("open_warm_legacy_render_cache requires the warm "
                         "contract (--cache-state warm + --legacy-render-cache)")
    cache_dir = Path(request.legacy_render_cache)
    if cache_dir.is_symlink() or not cache_dir.is_dir():
        raise ProbeError(
            f"legacy render cache MISSING or not a plain directory: "
            f"{cache_dir} — the warm contract (--cache-state warm + "
            f"--legacy-render-cache) requires a PRE-BUILT cache; bounded "
            f"preparation of one is a SEPARATE decision and is never taken "
            f"unilaterally here (no re-render, no auto-build)")
    inner = V2Cache(
        rows, source.candles, spec, train_count=train_count,
        cache_dir=str(cache_dir), cache_key=_cohort_fingerprint(source.candles))
    preflight = preflight_legacy_render_cache(inner)
    open_seconds = time.monotonic() - t_open
    t_fit = time.monotonic()
    zscore = fit_legacy_train_stats(source, rows, train_count, spec)
    fit_seconds = time.monotonic() - t_fit
    reader = ReadOnlyRenderCache(inner, max_entry_bytes=WARM_MAX_ENTRY_BYTES)
    adapter = WarmLegacyRenderCache(inner, reader=reader, zscore=zscore)
    proof = {
        **preflight,
        "open_and_preflight_seconds": round(open_seconds, 6),
        "stats_fit_seconds": round(fit_seconds, 6),
        "stats_applicable": zscore is not None,
        "cohort_fingerprint": inner._cache_key,
        "spec_signature": input_signature(spec),
        "adapter": ("WarmLegacyRenderCache over ReadOnlyRenderCache: strict "
                    "read-only; RAW entries normalized EXACTLY ONCE at egress "
                    "with the source-fitted eligible-TRAIN stats"),
    }
    return adapter, inner, zscore, proof


def crossbind_legacy_stats_to_array_manifest(zscore, array_cache) -> dict:
    """Bit-exact cross-bind of the legacy egress stats against the stats
    sealed into the (independently trust-verified) array cache manifest.

    ``verify_cache_trust`` already proved the sealed stats bit-match a refit
    over the CURRENT source's eligible TRAIN rows; this binds the VERY stats
    object the legacy adapter normalizes with to that same record, catching
    any mixed-commission risk (e.g. a render cache whose keys collide while
    its source differs). Mismatch raises :class:`ProbeError` — fail closed,
    no fallback.
    """
    prov = getattr(array_cache, "manifest", {}) or {}
    sealed = (prov.get("provenance") or {}).get("numeric_normalization")
    if zscore is None:
        if sealed is not None:
            raise ProbeError(
                "crossbind: EMA-free arm but the array cache manifest seals "
                "numeric_normalization statistics — inconsistent commission; "
                "failing closed")
        return {"applicable": False,
                "reason": "EMA-free arm: nothing to normalize, nothing to bind"}
    mine = zscore.to_manifest()
    if sealed != mine:
        raise ProbeError(
            "crossbind FAILED: the eligible-TRAIN stats the legacy adapter "
            "normalizes with do NOT bit-match the stats sealed into the "
            "trust-verified array cache manifest — mixed/wrong cache or "
            "stats provenance; failing closed (no fallback)")
    return {
        "applicable": True,
        "bit_exact_match": True,
        "mode": mine["mode"],
        "statistic": mine["statistic"],
        "fit_rows": mine["fit_rows"],
        "periods": [int(entry["period"]) for entry in mine["stats"]],
    }


def _hex_values(values) -> list:
    return [float(v).hex() for v in values]


def audit_legacy_numerics_single_pass(adapter, *, source, rows, spec: dict,
                                     indices, max_examples: int = 5) -> dict:
    """Prove RAW-numerics-normalized-EXACTLY-ONCE on the given indices —
    WITHOUT rendering anything.

    Per audited index ``i`` (a position into ``rows``):

    1. SOURCE CONSISTENCY (raw): the stored pickle numerics must
       bit-match (float.hex) the EMA vector recomputed from the VERIFIED
       source candles at the row's decision time — proving the entry holds
       RAW source-consistent values, not pre-normalized data and not
       wrong-source data. Targets must bit-match the source row too.
    2. SINGLE PASS: the adapter's egress numerics must bit-match
       ``stats.apply(stored_raw)`` EXACTLY — one application from raw.
    3. DOUBLE-NORMALIZATION DETECTOR: applying the stats a SECOND time to
       the egress output must DIFFER (reported as ``identity_stats`` when
       the fitted stats happen to be an identity transform — flagged, not
       a failure).

    Image PIXELS are deliberately NOT re-verified here: pixel-level
    verification would require rendering (cold work outside the warm
    contract); entry identity is bound by the stable key derivation and
    numerics/targets by this audit. Fails closed via the ``passed``
    verdict; callers abort on ``passed is False``.
    """
    periods = tuple(int(p) for p in spec.get("ema_periods", ()))
    stats = adapter.numeric_zscore_stats()
    problems = []
    examples = []
    audited = 0
    identity_stats = False
    for i in indices:
        if not 0 <= i < len(rows):
            problems.append(f"audit index {i} out of range")
            continue
        row = rows[i]
        stored_image, stored_numeric, stored_target = \
            adapter.read_raw_entry(i)
        audited += 1
        # (1a) targets: stored bits vs verified source row bits
        if _hex_values([stored_target]) != _hex_values(
                [float(row.target_return)]):
            problems.append(
                f"audit[{i}]: stored target bits differ from the verified "
                f"source row (wrong-source/tampered entry)")
        # (1b) numerics: stored RAW values vs source-recomputed EMA vectors
        if periods:
            expected_raw = _ema_vector(source.candles, periods,
                                       row.decision_at)
            if _hex_values(stored_numeric) != _hex_values(expected_raw):
                problems.append(
                    f"audit[{i}]: stored numerics are NOT the RAW source EMA "
                    f"vector (pre-normalized or wrong-source entry)")
            # (2) single pass from raw at egress
            emitted = adapter.row(i)[1]
            if stats is not None:
                expected_once = stats.apply(expected_raw)
                if _hex_values(emitted) != _hex_values(expected_once):
                    problems.append(
                        f"audit[{i}]: egress numerics do NOT bit-match "
                        f"stats.apply(stored_raw) EXACTLY ONCE (normalization "
                        f"missing, doubled or altered)")
                if stats is not None:
                    twice = stats.apply(expected_once)
                    if _hex_values(twice) == _hex_values(expected_once):
                        identity_stats = True
                    elif _hex_values(emitted) == _hex_values(twice):
                        problems.append(
                            f"audit[{i}]: egress numerics match the DOUBLE "
                            f"application of the stats — double-normalized")
        if len(examples) < max_examples:
            examples.append({"index": i,
                             "numeric_dim": len(stored_numeric),
                             "image_len": len(stored_image)})
    return {
        "audited_rows": audited,
        "requested_rows": len(list(indices)),
        "source_consistency_checked": True,
        "single_pass_checked": bool(periods and stats is not None),
        "double_normalization_detector_active": bool(stats is not None),
        "identity_stats_flagged": identity_stats,
        "image_pixels_reverified": False,
        "image_pixel_note": ("pixel-level re-verification would require "
                             "rendering (cold work); warm contract binds "
                             "entries via the stable key derivation and "
                             "audits numerics/targets against the source"),
        "examples": examples,
        "problems": problems,
        "passed": not problems,
    }


def compare_warm_batch_pair(legacy_batch, array_batch) -> dict:
    """BIT-EXACT comparison of one legacy-vs-array batch pair (images,
    numerics, targets + raw target bits). EXACTNESS is the contract — there
    is deliberately NO tolerance knob here (the adapter check proves
    identical inputs, not approximate ones)."""
    li, ln, lt, lraw = legacy_batch
    ai, an, at, araw = array_batch
    problems = []
    slots = (("images", li, ai), ("numerics", ln, an), ("targets", lt, at))
    bitwise = {}
    for name, left, right in slots:
        if (left is None) != (right is None):
            problems.append(f"presence differs across backends: {name}")
            bitwise[name] = None
            continue
        if left is None:
            bitwise[name] = None
            continue
        lc = left.detach().cpu()
        rc = right.detach().cpu()
        same_shape = tuple(lc.shape) == tuple(rc.shape) and lc.dtype == rc.dtype
        equal = bool(same_shape
                     and lc.contiguous().numpy().tobytes()
                     == rc.contiguous().numpy().tobytes())
        bitwise[name] = equal
        if not equal:
            err = _max_abs_err(left, right)
            problems.append(f"{name} batch is NOT bit-identical across the "
                            f"warm paths (max abs error {err})")
    lraw_hex = _hex_values(lraw or [])
    araw_hex = _hex_values(araw or [])
    raw_equal = lraw_hex == araw_hex
    if not raw_equal:
        problems.append("raw target label bits differ across the warm paths")
    return {
        "bitwise_identical_by_slot": bitwise,
        "raw_target_bits_identical": raw_equal,
        "bit_identical": not problems,
        "problems": problems,
    }


# ---------------------------------------------------------------------------
# PERF-1G-S3 — SMALL commissioned selection adapter check (BEFORE any epoch)
# ---------------------------------------------------------------------------
# Mechanism for the Parent's real-GPU pre-H check: verifies BOTH warm cache
# adapters deliver BIT-IDENTICAL inputs on a small deterministic selection
# (train batches + a short validation slice INCLUDING a partial last batch),
# audits single-pass normalization against the verified source, and proves
# the legacy side consumed the PRE-BUILT render cache (counters: hits > 0,
# misses == 0, renders == 0, writes == 0). NO training steps, NO model fit,
# NO epoch, NO cache build — and it FAILS CLOSED on any miss/invalid entry
# or any non-bitwise difference.

def _adapter_check_selection(eligible_train, eligible_val, batch_size):
    """Deterministic SMALL selection: evenly distributed train positions
    (bounded) + a short validation slice whose LAST chunk is PARTIAL. Pure
    function of the eligible row counts (same rule family as the probe's
    fixed selections)."""
    k_train = min(len(eligible_train),
                  max(batch_size, 2 * batch_size),
                  ADAPTER_CHECK_MAX_TRAIN_ROWS)
    k_train = min(k_train, len(eligible_train))
    if k_train < 1:
        raise ProbeError("adapter check: no eligible train rows")
    train_positions = _even_positions(len(eligible_train), k_train)
    # Validation slice: batch_size + 1 rows when possible => chunks
    # [batch_size, 1] => the PARTIAL last batch is explicit evidence.
    k_val = min(len(eligible_val), batch_size + 1,
                ADAPTER_CHECK_MAX_VALIDATION_ROWS)
    if k_val < 2:
        raise ProbeError(
            f"adapter check: need >= 2 eligible validation rows for a "
            f"PARTIAL-last-batch slice, only {len(eligible_val)} exist")
    val_relative = _even_positions(len(eligible_val), k_val)
    offset = len(eligible_train)
    val_positions = [offset + j for j in val_relative]
    train_chunks = [list(c) for c in _chunk_indices(train_positions,
                                                    batch_size)]
    val_chunks = [list(c) for c in _chunk_indices(val_positions, batch_size)]
    if not val_chunks or len(val_chunks[-1]) >= batch_size:
        raise ProbeError(
            "adapter check: validation slice did NOT produce a PARTIAL last "
            "batch; refusing to run without the contract requirement")
    return {
        "train_positions": train_positions,
        "validation_positions": val_positions,
        "train_chunk_sizes": [len(c) for c in train_chunks],
        "validation_chunk_sizes": [len(c) for c in val_chunks],
        "partial_last_validation_batch": True,
        "selection_rule": ("even-floor distribution over the eligible rows "
                           "(endpoints included, no duplicates); validation "
                           "slice = batch_size+1 rows => explicit PARTIAL "
                           "last batch; BOUNDED small selection"),
    }


def init_adapter_check_report(request: Perf1gRequest) -> dict:
    spec = ARMS[request.arm]
    return {
        "format": ADAPTER_CHECK_REPORT_FORMAT,
        "package": "PERF-1G-S3",
        "status": "pending",
        "exit_code": None,
        "reason": None,
        "started_utc": _utc_now(),
        "finished_utc": None,
        "kind": ("small commissioned selection cache-adapter check — runs "
                 "BEFORE any full epoch; NOT an epoch comparison"),
        "runs_training_steps": False,
        "fits_model": False,
        "builds_cache": False,
        "is_full_epoch_or_h": False,
        "provenance": {
            "git": _git_state(),
            "arm": request.arm,
            "spec_signature": input_signature(spec),
            "seed": request.seed,
            "source_identities": None,
            "array_cache_identity": None,
            "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device_requested": request.device,
            "device_resolved": None,
            "threads": torch.get_num_threads(),
            "platform": platform.platform(),
            # PERF-1G-S3 seal repair: seal_adapter_check_report subscripts
            # this key (same name as gpu_evidence.torch_cuda_available and
            # the main probe path's environment capture). Its absence made
            # sealing raise an unhandled KeyError AFTER the check body had
            # computed status/exit/reason — the child died before writing a
            # sealed report. Captured here so the seal always finds it.
            "torch_cuda_available": bool(torch.cuda.is_available()),
        },
        "measurement_contract": {
            "cache_state": request.cache_state,
            "legacy_input": ("PRE-BUILT render cache, strictly read-only "
                             "(WarmLegacyRenderCache); RAW entries "
                             "normalized EXACTLY ONCE at egress with the "
                             "source-fitted eligible-TRAIN stats"),
            "array_input": ("verified NORMALIZED memmap cache "
                            "(open_array_cache + NON-CIRCULAR "
                            "verify_cache_trust)"),
            "application_warm_vs_os_file_cache": (
                "'warm' here means the APPLICATION-level caches (render "
                "pickle entries / array memmaps) are pre-built and consumed "
                "read-only. It does NOT claim anything about the operating "
                "system's file/page cache, whose state is uncontrolled here "
                "and is neither cleared nor measured. NO system-wide cache "
                "clearing was performed."),
            "system_wide_cache_clearing_performed": False,
            "warmup_policy": ("input-only comparison: no model/optimizer "
                              "exists, therefore NO warmup steps are "
                              "executed or needed; stated explicitly"),
            "measurement_order": [
                "source verification + eligibility recount",
                "legacy render-cache open + FULL coverage preflight",
                "eligible-TRAIN stats fit (independent, from source)",
                "array cache open + NON-CIRCULAR trust verification",
                "stats cross-bind legacy <-> array manifest (bit-exact)",
                "single-pass normalization audit (no rendering)",
                "bit-exact batch comparisons (incl. PARTIAL last batch)",
                "finalization + report write",
            ],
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
                            "violation stops the check with a NON-ZERO exit"),
        },
        "setup_phases": {},
        "selection": None,
        "normalization_audit": None,
        "batch_comparisons": [],
        "legacy_cache_counters": None,
        "gpu_evidence": {
            "requested_device": request.device,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "collected": False,
            "collection_status": "never_attempted",
            "collection_error": None,
            "note": ("an absent/skipped GPU measurement is never a "
                     "zero-second success; skipped is NOT GPU proof"),
        },
        "resources": {"peak_rss_mib": None, "output_bytes": None},
        "totals": {
            "setup_total_seconds": None,
            "comparison_total_seconds": None,
            "finalization_seconds": None,
            "total_job_wall_seconds": None,
            "separation_note": ("setup/trust/stats/cache-check time, the "
                                "warm comparisons and finalization are "
                                "reported SEPARATELY; the TOTAL job wall "
                                "time is additionally reported explicitly"),
        },
    }


def seal_adapter_check_report(report: dict, *, status: str, exit_code: int,
                              reason, t_start: float) -> dict:
    """Seal the adapter-check report with consistent status/exit code; a
    cuda request can ONLY be sealed 'completed' with GENUINE collected GPU
    evidence (mirrors seal_probe_report discipline; never exit 0 at a
    non-completed status)."""
    if status not in ("completed", "aborted", "failed", "skipped"):
        raise ProbeError(f"seal_adapter_check_report: unknown status "
                         f"{status!r}")
    report["resources"]["peak_rss_mib"] = round(_current_rss_mib(), 1)
    if report["environment"]["device_requested"] == "cuda":
        evidence = report["gpu_evidence"]
        problems = validate_gpu_evidence(evidence)
        # Defensive read (PERF-1G-S3 seal repair): a MISSING/None flag is
        # treated as cuda-unavailable, so a 'collected' claim without a
        # proven environment flag still FAILS CLOSED (downgrade + documented
        # non-zero code) instead of raising KeyError or passing as success.
        if evidence.get("collected") and \
                not report["environment"].get("torch_cuda_available"):
            problems.append("evidence claims real collection but this "
                            "process reports cuda_available=False")
        evidence["problems"] = problems
        measured_ok = bool(evidence.get("collected")) and not problems
        if not measured_ok:
            if status == "completed":
                status = "failed"
            note = ("gpu measurement lacks genuine collected evidence "
                    f"(problems: {'; '.join(problems) or 'not collected'})")
            reason = f"{reason}; {note}" if reason else note
            if exit_code == 0 or exit_code < 0:
                exit_code = EXIT_CODE_MISSING_GPU_EVIDENCE
    report["status"] = status
    report["exit_code"] = int(exit_code)
    report["reason"] = reason
    report["finished_utc"] = _utc_now()
    report["totals"]["total_job_wall_seconds"] = round(
        time.monotonic() - t_start, 6)
    return report


def _write_adapter_check_report(report: dict, output_dir: Path,
                                request: Perf1gRequest):
    """Atomic publish into the NEW private output dir under its OWN
    versioned file name; NEVER overwrites historical reports; enforces the
    output-byte cap fail-closed (compact notice fallback, then refusal)."""
    path = output_dir / ADAPTER_CHECK_REPORT_FILE
    if path.exists():
        raise OSError(f"refusing to overwrite an existing adapter-check "
                      f"report: {path}")
    text = json.dumps(report, indent=2, sort_keys=True, default=str) + "\n"
    size = len(text.encode("utf-8"))
    if size > request.max_output_bytes:
        report["status"] = "aborted"
        report["exit_code"] = EXIT_STOPPED
        report["reason"] = (f"adapter-check output grew past the cap: {size} "
                            f"bytes > {request.max_output_bytes} bytes")
        report["caps"]["hits"].append({
            "cap": "max_output_bytes", "phase": "report_write",
            "observed": size, "limit": request.max_output_bytes})
        text = json.dumps(report, indent=2, sort_keys=True, default=str)
        if len(text.encode("utf-8")) > request.max_output_bytes:
            text = json.dumps({
                "format": ADAPTER_CHECK_REPORT_FORMAT,
                "status": report["status"],
                "exit_code": report["exit_code"],
                "reason": report["reason"],
            }, indent=2, sort_keys=True) + "\n"
            if len(text.encode("utf-8")) > request.max_output_bytes:
                report["reason"] += "; even a compact notice exceeds the cap"
                report["resources"]["output_bytes"] = 0
                return report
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


def run_cache_adapter_check(request: Perf1gRequest, *,
                            source_provider=None,
                            array_cache_provider=None) -> dict:
    """Execute the SMALL commissioned selection adapter check and write its
    OWN versioned report into the request's NEW private output directory.

    Providers allow synthetic verification without real data. Returns the
    sealed report. Every failure mode (missing/incomplete render cache,
    wrong-source entries, trust failure, audit failure, any non-bitwise
    batch difference, cap violation) is DOCUMENTED with status/reason/exit
    code — never retried, never a silent fallback, never exit 0 at a
    non-completed status.
    """
    report = init_adapter_check_report(request)
    t_start = time.monotonic()
    exit_code = EXIT_TECHNICAL_FAILURE
    status = "failed"
    reason = None
    watcher = None
    device = None
    output_dir = Path(request.output_dir)
    output_ready = False
    warm_adapter = None
    try:
        if output_dir.exists() and (not output_dir.is_dir()
                                    or any(output_dir.iterdir())):
            raise ProbeError("output dir must be NEW and empty (private): "
                             f"{output_dir}")
        output_ready = True
        # -- warm-contract guard: refuse to proceed WITHOUT the contract ---
        if request.cache_state != "warm" or not request.legacy_render_cache:
            raise ProbeError(
                "adapter check REFUSES to proceed without the explicit warm "
                "measurement contract (--cache-state warm + "
                "--legacy-render-cache <dir>)")
        device = resolve_device(request.device)
        report["environment"]["device_resolved"] = str(device)
        if device.type == "cuda" and torch.cuda.is_available():
            reset_gpu_peak_baseline(device)
        watcher = CapWatcher(request, t_start)
        spec = ARMS[request.arm]
        phases = report["setup_phases"]

        # ---- SETUP: source verification + eligibility ---------------------
        t0 = time.monotonic()
        source = source_provider() if source_provider else \
            _load_default_source(request)
        report["provenance"]["source_identities"] = source.identities
        if source.spec_signature != input_signature(spec):
            raise ProbeError("source spec signature disagrees with the arm "
                             "spec")
        phases["source_verification_and_hashes"] = {
            "seconds": time.monotonic() - t0,
            "method": "verified source-run load (artifact identities + "
                      "sha256) or injected synthetic provider",
        }
        t0 = time.monotonic()
        min_history = max(request.min_history,
                          max((int(p) for p in
                               spec.get("ema_periods", ())), default=0))
        eligible_train, eligible_val = _eligible_rows(source, min_history)
        rows = eligible_train + eligible_val
        phases["eligibility_recount"] = {
            "seconds": time.monotonic() - t0,
            "eligible_train": len(eligible_train),
            "eligible_validation": len(eligible_val),
            "min_history": min_history,
        }

        # ---- SETUP: legacy render cache open + FULL preflight + stats -----
        t0 = time.monotonic()
        warm_adapter, _inner, zscore, warm_proof = \
            open_warm_legacy_render_cache(request, source, rows,
                                          train_count=len(eligible_train),
                                          spec=spec)
        phases["legacy_render_cache_open_preflight_and_stats_fit"] = {
            **warm_proof,
            "seconds": time.monotonic() - t0,
        }

        # ---- SETUP: array cache open + NON-CIRCULAR trust ------------------
        t0 = time.monotonic()
        array_cache = array_cache_provider() if array_cache_provider \
            is not None else open_verified_array_cache(request)
        trust = verify_cache_trust(array_cache, _inner, spec,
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
            "trust_checks": trust.get("checks"),
        }

        # ---- SETUP: bit-exact stats cross-bind -----------------------------
        t0 = time.monotonic()
        crossbind = crossbind_legacy_stats_to_array_manifest(zscore,
                                                             array_cache)
        phases["stats_crossbind_legacy_to_array_manifest"] = {
            "seconds": time.monotonic() - t0, **crossbind,
        }
        watcher.check("setup")

        # ---- Selection (deterministic, BEFORE any comparison) --------------
        selection = _adapter_check_selection(eligible_train, eligible_val,
                                             request.batch_size)
        report["selection"] = selection

        # ---- Single-pass normalization audit (NO rendering) ----------------
        t0 = time.monotonic()
        audit_indices = sorted(set(selection["train_positions"])
                               | set(selection["validation_positions"]))
        audit = audit_legacy_numerics_single_pass(
            warm_adapter, source=source, rows=rows, spec=spec,
            indices=audit_indices)
        phases["normalization_audit_single_pass"] = {
            "seconds": time.monotonic() - t0,
            "audited_rows": audit["audited_rows"],
            "passed": audit["passed"],
        }
        report["normalization_audit"] = audit
        if not audit["passed"]:
            raise ProbeError(
                "adapter check: single-pass normalization/source audit "
                f"FAILED: {'; '.join(audit['problems'])}")

        # ---- Bit-exact batch comparisons (incl. PARTIAL last batch) --------
        t_compare = time.monotonic()
        timed_operations = 0
        device_strings = []
        comparison_tensors = []
        chunks = [("train", c) for c in
                  [list(cc) for cc in _chunk_indices(
                      selection["train_positions"], request.batch_size)]]
        chunks += [("validation", c) for c in
                   [list(cc) for cc in _chunk_indices(
                       selection["validation_positions"],
                       request.batch_size)]]
        for split, idxs in chunks:
            with SpanTimer(device) as timer:
                legacy_batch = _batch_tensors(
                    warm_adapter, idxs, spec, with_raw_targets=True,
                    device=device, backend=INPUT_BACKEND_LEGACY)
            timed_operations += 1
            with SpanTimer(device) as timer:
                array_batch = _batch_tensors(
                    array_cache, idxs, spec, with_raw_targets=True,
                    device=device, backend=INPUT_BACKEND_ARRAY)
            timed_operations += 1
            comparison = compare_warm_batch_pair(legacy_batch, array_batch)
            comparison.update({"split": split, "rows": len(idxs),
                               "partial_last_batch":
                                   bool(split == "validation"
                                        and len(idxs) < request.batch_size),
                               "seconds": timer.seconds,
                               "timing_method": timer.timing_method})
            report["batch_comparisons"].append(comparison)
            for tensor in list(legacy_batch[:3]) + list(array_batch[:3]):
                if tensor is not None:
                    comparison_tensors.append(tensor)
                    device_strings.append(str(tensor.device))
            sync_device(device)
            watcher.check(f"compare:{split}")
            watcher.check_vram(f"compare:{split}", device)
        report["totals"]["comparison_total_seconds"] = round(
            time.monotonic() - t_compare, 6)
        all_bit_identical = all(
            c["bit_identical"] for c in report["batch_comparisons"])
        if not all_bit_identical:
            problems = [p for c in report["batch_comparisons"]
                        for p in c["problems"]]
            raise ProbeStopGate(
                ["adapter check: warm paths are NOT bit-identical on the "
                 "commissioned selection: " + "; ".join(problems)])

        # ---- Legacy cache consumption PROOF (counters) ---------------------
        report["legacy_cache_counters"] = warm_adapter.counters
        counters = report["legacy_cache_counters"]
        if counters["misses"] != 0 or counters["renders"] != 0 \
                or counters["writes"] != 0 or counters["hits"] < 1:
            raise ProbeStopGate(
                [f"adapter check: legacy cache counters violate the warm "
                 f"contract (hits={counters['hits']}, "
                 f"misses={counters['misses']}, "
                 f"renders={counters['renders']}, "
                 f"writes={counters['writes']})"])

        # ---- GPU evidence from the REAL tensors this check produced --------
        if device.type == "cuda":
            try:
                evidence = collect_gpu_evidence(
                    device, tensors=comparison_tensors,
                    device_strings=device_strings,
                    timed_operations=timed_operations)
            except Exception as exc:
                report["gpu_evidence"]["collection_status"] = \
                    "collection_failed"
                report["gpu_evidence"]["collection_error"] = \
                    f"{type(exc).__name__}: {exc}"
            else:
                report["gpu_evidence"]["collections"] = [evidence]
                report["gpu_evidence"].update(evidence)
                report["gpu_evidence"]["collected"] = True
                report["gpu_evidence"]["collection_status"] = "collected"
                report["gpu_evidence"]["problems"] = \
                    validate_gpu_evidence(report["gpu_evidence"])

        report["setup_phases"] = phases
        report["totals"]["setup_total_seconds"] = round(
            sum(float(p.get("seconds", 0.0))
                for p in phases.values()), 6)
        status, exit_code = "completed", EXIT_COMPLETED
    except ProbeCapExceeded as exc:
        status, exit_code = "aborted", EXIT_STOPPED
        reason = str(exc)
        if watcher is not None:
            report["caps"]["hits"].extend(watcher.hits)
    except ProbeStopGate as exc:
        status, exit_code = "failed", EXIT_STOPPED
        reason = f"stopped at gate: {exc}"
    except ProbeError as exc:
        status, exit_code = "failed", EXIT_VALIDATION
        reason = str(exc)
    except (ArrayCacheError, WarmCacheMissError, ValueError) as exc:
        status, exit_code = "failed", EXIT_VALIDATION
        reason = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # documented technical failure, never retried
        status, exit_code = "failed", EXIT_TECHNICAL_FAILURE
        reason = f"{type(exc).__name__}: {exc}"
    if warm_adapter is not None and report["legacy_cache_counters"] is None:
        report["legacy_cache_counters"] = warm_adapter.counters
    # Timing separation even on failure paths: setup phases (source /
    # eligibility / cache-open+preflight / stats / trust / crossbind /
    # audit) vs the comparison span vs finalization; the TOTAL job wall
    # time is reported additionally and explicitly by the seal below.
    real_phases = {k: v for k, v in report["setup_phases"].items()
                   if isinstance(v, dict)}
    if real_phases:
        report["totals"]["setup_total_seconds"] = round(
            sum(float(p.get("seconds", 0.0)) for p in real_phases.values()),
            6)
    t_finalize = time.monotonic()
    seal_adapter_check_report(report, status=status, exit_code=exit_code,
                              reason=reason, t_start=t_start)
    report["totals"]["finalization_seconds"] = round(
        time.monotonic() - t_finalize, 6)
    if output_ready:
        try:
            _write_adapter_check_report(report, output_dir, request)
        except OSError as exc:
            report["reason"] = (f"{report['reason']}; report write failed: "
                                f"{exc}")
    return report


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------

def _run_stage1(request, spec, device, common, legacy_cache, array_cache,
                indices, stage1_section, executed_records=None):
    """ONE real training step PER backend, with G-R1 serialization discipline.

    Every backend's PUBLIC record is published PROGRESSIVELY into
    ``stage1_section`` (which lives inside the private report) as the steps
    execute, and the parity comparison is written into the SAME section
    BEFORE any gate decision is made. This function therefore NEVER raises
    on a parity/device problem: it RECORDS the problems into the section and
    returns them, so the caller can (a) secure real GPU evidence from the
    work that already ran and (b) only THEN decide the gate. An abort after
    one backend or mid-operation leaves exactly the executed sub-steps in
    the report — honestly marked, never a false success.

    Returns ``(records, parity, problems)``; ``parity`` is None when a
    device problem stopped the run before the comparison could run.
    """
    records = {}
    for backend, cache in ((INPUT_BACKEND_LEGACY, legacy_cache),
                           (INPUT_BACKEND_ARRAY, array_cache)):
        live = stage1_section["backends"][backend]
        try:
            rec = _measure_single_step(
                cache, backend, indices, spec, device, common,
                request.warmup_steps, live=live)
        except Exception as exc:
            # G-R1: mark WHY/HOW FAR this backend got before the error
            # surfaces; an exception outside the timed spans leaves the
            # live record at 'started'/'not_started' — say so honestly.
            if live.get("completion") in (None, "not_started", "started"):
                live["completion"] = "failed"
            live.setdefault("error", f"{type(exc).__name__}: {exc}")
            raise
        records[backend] = rec
        if executed_records is not None:
            # Keep a reference EVEN IF a later backend fails mid-operation,
            # so error finalization can still collect proofs from real work.
            executed_records[backend] = rec
        stage1_section["completed_backends"].append(backend)
        problems = _device_problems(device.type, rec["devices"])
        if problems:
            stage1_section["problems"].extend(problems)
            return records, None, problems
    parity = compare_stage1(records[INPUT_BACKEND_LEGACY],
                            records[INPUT_BACKEND_ARRAY],
                            request.parity_tolerance)
    # Serialize the parity comparison INTO the report BEFORE the gate:
    stage1_section["parity"] = parity
    if not parity["passed"]:
        stage1_section["problems"].extend(parity["problems"])
        return records, parity, stage1_section["problems"]
    return records, parity, []


def _new_stage1_section() -> dict:
    """The Stage-1 report section, created BEFORE any measurement so every
    abort path has somewhere honest to put what DID execute (G-R1)."""
    return {
        "started_utc": _utc_now(),
        "executed": False,
        "backends": {
            INPUT_BACKEND_LEGACY: {"backend": INPUT_BACKEND_LEGACY,
                                   "completion": "not_started"},
            INPUT_BACKEND_ARRAY: {"backend": INPUT_BACKEND_ARRAY,
                                  "completion": "not_started"},
        },
        "completed_backends": [],
        "parity": None,
        "problems": [],
        "projection": None,
        "scope_feasibility": None,
        "gate": {"passed": None, "stage2_allowed": None},
        "phase_seconds": None,
    }


def _document_collection_error(geo: dict, cause: str) -> None:
    """Record a GENUINE GPU-evidence collection failure WITH its cause.
    Existing successful proofs are never downgraded or discarded; the
    error list keeps every attempt's cause visible."""
    errors = geo.setdefault("collection_errors", [])
    if cause not in errors:
        errors.append(cause)
    if not geo.get("collected"):
        geo["collection_status"] = "collection_failed"
        geo["collection_error"] = cause


def _record_gpu_evidence_collection(report, device, executed_records, *,
                                    phase: str) -> None:
    """G-R1: collect REAL GPU evidence from work that ALREADY RAN.

    Uses the models/tensors of the EXECUTED measurement records themselves
    (``_model`` / ``_batch`` retained by ``_measure_single_step``) — never a
    newly constructed unused model, and never gated behind a successful
    Stage 2. A genuine collection error is DOCUMENTED with its cause
    (``collection_status='collection_failed'``) instead of being silently
    skipped, and earlier collections are preserved. Called from the error
    finalization path too: it triggers NO further fits and preserves
    whatever proofs already exist.
    """
    geo = report["gpu_evidence"]
    if device.type != "cuda":
        if geo.get("collection_status") != "not_applicable_cpu_request":
            geo["collection_status"] = "not_applicable_cpu_request"
            geo["note"] = (geo.get("note") or "") + (
                " (cpu request: no GPU evidence is applicable; none "
                "fabricated)")
        return
    if not torch.cuda.is_available():
        cause = ("torch.cuda.is_available() was False at collection time "
                 f"(phase={phase})")
        _document_collection_error(geo, cause)
        return
    try:
        models = [r.get("_model") for r in executed_records
                  if r.get("_model") is not None]
        tensors = []
        device_strings = []
        for r in executed_records:
            batch = r.get("_batch")
            if batch is not None:
                for tensor in batch[:3]:
                    if tensor is not None:
                        tensors.append(tensor)
                        device_strings.append(str(tensor.device))
            devs = r.get("devices") or {}
            for key in ("model", "batch_images", "batch_numerics",
                        "batch_targets"):
                if devs.get(key):
                    device_strings.append(devs[key])
        timed_ops = sum(int(r.get("event_timed_spans", 0))
                        for r in executed_records)
        evidence = collect_gpu_evidence(
            device,
            model=models[-1] if models else None,
            tensors=tensors,
            device_strings=device_strings,
            timed_operations=timed_ops)
    except Exception as exc:  # documented cause; NEVER masks the primary
        _document_collection_error(
            geo, f"phase={phase}: {type(exc).__name__}: {exc}")
        return
    evidence["collected_from_phase"] = phase
    evidence["evidence_source"] = (
        "models/tensors of the ALREADY-EXECUTED measurement records "
        "(not a newly constructed unused model; not gated behind Stage 2)")
    geo.setdefault("collections", []).append(evidence)
    if not geo.get("collected"):
        for key, value in evidence.items():
            geo[key] = value
        geo["collected"] = True
        geo["collection_status"] = "collected"
        geo["collection_error"] = None
    problems = validate_gpu_evidence(geo)
    geo["problems"] = problems
    if not problems:
        report["resources"]["gpu_measurement"] = "measured"
        report["resources"]["gpu_peak_mib"] = \
            geo.get("peak_allocated_mib")


def _run_validation_pass(model, cache, backend: str, spec: dict,
                         device: torch.device, val_indices: list,
                         batch_size: int) -> dict:
    """SHORT fixed validation pass in fixed-order mini-batches (sum-of-
    squares accumulation mirroring ``cnn_v2_training._mse_over``), measured
    SEPARATELY from training. Chunk sizes are recorded so the PARTIAL
    (uneven) last batch is explicit evidence."""
    chunks = [list(c) for c in _chunk_indices(val_indices, batch_size)]
    squared_sum = 0.0
    with SpanTimer(device) as timer:
        with torch.no_grad():
            for idxs in chunks:
                x, numeric, y, _ = _batch_tensors(cache, idxs, spec,
                                                  device=device,
                                                  backend=backend)
                squared_sum += float(((model(x, numeric) - y) ** 2).sum())
    mse = squared_sum / len(val_indices)
    if not math.isfinite(mse):
        raise ProbeStopGate([f"sanity: {backend} validation MSE is not "
                             f"finite ({mse})"])
    return {
        "rows": len(val_indices),
        "chunk_sizes": [len(c) for c in chunks],
        "partial_last_batch": bool(chunks and len(chunks[-1]) < batch_size),
        "validation_mse": mse,
        "seconds": timer.seconds,
        "timing_method": timer.timing_method,
        "measured_separately_from_training": True,
    }


def _run_stage2(request, spec, device, common, caches, train_chunks,
                val_indices, batch_size):
    records = {}
    for backend, cache in caches:
        model, optimizer = common.fresh_model_and_optimizer()
        _restore_rng_state(common.rng_states, device)
        loss_fn = torch.nn.MSELoss()
        steps = []
        batch = None  # last executed batch (evidence source; G-R1)
        for step_no, idxs in enumerate(train_chunks):
            with SpanTimer(device) as total_timer:
                with SpanTimer(device) as input_timer:
                    batch = _batch_tensors(cache, idxs, spec,
                                           device=device, backend=backend)
                with SpanTimer(device) as forward_timer:
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_fn(model(batch[0], batch[1]), batch[2])
                with SpanTimer(device) as backward_timer:
                    loss.backward()
                with SpanTimer(device) as optimizer_timer:
                    optimizer.step()
            steps.append({
                "step": step_no,
                "rows": len(idxs),
                "input_assembly_seconds": input_timer.seconds,
                "forward_seconds": forward_timer.seconds,
                "backward_seconds": backward_timer.seconds,
                "optimizer_seconds": optimizer_timer.seconds,
                "total_seconds": total_timer.seconds,
                "loss": float(loss.detach()),
            })
        post_state = {k: v.detach() for k, v in model.state_dict().items()}
        delta = {k: (post_state[k] - common.saved_state[k]).detach()
                 for k in post_state}
        validation = _run_validation_pass(model, cache, backend, spec,
                                          device, val_indices, batch_size)
        records[backend] = {
            "backend": backend,
            "initial_state_checksum": common.initial_checksum,
            "steps": steps,
            "final_weight_delta_checksum": _tensor_map_checksum(delta),
            "validation": validation,
            "event_timed_spans": len(steps) * 5 + 1,
            "_delta": delta,
            # G-R1: retain the EXECUTED model + last batch so GPU-evidence
            # collection can prove THIS work ran (never a fresh unused
            # model); internal keys never enter the JSON report.
            "_model": model,
            "_batch": batch,
        }
    # Cross-backend parity after the fixed step sequence + validation:
    problems = []
    delta_errors = {}
    for key in sorted(set(records[INPUT_BACKEND_LEGACY]["_delta"])
                      | set(records[INPUT_BACKEND_ARRAY]["_delta"])):
        ld = records[INPUT_BACKEND_LEGACY]["_delta"].get(key)
        ad = records[INPUT_BACKEND_ARRAY]["_delta"].get(key)
        if ld is None or ad is None:
            problems.append(f"parity(stage2): weight parameter {key!r} "
                            "missing on one backend")
            continue
        err = _max_abs_err(ld, ad)
        delta_errors[key] = err
        if not (err <= request.parity_tolerance):
            problems.append(f"parity(stage2): weight delta {key!r} max abs "
                            f"error {err} exceeds the fixed tolerance "
                            f"{request.parity_tolerance}")
    v_l = records[INPUT_BACKEND_LEGACY]["validation"]["validation_mse"]
    v_a = records[INPUT_BACKEND_ARRAY]["validation"]["validation_mse"]
    mse_err = abs(v_l - v_a)
    if not (mse_err <= request.parity_tolerance):
        problems.append(f"parity(stage2): validation MSE differs by "
                        f"{mse_err} (> fixed tolerance "
                        f"{request.parity_tolerance})")
    parity = {
        "tolerance": request.parity_tolerance,
        "weight_delta_max_abs_error_by_parameter": delta_errors,
        "weight_delta_max_abs_error": (max(delta_errors.values())
                                       if delta_errors else 0.0),
        "validation_mse_legacy": v_l,
        "validation_mse_array": v_a,
        "validation_mse_abs_diff": mse_err,
        "passed": not problems,
        "problems": problems,
    }
    if problems:
        raise ProbeStopGate(problems)
    return records, parity


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def init_report(request: Perf1gRequest) -> dict:
    spec = ARMS[request.arm]
    warm = request.cache_state == "warm"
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
            "spec_signature": input_signature(spec),
            "seed": request.seed,
            "source_identities": None,
            "array_cache_identity": None,
            "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
            "parity_tolerance": request.parity_tolerance,
            "selection_rule": ("even-floor distribution over the eligible "
                               "TRAIN rows ordered by decision time, "
                               "endpoints included, no duplicates; Stage-2 "
                               "train steps follow the trainer's sequential "
                               "mini-batch order from row 0"),
        },
        "measurement_contract": {
            "package": "PERF-1G-S3",
            "cache_state": request.cache_state,
            "legacy_input": ("PRE-BUILT render cache consumed STRICTLY "
                             "read-only (WarmLegacyRenderCache); RAW entries "
                             "normalized EXACTLY ONCE at egress with the "
                             "source-fitted eligible-TRAIN stats"
                             if warm else
                             "UNCACHED lazy V2Cache re-render path "
                             "(historical diagnostic mode; cache_dir=None)"),
            "array_input": ("verified NORMALIZED memmap cache "
                            "(open_array_cache + NON-CIRCULAR "
                            "verify_cache_trust)"),
            "is_h_budget_basis": False,
            "h_budget_note": (
                "The ~2362 s / 39-min legacy figure from earlier G reports "
                "was a SINGLE-STEP EXTRAPOLATION OF THE UNCACHED PATH — NOT "
                "a measured epoch, NOT a warm-legacy prediction, and it MUST "
                "NOT become PERF-1H's budget basis or speedup denominator. "
                "PERF-1H's primary comparison is WARM-Legacy vs WARM-Array "
                "under the same current train-only z-score semantics; its "
                "budget must be derived from the appropriate warm path."
                if not warm else
                "This run measures the WARM contract explicitly; any "
                "epoch-level projection below stays a clearly-labelled "
                "NON-ABORT diagnostic and only PERF-1H's own commissioned "
                "budget may use it."),
            "application_warm_vs_os_file_cache": (
                "'warm' denotes the APPLICATION-level caches (pre-built "
                "render pickle entries / array memmaps) consumed read-only. "
                "It says NOTHING about the operating system's file/page "
                "cache, whose state is uncontrolled here. NO system-wide "
                "cache clearing was performed."),
            "system_wide_cache_clearing_performed": False,
            "warmup_policy": ("warmup ONLY on disposable model/optimizer "
                              "copies; never enters the comparison state"),
            "measurement_order": [
                "setup: source verification, eligibility, cache opens/preflight, trust, stats",
                "stage 1: one real training step per backend + parity gate",
                "outstanding-scope feasibility gate",
                "stage 2: <=4 fixed steps per backend + short validation pass (incl. PARTIAL last batch)",
                "GPU evidence + finalization + report write",
            ],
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
            "enforcement": ("checked fail-closed at every measurement "
                            "boundary (setup / after each stage / before "
                            "the report write); ANY violation stops the "
                            "probe with a NON-ZERO exit — the probe never "
                            "continues past a violation; wall/RSS are also "
                            "hard-enforced by the supervised child process"),
        },
        "setup": {"phases": {}, "total_seconds": None},
        "stage1": None,
        "stage2": None,
        "execution": {
            # G-R1: honest stage/evidence accounting, kept SEPARATE from the
            # parity error itself so a report can state all three at once.
            "stages_reached": [],
            "stages_not_reached": [],
            "primary_error": None,
            "partially_executed": False,
            "supervisor_abort": False,
            "note": ("which stages were reached vs not reached, whether the "
                     "primary error was a parity violation (or something "
                     "else), and whether GPU-evidence collection FAILED vs "
                     "was NEVER ATTEMPTED are reported separately; a "
                     "partial execution is never marked as a success"),
        },
        "resources": {
            "peak_rss_mib": None,
            "gpu_peak_mib": None,
            "gpu_measurement": "unavailable",
            "output_bytes": None,
        },
        "gpu_evidence": {
            "requested_device": request.device,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "collected": False,
            "collection_status": "never_attempted",
            "collection_error": None,
            "collections": [],
            "problems": None,
            "note": ("a skipped/absent GPU measurement is never reported "
                     "as a zero-second success; skipped is NOT GPU proof; "
                     "'completed' is reachable ONLY with genuine collected "
                     "evidence on a cuda request; collection_status "
                     "distinguishes 'never_attempted' from "
                     "'collection_failed' (with the documented cause)"),
        },
    }


def seal_probe_report(report: dict, *, status: str, exit_code: int,
                      reason) -> dict:
    """Seal the report with consistent status/exit code. ENFORCE: a cuda
    request can ONLY be sealed 'completed' with GENUINE collected GPU
    evidence; missing/mocked/CPU-tainted proof downgrades to 'failed' with
    the documented NON-ZERO code (never exit 0 at status=failed).

    G-R1: sealing PRESERVES whatever proofs/completed sub-steps already
    exist (it never discards or re-runs anything) and finalizes the honest
    stage/evidence accounting: an execution that started work but did not
    reach 'completed' is marked partially-executed, and a parity failure
    stays FAILED with its non-zero exit code EVEN WHEN genuine GPU proofs
    were collected."""
    if status not in ("completed", "aborted", "failed", "skipped"):
        raise ProbeError(f"seal_probe_report: unknown status {status!r}")
    report["resources"]["peak_rss_mib"] = round(_current_rss_mib(), 1)
    execution = report.get("execution")
    if isinstance(execution, dict):
        reached = set(execution.get("stages_reached") or [])
        for stage in ("setup", "stage1", "stage2"):
            if stage not in reached:
                not_reached = execution.setdefault("stages_not_reached", [])
                if stage not in not_reached:
                    not_reached.append(stage)
        # G-R1 honest partial-execution marking: PARTIAL means something
        # STARTED but did not COMPLETE (one backend of two, a mid-operation
        # abort, an unfinished Stage 2). A fully executed Stage 1 whose
        # parity gate fired is complete-but-FAILED, not partial.
        s1 = report.get("stage1") or {}
        completions = {b: (r or {}).get("completion")
                       for b, r in (s1.get("backends") or {}).items()}
        s1_started = any(c not in (None, "not_started")
                         for c in completions.values())
        s1_complete = bool(completions) and all(
            c == "completed" for c in completions.values())
        s2 = report.get("stage2") or {}
        s2_started = bool(s2.get("started_utc"))
        s2_complete = bool(s2.get("executed"))
        incomplete = (s1_started and not s1_complete) or \
            (s2_started and not s2_complete)
        if status != "completed" and incomplete:
            execution["partially_executed"] = True
        if execution.get("primary_error") is None and reason:
            execution["primary_error"] = str(reason)
        geo = report.get("gpu_evidence") or {}
        if geo.get("collection_status") == "never_attempted" and \
                report["environment"]["device_requested"] == "cuda":
            # A cuda run that ended before any collection attempt: state WHY.
            geo["collection_status"] = "never_attempted"
            geo["collection_error"] = (
                "collection was NEVER ATTEMPTED because the run ended "
                f"(status={status}) before the evidence phase; this is a "
                "flow/reporting consequence, NOT independent proof of a "
                "GPU/hardware defect")
    if report["environment"]["device_requested"] == "cuda":
        evidence = report.get("gpu_evidence") or {}
        problems = validate_gpu_evidence(evidence)
        if evidence.get("collected") and \
                not report["environment"].get("cuda_available"):
            problems.append("evidence claims real collection but this "
                            "process reports cuda_available=False "
                            "(fabricated/mocked proof is never accepted)")
        evidence["problems"] = problems
        measured_ok = (report["resources"].get("gpu_measurement") == "measured"
                       and not problems)
        if not measured_ok:
            if status == "completed":
                status = "failed"
            note = ("gpu measurement lacks genuine collected evidence "
                    f"(problems: {'; '.join(problems) or 'not measured'})")
            reason = f"{reason}; {note}" if reason else note
            if exit_code == 0 or exit_code < 0:
                exit_code = EXIT_CODE_MISSING_GPU_EVIDENCE
    report["status"] = status
    report["exit_code"] = int(exit_code)
    report["reason"] = reason
    report["finished_utc"] = _utc_now()
    return report


def _write_report(report: dict, output_dir: Path, request: Perf1gRequest):
    """Serialize + enforce the output-byte cap BEFORE writing; atomic
    publish into a NEW private directory. NEVER overwrites an existing
    report on disk (historical reports stay untouched). If the full report
    would exceed the cap, a compact aborted notice (well under the cap) is
    written instead — the violation is documented, never swallowed."""
    path = output_dir / "perf1g_probe.json"
    if path.exists():
        raise OSError(f"refusing to overwrite an existing report: {path} "
                      "(historical reports are never rewritten)")
    text = json.dumps(report, indent=2, sort_keys=True, default=str) + "\n"
    size = len(text.encode("utf-8"))
    if size > request.max_output_bytes:
        report["status"] = "aborted"
        report["exit_code"] = EXIT_STOPPED
        report["reason"] = (f"output grew past the cap: {size} bytes > "
                            f"{request.max_output_bytes} bytes; the full "
                            "report was NOT written (cap enforced "
                            "fail-closed)")
        report["caps"]["hits"].append({
            "cap": "max_output_bytes", "phase": "report_write",
            "observed": size, "limit": request.max_output_bytes})
        # Keep whatever sections completed; if STILL too big, fall back to
        # a compact notice; if even THAT exceeds the cap, write NOTHING
        # oversized — the in-memory sealed report keeps the documentation.
        text = json.dumps(report, indent=2, sort_keys=True, default=str)
        if len(text.encode("utf-8")) > request.max_output_bytes:
            text = json.dumps({
                "format": REPORT_FORMAT, "status": report["status"],
                "exit_code": report["exit_code"], "reason": report["reason"],
                "caps": report["caps"],
            }, indent=2, sort_keys=True) + "\n"
            if len(text.encode("utf-8")) > request.max_output_bytes:
                report["reason"] = (report["reason"] + "; even a compact "
                                    "notice exceeds the cap — no report "
                                    "file was written")
                report["resources"]["output_bytes"] = 0
                return report
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(output_dir, 0o700)
    except OSError:
        pass
    path = output_dir / "perf1g_probe.json"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    report["resources"]["output_bytes"] = len(text.encode("utf-8"))
    return report


# ---------------------------------------------------------------------------
# PERF-1G-S1 — outstanding-scope feasibility (bounded G scope, NOT an epoch)
# ---------------------------------------------------------------------------

def evaluate_outstanding_scope_feasibility(*, elapsed_wall_seconds,
                                           wall_limit_seconds,
                                           per_backend_step_total_seconds,
                                           remaining_train_batches_per_backend,
                                           validation_rows,
                                           validation_chunk_count,
                                           warmup_steps_per_backend,
                                           backends):
    """Conservatively project the STILL-OUTSTANDING bounded G scope against
    the REMAINING wall budget (PERF-1G-S1; pure function, JSON-safe output).

    Replaces the former "extrapolate ONE measured step to a FULL train epoch
    and compare it with the SHORT probe wall budget" gate, which was
    over-scoped: the bounded G probe never runs a full epoch. A full epoch
    keeps its OWN separate H budget (PERF-1H) and its linear-extrapolation
    figure is reported only as a separate, clearly-labelled NON-ABORT
    diagnostic by the caller.

    Scope evaluated (the ACTUAL remaining bounded work only):

    * both commissioned input backends x the remaining fixed training
      batches each (``remaining_train_batches_per_backend`` <= 4),
    * the SHORT fixed validation pass incl. its PARTIAL last batch
      (``validation_rows`` / ``validation_chunk_count``),
    * the required warmup steps per backend (counted conservatively even
      though the current Stage-2 path executes no extra warmup),
    * finalization/report costs and a pre-set RESERVE (both PRE-SET,
      always strictly positive allowances — never measurements, never zero).

    Budget side: ``elapsed_wall_seconds`` is the ACTUALLY-elapsed total wall
    time INCLUDING source/stats/cache setup (ONE monotonic span from run
    start), subtracted ONCE from the EXISTING job wall limit. The projection
    prices ONLY not-yet-executed work at the MEASURED Stage-1 per-step span
    totals, so CPU setup time and GPU span times are never double-added.

    Estimate bases: every remaining training batch, validation chunk and
    warmup step is priced at its backend's MEASURED Stage-1 step total. A
    validation chunk is forward-only (bounded by a full
    forward+backward+optimizer step) and warmup is a full step, so this is a
    conservative UPPER bound resting on a real measured basis. A
    MISSING/invalid basis is NEVER substituted as zero cost: it yields an
    explicit problem and a fail-closed STOP. Negative/missing elapsed time
    or an invalid wall limit is likewise never treated as a go.

    The returned dict carries scope, elapsed time, remaining budget, the
    ACTUAL remaining batch/validation counts, the reserve, the remaining-
    cost projection and the gate VERDICT — the caller MUST save it into the
    report BEFORE raising any exception. The hard supervisor wall limit and
    the RSS/VRAM/output caps are unrelated to this function and stay
    UNCHANGED.
    """
    def _valid_positive_number(value):
        return (isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value)) and float(value) > 0.0)

    problems = []

    elapsed_ok = (isinstance(elapsed_wall_seconds, (int, float))
                  and not isinstance(elapsed_wall_seconds, bool)
                  and math.isfinite(float(elapsed_wall_seconds))
                  and float(elapsed_wall_seconds) >= 0.0)
    if not elapsed_ok:
        problems.append(
            f"elapsed wall time is missing/invalid ({elapsed_wall_seconds!r}); "
            "a negative or missing elapsed time is NEVER treated as a go")
    elapsed_value = (float(elapsed_wall_seconds)
                     if elapsed_ok and elapsed_wall_seconds is not None
                     else None)
    limit_ok = _valid_positive_number(wall_limit_seconds)
    if not limit_ok:
        problems.append(
            f"job wall limit is missing/invalid ({wall_limit_seconds!r})")
    limit_value = float(wall_limit_seconds) if limit_ok else None
    remaining_budget = (limit_value - elapsed_value
                        if (elapsed_ok and limit_ok
                            and elapsed_value is not None
                            and limit_value is not None) else None)

    # --- counts: must be the ACTUAL remaining bounded scope ---------------
    counts_ok = True
    for name, value in (
            ("remaining_train_batches_per_backend",
             remaining_train_batches_per_backend),
            ("validation_rows", validation_rows),
            ("validation_chunk_count", validation_chunk_count)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            problems.append(
                f"{name} is missing/invalid ({value!r}); refusing to "
                "project an unknown scope")
            counts_ok = False
    if (isinstance(warmup_steps_per_backend, bool)
            or not isinstance(warmup_steps_per_backend, int)
            or warmup_steps_per_backend < 0):
        problems.append(
            f"warmup_steps_per_backend is missing/invalid "
            f"({warmup_steps_per_backend!r})")
        counts_ok = False

    # --- measured unit bases (never zero-filled) --------------------------
    unit_bases = {}
    bases_ok = True
    for backend in backends:
        raw = (per_backend_step_total_seconds or {}).get(backend)
        if _valid_positive_number(raw):
            unit_bases[backend] = float(raw)
        else:
            bases_ok = False
            unit_bases[backend] = None
            problems.append(
                f"missing/invalid measured Stage-1 step-time basis for "
                f"backend {backend!r} ({raw!r}); a missing estimate basis "
                "is NEVER substituted as zero cost")

    # --- PRE-SET reserves/allowances (always strictly positive) -----------
    observed = max(elapsed_value, 0.0) if elapsed_value is not None else 0.0
    reserve = max(MIN_SCOPE_RESERVE_SECONDS,
                  SCOPE_RESERVE_FRACTION * observed)
    finalization = max(MIN_FINALIZATION_ESTIMATE_SECONDS,
                       FINALIZATION_FRACTION * observed)

    # --- conservative projection of the remaining work --------------------
    per_backend_projection = {}
    work_total = 0.0
    for backend in backends:
        unit = unit_bases[backend]
        if unit is None or not counts_ok:
            per_backend_projection[backend] = None
            continue
        steps = (remaining_train_batches_per_backend
                 + validation_chunk_count
                 + warmup_steps_per_backend)
        cost = unit * steps
        work_total += cost
        per_backend_projection[backend] = {
            "measured_step_total_seconds": round(unit, 6),
            "remaining_train_batches": remaining_train_batches_per_backend,
            "validation_chunks": validation_chunk_count,
            "warmup_steps": warmup_steps_per_backend,
            "projected_backend_seconds": round(cost, 6),
        }
    projection_known = bool(counts_ok and bases_ok)
    required = (work_total + finalization + reserve) if projection_known \
        else None

    fits = bool(projection_known and required is not None
                and elapsed_ok and limit_ok
                and remaining_budget is not None
                and remaining_budget >= 0.0
                and required <= remaining_budget)

    if not fits and not problems and required is not None \
            and remaining_budget is not None:
        problems.append(
            f"outstanding bounded scope projects to {required:.3f}s "
            f"(remaining work {work_total:.3f}s + finalization "
            f"{finalization:.3f}s + reserve {reserve:.3f}s), which does NOT "
            f"fit the remaining budget {remaining_budget:.3f}s (job wall "
            f"limit {limit_value:.3f}s minus elapsed-with-setup "
            f"{elapsed_value:.3f}s)")

    return {
        "gate": "outstanding-bounded-scope-vs-remaining-budget",
        "package": "PERF-1G-S1",
        "scope": {
            "description": (
                "STILL-OUTSTANDING bounded G scope only: both backends x "
                "the ACTUAL remaining fixed train batches (<=4) + the short "
                "fixed validation pass incl. the PARTIAL last batch + the "
                "required warmup + finalization/report costs + a pre-set "
                "reserve. NOT a full epoch."),
            "backends": list(backends),
            "remaining_train_batches_per_backend":
                remaining_train_batches_per_backend,
            "validation_rows": validation_rows,
            "validation_chunk_count": validation_chunk_count,
            "warmup_steps_per_backend": warmup_steps_per_backend,
            "pricing": (
                "every remaining batch/unit is priced at its backend's "
                "MEASURED Stage-1 step total; forward-only validation "
                "chunks and warmup steps are upper-bounded by a full "
                "training step; NO full-epoch term is included"),
        },
        "budget": {
            "job_wall_limit_seconds": limit_value,
            "elapsed_wall_seconds_including_setup": elapsed_value,
            "remaining_budget_seconds": (
                round(remaining_budget, 6)
                if remaining_budget is not None else None),
            "note": (
                "elapsed is ONE monotonic wall span from run start covering "
                "source/stats/cache setup AND Stage 1; it is subtracted "
                "ONCE from the EXISTING job wall limit — CPU setup time and "
                "device span times are never double-added. The small "
                "pre-run_probe child-startup gap is absorbed by the pre-set "
                "reserve; the external supervisor enforces the HARD limit "
                "independently and unchanged."),
        },
        "reserve_seconds": round(reserve, 6),
        "reserve_policy": (
            f"pre-set: max({MIN_SCOPE_RESERVE_SECONDS}, "
            f"{SCOPE_RESERVE_FRACTION} x elapsed); never zero"),
        "finalization_estimate_seconds": round(finalization, 6),
        "finalization_policy": (
            f"pre-set: max({MIN_FINALIZATION_ESTIMATE_SECONDS}, "
            f"{FINALIZATION_FRACTION} x elapsed); covers Stage-2 GPU-evidence "
            "collection, sealing and report write; never zero"),
        "remaining_work_projection_seconds": {
            "per_backend": per_backend_projection,
            "total": round(work_total, 6) if projection_known else None,
        },
        "verdict": {
            "fits_remaining_budget": fits,
            "required_seconds": round(required, 6)
            if required is not None else None,
            "slack_seconds": (round(remaining_budget - required, 6)
                              if (fits and required is not None
                                  and remaining_budget is not None)
                              else None),
            "stage2_allowed": fits,
        },
        "problems": problems,
        "hard_caps_note": (
            "this gate does NOT modify the hard supervisor wall limit or "
            "the RSS/VRAM/output caps; those remain enforced fail-closed "
            "elsewhere, unchanged"),
    }


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_probe(request: Perf1gRequest, *, source_provider=None,
              array_cache_provider=None) -> dict:
    """Execute the STAGED, CAPPED probe and write ``perf1g_probe.json``
    into the request's NEW private output directory. Providers allow
    synthetic verification without real data; the defaults load the
    verified source run and open the pre-built arm cache.

    PERF-1G-S3: with ``cache_state='warm'`` (+ ``legacy_render_cache``)
    the LEGACY backend consumes the PRE-BUILT render cache STRICTLY
    read-only (full coverage preflight, single-pass train-only
    normalization, stats cross-bind) instead of the uncached re-render
    path; with ``cache_adapter_check=True`` the SMALL commissioned
    selection adapter check runs INSTEAD of the staged stages.

    Returns the sealed report. Aborts (gate, cap, cache, identity) are
    DOCUMENTED with status/reason/exit code — never retried, never a
    silent fallback, never exit 0 at a non-completed status.
    """
    if request.cache_adapter_check:
        return run_cache_adapter_check(request,
                                       source_provider=source_provider,
                                       array_cache_provider=array_cache_provider)
    report = init_report(request)
    t_job_start = time.monotonic()
    exit_code = EXIT_TECHNICAL_FAILURE
    status = "failed"
    reason = None
    watcher = None
    device = None          # G-R1: safe references for the error path
    stage1_records = {}    # (assigned only once real work exists)
    warm_adapter = None    # G-S3: set once the warm legacy adapter exists
    warm_zscore = None     # G-S3: source-fitted eligible-TRAIN stats (warm)
    output_dir = Path(request.output_dir)
    output_ready = False
    try:
        if output_dir.exists() and (not output_dir.is_dir()
                                    or any(output_dir.iterdir())):
            raise ProbeError("output dir must be NEW and empty (private): "
                             f"{output_dir}")
        output_ready = True
        device = resolve_device(request.device)
        report["environment"]["device_resolved"] = str(device)
        if device.type == "cuda" and torch.cuda.is_available():
            reset_gpu_peak_baseline(device)  # OWN-process allocator scope
        watcher = CapWatcher(request, time.monotonic())
        spec = ARMS[request.arm]

        # ---- SETUP PHASES (timed separately from the measured steps) ----
        setup_phases = report["setup"]["phases"]
        t0 = time.monotonic()
        source = source_provider() if source_provider else \
            _load_default_source(request)
        report["provenance"]["source_identities"] = source.identities
        if source.spec_signature != input_signature(spec):
            raise ProbeError("source spec signature disagrees with the arm "
                             "spec")
        setup_phases["source_verification_and_hashes"] = {
            "seconds": time.monotonic() - t0,
            "method": "verified source-run load (artifact identity checks "
                      "+ sha256) or injected synthetic provider",
        }
        t0 = time.monotonic()
        min_history = max(request.min_history,
                          max((int(p) for p in
                               spec.get("ema_periods", ())), default=0))
        eligible_train, eligible_val = _eligible_rows(source, min_history)
        rows = eligible_train + eligible_val
        if request.cache_state == "warm":
            # PERF-1G-S3 WARM CONTRACT: the legacy backend consumes the
            # PRE-BUILT render cache STRICTLY read-only — full coverage
            # preflight (fail closed on ANY miss/wrong-source/stale entry:
            # no re-render, no write fallback, no auto-build), stats fitted
            # INDEPENDENTLY from the verified source, RAW numerics
            # normalized EXACTLY ONCE at egress.
            warm_adapter, _legacy_inner, warm_zscore, warm_proof = \
                open_warm_legacy_render_cache(request, source, rows,
                                              train_count=len(eligible_train),
                                              spec=spec)
            legacy_cache = warm_adapter
            setup_phases["legacy_render_cache_open_preflight_and_stats_fit"] = {
                **warm_proof,
                "seconds": time.monotonic() - t0,
                "method": "STRICTLY read-only open of the PRE-BUILT render "
                          "cache (WarmLegacyRenderCache over "
                          "ReadOnlyRenderCache): FULL lstat coverage "
                          "preflight over every commissioned row, then "
                          "independent eligible-TRAIN stats fit from the "
                          "verified source; RAW entries normalized EXACTLY "
                          "ONCE at egress; NO re-render / NO write fallback "
                          "/ NO auto-build on any incompleteness",
            }
        else:
            # Historical UNCACHED diagnostic path (clearly labelled; its
            # figures are NOT the warm H reference and NOT a budget basis).
            legacy_cache = V2Cache(
                rows, source.candles, spec,
                train_count=len(eligible_train), cache_dir=None,
                cache_key=_cohort_fingerprint(source.candles))
            setup_phases["legacy_cache_construction"] = {
                "seconds": time.monotonic() - t0,
                "method": "lazy V2Cache over the eligible rows (corrected "
                          "train-only z-score egress; renders on demand, no "
                          "disk writes) — UNCACHED DIAGNOSTIC MODE, not the "
                          "warm H reference",
                "eligible_train": len(eligible_train),
                "eligible_validation": len(eligible_val),
                "min_history": min_history,
            }
        t0 = time.monotonic()
        if array_cache_provider is not None:
            array_cache = array_cache_provider()
        else:
            array_cache = open_verified_array_cache(request)
        # G-S3: trust verification re-derives the expectation from the
        # SOURCE — in warm mode that is the inner key-bound V2Cache view of
        # the eligible rows (the adapter itself carries no row objects).
        trust_source = getattr(legacy_cache, "_inner", legacy_cache)
        trust = verify_cache_trust(array_cache, trust_source, spec,
                                   min_history=min_history)
        report["provenance"]["array_cache_identity"] = \
            getattr(array_cache, "identity", None)
        setup_phases["array_cache_open_and_trust_verification"] = {
            "seconds": time.monotonic() - t0,
            "method": "open_array_cache (strict read-only, PERF-1F numeric "
                      "semantics gate incl. stale raw-EMA rejection) + "
                      "verify_cache_trust NON-CIRCULARLY against the "
                      "verified source; NO auto-build, NO legacy fallback",
            "trust_verified": bool(trust.get("verified")),
            "trust_checks": trust.get("checks"),
        }
        if request.cache_state == "warm":
            # Bit-exact cross-bind of the stats the LEGACY adapter
            # normalizes with against the stats sealed into the
            # trust-verified ARRAY manifest (mixed-commission guard).
            t_cb = time.monotonic()
            crossbind = crossbind_legacy_stats_to_array_manifest(
                warm_zscore, array_cache)
            setup_phases["legacy_stats_crossbind_to_array_manifest"] = {
                "seconds": time.monotonic() - t_cb, **crossbind,
            }
        watcher.check("setup")
        report["execution"]["stages_reached"].append("setup")

        # ---- Fixed selections (deterministic, BEFORE any measurement) ---
        stage1_positions = _even_positions(len(eligible_train),
                                           request.batch_size)
        train_chunks = [list(c) for c in _chunk_indices(
            range(len(eligible_train)), request.batch_size)][:request.stage2_steps]
        default_val_rows = min(len(eligible_val),
                               4 * request.batch_size)
        val_rows = request.stage2_validation_rows or default_val_rows
        if val_rows > len(eligible_val):
            raise ProbeError(f"stage2 validation needs {val_rows} eligible "
                             f"validation rows; only {len(eligible_val)} "
                             "exist")
        # Guarantee a PARTIAL (uneven) last validation batch (probe-side
        # determinism choice; research semantics untouched — this is a
        # bounded probe, not a fit). If the window divides evenly, trim or
        # extend it by one row so the last chunk is uneven; where a partial
        # batch is IMPOSSIBLE (e.g. batch_size == 1, or no room to extend),
        # FAIL CLOSED instead of silently dropping the contract requirement.
        if request.batch_size == 1:
            raise ProbeError("stage2 validation cannot contain a PARTIAL "
                             "last batch with batch_size=1 (every chunk is "
                             "full); refusing to run without the contract "
                             "requirement")
        if val_rows % request.batch_size == 0:
            if val_rows > request.batch_size:
                val_rows -= 1
            elif len(eligible_val) > val_rows:
                val_rows += 1
            else:
                raise ProbeError(
                    "stage2 validation window cannot be made uneven (no "
                    "room to extend, trimming would drop below one full "
                    "batch); refusing to run without the PARTIAL-last-"
                    "batch contract requirement")
        val_indices = list(range(len(eligible_train),
                                 len(eligible_train) + val_rows))
        report["provenance"]["stage1_indices"] = stage1_positions
        report["provenance"]["stage2_train_chunk_sizes"] = \
            [len(c) for c in train_chunks]
        report["provenance"]["stage2_validation_rows"] = val_rows
        # PERF-1G-S3 (warm contract): prove RAW-numerics-normalized-
        # EXACTLY-ONCE on EVERY index this probe will consume — stored
        # values bit-match the source-recomputed RAW EMA vectors, egress
        # bit-matches stats.apply(raw) once, double application differs.
        # No rendering; fails closed (validation-class) on any mismatch.
        if request.cache_state == "warm":
            t_audit = time.monotonic()
            consumed = sorted(
                set(stage1_positions)
                | {i for chunk in train_chunks for i in chunk}
                | set(val_indices))
            audit = audit_legacy_numerics_single_pass(
                warm_adapter, source=source, rows=rows, spec=spec,
                indices=consumed)
            report["normalization_audit"] = audit
            if not audit["passed"]:
                raise ProbeError(
                    "warm contract: single-pass normalization/source audit "
                    f"FAILED: {'; '.join(audit['problems'])}")
            setup_phases["single_pass_normalization_audit"] = {
                "seconds": time.monotonic() - t_audit,
                "audited_rows": audit["audited_rows"],
                "passed": True,
            }

        common = CommonInitialState(spec, request.seed, device)

        # ---- STAGE 1: ONE real training step PER backend ---------------
        # G-R1: the Stage-1 section is created and attached to the report
        # BEFORE any measurement, so EVERY abort path (parity violation,
        # device surprise, cap, mid-operation error, supervisor kill of the
        # child between writes) leaves the executed records + the parity
        # comparison serialized in the private report instead of null.
        t0 = time.monotonic()
        stage1_section = _new_stage1_section()
        report["stage1"] = stage1_section
        report["execution"]["stages_reached"].append("stage1")
        # stage1_records is filled INCREMENTALLY (passed as executed_records)
        # so a mid-operation failure still leaves real records for proofs.
        _run_stage1(
            request, spec, device, common, legacy_cache, array_cache,
            stage1_positions, stage1_section,
            executed_records=stage1_records)
        stage1_section["phase_seconds"] = time.monotonic() - t0
        # Real GPU proofs from the work THAT ALREADY RAN (its own executed
        # model/tensors), collected BEFORE the gate decision — never only
        # after a successful Stage 2, never from a fresh unused model.
        _record_gpu_evidence_collection(
            report, device, list(stage1_records.values()), phase="stage1")
        watcher.check("stage1")
        watcher.check_vram("stage1", device)
        stage1_problems = stage1_section["problems"]
        if stage1_problems:
            # Parity/device gate FIRED: the records + comparison are already
            # serialized above; mark the gate honestly and STOP (Stage 2 is
            # never reached). Even WITH genuine GPU proofs the run stays
            # failed with a non-zero exit code.
            stage1_section["gate"] = {
                "passed": False,
                "parity_passed": False,
                "scope_feasibility_passed": None,
                "stage2_allowed": False,
                "problems": stage1_problems,
            }
            raise ProbeStopGate(stage1_problems)
        # ---- PERF-1G-S1 outstanding-scope feasibility gate ---------------
        # The former gate extrapolated ONE measured step to a FULL train
        # epoch and halted when that exceeded the SHORT probe wall budget —
        # over-scoped: the bounded G probe never runs a full epoch, and a
        # full epoch keeps its OWN separate H budget (PERF-1H). Instead the
        # STILL-OUTSTANDING bounded scope is evaluated: both backends x the
        # ACTUAL remaining fixed train batches + the short partial-batch
        # validation pass + the required warmup + finalization/report costs
        # + a pre-set reserve, checked against the REMAINING budget
        # (= the EXISTING job wall limit minus the actually-elapsed wall
        # time INCLUDING source/stats/cache setup — one monotonic span from
        # run start; setup wall and device span times are never double-
        # added). The hard supervisor wall limit and the RSS/VRAM/output
        # caps stay UNCHANGED and are enforced independently elsewhere.
        elapsed_wall_seconds = time.monotonic() - watcher.t_start
        feasibility = evaluate_outstanding_scope_feasibility(
            elapsed_wall_seconds=elapsed_wall_seconds,
            wall_limit_seconds=request.max_wall_seconds,
            per_backend_step_total_seconds={
                backend: ((stage1_records.get(backend) or {})
                          .get("timing") or {}).get("total_seconds")
                for backend in (INPUT_BACKEND_LEGACY, INPUT_BACKEND_ARRAY)},
            remaining_train_batches_per_backend=len(train_chunks),
            validation_rows=val_rows,
            validation_chunk_count=len(list(_chunk_indices(
                val_indices, request.batch_size))),
            warmup_steps_per_backend=request.warmup_steps,
            backends=(INPUT_BACKEND_LEGACY, INPUT_BACKEND_ARRAY))
        # G-S1: scope, elapsed time, remaining budget, the ACTUAL remaining
        # batch/validation counts, reserve, projection and VERDICT are saved
        # into the report BEFORE any exception is raised.
        stage1_section["scope_feasibility"] = feasibility
        # Full-epoch figure: kept ONLY as a SEPARATE, clearly-labelled
        # NON-ABORT diagnostic (its scope/assumptions travel with it); it is
        # NEVER by itself an abort reason for the short bounded probe.
        batches_per_epoch = max(1, math.ceil(len(eligible_train)
                                             / request.batch_size))
        epoch_diagnostics = {}
        for backend in (INPUT_BACKEND_LEGACY, INPUT_BACKEND_ARRAY):
            per_step = stage1_records[backend]["timing"]["total_seconds"]
            epoch_diagnostics[backend] = {
                "measured_step_total_seconds": per_step,
                "batches_per_epoch_projected": batches_per_epoch,
                "projected_epoch_seconds_linear": per_step * batches_per_epoch,
                "exceeds_short_probe_wall_budget":
                    per_step * batches_per_epoch > request.max_wall_seconds,
            }
        stage1_section["projection"] = {
            "role": "separate NON-ABORT diagnostic (PERF-1G-S1)",
            "is_abort_criterion": False,
            "scope_and_assumptions": [
                "LINEAR extrapolation of ONE measured Stage-1 step to one "
                "FULL train epoch per backend — a HYPOTHETICAL figure, NOT "
                "the commissioned bounded probe scope",
                ("the legacy path here consumes the PRE-BUILT render cache "
                 "WARM (strictly read-only, single-pass normalization), so "
                 "this is a WARM single-step extrapolation — still NOT a "
                 "measured epoch and NOT a throughput claim; PERF-1H's "
                 "budget must come from its own commissioned warm-vs-warm "
                 "measurement"
                 if request.cache_state == "warm" else
                 "the legacy path here renders UNCACHED (cache_dir=None), so "
                 "this is an uncached single-step extrapolation — NOT a "
                 "measured epoch, NOT a warm-cache forecast, NOT a "
                 "throughput claim, and NEVER PERF-1H's budget basis or "
                 "speedup denominator"),
                "a full epoch keeps its OWN separate H budget (PERF-1H); "
                "exceeding the short probe wall budget is NEVER by itself "
                "an abort reason for the bounded G probe",
            ],
            "batches_per_epoch_projected": batches_per_epoch,
            "per_backend": epoch_diagnostics,
        }
        if not feasibility["verdict"]["fits_remaining_budget"]:
            # Stage-1 PARITY passed (checked above) but the OUTSTANDING
            # bounded scope does not fit the remaining budget: STOP before
            # Stage 2 with records/proofs preserved and a NON-ZERO exit.
            stage1_section["gate"] = {
                "passed": False,
                "parity_passed": True,
                "scope_feasibility_passed": False,
                "stage2_allowed": False,
                "problems": feasibility["problems"],
            }
            raise ProbeStopGate(feasibility["problems"])
        # G-R1: the section was attached BEFORE the measurements and every
        # backend record + the parity comparison were serialized into it
        # progressively; here we only finalize the SUCCESS fields. Stage-1
        # PARITY and remaining-probe FEASIBILITY are reported SEPARATELY.
        stage1_section["executed"] = True
        stage1_section["gate"] = {
            "passed": True,
            "parity_passed": True,
            "scope_feasibility_passed": True,
            "stage2_allowed": True,
            "problems": [],
        }

        # ---- STAGE 2 (ONLY because Stage 1 passed): <=4 fixed steps +
        #      SHORT validation pass incl. a PARTIAL last batch ----------
        report["execution"]["stages_reached"].append("stage2")
        # Created BEFORE the steps so a mid-Stage-2 abort is honestly
        # marked partial instead of silently null (G-R1).
        report["stage2"] = {
            "executed": False,
            "started_utc": _utc_now(),
            "note": ("created BEFORE the measured steps; 'executed' flips "
                     "true only when the full fixed sequence + validation "
                     "pass completed"),
        }
        t0 = time.monotonic()
        stage2_records, stage2_parity = _run_stage2(
            request, spec, device, common,
            [(INPUT_BACKEND_LEGACY, legacy_cache),
             (INPUT_BACKEND_ARRAY, array_cache)],
            train_chunks, val_indices, request.batch_size)
        watcher.check("stage2")
        watcher.check_vram("stage2", device)
        stage2_seconds = time.monotonic() - t0
        report["stage2"].update({
            "executed": True,
            "steps_per_backend": {b: len(r["steps"])
                                  for b, r in stage2_records.items()},
            "backends": {b: {k: v for k, v in r.items()
                             if not k.startswith("_")}
                         for b, r in stage2_records.items()},
            "parity": stage2_parity,
            "phase_seconds": stage2_seconds,
        })

        # ---- GPU evidence, SECOND collection from the Stage-2 work THAT
        #      ALREADY RAN (its own executed models/tensors). The primary
        #      collection happened after Stage 1, BEFORE the gate — this
        #      only ADDS to the preserved proofs; a failure here is
        #      documented, never fatal to earlier proofs (G-R1). -------
        _record_gpu_evidence_collection(
            report, device, list(stage2_records.values()), phase="stage2")

        report["setup"]["total_seconds"] = round(
            sum(float(p.get("seconds", 0.0))
                for p in setup_phases.values()), 6)
        report["execution"]["stages_reached"].append("completed")
        status, exit_code = "completed", EXIT_COMPLETED
    except ProbeCapExceeded as exc:
        status, exit_code = "aborted", EXIT_STOPPED
        reason = str(exc)
        if watcher is not None:
            report["caps"]["hits"].extend(watcher.hits)
    except ProbeStopGate as exc:
        status, exit_code = "failed", EXIT_STOPPED
        reason = f"stopped at gate: {exc}"
    except ProbeError as exc:
        status, exit_code = "failed", EXIT_VALIDATION
        reason = str(exc)
    except (ArrayCacheError, ValueError) as exc:
        status, exit_code = "failed", EXIT_VALIDATION
        reason = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # documented technical failure, never retried
        status, exit_code = "failed", EXIT_TECHNICAL_FAILURE
        reason = f"{type(exc).__name__}: {exc}"
    # G-R1 error finalization: PRESERVE the proofs and completed sub-steps
    # that already exist; attempt NO further fits and FABRICATE nothing.
    # Only when real executed records exist and collection was never
    # attempted, try once from THOSE records; a genuine collection error is
    # documented with its cause and never masks the primary error.
    try:
        if device is not None and getattr(device, "type", None) == "cuda" \
                and stage1_records \
                and report["gpu_evidence"].get("collection_status") \
                == "never_attempted":
            _record_gpu_evidence_collection(
                report, device, list(stage1_records.values()),
                phase="error_finalization")
    except Exception as exc:
        report["gpu_evidence"]["collection_status"] = "collection_failed"
        report["gpu_evidence"]["collection_error"] = (
            f"error_finalization: {type(exc).__name__}: {exc}")
    report["setup"]["total_seconds"] = round(
        sum(float(p.get("seconds", 0.0))
            for p in report["setup"]["phases"].values()), 6)
    # PERF-1G-S3: warm-cache consumption PROOF (counters prove the legacy
    # backend read the PRE-BUILT render cache: hits > 0, misses == 0,
    # renders == 0, writes == 0) and SEPARATE + EXPLICIT totals: setup /
    # trust / stats / cache-check phases, warm training & validation spans,
    # and the TOTAL job wall time reported additionally and explicitly.
    if warm_adapter is not None:
        report["legacy_cache_counters"] = warm_adapter.counters
    s1 = report.get("stage1") or {}
    s2 = report.get("stage2") or {}
    report["timing_summary"] = {
        "setup_phases_seconds": {
            name: phase.get("seconds")
            for name, phase in report["setup"]["phases"].items()},
        "setup_total_seconds": report["setup"]["total_seconds"],
        "stage1_phase_seconds": s1.get("phase_seconds"),
        "stage2_phase_seconds_incl_validation": s2.get("phase_seconds"),
        "stage2_validation_seconds_per_backend": {
            backend: (record.get("validation") or {}).get("seconds")
            for backend, record in (s2.get("backends") or {}).items()},
        "finalization_note": ("sealing + report write are bounded by the "
                              "hard caps and included in the total job wall "
                              "time below"),
        "finalization_seconds": None,
        "total_job_wall_seconds": None,
        "separation_note": ("setup/trust/stats/cache-check time, warm "
                            "training & validation spans and finalization "
                            "are reported SEPARATELY; the TOTAL job wall "
                            "time (one monotonic span from run start to "
                            "seal) is additionally reported explicitly"),
    }
    t_finalize_start = time.monotonic()
    seal_probe_report(report, status=status, exit_code=exit_code,
                      reason=reason)
    # Finalization span + total job wall time are refreshed AFTER sealing
    # so the serialized report carries them explicitly (seal/write costs
    # stay inside the hard caps and inside the reported total).
    report["timing_summary"]["finalization_seconds"] = round(
        time.monotonic() - t_finalize_start, 6)
    report["timing_summary"]["total_job_wall_seconds"] = round(
        time.monotonic() - t_job_start, 6)
    # Only write into a verified-NEW output dir: a rejected request (or an
    # unavailable GPU) must NEVER drop a report into someone else's dir.
    if output_ready:
        try:
            _write_report(report, output_dir, request)
        except OSError as exc:
            report["reason"] = (f"{report['reason']}; report write failed: "
                                f"{exc}")
    return report


def _load_default_source(request: Perf1gRequest) -> SourceBundle:
    from market_trader.performance_probe import load_source_bundle
    return load_source_bundle(request.source_run, request.arm)
