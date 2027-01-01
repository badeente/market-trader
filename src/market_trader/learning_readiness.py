"""LEARN-1 bounded learning-readiness harness (CNN_LEARNING_READINESS_PLAN.md).

MEASUREMENT/DIAGNOSTIC TOOLING ONLY — this module never trains anything
production-bound and never modifies the researched pipeline. It implements
the three explicitly commissioned stage bodies behind ONE explicit stage
entry point each (``run_input_stage`` / ``run_tiny_fit_stage`` /
``run_curves_stage``); the REAL diagnosis runs with their own budgets are
SEPARATELY approved later and are NOT triggered by importing or testing
this module.

Stages (no implicit 'all', no auto-follow, no silent CPU fallback):

* ``input`` (LEARN-1A) — deterministically select 16 eligible TRAIN
  examples by stored source-ids; per example log the base image, the RAW
  EMA, the USED train-only stats, the ACTUAL image/numeric tensors and a
  fixed-model prediction. A physically-valid OHLC change inside the visible
  window is computed in an ISOLATED copy through the REAL preprocessing
  path (render -> pixels -> EMA -> z-score); the image-tensor difference is
  proven and the native EMA recompute is reported SEPARATELY (never sold as
  an isolated image intervention). Two artificial BRANCH probes (image
  fixed / numeric changed and vice versa) plus an invariance control
  (a common price transform can leave the window-relative image unchanged —
  NOT a bug; quantization is accounted for). An existing trained checkpoint
  is used ONLY with verified identity + matching loader; a missing
  checkpoint yields a freshly-initialized seed-0 state explicitly marked
  UNTRAINED (no historical reaction is ever reconstructed or invented).
  Input/tensor change, prediction delta and branch gradients / zero-grads
  are reported quantitatively; no direction or minimum magnitude of the
  market prediction is forced, and a delta alone proves neither learning
  nor quality.

* ``tiny-fit`` (LEARN-1B) — first 64 DISTINCT prepared TRAIN inputs within
  the first 512 eligible rows (hash of the ACTUAL tensor inputs for dup
  detection; same-input/contradictory-target cases surfaced; 'inconclusive'
  instead of endless search / forced memorization when too few distinct
  inputs or a constant target). The existing VERIFIED array cache is used
  READ-ONLY with the FULL-TRAIN reference stats (no feature/target
  rescaling). Throwaway model/Adam state, seed 0, batch 32, fixed order,
  the existing MSE and lr 0.01; MAX 200 optimizer updates per fit, at most
  THREE fits (real tiny set + TWO clearly SYNTHETIC controls with unchanged
  model). Pre-fixed criterion ``final_mse <= 0.1 * min(initial_mse,
  constant_mse)`` with ``constant_mse`` the MSE of the mean fitted on the
  tiny TRAIN set (positive finite baseline required; first-reach reported,
  then stop). NaN/Inf is a TECHNICAL error; zero gradients are quantified,
  never a blanket proof (inactive ReLU documented). On non-reach: NO EMA
  verdict — investigate targets/gradients/wiring/optimization/input-
  ambiguity and STOP before LEARN-1C.

* ``curves`` (LEARN-1C, machinery only) — ONE candles+ema50 fit, seed 0,
  <= 30 epochs, batch 32, lr 0.01, unchanged checkpoint/order rules, via
  ``fit_v2_model(..., learning_observer=...)``. TRAIN + validation MSE are
  evaluated before updates / after each epoch / after best-restore with the
  SAME model state and the SAME ``_mse_over`` definition (online batch-loss
  is NOT a substitute); extra evaluation runs only with gradients disabled,
  mini-batch-wise. Null-return MSE and the constant FULL-TRAIN-mean
  prediction are reported per split SEPARATELY; validation never affects
  stats/updates/baseline. Epoch#, model identity, current/best MSE,
  prediction mean/spread and consumed updates are stored; extra eval cost
  is measured separately. No 2025 data (the source loader already refuses
  reserved-window candles). Curves are NEVER invented from historical
  final values.

Trainer extension used here (additive, default-``None``, behaviour-neutral):
``cnn_v2_training.fit_v2_model(..., learning_observer=None)`` — see that
module's docstring. With ``None`` there is NO extra evaluation and every
update/return is identical to the historical path.

Every report separates ``execution_status`` / ``learning_readiness_passed``
/ ``inconclusive`` + reason. A valid NEGATIVE learning finding is NOT a
crash: it may exit 0 but NEVER auto-unlocks the EMA ablation
(``ema_ablation_auto_unlock`` is hard-forced ``False`` in every report).
Missing evidence is never 'passed'.

Purely additive module: frozen data/caches, H-artifacts, the research
agreement, normalization, the model class and the parity tolerance (0.0)
are untouched. Import performs NO I/O and starts NO work.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from market_trader.cnn_v2 import derive_architecture
from market_trader.cnn_v2_model import CnnV2Model
from market_trader.cnn_v2_training import (
    NUMERIC_SEMANTIC_VERSION, _batch_tensors, _causal_history_count,
    _chunk_indices, _ema_vector, _mse_over, _resolve_device,
    fit_numeric_zscore,
)
from market_trader.domain import Candle
from market_trader.image_pixels_v2 import tensor_values
from market_trader.chart_images_v2 import render_candles
from market_trader.image_spec import input_signature, validate_spec
from market_trader.v2_array_cache import (
    ArrayCacheError, MANIFEST_FILE, open_array_cache, verify_cache_trust,
)

REPORT_FORMAT = "market-trader.learning-readiness.v1"
CHECKPOINT_FORMAT = "market-trader.learning-readiness-checkpoint.v1"

# Arm mirrored EXACTLY from scripts/serie1_ablation.py (ARM_B candles+ema50).
# Read-only duplication: the runner owns the semantics; this module must not
# drift from it (the signature is what binds caches/reports to the recipe).
_SPEC_BASE = dict(n_candles=8, horizon_bars=2, volume=False,
                  ema_init="sma", normalization="train-only-zscore",
                  price_scale="window-low-high-exact-rational",
                  renderer_version="v2", reduction_version="v2")
ARM_CANDLES_EMA50 = {**_SPEC_BASE, "ema_periods": (50,)}

# Contract constants (LEARN-1B): hard caps, never auto-extended.
MAX_TINY_UPDATES = 200          # optimizer updates per fit
MAX_TINY_FITS = 3               # real tiny set + TWO synthetic controls
TINY_SET_SIZE = 64              # distinct prepared TRAIN inputs
TINY_WINDOW_ROWS = 512          # first eligible rows scanned for the set
TINY_BATCH_SIZE = 32
TRACE_SAMPLE_COUNT = 16         # LEARN-1A selected examples
CURVES_MAX_EPOCHS = 30          # LEARN-1C epoch bound
CRITERION_FACTOR = 0.1          # final <= 0.1 * min(initial, constant)

# LEARN-1R1: deterministic, PRE-BOUNDED image-perturbation policy. The
# candidate sequence is fixed BEFORE any probe runs; a candidate is chosen
# ONLY when the REAL preprocessed image tensor differs (quantization checked
# via actual tensor values — never by the price magnitude); there is NO
# selection by target, validation or prediction-change success.
PERTURB_MAX_ATTEMPTS = 2 * int(ARM_CANDLES_EMA50["n_candles"])
PERTURB_CANDIDATE_ORDER = (
    "visible-window candles newest->oldest; per candle: close+delta then "
    "close-delta; the FIRST candidate whose REAL image tensor differs wins")
PERTURB_ALLOWED_CHANGE = (
    "close +/- delta inside the candle's own [low, high] band (OHLC ordering "
    "re-checked on the constructed candle); open/high/low/times/"
    "availability stay intact")

# LEARN-1R2: the VRAM cap is OWN-process torch GPU-allocator memory, wired
# from the public CLI through the worker to the actual device and installed
# BEFORE any model/tensor allocation (fail-closed when not installable).
VRAM_INSTALL_METHOD = (
    "torch.cuda.set_per_process_memory_fraction (OWN-process torch caching "
    "allocator; mirrors performance_probe.reset_gpu_peak_baseline / "
    "perf1g_probe.CapWatcher.check_vram semantics) + own-counter boundary "
    "checks; allocated and reserved (and their peaks) reported SEPARATELY — "
    "never total physical VRAM")
VRAM_NOT_APPLICABLE_REASON = (
    "no OWN torch GPU allocator on this device; reported honestly as "
    "not_applicable — never as a measured zero")

# LEARN-1R4: the curves gate accepts ONLY final parent-completion proofs.
PARENT_FINAL_FORMAT = "market-trader.learning-readiness.parent-final.v1"
PARENT_FINAL_FILENAME = "learning_readiness.parent_final.json"
FINAL_PROOF_MAX_BYTES = 4 * 1024 * 1024

EXIT_CODE_COMPLETED = 0
EXIT_CODE_TECHNICAL = 2
EXIT_CODE_ABORTED = 3


class LearningReadinessError(ValueError):
    """Fail-closed harness error (never a silent fallback)."""


class TechnicalFitError(LearningReadinessError):
    """NaN/Inf loss or gradient during a diagnostic fit: TECHNICAL error."""


class CapAbortError(LearningReadinessError):
    """A resource cap (wall/RSS/VRAM/output) was hit: abort with evidence."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise LearningReadinessError(f"{name}: expected a positive int")
    return int(value)


def _require_positive_number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise LearningReadinessError(
            f"{name}: expected a positive finite number") from None
    if not math.isfinite(number) or number <= 0:
        raise LearningReadinessError(f"{name}: expected a positive finite "
                                     f"number, got {value!r}")
    return number


def _resolve_device_strict(device) -> torch.device:
    """Resolve the requested device WITHOUT any silent fallback: an
    unsupported mode (incl. cuda without a GPU) FAILS here, before work."""
    try:
        return _resolve_device(device)
    except ValueError as exc:
        raise LearningReadinessError(
            f"device {device!r} unsupported/unavailable — refusing a silent "
            f"fallback: {exc}") from exc


def _resolve_indexed_cuda_device(device, *, torch_cuda=None):
    """A-DEVICE-1: resolve an INDEXLESS cuda device to the ACTUAL current
    torch device index BEFORE any limiter/model/tensor work.

    The real torch allocator API (``set_per_process_memory_fraction``)
    rejects an indexless ``torch.device('cuda')`` with
    ``ValueError: Expected a torch.device with a specified index or an
    integer, but got:cuda`` — the exact failure of the real
    ``learn1-input-corrected-20270101`` attempt. Rules:

    * cpu / non-cuda devices pass through UNCHANGED — NO backend call;
    * an explicit index (``cuda:1``) is PRESERVED — never replaced by the
      current device;
    * an indexless cuda request resolves through the injectable CUDA
      backend's ``current_device()`` (production: ``torch.cuda``); the
      result must be a real non-negative int, within ``device_count()``
      when the backend exposes one;
    * a missing/raising/invalid resolution FAILS CLOSED here — before any
      stage work — instead of silently falling back to cpu/index 0.

    ``torch_cuda`` is the injection seam for tests (fake backend);
    production passes ``None`` and uses ``torch.cuda``.
    """
    dev = device if isinstance(device, torch.device) \
        else torch.device(str(device))
    if dev.type != "cuda":
        return dev
    if dev.index is not None:
        return dev
    cuda = torch_cuda if torch_cuda is not None else torch.cuda
    current = getattr(cuda, "current_device", None)
    if not callable(current):
        raise LearningReadinessError(
            "indexless cuda device requires a backend with current_device() "
            "to resolve the actual device index — failing closed BEFORE any "
            "limiter/model/tensor work (no silent cpu/index-0 fallback)")
    try:
        index = current()
    except Exception as exc:
        raise LearningReadinessError(
            f"current CUDA device index unavailable for the indexless cuda "
            f"request ({type(exc).__name__}: {exc}) — failing closed BEFORE "
            f"any limiter/model/tensor work (no silent cpu/index-0 fallback)"
        ) from exc
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise LearningReadinessError(
            f"invalid current CUDA device index {index!r} for the indexless "
            f"cuda request — failing closed BEFORE any limiter/model/tensor "
            f"work (no silent cpu/index-0 fallback)")
    count_fn = getattr(cuda, "device_count", None)
    if callable(count_fn):
        try:
            count = count_fn()
        except Exception as exc:
            raise LearningReadinessError(
                f"device_count unavailable while validating the current "
                f"CUDA device index ({type(exc).__name__}: {exc}) — failing "
                f"closed BEFORE any limiter/model/tensor work") from exc
        if isinstance(count, bool) or not isinstance(count, int) \
                or not 0 <= index < count:
            raise LearningReadinessError(
                f"current CUDA device index {index!r} outside the visible "
                f"device range (device_count={count!r}) — failing closed "
                f"BEFORE any limiter/model/tensor work")
    return torch.device("cuda", index)


def _resolve_stage_device(device, *, torch_cuda=None):
    """Stage-body device resolution (A-DEVICE-1): strict availability
    check FIRST (unchanged), then indexless-cuda resolution to the actual
    current torch device index so the limiter, model placement and every
    tensor input use the SAME indexed device. Fails closed before work."""
    return _resolve_indexed_cuda_device(
        _resolve_device_strict(device), torch_cuda=torch_cuda)


def _place_model_on_device(model, device):
    """Place the model's parameters AND buffers on ``device`` so its weights
    and every input/perturbation tensor fed to it reside on the SAME device
    BEFORE any forward/backward — the guard against the cuda
    'Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor)'
    mismatch. ``nn.Module.to`` is value-preserving and returns the same
    module instance: on an already-placed model (the entire cpu path) it
    changes NOTHING observable, so CPU behaviour stays byte-identical."""
    return model.to(device)


# ---------------------------------------------------------------------------
# LEARN-1R2 — REAL own-process torch GPU-allocator VRAM limit
# ---------------------------------------------------------------------------

def install_vram_limit(max_vram_mib, device, *, torch_cuda=None):
    """Install the OWN-process torch GPU-allocator limit BEFORE any
    model/tensor allocation (LEARN-1R2).

    Semantics: memory of THIS process's torch CUDA caching allocator only
    (allocated + reserved, peaks separately) — never total physical VRAM.
    Mechanism: ``torch.cuda.set_per_process_memory_fraction`` on the
    RESOLVED device, computed against the device's total memory; the cap is
    re-checked at stage boundaries via the own allocator counters
    (``memory_reserved``/``memory_allocated`` and their peaks).

    ``device`` must be the ACTUAL resolved device; an indexless ``cuda``
    request is resolved (A-DEVICE-1) to the ACTUAL current torch device
    index via the injectable backend's ``current_device()`` BEFORE any
    device API is called — an explicit index is preserved, and an
    unresolvable/invalid resolution FAILS CLOSED here (no silent
    cpu/index-0 fallback). ``cpu`` => honest
    ``not_applicable`` (never a measured zero). A cuda device whose limit
    cannot be reliably installed/verified FAILS CLOSED here — before any
    stage work (no warn-and-continue, no silent raise, no foreign
    cache-empty/reclaim). ``torch_cuda`` is an injection seam for tests
    (fake allocator); production passes ``torch.cuda``.
    """
    cap_mib = max_vram_mib
    requested = device if isinstance(device, torch.device) \
        else torch.device(str(device))
    # A-DEVICE-1: resolve an indexless cuda request to the ACTUAL current
    # torch device index BEFORE any device API work (fail-closed).
    dev = _resolve_indexed_cuda_device(requested, torch_cuda=torch_cuda)
    record = {
        "requested_device": str(requested),
        "resolved_device": str(dev),
        "cap_mib": cap_mib,
        "semantics": "OWN-process torch GPU caching allocator ONLY "
                     "(allocated + reserved + peaks separately); NOT total "
                     "physical VRAM",
        "install_method": VRAM_INSTALL_METHOD,
        "installed_before_allocations": True,
    }
    if dev.type != "cuda":
        # CPU: honest not_applicable — NEVER a measured zero. A cap value
        # given for cpu is recorded but not installable/applicable.
        if cap_mib is not None:
            record["cap_mib"] = _require_positive_number(
                cap_mib, "max_vram_mib")
        record.update(status="not_applicable",
                      enforced=False,
                      reason=VRAM_NOT_APPLICABLE_REASON)
        return record
    # cuda: the cap is MANDATORY and must be installable/verifiable.
    cap_mib = _require_positive_number(cap_mib, "max_vram_mib")
    record["cap_mib"] = cap_mib
    cuda = torch_cuda if torch_cuda is not None else torch.cuda
    try:
        if not cuda.is_available():
            raise LearningReadinessError(
                "torch.cuda.is_available() is False on the resolved cuda "
                "device — refusing a silent CPU fallback (fail-closed)")
        props = cuda.get_device_properties(dev)
        total_bytes = int(getattr(props, "total_memory", 0))
        if total_bytes <= 0:
            raise LearningReadinessError(
                "device total memory unreadable — VRAM limit not "
                "installable (fail-closed)")
        cap_bytes = int(cap_mib * 1024 * 1024)
        fraction = cap_bytes / total_bytes
        if not (0.0 < fraction <= 1.0):
            raise LearningReadinessError(
                f"VRAM cap {cap_mib} MiB is not expressible as a per-process "
                f"allocator fraction of the device total ({total_bytes} "
                f"bytes) — failing closed (no silently raised limit)")
        cuda.set_per_process_memory_fraction(fraction, dev)
        # Verify the installation took effect (read the counters back).
        cuda.reset_peak_memory_stats(dev)
        reserved_after = int(cuda.memory_reserved(dev))
        allocated_after = int(cuda.memory_allocated(dev))
    except LearningReadinessError:
        raise
    except Exception as exc:
        raise LearningReadinessError(
            f"VRAM limit installation/verification FAILED on {dev}: "
            f"{type(exc).__name__}: {exc} — failing closed BEFORE any stage "
            f"work (no warn-and-continue)") from exc
    record.update(
        status="installed",
        enforced=True,
        device_total_mib=round(total_bytes / (1024 * 1024), 3),
        installed_fraction=round(fraction, 9),
        baseline_reserved_mib=round(reserved_after / (1024 * 1024), 3),
        baseline_allocated_mib=round(allocated_after / (1024 * 1024), 3),
        verification="counter readback after set_per_process_memory_fraction "
                     "+ peak-baseline reset succeeded",
    )
    return record


def check_vram_boundary(vram_record, device, *, torch_cuda=None):
    """Boundary check of the OWN allocator counters against the installed
    cap (LEARN-1R2). Raises :class:`CapAbortError` — the caller seals an
    ``aborted`` report with a NON-ZERO exit and the last partial diagnosis.
    A cap hit is labelled as such ONLY when the own counters actually
    exceeded the cap; other technical errors keep their own names. Returns
    the observed own-memory snapshot (allocated/reserved + peaks, MiB)."""
    if not isinstance(vram_record, dict) or \
            vram_record.get("status") != "installed":
        return {"status": "not_applicable_or_not_installed",
                "reason": (vram_record or {}).get("reason") if isinstance(
                    vram_record, dict) else "no vram record"}
    dev = device if isinstance(device, torch.device) \
        else torch.device(str(vram_record["resolved_device"]))
    # A-DEVICE-1: keep the counter reads on the SAME indexed device the
    # limit was installed on (an indexless cuda request is resolved via
    # the actual current device index, fail-closed).
    dev = _resolve_indexed_cuda_device(dev, torch_cuda=torch_cuda)
    cuda = torch_cuda if torch_cuda is not None else torch.cuda
    cap_mib = float(vram_record["cap_mib"])
    try:
        reserved_mib = int(cuda.memory_reserved(dev)) / (1024 * 1024)
        allocated_mib = int(cuda.memory_allocated(dev)) / (1024 * 1024)
        peak_reserved_mib = int(cuda.max_memory_reserved(dev)) / (1024 * 1024)
        peak_allocated_mib = int(cuda.max_memory_allocated(dev)) / (1024 * 1024)
    except Exception as exc:
        raise LearningReadinessError(
            f"VRAM telemetry read FAILED on {dev}: {type(exc).__name__}: "
            f"{exc} — failing closed (telemetry failure stops the job)") \
            from exc
    snapshot = {
        "status": "ok",
        "device": str(dev),
        "cap_mib": cap_mib,
        "allocated_mib": round(allocated_mib, 3),
        "reserved_mib": round(reserved_mib, 3),
        "peak_allocated_mib": round(peak_allocated_mib, 3),
        "peak_reserved_mib": round(peak_reserved_mib, 3),
        "scope": "OWN-process torch caching allocator counters only",
    }
    exceeded = max(reserved_mib, allocated_mib,
                   peak_reserved_mib, peak_allocated_mib)
    if exceeded > cap_mib:
        raise CapAbortError(
            f"OWN torch GPU allocator cap hit on {dev}: observed "
            f"reserved={reserved_mib:.3f} MiB allocated={allocated_mib:.3f} "
            f"MiB peak_reserved={peak_reserved_mib:.3f} MiB "
            f"peak_allocated={peak_allocated_mib:.3f} MiB > cap "
            f"{cap_mib:.3f} MiB (own-allocator scope; partial diagnosis "
            f"kept, no success seal)")
    return snapshot



def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tensor_sha256(tensor) -> str:
    flat = tensor.detach().to("cpu").contiguous().view(-1)
    if flat.dtype == torch.float32:
        return _sha256_hex(flat.numpy().astype("<f4").tobytes())
    return _sha256_hex(flat.numpy().tobytes())


# ---------------------------------------------------------------------------
# Source identities + deterministic selection (LEARN-1A)
# ---------------------------------------------------------------------------

def selection_id(decision_at, target_return) -> str:
    """Stable per-row source id bound to the STORED decision moment + raw
    target bits (hex). Pure function: identical inputs => identical id."""
    payload = f"{decision_at.isoformat()}|{float(target_return).hex()}"
    return "sha256:" + _sha256_hex(payload.encode("utf-8"))


def _eligible_train_rows(candles, train_rows, min_history: int) -> list:
    return [row for row in train_rows
            if _causal_history_count(candles, row.decision_at) >= min_history]


def select_trace_samples(candles, train_rows, *, count: int = TRACE_SAMPLE_COUNT,
                         min_history: int = 50, spec: dict | None = None) -> dict:
    """Deterministically select ``count`` eligible TRAIN examples by their
    STORED source-ids: every eligible row gets a stable id (decision moment
    + raw target bits), ids are sorted, and the first ``count`` win — a pure
    function of the stored source data, reproducible across runs and
    independent of incidental input ordering. Ineligible rows (causal history
    < ``min_history``) are excluded and COUNTED; validation rows are never
    touched. Fails closed when fewer than ``count`` eligible rows exist."""
    count = _require_positive_int(count, "count")
    min_history = _require_positive_int(min_history, "min_history")
    if spec is not None:
        spec = validate_spec(spec)
    eligible = _eligible_train_rows(candles, train_rows, min_history)
    if len(eligible) < count:
        raise LearningReadinessError(
            f"trace selection needs >= {count} eligible TRAIN rows, got "
            f"{len(eligible)} (min_history={min_history}) — failing closed")
    indexed = []
    for position, row in enumerate(eligible):
        indexed.append({
            "source_id": selection_id(row.decision_at, row.target_return),
            "position": position,
            "decision_at": row.decision_at.isoformat(),
            "target_hex": float(row.target_return).hex(),
        })
    # Deterministic order: sort by the stored source-id; the original index
    # order is recorded alongside (secured, never guessed).
    ordered = sorted(indexed, key=lambda item: (item["source_id"],
                                                item["position"]))
    samples = [{"source_id": item["source_id"], "position": item["position"],
                "decision_at": item["decision_at"],
                "target_hex": item["target_hex"], "split": "train"}
               for item in ordered[:count]]
    return {
        "samples": samples,
        "selected": len(samples),
        "excluded_ineligible": len(train_rows) - len(eligible),
        "eligible_total": len(eligible),
        "min_history": min_history,
        "selection_rule": "sort eligible TRAIN rows by stored source-id "
                          "(decision_at + target bits), take first N",
        "spec_signature": (input_signature(spec) if spec is not None
                           else input_signature(ARM_CANDLES_EMA50)),
    }


def fit_reference_stats(candles, train_rows, spec: dict):
    """The FULL-TRAIN reference z-score stats (eligible TRAIN rows only —
    validation rows contribute nothing by construction). Reuses the existing
    ``fit_numeric_zscore``; degenerate constant features fail closed."""
    spec = validate_spec(spec)
    periods = tuple(int(p) for p in spec.get("ema_periods", ()))
    if not periods:
        return None
    rows = list(train_rows)
    if not rows:
        raise LearningReadinessError(
            "reference stats require a non-empty eligible TRAIN row set")
    return fit_numeric_zscore(candles, rows, periods, spec=spec)


# ---------------------------------------------------------------------------
# Model-state honesty: verified checkpoint OR explicitly UNTRAINED (LEARN-1A)
# ---------------------------------------------------------------------------

def model_state_checksum(model) -> str:
    """Canonical sha256 over the model's state (name/dtype/shape/bytes of
    every parameter, sorted) — the model-identity record used in curves and
    checkpoint verification."""
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state.keys()):
        tensor = state[name]
        flat = tensor.detach().to("cpu").contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(repr(tuple(tensor.shape)).encode("ascii"))
        digest.update(_tensor_sha256(tensor).encode("ascii"))
    return "sha256:" + digest.hexdigest()


def save_model_checkpoint(model, path, spec: dict, *, seed: int) -> dict:
    """Persist a DIAGNOSTIC checkpoint (state blob + JSON sidecar with the
    spec signature, seed and a checksum that reseals over the state). Stored
    SEPARATELY from H artifacts; the sidecar is the verified-identity record
    a later loader must match."""
    spec = validate_spec(spec)
    path = str(path)
    state = {k: v.detach().cpu().clone()
             for k, v in model.state_dict().items()}
    torch.save({"format": CHECKPOINT_FORMAT, "state": state}, path)
    record = {
        "format": CHECKPOINT_FORMAT,
        "spec_signature": input_signature(spec),
        "seed": int(seed),
        "state_checksum": model_state_checksum(model),
        "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
        "saved_utc": _utc_now(),
        "note": "diagnostic checkpoint; reload requires matching spec "
                "signature + resealing checksum (verified identity)",
    }
    sidecar = Path(path).with_suffix(".json")
    sidecar.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
    return record


def resolve_model_state(checkpoint_path, spec: dict, *, seed: int = 0):
    """Return ``(model, record)``.

    * ``checkpoint_path`` None or the file does NOT exist -> a freshly
      initialized seed-``seed`` state, EXPLICITLY marked UNTRAINED
      (``trained: False``, ``state: "untrained_seed0_init"``). No historical
      model reaction is reconstructed or invented.
    * The checkpoint file exists -> the sidecar identity record MUST exist,
      carry the CURRENT spec signature, and its checksum must reseal over the
      loaded state; anything unconfirmed FAILS CLOSED
      (LearningReadinessError) — never a silent acceptance of a foreign or
      stale checkpoint.
    """
    spec = validate_spec(spec)
    model = CnnV2Model(spec, seed=int(seed))
    if checkpoint_path is None:
        record = {
            "trained": False,
            "state": "untrained_seed0_init",
            "seed": int(seed),
            "spec_signature": input_signature(spec),
            "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
            "note": "freshly-initialized seed state; explicitly UNTRAINED — "
                    "no historical model reaction reconstructed or invented",
        }
    else:
        path = Path(str(checkpoint_path))
        if not path.is_file():
            record = {
                "trained": False,
                "state": "untrained_seed0_init",
                "seed": int(seed),
                "spec_signature": input_signature(spec),
                "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
                "requested_checkpoint": str(path),
                "note": "requested checkpoint MISSING; freshly-initialized "
                        "seed state, explicitly UNTRAINED — no historical "
                        "model reaction reconstructed or invented",
            }
        else:
            sidecar_path = path.with_suffix(".json")
            if not sidecar_path.is_file():
                raise LearningReadinessError(
                    f"checkpoint sidecar missing/unreadable: {sidecar_path} "
                    f"(verified identity required; failing closed)")
            try:
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise LearningReadinessError(
                    f"checkpoint sidecar corrupt: {sidecar_path}") from exc
            if not isinstance(sidecar, dict) or \
                    sidecar.get("format") != CHECKPOINT_FORMAT:
                raise LearningReadinessError(
                    f"checkpoint sidecar format unsupported: {sidecar_path}")
            if sidecar.get("spec_signature") != input_signature(spec):
                raise LearningReadinessError(
                    "checkpoint spec signature disagrees with the requested "
                    "spec (wrong recipe/identity; failing closed)")
            blob = torch.load(str(path), map_location="cpu",
                              weights_only=False)
            if not isinstance(blob, dict) or \
                    blob.get("format") != CHECKPOINT_FORMAT:
                raise LearningReadinessError(
                    f"checkpoint payload format unsupported: {path}")
            model.load_state_dict(blob["state"], strict=True)
            recomputed = model_state_checksum(model)
            if recomputed != sidecar.get("state_checksum"):
                raise LearningReadinessError(
                    "checkpoint state checksum does not reseal (tampered or "
                    "inconsistent; failing closed)")
            record = {
                "trained": True,
                "state": "loaded_verified_checkpoint",
                "seed": int(sidecar.get("seed", seed)),
                "spec_signature": sidecar.get("spec_signature"),
                "state_checksum": recomputed,
                "numeric_semantic_version": sidecar.get(
                    "numeric_semantic_version"),
                "checkpoint": str(path),
                "note": "loaded with verified identity + matching loader",
            }
    # Attach the identity record so traces can cite the model state without
    # rebuilding it (plain attribute only — state/checksum stay untouched).
    try:
        object.__setattr__(model, "_lr_model_record", record)
    except Exception:  # pragma: no cover - defensive; never fatal
        pass
    return model, record


# ---------------------------------------------------------------------------
# Real-path preprocessing in isolated copies (LEARN-1A)
# ---------------------------------------------------------------------------

def preprocess_row(row, candles, spec: dict, stats) -> dict:
    """One row's MODEL-FACING payload through the REAL preprocessing path,
    computed in an ISOLATED evaluation (no array-cache entry is created or
    mutated under any identity; no trust check is disabled; no cache
    rebuild):

    * ``image_flat_raw``  — RAW uint8 CHW producer values (render -> pixels),
    * ``raw_ema``         — RAW decision-candle EMA vector,
    * ``normalization``   — the USED train-only stats manifest (or None),
    * ``tensor_image`` / ``tensor_numeric`` / ``tensor_target`` — the ACTUAL
      float32 tensors the existing batch path would feed the model (the
      exact ``_batch_tensors`` conversion steps: uint8 -> float32 -> /255;
      z-scored numeric -> float32),
    * provenance fields (source id, decision moment, target bits, spec
      signature, semantic version, png digest).

    ``stats`` None means the EMA-free arm (raw numeric passthrough).
    """
    spec = validate_spec(spec)
    decision_at = row.decision_at
    png = render_candles(candles, spec=spec, decision_at=decision_at)
    image_flat = tensor_values(png, spec=spec)
    raw_ema = tuple(float(v) for v in _ema_vector(
        candles, spec.get("ema_periods", ()), decision_at))
    if stats is not None and raw_ema:
        numeric = tuple(stats.apply(raw_ema))
    else:
        numeric = raw_ema
    arch = derive_architecture(spec)
    channels, height, width = arch["input_shape"]
    numeric_dim = arch["numeric_input_dim"]
    tensor_image = torch.tensor(image_flat, dtype=torch.float32) \
        .div_(255.0).reshape(channels, height, width).unsqueeze(0)
    if numeric_dim:
        if len(numeric) != numeric_dim:
            raise LearningReadinessError(
                "numeric EMA dimension disagrees with the spec")
        tensor_numeric = torch.tensor(numeric, dtype=torch.float32) \
            .unsqueeze(0)
    else:
        if numeric:
            raise LearningReadinessError(
                "unexpected numeric input for an EMA-free spec")
        tensor_numeric = None
    target = float(row.target_return)
    tensor_target = torch.tensor(target, dtype=torch.float32).unsqueeze(0)
    return {
        "image_flat_raw": tuple(int(v) for v in image_flat),
        "raw_ema": raw_ema,
        "numeric_used": numeric,
        "normalization": (stats.to_manifest() if stats is not None else None),
        "tensor_image": tensor_image,
        "tensor_numeric": tensor_numeric,
        "tensor_target": tensor_target,
        "target": target,
        "target_hex": target.hex(),
        "source_id": selection_id(decision_at, target),
        "decision_at": decision_at.isoformat(),
        "spec_signature": input_signature(spec),
        "png_sha256": _sha256_hex(png),
        "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
        "provenance_complete": True,
    }


def compare_preprocessed(base: dict, modified: dict) -> dict:
    """Quantitative comparison of two REAL-path preprocessings. The IMAGE
    change is proven by tensor difference; the native EMA recompute is
    reported SEPARATELY (it is a consequence of the same causal-history
    change, never presented as an isolated image intervention). Targets are
    compared too: perturbation must NEVER change targets."""
    if base["target_hex"] != modified["target_hex"]:
        raise LearningReadinessError(
            "perturbation changed the TARGET — forbidden (targets are never "
            "recomputed from perturbed candles)")
    image_changed = not torch.equal(base["tensor_image"],
                                    modified["tensor_image"])
    diff = (base["tensor_image"] - modified["tensor_image"]).abs()
    changed_elements = int((diff > 0).sum().item()) if image_changed else 0
    max_abs = float(diff.max().item()) if image_changed else 0.0
    raw_ema_changed = tuple(base["raw_ema"]) != tuple(modified["raw_ema"])
    return {
        "image_tensor_changed": image_changed,
        "image_max_abs_diff": max_abs,
        "changed_image_elements": changed_elements,
        "raw_ema_changed": raw_ema_changed,
        "native_ema_recompute_reported_separately": True,
        "note": "the image change is geometrically PROVEN by the tensor "
                "difference; the native EMA recompute is a SEPARATE reported "
                "consequence of the same causal-history change and is never "
                "sold as an isolated image intervention; future data is "
                "never used for feature computation",
    }


def perturb_visible_window(row, candles, *, delta=Decimal("0.25")):
    """Physically-valid OHLC change INSIDE the visible window, computed in
    an ISOLATED copy (the input series is never mutated). Returns
    ``(new_candles, changed_index)``.

    The changed candle is the most recent candle of the visible window
    (completed AND available by ``decision_at`` — the renderer's own causal
    gate; no future data). Its close is shifted by ``delta``, falling back
    to the opposite direction and requiring the result to stay inside the
    candle's own ``[low, high]`` band so OHLC ordering remains physically
    valid (open/high/low/times/availability stay intact). If no visible
    candle admits such a change, this FAILS CLOSED — no fabricated geometry
    change is ever produced.
    """
    if not isinstance(delta, Decimal) or not delta.is_finite() or delta == 0:
        raise LearningReadinessError("delta: expected a nonzero finite Decimal")
    n_candles = int(ARM_CANDLES_EMA50["n_candles"])
    usable = [i for i, c in enumerate(candles)
              if c.close_time <= row.decision_at
              and c.available_at <= row.decision_at]
    if not usable:
        raise LearningReadinessError(
            "no candle completed+available by decision_at — cannot perturb")
    visible = usable[-n_candles:]
    for index in reversed(visible):
        candle = candles[index]
        for candidate in (candle.close + delta, candle.close - delta):
            if not (candle.low <= candidate <= candle.high):
                continue  # outside the physically-valid band
            if candidate == candle.close:
                continue  # would fabricate no change
            new_candle = Candle(
                instrument=candle.instrument, interval=candle.interval,
                open_time=candle.open_time, close_time=candle.close_time,
                available_at=candle.available_at, open=candle.open,
                high=candle.high, low=candle.low, close=candidate,
                volume=candle.volume)
            # Belt-and-braces OHLC validity re-check on the CONSTRUCTED
            # candle (low <= min(o,c) <= max(o,c) <= high).
            if not (new_candle.low
                    <= min(new_candle.open, new_candle.close)
                    <= max(new_candle.open, new_candle.close)
                    <= new_candle.high):
                continue
            new_series = tuple(
                new_candle if i == index else c
                for i, c in enumerate(candles))
            return new_series, index
    raise LearningReadinessError(
        "no physically-valid OHLC change available inside the visible "
        "window — failing closed (no fabricated geometry change)")


# ---------------------------------------------------------------------------
# LEARN-1R1 — deterministically PRE-BOUNDED, tensor-verified perturbation
# ---------------------------------------------------------------------------

def _perturbation_candidate_sequence(row, candles, *,
                                     delta: Decimal = Decimal("0.25")) -> list:
    """The FIXED, pre-bounded candidate sequence for one probe (LEARN-1R1).

    Order (recorded verbatim in every report): visible-window candles
    newest -> oldest; per candle: ``close + delta`` then ``close - delta``.
    A candidate is PHYSICALLY VALID only if the shifted close stays inside
    the candle's own ``[low, high]`` band and differs from the original
    close (OHLC ordering re-checked on the constructed candle). The bound
    is ``PERTURB_MAX_ATTEMPTS`` candidates — never an infinite search.
    Selection is NEVER by target, validation or prediction-change success:
    a candidate wins ONLY when the REAL preprocessed image tensor differs.
    """
    if not isinstance(delta, Decimal) or not delta.is_finite() or delta == 0:
        raise LearningReadinessError("delta: expected a nonzero finite Decimal")
    n_candles = int(ARM_CANDLES_EMA50["n_candles"])
    usable = [i for i, c in enumerate(candles)
              if c.close_time <= row.decision_at
              and c.available_at <= row.decision_at]
    if not usable:
        raise LearningReadinessError(
            "no candle completed+available by decision_at — cannot perturb")
    visible = usable[-n_candles:]
    sequence = []
    for index in reversed(visible):
        candle = candles[index]
        for shift in (delta, -delta):
            candidate_close = candle.close + shift
            if candidate_close == candle.close:
                continue  # would fabricate no change
            if not (candle.low <= candidate_close <= candle.high):
                continue  # outside the physically-valid band
            new_candle = Candle(
                instrument=candle.instrument, interval=candle.interval,
                open_time=candle.open_time, close_time=candle.close_time,
                available_at=candle.available_at, open=candle.open,
                high=candle.high, low=candle.low, close=candidate_close,
                volume=candle.volume)
            # Belt-and-braces OHLC validity re-check on the CONSTRUCTED
            # candle (low <= min(o,c) <= max(o,c) <= high).
            if not (new_candle.low
                    <= min(new_candle.open, new_candle.close)
                    <= max(new_candle.open, new_candle.close)
                    <= new_candle.high):
                continue
            sequence.append((index, shift, new_candle))
            if len(sequence) >= PERTURB_MAX_ATTEMPTS:
                break
        if len(sequence) >= PERTURB_MAX_ATTEMPTS:
            break
    return sequence


def bounded_image_perturbation(row, candles, spec, stats, *,
                               delta: Decimal = Decimal("0.25"),
                               base: dict | None = None) -> dict:
    """LEARN-1R1: the actually-effective, deterministically PRE-BOUNDED
    image perturbation probe.

    Walks the FIXED candidate sequence (``_perturbation_candidate_sequence``)
    and runs EVERY candidate through the REAL preprocessing path in an
    ISOLATED copy with the SAME fixed TRAIN stats (source/caches are never
    mutated; targets are never recomputed). A candidate COUNTS as a
    geometric probe ONLY when its REAL image tensor differs from the base
    tensor — quantization is checked by comparing actual tensor values
    (``torch.equal``), never by the magnitude of the price change. The
    first tensor-differing candidate wins; no desired prediction direction
    or minimum delta is forced and a genuine zero prediction reaction is
    allowed and reported as-is.

    Returns a report dict. ``status`` is ``"measured"`` when a tensor-
    differing candidate was found, else ``"inconclusive"`` with explicit
    missing coverage (NOT a successful probe, NOT a crash — a regular
    negative finding). Per-probe records: candidate count/kind tried, the
    chosen change, changed image elements, the tensor difference and the
    prediction delta; the native EMA recompute is reported SEPARATELY.
    """
    spec = validate_spec(spec)
    if base is None:
        base = preprocess_row(row, candles, spec, stats)
    sequence = _perturbation_candidate_sequence(row, candles, delta=delta)
    attempts = []
    chosen = None
    for index, shift, new_candle in sequence:
        new_series = tuple(new_candle if i == index else c
                           for i, c in enumerate(candles))
        modified = preprocess_row(row, new_series, spec, stats)
        comparison = compare_preprocessed(base, modified)
        tensor_differs = bool(comparison["image_tensor_changed"])
        attempts.append({
            "candle_index": index,
            "close_shift": str(shift),
            "physically_valid_ohlc": True,   # pre-checked by construction
            "image_tensor_differs": tensor_differs,
            "changed_image_elements": comparison["changed_image_elements"],
            "image_max_abs_diff": comparison["image_max_abs_diff"],
            "quantized_to_same_tensor": not tensor_differs,
        })
        if tensor_differs:
            chosen = {"candle_index": index, "close_shift": str(shift),
                      "comparison": comparison, "modified": modified}
            break
    result = {
        "kind": "bounded_image_perturbation",
        "candidate_policy": {
            "order": PERTURB_CANDIDATE_ORDER,
            "allowed_change": PERTURB_ALLOWED_CHANGE,
            "max_attempts": PERTURB_MAX_ATTEMPTS,
            "candidates_generated": len(sequence),
            "selection_rule": "first candidate whose REAL image tensor "
                              "differs; never by target/validation/"
                              "prediction-change success",
        },
        "candidates_attempted": len(attempts),
        "attempts": attempts,
        "quantization_check": "actual tensor values compared via "
                              "torch.equal (NOT price magnitude)",
        "native_ema_recompute_reported_separately": True,
        "source_and_cache_untouched": True,
        "targets_unchanged": True,
    }
    if chosen is None:
        result.update(
            status="inconclusive",
            counts_as_geometric_probe=False,
            reason="no candidate within the pre-bounded sequence produced a "
                   "REAL image-tensor change (all quantized to the same "
                   "tensor) — explicit MISSING COVERAGE, reported as "
                   "inconclusive; NOT counted as a successful image probe, "
                   "and NOT a crash (a regular negative finding)",
        )
        return result
    comparison = chosen["comparison"]
    result.update(
        status="measured",
        counts_as_geometric_probe=True,
        chosen_change={"candle_index": chosen["candle_index"],
                       "close_shift": chosen["close_shift"],
                       "changed_image_elements":
                           comparison["changed_image_elements"],
                       "image_max_abs_diff": comparison["image_max_abs_diff"],
                       "raw_ema_changed": comparison["raw_ema_changed"],
                       "native_ema_recompute": "reported separately (see "
                                               "comparison / measurement "
                                               "block); never sold as an "
                                               "isolated image intervention"},
        comparison=comparison,
        modified_provenance={
            k: chosen["modified"][k] for k in
            ("source_id", "decision_at", "target_hex", "spec_signature",
             "png_sha256", "numeric_semantic_version")},
    )
    # Private in-process payload for the caller (prediction delta / branch
    # probes); popped before any serialization.
    result["_modified_payload"] = chosen["modified"]
    return result


def probe_prediction_delta(model, base: dict, modified: dict, *,
                           device: str = "cpu") -> dict:
    """Prediction delta for ONE bounded image perturbation (LEARN-1R1):
    the FIXED model, numeric branch held at base, image branch changed to
    the perturbed tensor. No direction or minimum magnitude is forced; a
    genuine zero reaction is reported as-is. The perturbation is counted as
    a geometric probe ONLY on the REAL tensor difference (checked by the
    caller), never on the size of this delta."""
    device = _resolve_device_strict(device)
    model = _place_model_on_device(model, device)
    xb = base["tensor_image"].to(device)
    nb = (base["tensor_numeric"].to(device)
          if base["tensor_numeric"] is not None else None)
    xm = modified["tensor_image"].to(device)
    with torch.no_grad():
        pred_base = float(model(xb, nb).reshape(-1)[0])
        pred_perturbed = float(model(xm, nb).reshape(-1)[0])
    return {
        "prediction_base": pred_base,
        "prediction_perturbed": pred_perturbed,
        "prediction_delta": pred_perturbed - pred_base,
        "prediction_delta_nonzero": bool(pred_perturbed != pred_base),
        "note": "reported quantitatively; no forced direction or minimum "
                "magnitude; a zero reaction is a genuine measurement",
    }


def _scale_candles(candles, factor: Decimal):
    """Isolated copy with EVERY price multiplied by a common factor (the
    invariance-control transform). Times/volume stay intact."""
    return tuple(Candle(instrument=c.instrument, interval=c.interval,
                        open_time=c.open_time, close_time=c.close_time,
                        available_at=c.available_at,
                        open=c.open * factor, high=c.high * factor,
                        low=c.low * factor, close=c.close * factor,
                        volume=c.volume) for c in candles)


def invariance_control(row, candles, transformed_candles, spec: dict,
                       stats) -> dict:
    """A suitable COMMON price transformation can leave the window-relative
    normalized image UNCHANGED — that is EXPECTED, not a bug. The numeric
    EMA under FIXED global TRAIN stats still changes; no whole-model
    invariance is assumed. Quantization (uint8 pixels / rounded coordinates)
    is accounted for by MEASURING the exact tensor difference instead of
    assuming bitwise equality blindly."""
    spec = validate_spec(spec)
    base = preprocess_row(row, candles, spec, stats)
    transformed = preprocess_row(row, transformed_candles, spec, stats)
    image_identical = torch.equal(base["tensor_image"],
                                  transformed["tensor_image"])
    diff = (base["tensor_image"] - transformed["tensor_image"]).abs()
    max_abs = float(diff.max().item())
    numeric_changed = (tuple(base["numeric_used"])
                       != tuple(transformed["numeric_used"]))
    return {
        "transform": "common price factor applied to every candle "
                     "(window-relative rendering)",
        "image_identical": bool(image_identical),
        "image_max_abs_diff": max_abs,
        "numeric_changed": bool(numeric_changed),
        "quantization_note": "pixels are uint8 and coordinates are rounded; "
                             "an unchanged image here is quantization-"
                             "consistent, NOT a bug, and exact equality is "
                             "measured rather than assumed",
        "note": "window-relative normalization makes the IMAGE invariant "
                "under a common price transform by construction; the fixed "
                "global TRAIN stats make the NUMERIC input NON-invariant; "
                "no whole-model invariance is assumed or claimed",
    }


# ---------------------------------------------------------------------------
# Traces + artificial branch probes (LEARN-1A)
# ---------------------------------------------------------------------------

def _trace_from_base(base: dict, model, device) -> dict:
    model = _place_model_on_device(model, device)
    tensor_image = base["tensor_image"].to(device)
    tensor_numeric = (base["tensor_numeric"].to(device)
                      if base["tensor_numeric"] is not None else None)
    with torch.no_grad():
        prediction = float(model(tensor_image, tensor_numeric).reshape(-1)[0])
    record = getattr(model, "_lr_model_record", None)
    if record is None:
        record = {"trained": None, "state": "unknown",
                  "note": "model passed without a resolved identity record"}
    return {
        **{k: v for k, v in base.items()},
        "prediction": prediction,
        "prediction_finite": math.isfinite(prediction),
        "model_state": record,
        "tensor_image_sha256": _tensor_sha256(base["tensor_image"]),
        "tensor_numeric_sha256": (
            _tensor_sha256(base["tensor_numeric"])
            if base["tensor_numeric"] is not None else None),
        "device": str(device),
    }


def trace_example(row, candles, spec: dict, stats, model, *,
                  device: str = "cpu") -> dict:
    """One example's full input->prediction trace: base payload (raw image,
    raw EMA, used stats, ACTUAL tensors) + the FIXED-model prediction under
    ``no_grad`` + the model-state identity. Weights and normalization stats
    stay UNCHANGED between variants (nothing here refits anything)."""
    spec = validate_spec(spec)
    device = _resolve_device_strict(device)
    base = preprocess_row(row, candles, spec, stats)
    return _trace_from_base(base, model, device)


def _input_grad_l2(model, tensor_image, tensor_numeric, vary: str):
    """Gradient of the scalar prediction wrt ONE input branch (the other
    branch held FIXED). Returns ``(l2, zero_count, total, finite)``. Any
    parameter .grad buffers populated by this probe are cleared afterwards
    so the probe never permanently changes model state."""
    model = _place_model_on_device(model, tensor_image.device)
    for p in model.parameters():
        p.grad = None
    if vary == "numeric":
        leaf = tensor_numeric.clone().requires_grad_(True)
        prediction = model(tensor_image, leaf).reshape(-1).sum()
    else:
        leaf = tensor_image.clone().requires_grad_(True)
        prediction = model(leaf, tensor_numeric).reshape(-1).sum()
    prediction.backward()
    grad = leaf.grad
    if grad is None:
        # The prediction does not depend on this branch AT ALL for this
        # model — a provably silent branch; quantify it as all-zero grads
        # (no verdict about wiring/features is drawn from this alone).
        total = int(leaf.numel())
        return 0.0, total, total, True
    flat = grad.reshape(-1)
    l2 = float(flat.norm().item())
    zero_count = int((flat == 0).sum().item())
    finite = bool(torch.isfinite(flat).all().item())
    for p in model.parameters():
        p.grad = None
    return l2, zero_count, int(flat.numel()), finite


def branch_probes(model, base: dict, modified: dict, *,
                  device: str = "cpu") -> dict:
    """TWO ISOLATED TENSOR interventions, explicitly ARTIFICIAL branch
    probes — NOT new market examples and NOT labelled ablation data:

    * numeric probe: image HELD FIXED at base, numeric EMA input CHANGED;
    * image probe: numeric HELD FIXED at base, image CHANGED.

    Prediction deltas and branch gradients / zero-grads are reported
    QUANTITATIVELY. No direction or minimum magnitude is forced; a delta
    alone proves neither learning nor quality, and zero gradients are NOT a
    blanket proof of a broken feature (inactive ReLU documented)."""
    device = _resolve_device_strict(device)
    model = _place_model_on_device(model, device)
    was_training = model.training
    xb = base["tensor_image"].to(device)
    nb = (base["tensor_numeric"].to(device)
          if base["tensor_numeric"] is not None else None)
    xm = modified["tensor_image"].to(device)
    nm = (modified["tensor_numeric"].to(device)
          if modified["tensor_numeric"] is not None else None)
    with torch.no_grad():
        pred_base = float(model(xb, nb).reshape(-1)[0])
        pred_numeric_variant = float(model(xb, nm).reshape(-1)[0])
        pred_image_variant = float(model(xm, nb).reshape(-1)[0])
    numeric_grad = _input_grad_l2(model, xb, nb, "numeric")
    image_grad = _input_grad_l2(model, xb, nb, "image")
    if model.training is not was_training:  # pragma: no cover - defensive
        raise LearningReadinessError("branch probes altered model mode")
    return {
        "kind": "artificial_branch_probe",
        "not_market_examples": True,
        "numeric_probe": {
            "kind": "artificial_branch_probe",
            "description": "image FIXED at base / numeric EMA input CHANGED "
                           "(artificial tensor intervention)",
            "image_tensor_identical": True,
            "numeric_tensor_changed": bool(not torch.equal(nb, nm)),
            "prediction_delta": pred_numeric_variant - pred_base,
            "gradient_l2": numeric_grad[0],
            "zero_grad_elements": numeric_grad[1],
            "finite": numeric_grad[3],
        },
        "image_probe": {
            "kind": "artificial_branch_probe",
            "description": "numeric HELD FIXED at base / image CHANGED "
                           "(artificial tensor intervention)",
            "numeric_tensor_identical": True,
            "image_tensor_changed": bool(not torch.equal(xb, xm)),
            "prediction_delta": pred_image_variant - pred_base,
            "gradient_l2": image_grad[0],
            "zero_grad_elements": image_grad[1],
            "finite": image_grad[3],
        },
        "gradient_report": {
            "finite": bool(numeric_grad[3] and image_grad[3]),
            "numeric_branch": {
                "grad_l2": numeric_grad[0],
                "zero_grad_elements": numeric_grad[1],
                "total_elements": numeric_grad[2],
            },
            "image_branch": {
                "grad_l2": image_grad[0],
                "zero_grad_elements": image_grad[1],
                "total_elements": image_grad[2],
            },
            "inactive_path_note": "zero gradients are NOT blanket proof of "
                                  "a broken feature: ReLU units can be "
                                  "inactive (dead) at these inputs, which "
                                  "silences a branch without implying a "
                                  "wiring fault — documented, not concluded",
            "note": "quantitative report only; no forced prediction "
                    "direction or minimum magnitude; a delta alone proves "
                    "neither learning nor quality; NO verdict on the EMA "
                    "arm is derivable from these probes alone",
        },
    }


# ---------------------------------------------------------------------------
# Tiny-set selection (LEARN-1B) — READ-ONLY over the verified array cache
# ---------------------------------------------------------------------------

def _row_input_hash(images_u8_row: bytes, numeric_row: bytes) -> str:
    """Hash of the ACTUAL tensor inputs (uint8 image bytes + float64 numeric
    bytes) for duplicate detection. Targets are NOT part of the input hash:
    same-input/contradictory-target cases must stay visible."""
    digest = hashlib.sha256()
    digest.update(images_u8_row)
    digest.update(numeric_row)
    return digest.hexdigest()


def select_tiny_set(cache, *, count: int = TINY_SET_SIZE,
                    window: int = TINY_WINDOW_ROWS) -> dict:
    """First ``count`` DISTINCT prepared TRAIN inputs within the first
    ``window`` eligible TRAIN rows of an OPENED (verified) array cache —
    STRICTLY read-only (memmap fancy-index copies; nothing is written, no
    stale entry is adopted under a false identity, no trust check is
    disabled, no cache rebuild).

    Duplicate detection hashes the ACTUAL tensor inputs. Same-input rows
    with CONTRADICTORY targets are surfaced. Too few distinct inputs or a
    constant target among the selection => ``inconclusive`` (instead of
    endless search / forced memorization). The scan is BOUNDED by the
    window (never endless). Validation rows are NEVER read for updates and
    selection is NEVER by validation success."""
    count = _require_positive_int(count, "count")
    window = _require_positive_int(window, "window")
    if not hasattr(cache, "read_batch") or not hasattr(cache, "train_count"):
        raise LearningReadinessError(
            "select_tiny_set requires an opened ArrayCache (read-only); "
            "refusing any other input (no silent fallback)")
    train_count = int(cache.train_count)
    scan_limit = min(window, train_count)
    if scan_limit < 1:
        raise LearningReadinessError(
            "array cache holds no eligible TRAIN rows — tiny set impossible")
    digest_by_position: dict[int, str] = {}
    positions_by_digest: dict[str, list[int]] = {}
    order: list[int] = []          # first-seen positions, in scan order
    targets_by_position: dict[int, float] = {}
    scanned = 0
    for chunk in _chunk_indices(range(scan_limit), TINY_BATCH_SIZE):
        images, numeric, raw_targets = cache.read_batch(chunk)
        for k, index in enumerate(chunk):
            scanned += 1
            numeric_row = (numeric[k].numpy().astype("<f8").tobytes()
                           if numeric is not None else b"")
            digest = _row_input_hash(
                images[k].contiguous().numpy().tobytes(), numeric_row)
            digest_by_position[index] = digest
            targets_by_position[index] = float(raw_targets[k])
            if digest not in positions_by_digest:
                positions_by_digest[digest] = []
                order.append(index)
            positions_by_digest[digest].append(index)
    selected = order[:count]
    duplicate_groups = sorted(
        ({"input_hash": digest, "positions": positions}
         for digest, positions in positions_by_digest.items()
         if len(positions) > 1),
        key=lambda g: g["positions"][0])
    contradictory = []
    for group in duplicate_groups:
        by_target: dict[str, list[int]] = {}
        for position in group["positions"]:
            by_target.setdefault(
                targets_by_position[position].hex(), []).append(position)
        if len(by_target) > 1:
            hexes = sorted(by_target)
            for other in hexes[1:]:
                for pa in by_target[hexes[0]]:
                    for pb in by_target[other]:
                        contradictory.append({
                            "input_hash": group["input_hash"],
                            "index_a": pa, "index_b": pb,
                            "target_a": float.fromhex(hexes[0]),
                            "target_b": float.fromhex(other),
                        })
    selected_targets = [targets_by_position[i] for i in selected]
    constant_target = bool(selected_targets) and len(
        {t.hex() for t in selected_targets}) == 1
    result = {
        "split_scope": "train-only",
        "scanned": scanned,
        "scan_limit": scan_limit,
        "count_requested": count,
        "selected_indices": selected,
        "distinct_inputs": len(order),
        "input_hashes": [digest_by_position[i] for i in selected],
        "duplicate_groups": duplicate_groups,
        "contradictory_target_pairs": len(contradictory),
        "contradictory_pairs_detail": contradictory,
        "constant_target": constant_target,
    }
    if len(order) < count:
        result.update(status="inconclusive",
                      reason=f"too few distinct prepared TRAIN inputs within "
                             f"the first {scan_limit} eligible rows "
                             f"({len(order)} distinct < {count} requested); "
                             f"refusing endless search / forced memorization")
    elif constant_target:
        result.update(status="inconclusive",
                      reason="constant target among the selected distinct "
                             "inputs — tiny-fit signal inconclusive by "
                             "construction (no endless search)")
    else:
        result.update(status="ok", reason=None)
    return result


# ---------------------------------------------------------------------------
# Bounded diagnostic fit loop (LEARN-1B) — isolated loop, IDENTICAL step
# ---------------------------------------------------------------------------

def constant_baseline_mse(targets) -> dict:
    """MSE of the MEAN fitted on the tiny TRAIN targets (the constant
    baseline). A POSITIVE FINITE baseline is required to certify the
    criterion; non-finite targets are a TechnicalFitError-class failure. A
    zero-variance / zero-MSE baseline simply is not 'positive' — reported,
    never silently passed."""
    values = [float(t) for t in targets]
    if not values:
        raise LearningReadinessError(
            "constant baseline requires at least one target")
    if not all(math.isfinite(v) for v in values):
        raise TechnicalFitError(
            "non-finite target in the tiny TRAIN set — technical error "
            "(NaN/Inf is never a learning result)")
    mean = math.fsum(values) / len(values)
    mse = math.fsum((v - mean) ** 2 for v in values) / len(values)
    return {
        "mean": mean,
        "mse_of_mean_prediction": mse,
        "positive_finite": bool(math.isfinite(mse) and mse > 0.0),
        "row_count": len(values),
    }


def _full_train_mse(model, batches) -> float:
    """Full tiny-TRAIN MSE at FIXED weights (no_grad, mini-batch-wise over
    the provided batches — the SAME definition style as ``_mse_over``:
    sum-of-squares / row count in fixed order). Online batch-loss is NOT
    used as a substitute."""
    was_training = model.training
    total = 0.0
    rows = 0
    with torch.no_grad():
        for x, n, y in batches:
            prediction = model(x, n)
            total += float(((prediction - y) ** 2).sum().item())
            rows += int(y.numel())
    if model.training is not was_training:  # pragma: no cover
        raise LearningReadinessError("evaluation altered model mode")
    if rows < 1:
        raise LearningReadinessError("empty tiny TRAIN batch set")
    return total / rows


def _cycle(iterable):
    """Deterministic infinite cycling over a fixed-order sequence (no RNG,
    no shuffling — the update sequence is a pure function of the inputs)."""
    while True:
        for item in iterable:
            yield item


def run_tiny_fit(model, batches, *, max_updates: int,
                 optimizer_factory=None, log_every: int = 10,
                 criterion_factor: float = CRITERION_FACTOR,
                 label: str = "tiny-fit", synthetic: bool = False) -> dict:
    """ISOLATED DIAGNOSTIC loop with an IDENTICAL Adam/MSE step to the
    existing trainer routine (zero_grad(set_to_none=True) -> MSELoss ->
    backward -> step; lr 0.01; fixed order; NO shuffling; NO second
    production trainer). Bounded HARD by ``max_updates`` (contract cap 200;
    unit tests use SMALLER own limits — never extended automatically).

    Pre-fixed criterion: ``final_full_train_mse <= criterion_factor *
    min(initial_full_train_mse, constant_mse)`` where ``constant_mse`` is
    the MSE of the mean fitted on the tiny TRAIN set (positive finite
    baseline REQUIRED to certify). The FIRST reach is reported, then the
    fit STOPS. NaN/Inf loss/grad => TechnicalFitError (technical error,
    never a learning result). Logs: initial / every ``log_every`` / end,
    zero- and mean-baselines, prediction mean/spread, finite per-branch
    gradients and the ACTUAL parameter delta."""
    max_updates = _require_positive_int(max_updates, "max_updates")
    batches = [tuple(item)[:3] if len(tuple(item)) == 4 else tuple(item)
               for item in batches]  # tolerate _batch_tensors 4-tuples
    if not batches:
        raise LearningReadinessError("tiny fit requires at least one batch")
    for x, n, y in batches:
        if not (bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all())
                and (n is None or bool(torch.isfinite(n).all()))):
            raise TechnicalFitError(
                "non-finite input/target tensors — technical error before "
                "any update")
    all_targets = [float(t) for (_, _, y) in batches for t in y.tolist()]
    baseline = constant_baseline_mse(all_targets)
    zero_return_mse = (math.fsum(t * t for t in all_targets)
                       / len(all_targets))
    parameters = list(model.parameters())
    if optimizer_factory is None:
        optimizer = torch.optim.Adam(parameters, lr=0.01)
    else:
        optimizer = optimizer_factory(parameters)
    loss_fn = torch.nn.MSELoss()
    initial_mse = _full_train_mse(model, batches)
    if not math.isfinite(initial_mse):
        raise TechnicalFitError(
            "initial full-train MSE is non-finite — technical error")
    initial_params = [p.detach().clone() for p in parameters]
    threshold = (criterion_factor
                 * min(initial_mse, baseline["mse_of_mean_prediction"])
                 if baseline["positive_finite"] else None)
    loss_log = [{"updates": 0, "full_train_mse": initial_mse,
                 "phase": "initial"}]
    updates = 0
    stopped_reason = None
    first_reach = None
    cycle = _cycle(batches)
    while updates < max_updates:
        x, n, y = next(cycle)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x, n)
        loss = loss_fn(prediction, y)
        if not bool(torch.isfinite(loss).item()):
            raise TechnicalFitError(
                f"non-finite loss at update {updates + 1} — technical error")
        loss.backward()
        for p in parameters:
            if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                raise TechnicalFitError(
                    f"non-finite gradient at update {updates + 1} — "
                    "technical error")
        optimizer.step()
        updates += 1
        need_log = (updates % log_every == 0 or updates == max_updates)
        if need_log or threshold is not None:
            current = _full_train_mse(model, batches)
            if not math.isfinite(current):
                raise TechnicalFitError(
                    f"non-finite full-train MSE at update {updates} — "
                    "technical error")
            if need_log:
                loss_log.append({"updates": updates,
                                 "full_train_mse": current,
                                 "phase": "periodic" if updates != max_updates
                                 else "end"})
            # Criterion at EVERY update (tiny sets keep this bounded);
            # first reach reported, then the fit STOPS.
            if threshold is not None and current <= threshold:
                first_reach = updates
                stopped_reason = "criterion_reached"
                loss_log.append({"updates": updates,
                                 "full_train_mse": current,
                                 "phase": "criterion_reached"})
                break
    if stopped_reason is None:
        stopped_reason = "update_limit_reached"
        if loss_log[-1]["updates"] != updates:
            loss_log.append({"updates": updates,
                             "full_train_mse": loss_log[-1]["full_train_mse"],
                             "phase": "end"})
    final_mse = loss_log[-1]["full_train_mse"]
    # End-state measurements: prediction mean/spread + per-branch gradients
    # (finite) + the ACTUAL parameter delta.
    with torch.no_grad():
        predictions = torch.cat([model(x, n).reshape(-1)
                                 for x, n, _ in batches])
    prediction_mean = float(predictions.mean().item())
    prediction_spread = (float(predictions.std(unbiased=False).item())
                         if predictions.numel() > 1 else 0.0)
    x_last, n_last, y_last = batches[-1]
    num_grad = (_input_grad_l2(model, x_last, n_last, "numeric")
                if n_last is not None else (0.0, 0, 0, True))
    img_grad = _input_grad_l2(model, x_last, n_last, "image")
    delta_sq = 0.0
    for p0, p1 in zip(initial_params, parameters):
        delta_sq += float(((p1.detach() - p0) ** 2).sum().item())
    parameter_delta_l2 = math.sqrt(delta_sq)
    for p in parameters:
        p.grad = None
    return {
        "label": label,
        "kind": label,  # machine-readable alias used by stage reports
        "synthetic": bool(synthetic),
        "updates": updates,
        "max_updates": max_updates,
        "stopped_reason": stopped_reason,
        "first_reach_update": first_reach,
        "initial_full_train_mse": initial_mse,
        "final_full_train_mse": final_mse,
        "zero_return_mse": zero_return_mse,
        "constant_baseline": baseline,
        "criterion": {
            "form": "final_full_train_mse <= 0.1 * min(initial_mse, "
                    "constant_mse)",
            "factor": criterion_factor,
            "threshold": threshold,
            "baseline_positive_finite": baseline["positive_finite"],
            "met": bool(first_reach is not None),
            "note": "diagnostic criterion, NOT a market-quality gate",
        },
        "loss_log": loss_log,
        "prediction_mean": prediction_mean,
        "prediction_spread": prediction_spread,
        "branch_gradients": {
            "finite": bool(num_grad[3] and img_grad[3]),
            "numeric_branch": {"grad_l2": num_grad[0],
                               "zero_grad_elements": num_grad[1]},
            "image_branch": {"grad_l2": img_grad[0],
                             "zero_grad_elements": img_grad[1]},
            "inactive_path_note": "zero gradients are quantified, never a "
                                  "blanket proof: inactive ReLU units can "
                                  "silence a branch at these inputs",
        },
        "parameter_delta_l2": parameter_delta_l2,
        "optimizer": "adam",
        "learning_rate": 0.01,
        "loss": "mse_forward_return",
        "batch_size_observed": [int(y.numel()) for (_, _, y) in batches],
        "shuffled": False,
        "note": "isolated diagnostic loop with an IDENTICAL Adam/MSE step; "
                "throwaway state; TRAIN evaluation is NOT independent "
                "validation",
    }


class FitBudget:
    """Hard budget guard: at most ``limit`` fits per stage run; a further
    acquire FAILS CLOSED (never auto-extends, never retries)."""

    def __init__(self, limit: int = MAX_TINY_FITS):
        self.limit = _require_positive_int(limit, "limit")
        self.used = 0
        self.names: list[str] = []

    def acquire(self, name: str) -> str:
        if self.used >= self.limit:
            raise LearningReadinessError(
                f"fit budget exhausted ({self.limit} fits: {self.names}); "
                f"refusing '{name}' — no auto-extension, no auto-retry")
        self.used += 1
        self.names.append(name)
        return name


# ---------------------------------------------------------------------------
# Clearly SYNTHETIC positive controls (LEARN-1B) — unchanged model class
# ---------------------------------------------------------------------------

def _control_dimensions(spec: dict):
    arch = derive_architecture(validate_spec(spec))
    channels, height, width = arch["input_shape"]
    return channels, height, width, arch["numeric_input_dim"]


def synthesize_numeric_control_task(*, seed: int = 0, count: int = 64,
                                    spec: dict | None = None) -> dict:
    """SYNTHETIC control (1): image CONSTANT across examples, numeric
    deterministically varying, artificial target PROPORTIONAL to the
    normalized EMA input. Fixed generator-spec/seed, target scale 0.01.
    NO market claim whatsoever — this demonstrates the numeric signal path
    carries a learnable signal through the UNCHANGED model class."""
    spec = validate_spec(spec or ARM_CANDLES_EMA50)
    count = _require_positive_int(count, "count")
    channels, height, width, numeric_dim = _control_dimensions(spec)
    rng = random.Random((int(seed) * 1000003 + 12345) & 0xFFFFFFFF)
    constant_image = bytes(rng.randrange(256)
                           for _ in range(channels * height * width))
    examples = []
    for i in range(count):
        numeric_value = ((i * 37) % 11 - 5) * 0.5
        target = 0.01 * numeric_value
        examples.append({
            "image_uint8_chw": constant_image,
            "numeric": tuple([numeric_value] * max(numeric_dim, 1)),
            "target": target,
        })
    generator_spec = {
        "kind": "synthetic_control_numeric_varying_image_constant",
        "seed": int(seed),
        "count": count,
        "target_scale": 0.01,
        "image_mode": "constant",
        "numeric_rule": "((i*37) % 11 - 5) * 0.5",
        "target_rule": "0.01 * numeric[0]",
        "market_claim": False,
        "note": "clearly SYNTHETIC; demonstrates the numeric signal path "
                "only; no market interpretation",
    }
    return {"generator_spec": generator_spec, "examples": examples,
            "input_shape": [channels, height, width],
            "numeric_dim": numeric_dim}


def synthesize_image_control_task(*, seed: int = 0, count: int = 64,
                                  spec: dict | None = None) -> dict:
    """SYNTHETIC control (2): numeric CONSTANT, simply varying image
    intensity pattern (uniform gray level per example), artificial target
    PROPORTIONAL to the image mean. Fixed generator-spec/seed, target scale
    0.01. NO market claim — demonstrates the image signal path."""
    spec = validate_spec(spec or ARM_CANDLES_EMA50)
    count = _require_positive_int(count, "count")
    channels, height, width, numeric_dim = _control_dimensions(spec)
    constant_numeric = ((int(seed) * 17) % 7 - 3) * 0.25
    examples = []
    for i in range(count):
        level = 2 + ((i * 53 + int(seed) * 29) % 250)
        image = bytes([level]) * (channels * height * width)
        mean01 = level / 255.0
        target = 0.01 * mean01
        examples.append({
            "image_uint8_chw": image,
            "numeric": tuple([constant_numeric] * max(numeric_dim, 1)),
            "target": target,
        })
    generator_spec = {
        "kind": "synthetic_control_image_varying_numeric_constant",
        "seed": int(seed),
        "count": count,
        "target_scale": 0.01,
        "image_mode": "varying_uniform_intensity",
        "numeric_mode": "constant",
        "image_rule": "uniform gray level 2 + ((i*53 + seed*29) % 250)",
        "target_rule": "0.01 * image_mean_[0,1]",
        "market_claim": False,
        "note": "clearly SYNTHETIC; demonstrates the image signal path "
                "only; no market interpretation",
    }
    return {"generator_spec": generator_spec, "examples": examples,
            "input_shape": [channels, height, width],
            "numeric_dim": numeric_dim}


def synthetic_batches(task: dict, *, batch_size: int = TINY_BATCH_SIZE,
                      device: str = "cpu"):
    """Materialize a synthetic control task into fixed-order mini-batches
    using the EXISTING conversion steps (uint8 -> float32 -> /255; numeric
    float64 -> float32; targets float32) — the same model class consumes
    them unchanged."""
    device = _resolve_device_strict(device)
    batch_size = _require_positive_int(batch_size, "batch_size")
    channels, height, width = task["input_shape"]
    numeric_dim = task["numeric_dim"]
    batches = []
    examples = task["examples"]
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        images = torch.empty((len(chunk), channels, height, width),
                             dtype=torch.float32, device=device)
        numerics = (torch.empty((len(chunk), numeric_dim),
                                dtype=torch.float32, device=device)
                    if numeric_dim else None)
        targets = torch.empty(len(chunk), dtype=torch.float32, device=device)
        for k, example in enumerate(chunk):
            raw = np.frombuffer(example["image_uint8_chw"], dtype=np.uint8)
            images[k] = torch.from_numpy(raw.copy()).to(torch.float32) \
                .div_(255.0).reshape(channels, height, width)
            if numeric_dim:
                numerics[k] = torch.tensor(example["numeric"],
                                           dtype=torch.float32,
                                           device=device)
            targets[k] = torch.tensor(example["target"],
                                      dtype=torch.float32, device=device)
        batches.append((images, numerics, targets))
    return batches


# ---------------------------------------------------------------------------
# Learning-curve machinery (LEARN-1C) — via the additive learning_observer
# ---------------------------------------------------------------------------

def curves_section(points, *, baseline_present: bool) -> dict:
    """Curve points come ONLY from live observer records of an executed fit.
    Historical final values are NEVER back-filled into curve points: with no
    observer records the section is explicitly 'missing', never synthesized."""
    points = list(points or [])
    return {
        "points": points,
        "observer_records_missing": not points,
        "invented_from_historical_finals": False,
        "baseline_present": bool(baseline_present),
        "note": "curves are produced exclusively from live observer records "
                "during an executed fit; historical final values are never "
                "reconstructed into curve points",
    }


def _split_targets(cache, start: int, end: int) -> list[float]:
    """Raw targets of cache rows [start, end): the array cache serves
    float64 memmap targets read-only; the legacy lazy cache carries the
    rows' own ``target_return`` labels."""
    if hasattr(cache, "read_batch"):
        _, _, raw_targets = cache.read_batch(list(range(start, end)))
        return [float(t) for t in raw_targets]
    rows = list(cache._rows)[start:end]  # noqa: SLF001 (legacy V2Cache view)
    return [float(row.target_return) for row in rows]


def run_curves_machinery(cache, spec: dict, *, seed: int = 0, epochs: int = 3,
                         batch_size: int = TINY_BATCH_SIZE, device: str = "cpu",
                         backend: str = "legacy", jsonl_path=None) -> dict:
    """Execute ONE bounded fit WITH the learning-curve observer and return
    the machinery report. Bounds enforced here: epochs <= 30, batch/lr
    unchanged, checkpoint/order rules untouched. Extra evaluation runs ONLY
    with gradients disabled (``_mse_over`` is ``@torch.no_grad``),
    mini-batch-wise, with the SAME model state and the SAME ``_mse_over``
    definition per split — online batch-loss is NOT used as a substitute.
    The restored best state is evaluated on the RETURNED model in this
    wrapper. Validation never influences stats/updates/baseline: baselines
    are computed from the FULL-TRAIN targets only."""
    spec = validate_spec(spec)
    device = _resolve_device_strict(device)
    epochs = _require_positive_int(epochs, "epochs")
    if epochs > CURVES_MAX_EPOCHS:
        raise LearningReadinessError(
            f"curves epochs {epochs} exceeds the LEARN-1C bound "
            f"{CURVES_MAX_EPOCHS} — failing closed (no extension)")
    from market_trader.cnn_v2_training import fit_v2_model
    train_start, train_end = 0, int(cache.train_count)
    val_start, val_end = train_end, int(cache.row_count)
    if train_end < 1 or val_end <= val_start:
        raise LearningReadinessError(
            "curves machinery requires non-empty TRAIN and validation "
            "splits in the cache")
    train_targets = _split_targets(cache, train_start, train_end)
    val_targets = _split_targets(cache, val_start, val_end)
    train_mean = math.fsum(train_targets) / len(train_targets)

    def _null_return_mse(targets):
        return (math.fsum(t * t for t in targets) / len(targets)
                if targets else 0.0)

    def _constant_mse(targets):
        return (math.fsum((t - train_mean) ** 2 for t in targets)
                / len(targets) if targets else 0.0)

    records: list[dict] = []
    jsonl_fh = None
    if jsonl_path is not None:
        jsonl_fh = open(jsonl_path, "w", encoding="utf-8")

    def learner(model, epoch_index, validation_mse):
        t0 = time.perf_counter()
        identity_before = model_state_checksum(model)
        train_mse = _mse_over(model, cache, train_start, train_end, spec,
                              batch_size, device=str(device), backend=backend)
        measured_val_mse = _mse_over(model, cache, val_start, val_end, spec,
                                     batch_size, device=str(device),
                                     backend=backend)
        identity_after = model_state_checksum(model)
        if identity_before != identity_after:
            raise LearningReadinessError(
                "curve measurement altered the model state — forbidden")
        # Prediction mean/spread per split (no_grad, mini-batch) — bounded.
        pred_stats = {}
        for name, (start, end) in (("train", (train_start, train_end)),
                                   ("validation", (val_start, val_end))):
            preds = []
            with torch.no_grad():
                for idxs in _chunk_indices(range(start, end), batch_size):
                    x, n_, _, _ = _batch_tensors(cache, idxs, spec,
                                                 device=str(device),
                                                 backend=backend)
                    preds.append(model(x, n_).reshape(-1))
            stacked = torch.cat(preds) if preds else torch.empty(0)
            pred_stats[name] = {
                "mean": (float(stacked.mean().item())
                         if stacked.numel() else 0.0),
                "spread": (float(stacked.std(unbiased=False).item())
                           if stacked.numel() > 1 else 0.0),
            }
        consumed_updates = 0 if epoch_index < 0 else \
            (epoch_index + 1) * math.ceil(train_end / batch_size)
        record = {
            "epoch": epoch_index,
            "model_identity_before": identity_before,
            "model_identity_after": identity_after,
            "train_mse": train_mse,
            "validation_mse": (float(validation_mse)
                               if validation_mse is not None
                               else measured_val_mse),
            "validation_mse_measured": measured_val_mse,
            "prediction_stats": pred_stats,
            "consumed_updates": consumed_updates,
            "measurement_seconds": time.perf_counter() - t0,
            "mse_definition": "cnn_v2_training._mse_over (no_grad, "
                              "mini-batch, fixed order)",
        }
        records.append(record)
        if jsonl_fh is not None:
            jsonl_fh.write(json.dumps(record, sort_keys=True) + "\n")
            jsonl_fh.flush()

    t_fit_start = time.perf_counter()
    train_arg = (list(range(train_end)) if backend == "array"
                 else list(cache.train_rows()))
    val_arg = (list(range(val_start, val_end)) if backend == "array"
               else list(cache.validation_rows()))
    model, info = fit_v2_model(cache, train_arg, val_arg, spec, seed=int(seed),
                               epochs=epochs, batch_size=batch_size,
                               device=str(device), backend=backend,
                               learning_observer=learner)
    fit_seconds = time.perf_counter() - t_fit_start
    if jsonl_fh is not None:
        jsonl_fh.close()
    # Explicit best-restore evaluation ON THE RETURNED MODEL (wrapper job):
    # same model state, same _mse_over definition.
    t_restore = time.perf_counter()
    post_restore_train = _mse_over(model, cache, train_start, train_end, spec,
                                   batch_size, device=str(device),
                                   backend=backend)
    post_restore_val = _mse_over(model, cache, val_start, val_end, spec,
                                 batch_size, device=str(device),
                                 backend=backend)
    restore_seconds = time.perf_counter() - t_restore
    extra_eval_seconds = (sum(r["measurement_seconds"] for r in records)
                          + restore_seconds)
    return {
        "curves": records,
        "post_restore": {
            "train_mse": post_restore_train,
            "validation_mse": post_restore_val,
            "model_identity": model_state_checksum(model),
            "matches_trainer_final_validation": (
                abs(post_restore_val
                    - float(info["final_validation_mse"])) <= 0.0),
            "note": "restored best state evaluated on the RETURNED model in "
                    "this wrapper (same state, same _mse_over definition)",
        },
        "baselines": {
            "constant_prediction": train_mean,
            "null_return_mse": {
                "train": _null_return_mse(train_targets),
                "validation": _null_return_mse(val_targets),
            },
            "constant_mse": {
                "train": _constant_mse(train_targets),
                "validation": _constant_mse(val_targets),
            },
            "fit_rows": "FULL eligible TRAIN rows (validation contributes "
                        "nothing to stats/updates/baseline)",
        },
        "extra_eval_cost_seconds": extra_eval_seconds,
        "fit_seconds": fit_seconds,
        "training": info,
        "bounds": {"epochs_cap": CURVES_MAX_EPOCHS, "seed": int(seed),
                   "batch_size": batch_size, "learning_rate": 0.01,
                   "device": str(device), "backend": backend},
    }


# ---------------------------------------------------------------------------
# Reports: separation of execution / readiness / inconclusive + sealing
# ---------------------------------------------------------------------------

def init_report(stage: str, *, arm: str, spec_signature: str, seed: int,
                device: str, caps: dict) -> dict:
    if stage not in ("input", "tiny-fit", "curves"):
        raise LearningReadinessError(
            f"stage {stage!r}: explicit stage required (no implicit 'all')")
    return {
        "format": REPORT_FORMAT,
        "stage": stage,
        "arm": arm,
        "spec_signature": spec_signature,
        "seed": int(seed),
        "device": device,
        "caps": dict(caps),
        "started_utc": _utc_now(),
        "finished_utc": None,
        "execution_status": "pending",
        "exit_code": None,
        "learning_readiness_passed": None,
        "inconclusive": None,
        "reason": None,
        # Hard invariant: a report NEVER auto-unlocks the EMA ablation.
        "ema_ablation_auto_unlock": False,
        "measurements": {},
        "completed_work": [],
        "missing_evidence": [],
        "resources": {},
    }


def seal_report(report: dict, *, execution_status: str, exit_code: int,
                learning_readiness_passed, evidence_complete: bool = False,
                inconclusive=None, reason=None,
                ema_ablation_auto_unlock: bool = False) -> dict:
    """Seal a report ENFORCING the LEARN-1D contracts:

    * ``ema_ablation_auto_unlock`` is FORCED False in every sealed report —
      no finding (positive, negative or inconclusive) ever auto-unlocks the
      EMA ablation; that decision stays human;
    * a NON-completed execution can NEVER carry ``passed=True`` (aborted ->
      exit 3, failed -> exit 2 — consistent non-zero codes);
    * ``passed=True`` requires COMPLETE evidence; otherwise it is downgraded
      (missing evidence is never 'passed');
    * a fully-measured NEGATIVE finding (completed, passed=False,
      inconclusive=False) MAY keep exit 0 — it is a finding, not a crash.
    """
    if execution_status not in ("completed", "aborted", "failed"):
        raise LearningReadinessError(
            f"execution_status {execution_status!r} unsupported")
    sealed = dict(report)
    sealed["execution_status"] = execution_status
    sealed["status"] = execution_status  # alias kept for supervisors/tests
    sealed["ema_ablation_auto_unlock"] = False  # hard-forced, always
    if execution_status != "completed":
        if learning_readiness_passed is True:
            learning_readiness_passed = None
            refusal = (f"success seal refused: execution {execution_status} "
                       f"can never carry passed=True")
            reason = f"{reason}; {refusal}" if reason else refusal
        sealed["exit_code"] = (EXIT_CODE_ABORTED if execution_status ==
                               "aborted" else EXIT_CODE_TECHNICAL)
    else:
        sealed["exit_code"] = int(exit_code)
        if learning_readiness_passed is True and not evidence_complete:
            learning_readiness_passed = None
            downgrade = ("success seal downgraded: missing evidence — "
                         "missing evidence is never 'passed'")
            reason = f"{reason}; {downgrade}" if reason else downgrade
    if inconclusive is True and not reason:
        raise LearningReadinessError("inconclusive findings require a reason")
    sealed["learning_readiness_passed"] = learning_readiness_passed
    sealed["inconclusive"] = inconclusive
    sealed["reason"] = reason
    sealed["finished_utc"] = _utc_now()
    return sealed


def report_exit_code(report: dict) -> int:
    """Documented exit-code mapping: completed -> the report's own code
    (0 including fully-measured negative findings and complete-but-
    inconclusive outcomes); aborted -> 3; failed -> 2; pending/unknown -> 2."""
    status = report.get("execution_status")
    if status == "completed":
        code = report.get("exit_code")
        code = int(code) if isinstance(code, int) else 0
        return code if code >= 0 else EXIT_CODE_TECHNICAL
    if status == "aborted":
        return EXIT_CODE_ABORTED
    return EXIT_CODE_TECHNICAL


# ---------------------------------------------------------------------------
# Private output discipline (bounded incremental persistence)
# ---------------------------------------------------------------------------

def _output_budget_guard(output_dir: str, max_output_bytes) -> None:
    if max_output_bytes is None:
        return
    limit = _require_positive_number(max_output_bytes, "max_output_bytes")
    total = 0
    for root, _dirs, files in os.walk(output_dir):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                continue
    if total > limit:
        raise CapAbortError(
            f"output budget exceeded: {total} bytes > {int(limit)} bytes "
            f"(partial evidence KEPT, no success seal)")


def _write_report_json(path: str, report: dict) -> None:
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(directory, f".{os.path.basename(path)}."
                                 f"{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=2, sort_keys=True, default=str)
                 + "\n")
    os.replace(tmp, path)


def _persist_best_effort(output_dir: str, report: dict, filename: str) -> None:
    """Persistence is best-effort: an unwritable output directory must
    never mask the actual fail-closed decision already made."""
    try:
        _write_report_json(os.path.join(output_dir, filename), report)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Source/cache access shared by the stage bodies (fail BEFORE any fit)
# ---------------------------------------------------------------------------

class _BundleCohortShim:
    """Adapter presenting a source bundle (.candles/.train/.validation) in
    the cohort shape ``verify_cache_trust``/_resolve_source expects, so the
    EXISTING non-circular trust verification runs unchanged."""

    def __init__(self, bundle):
        candles = tuple(bundle.candles)
        train = list(bundle.train)
        validation = list(bundle.validation)
        self.data = type("D", (), {"candles": candles})()
        self.training = type("T", (), {"train": train,
                                       "validation": validation})()


class _EligibleBundleView:
    """A source bundle resolved at ELIGIBLE granularity: same candles, but
    only the rows whose causal history >= min_history, each split ordered by
    decision_at. Derived PURELY from the source candles/rows — never from
    the cache's own manifest claims — so presenting this view keeps the
    trust verification NON-CIRCULAR."""

    def __init__(self, candles, train, validation):
        self.candles = candles
        self.train = train
        self.validation = validation


def _open_verified_cache(array_cache_dir, bundle, spec: dict, *,
                         min_history: int = 50):
    """Open the array cache STRICTLY read-only and verify trust
    NON-CIRCULARLY against the current source bundle. Missing/wrong/stale
    caches FAIL CLOSED here — before any fit work begins (no silent legacy
    fallback, no automatic cache build, no trust-check disable).

    SOURCE GRANULARITY: the array cache is BUILT from the ELIGIBLE set
    (scripts/serie1_array_cache_build.py drops min_history-ineligible rows
    before building and orders each split by decision_at, so its manifest
    records splits.excluded=0). The trust check therefore presents the
    source at that SAME eligible granularity via ``_eligible_source_view``
    — presenting the RAW cohort would recount excluded>0 against the
    manifest's 0 and falsely reject a CORRECT cache. The check's POWER is
    unchanged: ``verify_cache_trust``/``_resolve_source`` still recompute
    eligibility, row identity/order, splits and the z-score stats
    independently from the source candles; a genuinely stale/wrong cache
    is still rejected."""
    root = Path(str(array_cache_dir))
    manifest_path = root / MANIFEST_FILE
    if not root.is_dir():
        raise LearningReadinessError(
            f"array cache directory missing/not a directory: {root}")
    if not manifest_path.is_file():
        raise LearningReadinessError(
            f"array cache incomplete (no manifest): {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LearningReadinessError(
            f"array cache manifest unreadable: {manifest_path}") from exc
    identity = manifest.get("identity")
    if not isinstance(identity, str) or not identity:
        raise LearningReadinessError(
            f"array cache manifest has no identity: {manifest_path}")
    try:
        opened = open_array_cache(str(root), identity)
        view = _eligible_source_view(bundle, spec, min_history=min_history)
        verify_cache_trust(opened, _BundleCohortShim(view), spec,
                           min_history=min_history)
    except ArrayCacheError as exc:
        raise LearningReadinessError(
            f"array cache REJECTED ({root}): {exc} — no silent fallback, "
            f"no automatic rebuild") from exc
    return opened


def _eligible_split(bundle, spec: dict, *, min_history: int = 50):
    candles = tuple(bundle.candles)
    train = _eligible_train_rows(candles, list(bundle.train), min_history)
    validation = [row for row in bundle.validation
                  if _causal_history_count(candles, row.decision_at)
                  >= min_history]
    return candles, train, validation


def _eligible_source_view(bundle, spec: dict, *, min_history: int = 50):
    """Resolve a source bundle to the ELIGIBLE granularity the array-cache
    build consumed (``scripts/serie1_array_cache_build.py``): drop rows
    whose causal history < min_history and order each split by decision_at,
    EXACTLY mirroring the build's eligible() step. Used ONLY to present the
    source to the non-circular ``verify_cache_trust`` check — eligibility,
    order, splits and stats are still re-derived from the source candles
    there, never echoed back from the cache manifest under test."""
    candles, train, validation = _eligible_split(bundle, spec,
                                                 min_history=min_history)
    return _EligibleBundleView(
        candles,
        sorted(train, key=lambda row: row.decision_at),
        sorted(validation, key=lambda row: row.decision_at))


# ---------------------------------------------------------------------------
# Stage bodies (explicit, bounded; each invoked ONCE, never auto-followed)
# ---------------------------------------------------------------------------

def run_input_stage(*, source_provider, array_cache_dir, output_dir,
                    device: str = "cpu", seed: int = 0, persist=None,
                    checkpoint_path=None, max_output_bytes=None,
                    max_vram_mib=None, spec: dict | None = None,
                    torch_cuda=None) -> dict:
    """LEARN-1A stage body. ``source_provider`` is a callable returning the
    source bundle (.candles/.train/.validation) — injected by tests with
    synthetic fixtures; the commissioned real run wires the verified source
    loader. Everything below fails closed BEFORE any heavy work on a wrong
    device/missing source/cache.

    LEARN-1R1: the image perturbation is the deterministically PRE-BOUNDED
    ``bounded_image_perturbation`` probe — ONLY an actually-DIFFERENT image
    tensor counts as a geometric probe; exhausted candidates report
    explicit missing coverage / ``inconclusive`` (never a successful probe,
    never a crash). LEARN-1R2: ``max_vram_mib`` is installed as a REAL
    own-process torch GPU-allocator limit on the resolved device BEFORE any
    model/tensor allocation (fail-closed when not installable; honest
    ``not_applicable`` on cpu)."""
    spec = validate_spec(spec or ARM_CANDLES_EMA50)
    device_obj = _resolve_stage_device(device, torch_cuda=torch_cuda)
    # A-DEVICE-1 (fail-closed): an indexless 'cuda' request is now the
    # ACTUAL current torch device index here, so the limiter below AND
    # every model/tensor placement use the SAME indexed device.
    if int(seed) != 0:
        raise LearningReadinessError("LEARN-1 contract pins seed 0")
    # LEARN-1R2: install the VRAM limit BEFORE any model/tensor allocation.
    vram_record = install_vram_limit(max_vram_mib, device_obj,
                                     torch_cuda=torch_cuda)
    report = init_report("input", arm="candles+ema50",
                         spec_signature=input_signature(spec), seed=seed,
                         device=str(device_obj),
                         caps={"max_output_bytes": max_output_bytes,
                               "max_vram_mib": max_vram_mib})
    report["resources"]["vram_limit"] = vram_record
    try:
        bundle = source_provider()
        for attr in ("candles", "train", "validation"):
            if not hasattr(bundle, attr):
                raise LearningReadinessError(
                    f"source bundle lacks '{attr}' — missing source fails "
                    f"BEFORE any work")
        opened = _open_verified_cache(array_cache_dir, bundle, spec)
        report["measurements"]["array_cache_identity"] = opened.identity
        candles, train_eligible, _ = _eligible_split(bundle, spec)
        stats = fit_reference_stats(candles, train_eligible, spec)
        _record_stage_identities(
            report, bundle=bundle, opened=opened,
            stats_manifest=(stats.to_manifest() if stats is not None
                            else None),
            cache_manifest=getattr(opened, "_manifest", None))
        selection = select_trace_samples(candles, train_eligible,
                                         count=TRACE_SAMPLE_COUNT,
                                         min_history=50, spec=spec)
        model, model_record = resolve_model_state(checkpoint_path, spec,
                                                 seed=seed)
        # Place the model on the RESOLVED device ONCE, before ANY
        # forward/branch-probe: weights, buffers and every input/perturbation
        # tensor must live on the SAME device (cuda mismatch guard). A
        # cpu-resolved model is moved cpu->cpu: value-preserving no-op, so
        # CPU behaviour stays byte-identical.
        model = _place_model_on_device(model, device_obj)
        report["measurements"]["selection"] = selection
        _persist_best_effort(output_dir, report,
                             "learning_readiness.partial.json")
        if persist is not None:
            persist(dict(report))
        traces = []
        perturbations = []
        probes = []
        invariances = []
        geometric_probes = 0
        missing_coverage_ids = []
        for sample in selection["samples"]:
            row = train_eligible[sample["position"]]
            # LEARN-1R2 boundary check BEFORE this sample's allocations.
            report["resources"]["vram_observed"] = check_vram_boundary(
                vram_record, device_obj, torch_cuda=torch_cuda)
            base = preprocess_row(row, candles, spec, stats)
            trace = _trace_from_base(base, model, str(device_obj))
            traces.append({k: v for k, v in trace.items()
                           if k in ("source_id", "decision_at", "target_hex",
                                    "prediction", "prediction_finite",
                                    "raw_ema", "normalization", "target",
                                    "png_sha256", "tensor_image_sha256",
                                    "tensor_numeric_sha256", "model_state",
                                    "provenance_complete", "spec_signature",
                                    "numeric_semantic_version")})
            # LEARN-1R1: ONLY an actually-different image tensor counts.
            pert = bounded_image_perturbation(row, candles, spec, stats,
                                               delta=Decimal("0.25"),
                                               base=base)
            modified = pert.pop("_modified_payload", None)
            pert_record = dict(pert, source_id=sample["source_id"],
                               decision_at=sample["decision_at"])
            if pert["status"] == "measured" and modified is not None:
                geometric_probes += 1
                pert_record["prediction_delta_report"] = \
                    probe_prediction_delta(model, base, modified,
                                           device=str(device_obj))
                probes.append(branch_probes(model, base, modified,
                                            device=str(device_obj)))
            else:
                # Exhausted/no tensor-differing candidate: explicit MISSING
                # coverage — NOT a successful geometric probe, NOT a crash.
                missing_coverage_ids.append(sample["source_id"])
                pert_record["counts_as_geometric_probe"] = False
            perturbations.append(pert_record)
            # Invariance control on a bounded subset (cost-bounded):
            if len(invariances) < 4:
                invariances.append(invariance_control(
                    row, candles, _scale_candles(candles, Decimal(2)),
                    spec, stats))
            if persist is not None:
                persist(dict(report, measurements=dict(
                    report["measurements"], traces=list(traces),
                    perturbations=list(perturbations))))
        coverage_complete = geometric_probes == len(selection["samples"])
        report["measurements"].update({
            "model_state": model_record,
            "traces": traces,
            "perturbations": perturbations,
            "branch_probes": probes,
            "image_probe_coverage": {
                "expected": len(selection["samples"]),
                "geometric_probes_counted": geometric_probes,
                "missing_coverage_source_ids": missing_coverage_ids,
                "complete": coverage_complete,
                "counting_rule": "ONLY an actually-DIFFERENT image tensor "
                                 "counts as a geometric probe (LEARN-1R1); "
                                 "exhausted candidates are explicit missing "
                                 "coverage, never a successful probe",
            },
            "invariance_controls": len(invariances),
            "invariance_detail": invariances,
            "artifact_policy": "isolated copies via the REAL preprocessing "
                               "path; NO stale array entry under a false "
                               "identity, NO cache manipulation, NO trust-"
                               "check disable, NO full cache rebuild",
            "interpretation_guard": "input/tensor change, prediction delta "
                                    "and branch gradients are reported "
                                    "QUANTITATIVELY; no forced direction or "
                                    "minimum magnitude; a delta alone proves "
                                    "neither learning nor quality",
        })
        report["completed_work"] = ["selection", "traces", "perturbations",
                                    "branch_probes", "invariance_controls"]
        if not missing_coverage_ids:
            report["missing_evidence"] = []
        else:
            report["missing_evidence"] = [
                f"image geometric probe coverage missing for "
                f"{len(missing_coverage_ids)} example(s): "
                f"{missing_coverage_ids} (pre-bounded candidate sequence "
                f"exhausted without a REAL tensor change — reported, not "
                f"counted as probes)"]
        sealed = seal_report(
            report, execution_status="completed", exit_code=0,
            learning_readiness_passed=None,
            evidence_complete=coverage_complete,
            inconclusive=not coverage_complete,
            reason=("input-stage measurement complete; the learning-"
                    "readiness verdict is deferred to the tiny-fit/curves "
                    "stages (separately approved runs)"
                    if coverage_complete else
                    "input-stage measurement complete BUT image geometric "
                    "probe coverage is INCOMPLETE (bounded candidate "
                    "sequence exhausted without a real tensor change for "
                    f"{len(missing_coverage_ids)} example(s)) — reported "
                    "as inconclusive coverage, NOT as successful probes; a "
                    "full A acceptance requires the agreed 16-example "
                    "coverage"))
        _persist_best_effort(output_dir, sealed, "learning_readiness.json")
        _output_budget_guard(output_dir, max_output_bytes)
        if persist is not None:
            persist(sealed)
        return sealed
    except CapAbortError as exc:
        # LEARN-1R2: a cap hit is its OWN non-zero abort with the last
        # partial diagnosis — never a success seal, never relabelled.
        report["resources"]["vram_observed"] = dict(
            report["resources"].get("vram_observed") or {},
            cap_abort=str(exc))
        sealed = seal_report(report, execution_status="aborted",
                             exit_code=EXIT_CODE_ABORTED,
                             learning_readiness_passed=None,
                             inconclusive=False,
                             reason=f"cap abort: {exc}")
        _persist_best_effort(output_dir, sealed,
                             "learning_readiness.partial.json")
        _persist_best_effort(output_dir, sealed, "learning_readiness.json")
        raise
    except LearningReadinessError as exc:
        sealed = seal_report(report, execution_status="failed",
                             exit_code=EXIT_CODE_TECHNICAL,
                             learning_readiness_passed=None,
                             inconclusive=False, reason=str(exc))
        _persist_best_effort(output_dir, sealed,
                             "learning_readiness.partial.json")
        raise
    except Exception as exc:
        sealed = seal_report(report, execution_status="failed",
                             exit_code=EXIT_CODE_TECHNICAL,
                             learning_readiness_passed=None,
                             inconclusive=False,
                             reason=f"technical error: {type(exc).__name__}: "
                                    f"{exc}")
        _persist_best_effort(output_dir, sealed,
                             "learning_readiness.partial.json")
        raise


def run_tiny_fit_stage(*, source_provider, array_cache_dir, output_dir,
                       device: str = "cpu", seed: int = 0,
                       max_updates: int = MAX_TINY_UPDATES, persist=None,
                       max_output_bytes=None, max_vram_mib=None,
                       spec: dict | None = None, torch_cuda=None) -> dict:
    """LEARN-1B stage body: selection (read-only) + at most THREE bounded
    fits (real tiny set + TWO clearly SYNTHETIC controls), hard-capped at
    ``max_updates`` <= MAX_TINY_UPDATES (200) updates per fit. LEARN-1R2:
    the VRAM limit is installed as a REAL own-allocator cap on the resolved
    device BEFORE any model/tensor allocation (fail-closed; honest
    ``not_applicable`` on cpu)."""
    spec = validate_spec(spec or ARM_CANDLES_EMA50)
    device_obj = _resolve_stage_device(device, torch_cuda=torch_cuda)
    # A-DEVICE-1 (fail-closed): indexless 'cuda' resolved to the ACTUAL
    # current torch device index BEFORE limiter/model/tensor work.
    if int(seed) != 0:
        raise LearningReadinessError("LEARN-1 contract pins seed 0")
    if max_updates > MAX_TINY_UPDATES:
        raise LearningReadinessError(
            f"max_updates {max_updates} exceeds the hard cap "
            f"{MAX_TINY_UPDATES} — no auto-extension")
    # LEARN-1R2: install BEFORE any model/tensor allocation.
    vram_record = install_vram_limit(max_vram_mib, device_obj,
                                     torch_cuda=torch_cuda)
    report = init_report("tiny-fit", arm="candles+ema50",
                         spec_signature=input_signature(spec), seed=seed,
                         device=str(device_obj),
                         caps={"max_updates": max_updates,
                               "max_output_bytes": max_output_bytes,
                               "max_vram_mib": max_vram_mib})
    report["resources"]["vram_limit"] = vram_record
    try:
        bundle = source_provider()
        opened = _open_verified_cache(array_cache_dir, bundle, spec)
        report["measurements"]["array_cache_identity"] = opened.identity
        _record_stage_identities(
            report, bundle=bundle, opened=opened,
            stats_manifest=(getattr(opened, "_manifest", None) or {})
            .get("provenance", {}).get("numeric_normalization"),
            cache_manifest=getattr(opened, "_manifest", None))
        candles, _train_eligible, _ = _eligible_split(bundle, spec)
        del candles
        selection = select_tiny_set(opened, count=TINY_SET_SIZE,
                                    window=TINY_WINDOW_ROWS)
        report["measurements"]["tiny_set_selection"] = selection
        _persist_best_effort(output_dir, report,
                             "learning_readiness.partial.json")
        if persist is not None:
            persist(dict(report))
        budget = FitBudget(MAX_TINY_FITS)
        fits = []
        if selection["status"] == "ok":
            real_batches = _tiny_set_batches(opened, selection, spec,
                                             device=str(device_obj))
            budget.acquire("real_tiny_set")
            # LEARN-1R2 boundary check BEFORE this fit's allocations.
            report["resources"]["vram_observed"] = check_vram_boundary(
                vram_record, device_obj, torch_cuda=torch_cuda)
            model = CnnV2Model(spec, seed=seed)
            model = _place_model_on_device(model, device_obj)
            fits.append(run_tiny_fit(model, real_batches,
                                     max_updates=max_updates,
                                     label="real_tiny_set", synthetic=False))
            control_tasks = (
                ("synthetic_control_numeric",
                 synthesize_numeric_control_task(seed=seed, count=64,
                                                 spec=spec)),
                ("synthetic_control_image",
                 synthesize_image_control_task(seed=seed, count=64,
                                               spec=spec)),
            )
            for kind, task in control_tasks:
                batches = synthetic_batches(task, batch_size=TINY_BATCH_SIZE,
                                            device=str(device_obj))
                budget.acquire(kind)
                report["resources"]["vram_observed"] = check_vram_boundary(
                    vram_record, device_obj, torch_cuda=torch_cuda)
                model = CnnV2Model(spec, seed=seed)
                model = _place_model_on_device(model, device_obj)
                record = run_tiny_fit(model, batches,
                                      max_updates=max_updates,
                                      label=kind, synthetic=True)
                record["generator_spec"] = task["generator_spec"]
                fits.append(record)
        real_fit = fits[0] if fits else None
        controls = fits[1:]
        controls_demonstrated = bool(controls) and all(
            f["final_full_train_mse"] < f["initial_full_train_mse"]
            for f in controls)
        if selection["status"] != "ok":
            passed = None
            inconclusive = True
            reason = selection["reason"]
        elif real_fit["criterion"]["met"]:
            passed = True
            inconclusive = False
            reason = ("tiny-fit diagnostic criterion MET on the real tiny "
                      "set (adaptability on THESE examples — NOT "
                      "generalization); synthetic controls: "
                      + ("demonstrated" if controls_demonstrated
                         else "NOT clearly demonstrated"))
        else:
            passed = False
            inconclusive = False
            reason = ("tiny-fit diagnostic criterion NOT met — NO EMA "
                      "verdict; investigate targets, gradients, update "
                      "wiring, optimization and possible input-ambiguity; "
                      "STOP before LEARN-1C and request review (a measured "
                      "negative finding is a finding, not a crash)")
        report["measurements"].update({
            "fits": fits,
            "fit_budget": {"limit": budget.limit, "used": budget.used,
                           "names": budget.names},
            "controls_demonstrated": controls_demonstrated,
            "finding_note": reason,
            "artifact_separation": "each fit's artifacts are stored under "
                                   "its own kind directory; synthetic "
                                   "controls are strictly separated from "
                                   "the real tiny set and carry NO market "
                                   "claim",
        })
        report["completed_work"] = ["selection"] + [
            f"fit:{f['label']}" for f in fits]
        evidence_complete = (selection["status"] == "ok"
                             and len(fits) == MAX_TINY_FITS)
        sealed = seal_report(report, execution_status="completed",
                             exit_code=0, learning_readiness_passed=passed,
                             evidence_complete=evidence_complete,
                             inconclusive=inconclusive, reason=reason)
        _persist_best_effort(output_dir, sealed, "learning_readiness.json")
        _output_budget_guard(output_dir, max_output_bytes)
        if persist is not None:
            persist(sealed)
        return sealed
    except CapAbortError as exc:
        # LEARN-1R2: own non-zero cap abort with the last partial diagnosis.
        report["resources"]["vram_observed"] = dict(
            report["resources"].get("vram_observed") or {},
            cap_abort=str(exc))
        sealed = seal_report(report, execution_status="aborted",
                             exit_code=EXIT_CODE_ABORTED,
                             learning_readiness_passed=None,
                             inconclusive=False,
                             reason=f"cap abort: {exc}")
        _persist_best_effort(output_dir, sealed,
                             "learning_readiness.partial.json")
        _persist_best_effort(output_dir, sealed, "learning_readiness.json")
        raise
    except LearningReadinessError as exc:
        sealed = seal_report(report, execution_status="failed",
                             exit_code=EXIT_CODE_TECHNICAL,
                             learning_readiness_passed=None,
                             inconclusive=False, reason=str(exc))
        _persist_best_effort(output_dir, sealed,
                             "learning_readiness.partial.json")
        raise
    except Exception as exc:
        sealed = seal_report(report, execution_status="failed",
                             exit_code=EXIT_CODE_TECHNICAL,
                             learning_readiness_passed=None,
                             inconclusive=False,
                             reason=f"technical error: {type(exc).__name__}: "
                                    f"{exc}")
        _persist_best_effort(output_dir, sealed,
                             "learning_readiness.partial.json")
        raise


def _tiny_set_batches(opened_cache, selection: dict, spec: dict, *,
                      device: str):
    """Materialize the selected distinct TRAIN inputs through the EXISTING
    ``_batch_tensors`` array path (real inputs, read-only cache; the
    full-TRAIN reference stats are baked into the cache payloads — no
    feature/target rescaling)."""
    batches = []
    indices = selection["selected_indices"]
    for chunk in _chunk_indices(indices, TINY_BATCH_SIZE):
        x, n, y, _ = _batch_tensors(opened_cache, list(chunk), spec,
                                    device=device, backend="array")
        batches.append((x, n, y))
    if not batches:
        raise LearningReadinessError("tiny set produced no batches")
    return batches


def _read_cache_manifest_identity(array_cache_dir):
    """Read ONLY the cache manifest's sealed identity (a small JSON read —
    NOT a cache open: no memmaps, no trust verification, no payload access).
    Returns the identity string or None when unreadable/missing."""
    try:
        manifest_path = Path(str(array_cache_dir)) / MANIFEST_FILE
        body = json.loads(manifest_path.read_text(encoding="utf-8"))
        identity = body.get("identity") if isinstance(body, dict) else None
        return identity if isinstance(identity, str) and identity else None
    except (OSError, ValueError):
        return None


def _validate_gpu_limiter_binding(vram_record, vram_snapshot, device,
                                  configured_vram):
    """LEARN-1R-S1 — strict, consistent validation of the BINDING parent
    GPU-limiter paths ``resources.observed.vram_limit_record`` and
    ``resources.observed.vram_observed_snapshot`` for a cuda device.

    Returns a list of problems (empty = consistent). Checks:
    * the record exists and is a dict (``None``/missing is NOT a successful
      installation — no shadow path, no None-as-success);
    * install status is ``installed`` AND ``enforced`` is True (a record
      claiming installed-but-not-enforced is a contradiction);
    * the record device matches the proof device (``resolved_device``/
      ``requested_device`` start with ``cuda`` and, when the proof pins an
      index, the index matches — ``cuda`` vs ``cuda:0`` are compatible);
    * the configured limit (``cap_mib``) is a positive real number and, when
      a configured ``max_vram_mib`` cap is present, agrees with it;
    * the OWN-allocator semantics label is present (never total physical
      VRAM);
    * the required REAL measurement fields exist in the observed snapshot
      (allocated/reserved + both peaks, status ok, device, cap) — a missing
      measurement is NOT full GPU acceptance.
    """
    problems = []
    if not isinstance(vram_record, dict):
        problems.append("cuda proof lacks a resources.observed."
                        "vram_limit_record dict — a missing/None limiter "
                        "record is NOT a successful installation and means "
                        "NO full GPU acceptance")
        vram_record = {}
    if vram_record.get("status") != "installed":
        problems.append(f"cuda GPU limiter status "
                        f"{vram_record.get('status')!r} is not 'installed' "
                        "— NO full GPU acceptance")
    if vram_record.get("enforced") is not True:
        problems.append("cuda GPU limiter is not marked enforced — "
                        "installation status/enforcement contradiction means "
                        "NO full GPU acceptance")
    record_device = str(vram_record.get("resolved_device")
                        or vram_record.get("requested_device") or "")
    if not record_device.startswith("cuda"):
        problems.append(f"cuda GPU limiter record device {record_device!r} "
                        "does not match the cuda proof device — wrong device "
                        "means NO full GPU acceptance")
    elif ":" in str(device) and ":" in record_device and \
            record_device.split(":", 1)[1] != str(device).split(":", 1)[1]:
        problems.append(f"cuda GPU limiter record device {record_device!r} "
                        f"does not match the proof device {device!r} — wrong "
                        "device index means NO full GPU acceptance")
    cap = vram_record.get("cap_mib")
    if isinstance(cap, bool) or not isinstance(cap, (int, float)) \
            or cap <= 0:
        problems.append(f"cuda GPU limiter cap_mib {cap!r} is not a positive "
                        "real number — configured limit missing means NO "
                        "full GPU acceptance")
    elif configured_vram is not None:
        try:
            if float(cap) != float(configured_vram):
                problems.append(f"cuda GPU limiter cap_mib {cap!r} "
                                f"contradicts the configured max_vram_mib "
                                f"{configured_vram!r} — contradictory cap "
                                "means NO full GPU acceptance")
        except (TypeError, ValueError):
            problems.append("cuda GPU limiter cap_mib is not comparable "
                            "with the configured max_vram_mib")
    if "OWN-process" not in str(vram_record.get("semantics") or ""):
        problems.append("cuda GPU limiter lacks the OWN-process allocator "
                        "semantics label — it must never be sold as total "
                        "physical VRAM")
    if not isinstance(vram_snapshot, dict):
        problems.append("cuda proof lacks a resources.observed."
                        "vram_observed_snapshot dict — the required real GPU "
                        "measurement is missing, which is NOT full GPU "
                        "acceptance")
        return problems
    if vram_snapshot.get("status") != "ok":
        problems.append(f"cuda VRAM observation status "
                        f"{vram_snapshot.get('status')!r} is not 'ok' — the "
                        "required real measurement is missing/failed")
    for field in ("allocated_mib", "reserved_mib", "peak_allocated_mib",
                  "peak_reserved_mib"):
        value = vram_snapshot.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"cuda VRAM observation lacks a real numeric "
                            f"{field} — required GPU measurement field "
                            "missing means NO full GPU acceptance")
    snap_device = str(vram_snapshot.get("device") or "")
    if snap_device and not snap_device.startswith("cuda"):
        problems.append(f"cuda VRAM observation device {snap_device!r} does "
                        "not match the cuda proof device")
    return problems


def _validate_final_parent_proof(body, *, expected_stage, expected_spec_signature,
                                 expected_seed, expected_arm):
    """STRICT validation of ONE final parent-completion proof (LEARN-1R4).
    Returns a list of problems; an EMPTY list means the proof is acceptable.
    Validates format, mandatory fields, a REAL integer exit 0 (not bool or
    string), stage, terminal status, resource coverage, explicit-missing
    discipline, identities and the stage-specific learning evidence. Never
    accepts partial/failure/lookalike JSONs."""
    problems = []
    if not isinstance(body, dict):
        return ["proof is not a JSON object"]
    if body.get("format") != PARENT_FINAL_FORMAT:
        problems.append(f"format {body.get('format')!r} != {PARENT_FINAL_FORMAT!r}")
    if body.get("parent_final") is not True:
        problems.append("parent_final marker missing/false")
    if body.get("stage") != expected_stage:
        problems.append(f"stage {body.get('stage')!r} != {expected_stage!r}")
    if body.get("arm") != expected_arm:
        problems.append(f"arm {body.get('arm')!r} != {expected_arm!r}")
    seed = body.get("seed")
    if isinstance(seed, bool) or seed != expected_seed:
        problems.append(f"seed {seed!r} != {expected_seed!r}")
    if body.get("spec_signature") != expected_spec_signature:
        problems.append("spec_signature disagrees with the intended work")
    if body.get("execution_status") != "completed":
        problems.append(f"terminal status {body.get('execution_status')!r} "
                        f"is not completed")
    exit_code = body.get("exit_code")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int) \
            or exit_code != 0:
        problems.append(f"exit_code {exit_code!r} is not a real integer 0")
    if body.get("ema_ablation_auto_unlock") is not False:
        problems.append("ema_ablation_auto_unlock must be strictly False")
    # --- finalization block (parent proof of its own persistence) ---
    fin = body.get("finalization")
    if not isinstance(fin, dict):
        problems.append("finalization block missing")
        fin = {}
    else:
        child_pid = fin.get("child_pid")
        if isinstance(child_pid, bool) or not isinstance(child_pid, int):
            problems.append("finalization.child_pid missing/not a real int")
        if fin.get("work_completed") is not True:
            problems.append("finalization.work_completed is not True")
        if fin.get("child_report_state") != "sealed":
            problems.append("finalization.child_report_state != 'sealed'")
    verified = body.get("finalization_verified")
    if not isinstance(verified, dict) or \
            verified.get("on_disk_readback_matches") is not True:
        problems.append("final parent proof was not verified on disk")
    # --- resources: configured caps AND observed values, explicit missing ---
    # LEARN-1R-S1: the SINGLE binding parent path for the GPU limiter is
    # ``resources.observed.vram_limit_record`` (+ measurement
    # ``resources.observed.vram_observed_snapshot``) — exactly the paths the
    # parent builder writes. The child path ``child_report.resources.vram_limit``
    # is a SEPARATE preliminary scope and is NEVER mixed into this parent-schema
    # check. There is NO second/shadow path and ``None`` is never accepted as a
    # successful installation.
    resources = body.get("resources")
    if not isinstance(resources, dict):
        problems.append("resources block missing")
        resources = {}
    device = str(body.get("device") or "")
    observed = resources.get("observed")
    if observed is None:
        problems.append("resources.observed missing (must be present or "
                        "explicitly marked missing — never fabricated)")
        observed = {}
    elif not isinstance(observed, dict):
        observed = {}
    configured_caps = resources.get("configured_caps")
    if not isinstance(configured_caps, dict):
        configured_caps = {}
    configured_vram = configured_caps.get("max_vram_mib")
    if configured_vram is None and isinstance(body.get("caps"), dict):
        configured_vram = body["caps"].get("max_vram_mib")
    vram_record = observed.get("vram_limit_record")
    vram_snapshot = observed.get("vram_observed_snapshot")
    if device.startswith("cuda"):
        problems.extend(_validate_gpu_limiter_binding(
            vram_record, vram_snapshot, device, configured_vram))
    elif isinstance(vram_record, dict) and \
            vram_record.get("status") == "installed":
        # cpu / non-cuda stays honest N/A: a GPU limiter is NOT required, but
        # a record claiming an INSTALLED GPU limiter on a non-cuda device is a
        # contradiction (cpu must be honest not_applicable, never a fabricated
        # GPU install).
        problems.append("non-cuda proof claims an installed GPU VRAM limiter "
                        "— cpu/non-cuda must stay honest not_applicable (no "
                        "fabricated GPU install)")
    # --- identities (must be present; never guessed from old reports) ---
    identities = body.get("identities")
    if not isinstance(identities, dict):
        problems.append("identities block missing")
        identities = {}
    for key in ("source_identity", "cache_identity",
                "normalization_identity", "source_run"):
        value = identities.get(key)
        if value is None or value == "" or value == {}:
            problems.append(f"identity {key!r} missing — proofs must bind "
                            f"it, not guess it")
    # --- embedded child stage report ---
    child = body.get("child_report")
    if not isinstance(child, dict):
        problems.append("child_report missing/not embedded")
        child = {}
    if child.get("format") != REPORT_FORMAT:
        problems.append("embedded child report format wrong")
    if child.get("stage") != expected_stage:
        problems.append("embedded child report stage mismatch")
    if child.get("execution_status") != "completed":
        problems.append("embedded child report is not completed (failure "
                        "evidence must not be masked)")
    child_exit = child.get("exit_code")
    if isinstance(child_exit, bool) or not isinstance(child_exit, int) \
            or child_exit != 0:
        problems.append("embedded child exit_code is not a real integer 0")
    measurements = child.get("measurements")
    if not isinstance(measurements, dict):
        measurements = {}
    if expected_stage == "input":
        # The allowed A learning verdict stays NULL (no training in A is
        # intended — it is NOT a B substitute).
        if child.get("learning_readiness_passed") is not None:
            problems.append("A proof must carry the intended null learning "
                            "verdict")
        if child.get("inconclusive") is not False:
            problems.append("A proof must not be inconclusive")
        coverage = measurements.get("image_probe_coverage")
        if not isinstance(coverage, dict) or coverage.get("complete") is not True \
                or coverage.get("geometric_probes_counted") != \
                        coverage.get("expected"):
            problems.append("A proof lacks complete 16-example geometric "
                            "probe coverage (only real tensor changes "
                            "counted)")
    elif expected_stage == "tiny-fit":
        if child.get("learning_readiness_passed") is not True:
            problems.append("B proof does not carry an ACCEPTED tiny-fit "
                            "verdict (passed must be True)")
        if child.get("inconclusive") is not False:
            problems.append("B proof must not be inconclusive")
        fits = measurements.get("fits")
        if not isinstance(fits, list) or len(fits) != 3:
            problems.append("B proof must contain exactly three fits")
            fits = []
        by_label = {f.get("label"): f for f in fits
                    if isinstance(f, dict)}
        real = by_label.get("real_tiny_set")
        if not isinstance(real, dict) or real.get("synthetic") is not False \
                or not real.get("criterion", {}).get("met"):
            problems.append("B real tiny-fit criterion not met/missing")
        for label in ("synthetic_control_numeric", "synthetic_control_image"):
            control = by_label.get(label)
            if not isinstance(control, dict) or control.get("synthetic") is not True:
                problems.append(f"B synthetic control {label} missing")
                continue
            # EACH control's own criterion.met is checked — a blanket
            # summary boolean or 'loss slightly smaller' is NOT enough.
            if not control.get("criterion", {}).get("met"):
                problems.append(f"B synthetic control {label} does not meet "
                                f"the original criterion (criterion.met "
                                f"False/missing)")
    # --- top-level probe coverage summary ---
    probe_coverage = body.get("probe_coverage")
    if not isinstance(probe_coverage, dict):
        problems.append("probe_coverage summary missing")
    return problems


def _scan_final_parent_proofs(search_paths):
    """Collect candidate FINAL parent proofs (LEARN-1R4). ONLY files named
    exactly ``learning_readiness.parent_final.json`` with the parent-final
    format are considered — partial files, failure files and any
    name-lookalike JSONs are ignored (they can never masquerade as final).
    Returns ``(proofs_by_stage, problems)`` where proofs_by_stage maps a
    stage to a list of ``(path, body, content_sha256)`` and problems lists
    parse-level rejections (contradictions/ambiguity included)."""
    proofs_by_stage = {}
    problems = []
    seen_bodies = {}
    for root_path in search_paths:
        root = Path(str(root_path))
        if not root.is_dir():
            continue
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if name != PARENT_FINAL_FILENAME:
                    continue  # exact final filename only
                path = os.path.join(dirpath, name)
                try:
                    if os.path.getsize(path) > FINAL_PROOF_MAX_BYTES:
                        problems.append(f"{path}: exceeds the proof size "
                                        f"bound — rejected")
                        continue
                    body = json.loads(Path(path).read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    problems.append(f"{path}: unreadable/corrupt proof — "
                                    f"rejected ({exc})")
                    continue
                if not isinstance(body, dict) or \
                        body.get("format") != PARENT_FINAL_FORMAT:
                    problems.append(f"{path}: not a parent-final proof — "
                                    f"rejected (lookalike JSON)")
                    continue
                stage = body.get("stage")
                if stage not in ("input", "tiny-fit"):
                    problems.append(f"{path}: stage {stage!r} is not a gate "
                                    f"stage — rejected")
                    continue
                content_sha = _sha256_hex(
                    json.dumps(body, sort_keys=True, default=str)
                    .encode("utf-8"))
                previous = seen_bodies.get((stage, content_sha))
                if previous is not None:
                    continue  # identical duplicate via another path: dedup
                if (stage, content_sha) not in seen_bodies:
                    seen_bodies[(stage, content_sha)] = path
                    proofs_by_stage.setdefault(stage, []).append(
                        (path, body, content_sha))
    # Ambiguity / contradiction checks per stage.
    for stage, entries in list(proofs_by_stage.items()):
        if len(entries) > 1:
            paths = [e[0] for e in entries]
            statuses = {str(e[1].get("execution_status")) for e in entries}
            if len(statuses) > 1 or "completed" not in statuses:
                problems.append(
                    f"stage {stage!r}: contradictory final proofs "
                    f"({sorted(statuses)}) across {paths} — failure evidence "
                    f"must not be masked by a success report; rejected")
                proofs_by_stage[stage] = []
            else:
                problems.append(
                    f"stage {stage!r}: {len(entries)} DISTINCT final proofs "
                    f"({paths}) — ambiguous candidates are rejected")
                proofs_by_stage[stage] = []
    return proofs_by_stage, problems


def _gate_identities_consistent(a_body, b_body):
    """Cross-proof identity binding (LEARN-1R4): A and B must bind the SAME
    source/eligible identity, cache identity, train-only normalization
    identity, spec signature, arm and seed. Per-stage code hashes are NOT
    blindly equated across stages (different stages may run different
    harness revisions — they are KEPT per stage, never used to link)."""
    problems = []
    ia = a_body.get("identities") or {}
    ib = b_body.get("identities") or {}
    for key in ("source_identity", "cache_identity",
                "normalization_identity", "source_run"):
        if ia.get(key) != ib.get(key):
            problems.append(f"identity {key!r} differs between the A and B "
                            f"proofs — they do not bind the same work")
    for key in ("spec_signature", "arm", "seed"):
        if a_body.get(key) != b_body.get(key):
            problems.append(f"{key!r} differs between the A and B proofs")
    return problems


def run_curves_stage(*, source_run, array_cache_dir, output_dir,
                     device: str = "cpu", seed: int = 0, epochs: int = 3,
                     prior_evidence_search_paths=None, on_gate: str = "report",
                     max_output_bytes=None, max_vram_mib=None,
                     spec: dict | None = None, torch_cuda=None) -> dict:
    """LEARN-1C stage entry. GATE FIRST (LEARN-1R4): curves run ONLY after
    BOTH a final LEARN-1A input proof AND an acceptable final LEARN-1B
    tiny-fit proof exist in the supplied search paths. The gate validates
    the final parent proofs strictly (format, mandatory fields, real integer
    exit 0, stage, terminal status, resource coverage, identities, per-stage
    learning evidence incl. EACH synthetic control's own criterion.met) and
    REFUSES BEFORE any source load, cache open or fit. No retry, no
    auto-follow; a green machine proof is still not a human run approval.
    ``on_gate='raise'`` raises (CLI worker path); the default returns the
    sealed refused report."""
    spec = validate_spec(spec or ARM_CANDLES_EMA50)
    device_obj = _resolve_stage_device(device, torch_cuda=torch_cuda)
    # A-DEVICE-1 (fail-closed): indexless 'cuda' resolved to the ACTUAL
    # current torch device index BEFORE limiter/gate/work.
    if int(seed) != 0:
        raise LearningReadinessError("LEARN-1 contract pins seed 0")
    # LEARN-1R2: the VRAM limit is installed BEFORE any model/tensor
    # allocation of the curves machinery (fail-closed; cpu => honest N/A).
    vram_record = install_vram_limit(max_vram_mib, device_obj,
                                     torch_cuda=torch_cuda)
    report = init_report("curves", arm="candles+ema50",
                         spec_signature=input_signature(spec), seed=seed,
                         device=str(device_obj),
                         caps={"epochs_cap": CURVES_MAX_EPOCHS,
                               "max_output_bytes": max_output_bytes,
                               "max_vram_mib": max_vram_mib})
    report["resources"]["vram_limit"] = vram_record
    search_paths = list(prior_evidence_search_paths or [])
    expected_spec_signature = input_signature(spec)
    proofs, problems = _scan_final_parent_proofs(search_paths)
    a_entries = proofs.get("input", [])
    b_entries = proofs.get("tiny-fit", [])
    gate_reasons = list(problems)
    if not a_entries:
        gate_reasons.append("no completed FINAL LEARN-1A input proof found "
                            "(only a non-final/child report does NOT count)")
    if not b_entries:
        gate_reasons.append("no completed FINAL LEARN-1B tiny-fit proof "
                            "found (an A report alone NEVER admits C)")
    a_body = b_body = None
    if a_entries:
        a_path, a_body, _sha = a_entries[0]
        for problem in _validate_final_parent_proof(
                a_body, expected_stage="input",
                expected_spec_signature=expected_spec_signature,
                expected_seed=seed, expected_arm="candles+ema50"):
            gate_reasons.append(f"A proof {a_path}: {problem}")
    if b_entries:
        b_path, b_body, _sha = b_entries[0]
        for problem in _validate_final_parent_proof(
                b_body, expected_stage="tiny-fit",
                expected_spec_signature=expected_spec_signature,
                expected_seed=seed, expected_arm="candles+ema50"):
            gate_reasons.append(f"B proof {b_path}: {problem}")
    if a_body is not None and b_body is not None:
        gate_reasons.extend(_gate_identities_consistent(a_body, b_body))
        # Cache identity must match the CURRENT intended cache (manifest
        # identity read only — NOT a cache open).
        manifest_identity = _read_cache_manifest_identity(array_cache_dir)
        if manifest_identity is None:
            gate_reasons.append(
                f"cannot bind the proofs' cache identity to the intended "
                f"cache {array_cache_dir!r} (manifest unreadable/missing)")
        elif a_body.get("identities", {}).get("cache_identity") \
                != manifest_identity:
            gate_reasons.append(
                "A proof cache identity disagrees with the intended cache "
                "manifest identity")
    if gate_reasons:
        reason = ("LEARN-1C gate: curves require BOTH a final LEARN-1A "
                  "input proof AND an acceptable final LEARN-1B tiny-fit "
                  "proof; refused BEFORE any source load, cache open or fit "
                  "(no retry, no auto-follow; STOP, no EMA verdict). "
                  + " | ".join(gate_reasons))
        sealed = seal_report(report, execution_status="aborted",
                             exit_code=EXIT_CODE_ABORTED,
                             learning_readiness_passed=None,
                             inconclusive=False, reason=reason)
        sealed["gate"] = {"searched": search_paths,
                          "found_final_proofs": sorted(proofs),
                          "reasons": gate_reasons}
        _persist_best_effort(output_dir, sealed,
                             "learning_readiness.partial.json")
        if on_gate == "raise":
            raise LearningReadinessError(reason)
        return sealed
    # Gate passed: the commissioned real run continues here with the
    # separately approved budget — open the verified cache and execute the
    # machinery. (Synthetic tests exercise the gate refusal / the positive
    # gate smoke stops at a source-loader sentinel; the real source/cache
    # wiring belongs to the CLI worker, never to tests.)
    report["measurements"]["c_gate_proofs"] = {
        "input_proof_path": a_entries[0][0],
        "tiny_fit_proof_path": b_entries[0][0],
        "gate": "BOTH final parent proofs validated (LEARN-1R4)",
    }
    from market_trader.performance_probe import load_source_bundle
    bundle = load_source_bundle(source_run, "candles+ema50")
    opened = _open_verified_cache(array_cache_dir, bundle, spec)
    report["measurements"]["array_cache_identity"] = opened.identity
    machinery = run_curves_machinery(
        opened, spec, seed=seed, epochs=min(epochs, CURVES_MAX_EPOCHS),
        batch_size=TINY_BATCH_SIZE, device=str(device_obj), backend="array",
        jsonl_path=os.path.join(output_dir, "learning_curves.jsonl"))
    report["measurements"].update(machinery)
    report["completed_work"] = ["curves_machinery"]
    sealed = seal_report(
        report, execution_status="completed", exit_code=0,
        learning_readiness_passed=None, evidence_complete=True,
        inconclusive=False,
        reason="curves machinery executed; learning-curves are DEVELOPMENT "
               "diagnostics, not an independent conclusion")
    _persist_best_effort(output_dir, sealed, "learning_readiness.json")
    _output_budget_guard(output_dir, max_output_bytes)
    return sealed


# ---------------------------------------------------------------------------
# Stage identities (LEARN-1R4 binding: source / cache / normalization)
# ---------------------------------------------------------------------------

def source_bundle_identity(bundle) -> dict:
    """Deterministic content fingerprint of a source bundle (candles + row
    identities). Binds A/B stage proofs to the SAME source without loading
    anything at gate time. Pure function of the stored data."""
    candles = tuple(bundle.candles)
    candle_digest = hashlib.sha256()
    for c in candles:
        # str(Decimal) is the exact canonical representation (no float loss).
        candle_digest.update(
            f"{c.open_time.isoformat()}|{c.close_time.isoformat()}|"
            f"{c.open}|{c.high}|{c.low}|{c.close}|{c.volume}".encode("utf-8"))
        candle_digest.update(b"\n")

    def _row_digest(rows):
        digest = hashlib.sha256()
        ordered = sorted(rows, key=lambda r: (r.decision_at.isoformat(),
                                               float(r.target_return).hex()))
        for r in ordered:
            digest.update(f"{r.decision_at.isoformat()}|"
                          f"{float(r.target_return).hex()}".encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    return {
        "candle_count": len(candles),
        "candles_sha256": "sha256:" + candle_digest.hexdigest(),
        "train_row_count": len(list(bundle.train)),
        "validation_row_count": len(list(bundle.validation)),
        "train_rows_sha256": "sha256:" + _row_digest(bundle.train),
        "validation_rows_sha256": "sha256:" + _row_digest(bundle.validation),
    }


def normalization_manifest_sha256(manifest) -> str | None:
    """Canonical sha256 of a train-only normalization manifest (or None)."""
    if manifest is None:
        return None
    return "sha256:" + _sha256_hex(
        json.dumps(manifest, sort_keys=True).encode("utf-8"))


def _record_stage_identities(report, *, bundle, opened, stats_manifest,
                             cache_manifest=None):
    """Record the R4 identity block into a stage report. Source/eligible
    identity + cache identity + train-only normalization identity + per-stage
    schema/code identity. Missing identities stay explicitly missing (None) —
    they are never guessed from old reports."""
    identities = {
        "source_identity": source_bundle_identity(bundle)
        if bundle is not None else None,
        "cache_identity": getattr(opened, "identity", None),
        "normalization_identity": normalization_manifest_sha256(
            stats_manifest),
        "harness_schema": {
            "report_format": REPORT_FORMAT,
            "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
        },
    }
    if cache_manifest is not None:
        sealed_norm = (cache_manifest.get("provenance") or {}).get(
            "numeric_normalization")
        if sealed_norm is not None:
            identities["cache_sealed_normalization_identity"] = \
                normalization_manifest_sha256(sealed_norm)
    try:
        identities["harness_code_sha256"] = "sha256:" + _sha256_hex(
            Path(__file__).read_bytes())
    except OSError:  # pragma: no cover - defensive; never fatal
        identities["harness_code_sha256"] = None
    report["measurements"]["identities"] = identities
    return identities
