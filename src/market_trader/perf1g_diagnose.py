"""PERF-1G-R2 bounded DIAGNOSIS RUNNER — isolate WHY the Stage-1 parity gate
fired on GPU WITHOUT assuming it is harmless noise.

MEASUREMENT/DIAGNOSIS ONLY. This module NEVER runs a fit, NEVER compares a
full epoch, NEVER sweeps seeds, NEVER builds a cache and NEVER implements
the later G-R3 minimal fix (aligning the array /255 conversion to the legacy
device op is a SEPARATE, later step informed by THIS diagnosis). It WIRES
the EXISTING PERF-1G-R2 diagnostic functions of ``market_trader.perf1g_probe``
against the REAL Serie-1 source bundle and the PRE-BUILT z-scored array
cache of ONE arm, and emits ONE private versioned JSON diagnosis report:

* (i) CONVERSION-ORDER ISOLATION — :func:`perf1g_probe.diagnose_device_conversion`
  on a REAL uint8 image fixture drawn from the array cache's raw u8 payload
  at the SAME fixed eligible-train indices as the diagnosis batch: the three
  conversion orders are measured separately with boundary synchronization,
  giving per-mode internal determinism and pairwise deviations. This isolates
  the float32 /255 conversion-order difference (legacy divides ON the device;
  the current array path divides on CPU BEFORE transfer).
* (ii) PER-BACKEND SELF-REPEATABILITY —
  :func:`perf1g_probe.self_comparison_pair` for Legacy<->Legacy AND
  Array<->Array on the FIXED batch from a byte-identical
  :class:`~market_trader.perf1g_probe.CommonInitialState` with a fresh
  optimizer and restored RNG per repetition: inputs/predictions/loss/
  gradients/updates identity reported separately per backend.
* (iii) RESIDUAL KERNEL/UPDATE DEVIATION —
  :func:`perf1g_probe.compare_arm_reports` Legacy-vs-Array (tolerance FIXED
  BEFORE the run, default 0.0 = EXACT; overrides recorded, never silent),
  interpreted SEPARATELY from (i)/(ii) so conversion-order effects and
  residual kernel/update deviations are not conflated. Tiny absolute
  deviations are reported AS-IS — never declared benign, never declared
  proof of GPU non-determinism.

The report separates (i) conversion-order difference, (ii) residual
kernel/update deviation and (iii) per-backend self-repeatability into
explicit sections and records run counts, sample/source/code identities,
resolved device, the synchronization method and every error magnitude +
bitwise flag.

Boundaries enforced IN CODE: no epoch comparison, no seed sweep (exactly one
fixed seed), no full-cache build (a missing/incompatible cache ABORTS —
never auto-build, never legacy fallback), repeat counts bounded to [1, 8],
and NO G-R3 fix. A cuda request on a CUDA-less host RAISES/SKIPS cleanly —
never a silent CPU fallback; CPU results are explicitly labeled NON-GPU
synthetic evidence. Synthetic/mocked GPU proofs are never accepted.

Report: NEW versioned format ``market-trader.serie1-perf1g-r2-diagnose.v1``
(see :data:`REPORT_FORMAT`) written into a NEW private output directory;
historical reports on disk keep THEIR format and are never rewritten.

No auto-start on import: importing performs no I/O and starts nothing; every
action happens only inside :func:`run_diagnosis` or the script's ``main()``.

Purely additive: ``perf1g_probe``, ``performance_probe``,
``cnn_v2_training`` and ``v2_array_cache`` are imported read-only and never
modified.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import torch

from market_trader.cnn_v2_training import (
    INPUT_BACKEND_ARRAY, INPUT_BACKEND_LEGACY, V2Cache, _cohort_fingerprint,
)
from market_trader.image_spec import input_signature
from market_trader.performance_probe import (
    ARMS, ProbeError, SourceBundle, sync_device, _git_state, _utc_now,
)
from market_trader import perf1g_probe as g

REPORT_FORMAT = "market-trader.serie1-perf1g-r2-diagnose.v1"

# Documented, stable exit codes (never exit 0 at a non-completed status):
EXIT_COMPLETED = 0        # diagnosis ran, all three parts executed, report sealed
EXIT_TECHNICAL_FAILURE = 1  # unexpected exception (documented, no retry)
EXIT_VALIDATION = 2       # bad request / unavailable device / cache missing
                          # or REJECTED / output dir not new

DEFAULT_BATCH_SIZE = g.DEFAULT_BATCH_SIZE     # 32 — the fixed diagnosis batch
DEFAULT_SEED = 0                              # exactly ONE seed; no sweep
MAX_REPEATS = 8                               # bounded micro-diagnosis cap
DEFAULT_REPEATED_CONVERSION_RUNS = 2          # repeats for the conversion diag
DEFAULT_TOLERANCE = g.DEFAULT_PARITY_TOLERANCE  # 0.0 = EXACT, fixed pre-run
DEFAULT_MIN_HISTORY = g.DEFAULT_MIN_HISTORY   # 50
FIXTURE_MAX_ROWS = 64                         # u8 fixture rows kept bounded
DIAGNOSE_MAX_OUTPUT_BYTES = 8 * 1024 * 1024   # bounded private report


@dataclass(frozen=True)
class DiagnoseRequest:
    source_run: str
    output_dir: str
    arm: str
    seed: int
    device: str
    array_cache_root: str
    batch_size: int
    repeats: int
    tolerance: float
    min_history: int


def validate_diagnose_request(**kwargs) -> DiagnoseRequest:
    """Validate EVERY runner argument fail-closed; create nothing on disk."""
    required = ("source_run", "output_dir", "arm", "seed", "device",
                "array_cache_root", "batch_size", "repeats", "tolerance",
                "min_history")
    missing = [name for name in required if kwargs.get(name) is None]
    if missing:
        raise ProbeError(f"missing required arguments: {', '.join(missing)}")
    unknown = set(kwargs) - set(DiagnoseRequest.__dataclass_fields__)
    if unknown:
        raise ProbeError(f"unknown arguments: {', '.join(sorted(unknown))}")

    for name in ("source_run", "output_dir", "array_cache_root"):
        value = kwargs[name]
        if not isinstance(value, str) or not value.strip():
            raise ProbeError(f"{name}: expected a non-empty string path")
    if kwargs["arm"] not in ARMS:
        raise ProbeError(f"arm: expected one of {sorted(ARMS)}, got "
                         f"{kwargs['arm']!r}")
    if kwargs["device"] not in ("cpu", "cuda"):
        raise ProbeError(f"device: expected 'cpu' or 'cuda', got "
                         f"{kwargs['device']!r}")

    seed = kwargs["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ProbeError(f"seed: expected a non-negative int, got {seed!r}")

    batch_size = g._require_positive_int(kwargs["batch_size"], "batch_size",
                                         maximum=g.MAX_BATCH_SIZE)
    repeats = g._require_positive_int(kwargs["repeats"], "repeats",
                                      maximum=MAX_REPEATS)
    tolerance = kwargs["tolerance"]
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) \
            or not math.isfinite(float(tolerance)) or float(tolerance) < 0:
        raise ProbeError("tolerance: expected a non-negative finite number, "
                         f"got {tolerance!r}")
    min_history = kwargs["min_history"]
    if isinstance(min_history, bool) or not isinstance(min_history, int) \
            or min_history < 0:
        raise ProbeError(f"min_history: expected a non-negative int, got "
                         f"{min_history!r}")

    return DiagnoseRequest(
        source_run=kwargs["source_run"], output_dir=kwargs["output_dir"],
        arm=kwargs["arm"], seed=int(seed), device=kwargs["device"],
        array_cache_root=kwargs["array_cache_root"],
        batch_size=batch_size, repeats=repeats,
        tolerance=float(tolerance), min_history=min_history)


def resolve_device(device: str) -> torch.device:
    """Resolve the REQUESTED device or ERROR — never a silent CPU fallback
    (delegates to the probe's documented resolver)."""
    return g.resolve_device(device)


def _init_report(request: DiagnoseRequest) -> dict:
    spec = ARMS[request.arm]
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
            "numeric_semantic_version": None,
            "comparison_tolerance": request.tolerance,
            "comparison_tolerance_overridden_from_exact":
                float(request.tolerance) != 0.0,
            "selection_rule": (
                "even-floor distribution over the eligible TRAIN rows ordered "
                "by decision time, endpoints included, no duplicates; the "
                "SAME fixed indices feed the diagnosis batch, the "
                "per-backend self-comparisons and (a prefix of them) the "
                "real uint8 image fixture"),
            "batch_indices": None,
            "fixture_row_indices": None,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "rocm": getattr(torch.version, "hip", None),
            "cuda_available": bool(torch.cuda.is_available()),
            "device_requested": request.device,
            "device_resolved": None,
            "platform": platform.platform(),
            "threads": torch.get_num_threads(),
        },
        "boundaries": {
            "is_epoch_comparison": False,
            "triggers_seed_sweep": False,
            "builds_full_cache": False,
            "runs_real_fit": False,
            "implements_gr3_fix": False,
            "gr3_note": (
                "DIAGNOSIS ONLY: the G-R3 minimal fix (aligning the array "
                "/255 conversion order to the legacy device op) is NOT "
                "implemented here; it is a separate later step informed by "
                "this diagnosis"),
            "seeds_used": [request.seed],
            "repeats_bound": MAX_REPEATS,
            "repeats_used": request.repeats,
            "training_steps_executed": (
                "2 per backend via self_comparison_pair (fixed batch only); "
                "NO warmup updates enter any compared state"),
            "note": ("bounded micro-diagnosis on ONE fixed batch of ONE arm "
                     "with ONE seed; historical reports are never rewritten"),
        },
        "run_counts": None,
        "fixture_identity": None,
        "diagnosis": {
            "conversion_order_isolation": None,
            "per_backend_self_repeatability": {},
            "cross_backend_comparison": None,
            "interpretation_separation": None,
        },
        "gpu_labeling": {
            "requested_device": request.device,
            "non_gpu_synthetic_evidence": None,
            "note": ("results of a cpu-resolved run are NEVER GPU proof; a "
                     "skipped/absent GPU is never a measurement; mocked "
                     "cuda_available=True tricks are never accepted"),
        },
        "resources": {"output_bytes": None},
    }


def _seal(report: dict, *, status: str, exit_code: int, reason) -> dict:
    if status not in ("completed", "failed"):
        raise ProbeError(f"_seal: unknown status {status!r}")
    report["status"] = status
    report["exit_code"] = int(exit_code)
    report["reason"] = reason
    report["finished_utc"] = _utc_now()
    report["gpu_labeling"]["non_gpu_synthetic_evidence"] = (
        report["environment"]["device_resolved"] != "cuda")
    return report


def _write_report(report: dict, output_dir: Path) -> None:
    """Serialize into the NEW private directory; NEVER overwrite an existing
    report. If the report somehow exceeds the bounded size, a compact notice
    (well under the bound) is written instead — the violation is documented,
    never swallowed."""
    path = output_dir / "perf1g_r2_diagnose.json"
    if path.exists():
        raise OSError(f"refusing to overwrite an existing report: {path} "
                      "(historical reports are never rewritten)")
    text = json.dumps(report, indent=2, sort_keys=True, default=str) + "\n"
    if len(text.encode("utf-8")) > DIAGNOSE_MAX_OUTPUT_BYTES:
        report["reason"] = (f"{report.get('reason')}; report exceeded the "
                            f"{DIAGNOSE_MAX_OUTPUT_BYTES}-byte bound — a "
                            "compact notice was written instead")
        text = json.dumps({
            "format": REPORT_FORMAT, "status": report["status"],
            "exit_code": report["exit_code"], "reason": report["reason"],
        }, indent=2, sort_keys=True) + "\n"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(output_dir, 0o700)
    except OSError:
        pass
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    report["resources"]["output_bytes"] = len(text.encode("utf-8"))


def _open_arm_cache(array_cache_root: str, arm: str):
    """Open the arm's PRE-BUILT array cache STRICTLY read-only through the
    probe's documented wiring (manifest identity + build-report cross-bind +
    PERF-1F numeric-semantics gate inside open_array_cache). Missing/
    incompatible caches ABORT — no auto-build, no legacy fallback."""
    fake = type("_Req", (), {"array_cache_root": array_cache_root,
                             "arm": arm})()  # noqa: duck-type Perf1gRequest
    return g.open_verified_array_cache(fake)  # type: ignore[arg-type]


def _fixture_from_array_cache(array_cache, indices: list) -> np.ndarray:
    """Draw the REAL uint8 image fixture: the array cache's OWN raw u8
    payload at the given fixed eligible-train indices (bounded to
    FIXTURE_MAX_ROWS rows). NOT a synthetic toy — the actual bytes both
    conversion paths derive their float32 /255 images from."""
    read_batch = getattr(array_cache, "read_batch", None)
    if read_batch is None:
        raise ProbeError("array cache cannot expose its raw uint8 payload "
                         "(read_batch missing); refusing to fabricate a "
                         "fixture")
    chosen = list(indices)[:FIXTURE_MAX_ROWS]
    images_u8, _numeric, _targets = read_batch(chosen)
    arr = np.asarray(images_u8.detach().cpu().numpy())
    if arr.dtype != np.uint8:
        raise ProbeError("array cache raw payload is not uint8; refusing "
                         "to fabricate a fixture")
    return arr.copy()


def _run_default_source(request: DiagnoseRequest) -> SourceBundle:
    from market_trader.performance_probe import load_source_bundle
    return load_source_bundle(request.source_run, request.arm)


def _interpret_separation(conversion, self_reports, cross) -> dict:
    """Explicitly SEPARATE (i) conversion-order difference, (ii) residual
    kernel/update deviation and (iii) per-backend self-repeatability from
    the recorded magnitudes/flags. Facts only — a tiny absolute deviation
    is reported AS-IS and is NEVER declared benign."""
    def _self_holds(rep):
        return bool(rep) and rep.get("byte_identical_initialization") \
            and rep.get("input_identical") \
            and rep.get("prediction_identical") \
            and rep.get("gradients_identical") \
            and rep.get("updates_identical") \
            and rep.get("loss_abs_diff") == 0.0
    legacy_ok = _self_holds(
        self_reports.get(INPUT_BACKEND_LEGACY))
    array_ok = _self_holds(
        self_reports.get(INPUT_BACKEND_ARRAY))
    conversion_pairs = conversion.get("pairwise_deviations") or {}
    conversion_max = max((float(p["max_abs_error"])
                          for p in conversion_pairs.values()), default=None)
    conversion_all_bitwise = (
        all(bool(p["bitwise_identical"]) for p in conversion_pairs.values())
        if conversion_pairs else None)
    inputs_identical = bool(cross.get("inputs_identical"))
    residual = {
        "prediction_checksums_identical": cross.get(
            "prediction_checksums_identical"),
        "gradient_checksums_identical": cross.get(
            "gradient_checksums_identical"),
        "update_checksums_identical": cross.get(
            "update_checksums_identical"),
        "loss_max_abs_diff": cross.get("loss_max_abs_diff"),
    }
    if not inputs_identical:
        attribution = ("inputs DIFFER across backends before any kernel: "
                       "the cross-backend residual is dominated by the "
                       "input/conversion-order difference measured in "
                       "(i); it is NOT clean evidence about kernels")
    elif not (legacy_ok and array_ok):
        attribution = ("inputs are identical BUT at least one backend is "
                       "not self-repeatable (iii fails); cross-backend "
                       "residuals CONFOUND backend non-determinism with "
                       "any conversion/kernel effect — resolve (iii) first")
    else:
        any_residual = (not all(v is True for v in residual.values()))
        attribution = ("inputs identical AND both backends self-repeatable: "
                       + ("ANY remaining cross-backend residual above IS a "
                          "residual kernel/update deviation attributable to "
                          "the backend pipelines PAST input assembly (ii)"
                          if any_residual else
                          "no residual remains beyond exact equality"))
    return {
        "conversion_order_max_abs_error": conversion_max,
        "conversion_order_all_bitwise_identical": conversion_all_bitwise,
        "self_repeatability_legacy_holds": legacy_ok,
        "self_repeatability_array_holds": array_ok,
        "inputs_identical_across_backends": inputs_identical,
        "residual_cross_backend_fields": residual,
        "attribution": attribution,
        "honesty_note": ("magnitudes are reported AS-IS; a tiny absolute "
                         "deviation proves neither harmlessness nor GPU "
                         "non-determinism — see (i)/(ii)/(iii) separately"),
    }


def run_diagnosis(request: DiagnoseRequest, *,
                  source_provider=None,
                  array_cache_provider=None) -> dict:
    """Execute the bounded three-part diagnosis and write
    ``perf1g_r2_diagnose.json`` into the request's NEW private output
    directory. Providers allow synthetic verification without real data;
    the defaults load the verified source run and open the pre-built arm
    cache (both backends over the SAME eligible rows).

    Returns the sealed report. Aborts (device, cache, identity) are
    DOCUMENTED with status/reason/exit code — never retried, never a silent
    fallback, never exit 0 at a non-completed status.
    """
    report = _init_report(request)
    status = "failed"
    exit_code = EXIT_TECHNICAL_FAILURE
    reason = None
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
        spec = ARMS[request.arm]

        # ---- Load the VERIFIED source + BOTH backend caches -------------
        source = source_provider() if source_provider else \
            _run_default_source(request)
        report["provenance"]["source_identities"] = source.identities
        if source.spec_signature != input_signature(spec):
            raise ProbeError("source spec signature disagrees with the arm "
                             "spec")
        min_history = max(request.min_history,
                          max((int(p) for p in spec.get("ema_periods", ())),
                              default=0))
        eligible_train, eligible_val = g._eligible_rows(source, min_history)
        # Legacy V2Cache over the SAME eligible rows (identical wiring to
        # the probe/setup path; lazy render, no disk writes).
        legacy_cache = V2Cache(
            eligible_train + eligible_val, source.candles, spec,
            train_count=len(eligible_train), cache_dir=None,
            cache_key=_cohort_fingerprint(source.candles))
        if array_cache_provider is not None:
            array_cache = array_cache_provider()
        else:
            array_cache = _open_arm_cache(request.array_cache_root,
                                          request.arm)
        from market_trader.v2_array_cache import verify_cache_trust
        trust = verify_cache_trust(array_cache, legacy_cache, spec,
                                   min_history=min_history)
        if not trust.get("verified"):
            raise ProbeError("array cache FAILED non-circular trust "
                             f"verification against the source: "
                             f"{trust.get('checks')}")
        report["provenance"]["array_cache_identity"] = \
            getattr(array_cache, "identity", None)
        # Record whatever semantic-version fact the manifest declares (the
        # PERF-1F gate inside open_array_cache already rejected stale ones).
        report["provenance"]["numeric_semantic_version"] = None
        for key, value in (getattr(array_cache, "manifest", None) or {}).items():
            if "semantic" in key:
                report["provenance"]["numeric_semantic_version"] = value
                break

        # ---- FIXED batch + byte-identical common state -------------------
        indices = g._even_positions(len(eligible_train), request.batch_size)
        report["provenance"]["batch_indices"] = indices
        common = g.CommonInitialState(spec, request.seed, device)

        # ---- (i) CONVERSION-ORDER ISOLATION on REAL u8 bytes -------------
        fixture_u8 = _fixture_from_array_cache(array_cache, indices)
        report["provenance"]["fixture_row_indices"] = \
            list(indices)[:FIXTURE_MAX_ROWS]
        report["fixture_identity"] = g.fixture_identity(fixture_u8)
        report["fixture_identity"]["drawn_from"] = (
            "array cache raw uint8 payload at the fixed eligible-train "
            "indices (REAL bytes, not a synthetic toy)")
        sync_device(device)  # boundary sync before the timed conversions
        conversion = g.diagnose_device_conversion(
            fixture_u8, device=device, repeats=request.repeats)

        # ---- (ii) PER-BACKEND SELF-REPEATABILITY on the fixed batch ------
        self_reports = {}
        for backend, cache in ((INPUT_BACKEND_LEGACY, legacy_cache),
                               (INPUT_BACKEND_ARRAY, array_cache)):
            self_reports[backend] = g.self_comparison_pair(
                cache, backend, indices, spec, device, common)

        # ---- (iii) CROSS-BACKEND comparison at the FIXED tolerance -------
        cross = g.compare_arm_reports(self_reports[INPUT_BACKEND_LEGACY],
                                      self_reports[INPUT_BACKEND_ARRAY],
                                      tolerance=request.tolerance)

        report["diagnosis"]["conversion_order_isolation"] = conversion
        report["diagnosis"]["per_backend_self_repeatability"] = self_reports
        report["diagnosis"]["cross_backend_comparison"] = cross
        report["diagnosis"]["interpretation_separation"] = \
            _interpret_separation(conversion, self_reports, cross)
        report["run_counts"] = {
            "conversion_modes": len(g.CONVERSION_MODES),
            "repeats_per_conversion_mode": request.repeats,
            "total_conversions": conversion["run_counts"][
                "total_conversions"],
            "self_comparison_repetitions_per_backend": 2,
            "backends_self_compared": [INPUT_BACKEND_LEGACY,
                                       INPUT_BACKEND_ARRAY],
            "batch_size": request.batch_size,
            "eligible_train_rows": len(eligible_train),
            "eligible_validation_rows": len(eligible_val),
            "fixture_rows": int(np.asarray(fixture_u8).shape[0]),
        }
        status, exit_code = "completed", EXIT_COMPLETED
    except ProbeError as exc:
        status, exit_code = "failed", EXIT_VALIDATION
        reason = str(exc)
    except Exception as exc:  # documented technical failure, never retried
        status, exit_code = "failed", EXIT_TECHNICAL_FAILURE
        reason = f"{type(exc).__name__}: {exc}"
    _seal(report, status=status, exit_code=exit_code, reason=reason)
    if output_ready:
        try:
            _write_report(report, output_dir)
        except OSError as exc:
            base = report["reason"] or ""
            report["reason"] = (f"{base}; report write failed: {exc}"
                                if base else f"report write failed: {exc}")
    return report