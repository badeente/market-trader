"""Serie-1 PERF-1G bounded REAL-training PROBE: thin CLI + supervisor entry.

NO auto-start on import: every action happens only inside ``main()`` under
the ``__main__`` guard. This script never measures by itself; the actual
staged/capped measurement lives in ``market_trader.perf1g_probe`` and runs
only as a supervised CHILD process of this entry:

  gauge/plan (this process, the SUPERVISOR):
    - validates every argument fail-closed (caps, enums, seed, tolerance),
    - resolves the requested device LOUDLY here: a cuda request on a
      CUDA-less host SKIPS cleanly with a NON-ZERO exit code and never
      spawns a child that would silently fall back to CPU,
    - spawns the measurement child with the SAME validated arguments,
    - enforces a hard wall-clock limit + RSS cap with the child's PID
      captured; on overrun it stops ONLY its own child process group,
      documents the abort, and never auto-retries,
    - guarantees a versioned ``perf1g_probe.json`` (format
      market-trader.serie1-perf1g-probe.v1) exists in the output dir even
      when the child was killed before it could seal its own report.
      Historical reports on disk are never rewritten.

Usage (ap3 torch venv, from the repo root):
  PYTHONPATH=src <ap3>/bin/python scripts/serie1_perf1g_probe.py \
      --source-run <serie1-run-dir> --output-dir <new-private-dir> \
      --array-cache-root <root-with-per-arm-caches> \
      --arm candles|candles+ema50 --seed N --device cpu|cuda \
      --max-wall-seconds S --max-rss-mib M --max-vram-mib M \
      --max-output-bytes B \
      [--batch-size 32] [--stage2-steps 4] [--warmup-steps 1] \
      [--parity-tolerance 0.0] [--min-history 50] \
      [--stage2-validation-rows N] \
      [--cache-state warm] [--legacy-render-cache <pre-built-dir>] \
      [--cache-adapter-check]

PERF-1G-S3 measurement contract: ``--cache-state warm`` +
``--legacy-render-cache <dir>`` bind the LEGACY backend to the PRE-BUILT
render cache (strictly read-only; single-pass train-only normalization;
fail-closed preflight — no re-render/write/auto-build) for the fair
WARM-vs-WARM PERF-1H reference. ``--cache-adapter-check`` runs the SMALL
commissioned selection adapter check instead of the staged stages. Env
fallbacks: SERIE1_PERF1G_CACHE_STATE / SERIE1_PERF1G_LEGACY_RENDER_CACHE /
SERIE1_PERF1G_CACHE_ADAPTER_CHECK. Without the warm contract the historical
UNCACHED diagnostic mode is preserved and clearly labelled.

Intended real-run configuration (accepted as args, NOT hardcoded; env
fallbacks shown below may supply the data-path values):
  --device cuda --arm "candles+ema50" --seed 0 --batch-size 32
  --source-run /data/hermes-ai/market-trader/experiments/serie1-20261228T085004Z
  --array-cache-root /data/hermes-ai/market-trader/array-caches-zscore

Documented, stable exit codes (never exit 0 at a non-completed status):
  0  completed (both stages ran, all gates passed, report sealed)
  1  technical failure (documented, no retry)
  2  validation / unavailable device / cache missing or REJECTED
  3  stopped at a stage gate (parity / device surprise / infeasible
     OUTSTANDING-SCOPE projection per PERF-1G-S1) or a cap violation
  4  a cuda run sealed WITHOUT genuine collected GPU evidence
     (perf1g_probe.EXIT_* propagated by child AND supervisor)

A requested-but-unavailable GPU SKIPS cleanly HERE (exit 2) with an
explicit message; it is never silently downgraded to CPU, and a missing
GPU measurement is never reported as a zero-second success.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Make the package importable when invoked as a plain script path.
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from market_trader import performance_probe as probe  # noqa: E402
from market_trader import perf1g_probe as g  # noqa: E402

# Supervisor exit codes mirror market_trader.perf1g_probe (documented,
# stable): EXIT_COMPLETED=0, EXIT_TECHNICAL_FAILURE=1, EXIT_VALIDATION=2,
# EXIT_STOPPED=3, EXIT_CODE_MISSING_GPU_EVIDENCE=4.


def _propagate_exit(status: str, code) -> int:
    """Map a supervised/child result to a stable NON-ZERO exit code for any
    non-completed status (fail-closed: status=failed must NEVER exit 0)."""
    if status == "completed":
        return g.EXIT_COMPLETED
    if status == "aborted":
        return g.EXIT_STOPPED
    if isinstance(code, int) and not isinstance(code, bool) and code > 0:
        return code
    return g.EXIT_TECHNICAL_FAILURE


def _env_flag(name: str) -> bool:
    """Truthiness for boolean env fallbacks (empty/0/false are OFF)."""
    return os.environ.get(name, "").strip().lower() not in ("", "0", "false")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bounded staged REAL-training probe for BOTH Serie-1 "
                    "input backends (PERF-1G de-risk stage; measurement "
                    "only; never optimizes, never runs the full-epoch "
                    "PERF-1H comparison).")
    # Data paths (arg required; env fallbacks may supply them so the
    # commissioned real-run configuration is never hardcoded):
    parser.add_argument("--source-run",
                        default=os.environ.get("SERIE1_PERF1G_SOURCE_RUN"),
                        help="verified Serie-1 run directory (read-only); "
                             "env fallback SERIE1_PERF1G_SOURCE_RUN")
    parser.add_argument("--output-dir", required=True,
                        help="NEW private output directory (must not exist "
                             "or be empty; created 0700)")
    parser.add_argument("--array-cache-root",
                        default=os.environ.get(
                            "SERIE1_PERF1G_ARRAY_CACHE_ROOT"),
                        help="root holding the pre-built per-arm array "
                             "caches (<root>/<arm_with_underscores>/); env "
                             "fallback SERIE1_PERF1G_ARRAY_CACHE_ROOT; a "
                             "missing/incompatible cache ABORTS (never "
                             "auto-build, never legacy fallback)")
    parser.add_argument("--arm",
                        default=os.environ.get("SERIE1_PERF1G_ARM"),
                        choices=tuple(probe.ARMS),
                        help="env fallback SERIE1_PERF1G_ARM")
    parser.add_argument("--seed", type=int,
                        default=int(os.environ.get("SERIE1_PERF1G_SEED",
                                                   "0")),
                        help="model seed (drives the byte-identical "
                             "initial state of BOTH backends); env "
                             "fallback SERIE1_PERF1G_SEED")
    parser.add_argument("--device",
                        default=os.environ.get("SERIE1_PERF1G_DEVICE"),
                        choices=("cpu", "cuda"), required=False,
                        help="explicit and REQUIRED; a cuda request on a "
                             "CUDA-less host SKIPS cleanly (exit 2), never "
                             "silently falls back to CPU; env fallback "
                             "SERIE1_PERF1G_DEVICE")
    # Caps: command-line arguments, fixed BEFORE the run, enforced
    # fail-closed (no env fallback — they must be explicit per run):
    parser.add_argument("--max-wall-seconds", required=True, type=float)
    parser.add_argument("--max-rss-mib", required=True, type=float)
    parser.add_argument("--max-vram-mib", required=True, type=float)
    parser.add_argument("--max-output-bytes", required=True, type=int)
    # Bounded measurement knobs (defaults fixed BEFORE any real run):
    parser.add_argument("--batch-size", type=int,
                        default=g.DEFAULT_BATCH_SIZE)
    parser.add_argument("--stage2-steps", type=int,
                        default=g.DEFAULT_STAGE2_STEPS,
                        help=f"fixed Stage-2 training steps per backend "
                             f"(1..{g.MAX_STAGE2_STEPS})")
    parser.add_argument("--warmup-steps", type=int,
                        default=g.DEFAULT_WARMUP_STEPS,
                        help="warmup on DISPOSABLE model/optimizer copies "
                             "only (never enters the comparison state)")
    parser.add_argument("--parity-tolerance", type=float,
                        default=g.DEFAULT_PARITY_TOLERANCE,
                        help="FIXED cross-backend parity tolerance decided "
                             "BEFORE the run (default 0.0 = EXACT per the "
                             "PERF-1C/1F byte-identical-conversion "
                             "contract; overrides are recorded in the "
                             "report)")
    parser.add_argument("--min-history", type=int,
                        default=g.DEFAULT_MIN_HISTORY,
                        help="shared eligibility threshold (floored by "
                             "max(ema_periods))")
    parser.add_argument("--stage2-validation-rows", type=int, default=None,
                        help="override for the SHORT fixed validation "
                             "window (default min(eligible_validation, "
                             "4*batch_size)); the window is guaranteed to "
                             "end in a PARTIAL (uneven) last batch or the "
                             "probe refuses to run")
    # PERF-1G-S3 explicit measurement contract (args + env fallbacks;
    # NEVER hardcoded):
    parser.add_argument("--cache-state",
                        default=os.environ.get("SERIE1_PERF1G_CACHE_STATE"),
                        choices=("warm",),
                        help="explicit measurement contract: 'warm' binds "
                             "the LEGACY backend to a PRE-BUILT render "
                             "cache (strictly read-only, single-pass "
                             "train-only normalization) for the fair "
                             "WARM-vs-WARM PERF-1H reference. Absent = the "
                             "historical UNCACHED diagnostic mode, whose "
                             "figures are NOT a warm prediction and NOT an "
                             "H budget basis; env fallback "
                             "SERIE1_PERF1G_CACHE_STATE")
    parser.add_argument("--legacy-render-cache",
                        default=os.environ.get(
                            "SERIE1_PERF1G_LEGACY_RENDER_CACHE"),
                        help="PRE-BUILT per-row legacy render-cache "
                          "directory consumed STRICTLY read-only under "
                          "--cache-state warm; REQUIRED with it (missing/"
                          "incomplete/wrong-source entries ABORT: never "
                          "re-render, never write, never auto-build); env "
                          "fallback SERIE1_PERF1G_LEGACY_RENDER_CACHE")
    parser.add_argument("--cache-adapter-check", action="store_true",
                        default=_env_flag("SERIE1_PERF1G_CACHE_ADAPTER_CHECK"),
                        help="run the SMALL commissioned selection "
                             "cache-adapter check INSTEAD of the staged "
                             "probe stages (bit-identical inputs across "
                             "both warm paths incl. a short validation "
                             "slice with a PARTIAL last batch; NO training "
                             "steps, NO epoch, NO cache build) — the "
                             "pre-H adapter verification for the Parent's "
                             "real-GPU run; requires --cache-state warm "
                             "plus --legacy-render-cache; env fallback "
                             "SERIE1_PERF1G_CACHE_ADAPTER_CHECK")
    # Internal: marks the supervised measurement CHILD (never user-facing).
    parser.add_argument("--_execute", action="store_true",
                        help=argparse.SUPPRESS)
    return parser


def _cli_to_kwargs(args: argparse.Namespace) -> dict:
    return {
        "source_run": args.source_run,
        "output_dir": args.output_dir,
        "arm": args.arm,
        "seed": args.seed,
        "device": args.device,
        "array_cache_root": args.array_cache_root,
        "batch_size": args.batch_size,
        "stage2_steps": args.stage2_steps,
        "warmup_steps": args.warmup_steps,
        "parity_tolerance": args.parity_tolerance,
        "min_history": args.min_history,
        "stage2_validation_rows": args.stage2_validation_rows,
        "max_wall_seconds": args.max_wall_seconds,
        "max_rss_mib": args.max_rss_mib,
        "max_vram_mib": args.max_vram_mib,
        "max_output_bytes": args.max_output_bytes,
        # PERF-1G-S3 measurement contract:
        "cache_state": args.cache_state,
        "legacy_render_cache": args.legacy_render_cache,
        "cache_adapter_check": args.cache_adapter_check,
    }


def _execute_child(kwargs: dict) -> int:
    """CHILD mode: run the ONE staged, capped probe in-process and seal the
    versioned report. Exits with the documented code for its status."""
    request = g.validate_probe_request(**kwargs)
    report = g.run_probe(request)
    status = report["status"]
    print(f"[perf1g] status={status} reason={report.get('reason')}")
    return _propagate_exit(status, report.get("exit_code"))


def _write_abort_report(output_dir: str, supervision: dict,
                        request_kwargs: dict) -> None:
    """Document a supervisor abort even when the child died before sealing
    its own report. Never fabricates measurements: timings stay null, and
    the report HONESTLY states that partial execution cannot be ruled out
    (the child may have completed sub-steps before it was stopped) — a
    supervisor abort is NEVER a misleading success (G-R1). In PERF-1G-S3
    adapter-check mode the abort document uses the adapter-check format /
    file name instead of the staged-probe ones."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(out, 0o700)
    except OSError:
        pass
    check_mode = bool(request_kwargs.get("cache_adapter_check"))
    report_name = (g.ADAPTER_CHECK_REPORT_FILE if check_mode
                   else "perf1g_probe.json")
    report_format = (g.ADAPTER_CHECK_REPORT_FORMAT if check_mode
                     else g.REPORT_FORMAT)
    report_path = out / report_name
    if report_path.exists():
        return  # the child sealed its own report; keep it untouched
    report = {
        "format": report_format,
        "status": "aborted",
        "exit_code": supervision["exit_code"],
        "reason": supervision["reason"],
        "started_utc": supervision["started_utc"],
        "finished_utc": supervision["finished_utc"],
        "supervisor": {"pid": supervision["pid"],
                       "child_killed": supervision["child_killed"],
                       "note": "supervisor stopped ONLY its own child "
                               "process group; no auto-retry"},
        "request": {k: v for k, v in request_kwargs.items()},
        "execution": {
            # G-R1: an external kill gives NO knowledge about how far the
            # child got; say exactly that instead of implying completeness.
            "stages_reached": [],
            "stages_not_reached": ["setup", "stage1", "stage2"],
            "primary_error": supervision["reason"],
            "partially_executed": "unknown — the supervised child was "
                                  "stopped externally; sub-steps may or may "
                                  "not have completed, and this report does "
                                  "NOT claim otherwise",
            "supervisor_abort": True,
            "note": ("a supervisor abort is never a success: status=aborted "
                     "with a NON-ZERO exit code, and no measurement is "
                     "claimed"),
        },
        "stage1": None,
        "stage2": None,
        "gpu_evidence": {
            "collected": False,
            "collection_status": "never_attempted_by_this_report",
            "collection_error": None,
            "note": ("the supervisor cannot collect GPU evidence for a dead "
                     "child; collected=false here is a flow consequence of "
                     "the abort, NOT proof of a GPU defect"),
        },
        "resources": {"gpu_measurement": "unavailable",
                      "note": "an aborted/missing GPU measurement is never "
                              "a zero-second success"},
    }
    tmp = report_path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, report_path)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    kwargs = _cli_to_kwargs(args)
    try:
        request = g.validate_probe_request(**kwargs)
    except (probe.ProbeError, TypeError) as exc:
        print(f"[perf1g] request rejected: {exc}", file=sys.stderr)
        return g.EXIT_VALIDATION
    # Fail LOUDLY here (supervisor side) on a missing/invalid device or an
    # unavailable GPU BEFORE spending any child process: a cuda request on
    # a CUDA-less host SKIPS cleanly (exit 2); never a silent CPU fallback.
    try:
        g.resolve_device(request.device)
    except probe.ProbeError as exc:
        print(f"[perf1g] SKIPPED: device unavailable — {exc}",
              file=sys.stderr)
        return g.EXIT_VALIDATION

    if args._execute:
        return _execute_child(kwargs)

    # SUPERVISOR mode: hard wall limit + RSS cap, captured child PID, own
    # children only, documented abort, no auto-retries.
    output_dir = Path(request.output_dir)
    if output_dir.exists() and (not output_dir.is_dir()
                                or any(output_dir.iterdir())):
        print(f"[perf1g] output dir must be NEW and empty: {output_dir}",
              file=sys.stderr)
        return g.EXIT_VALIDATION
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(output_dir, 0o700)
    except OSError:
        pass
    child_argv = [sys.executable, str(Path(__file__).resolve()),
                  "--source-run", request.source_run,
                  "--output-dir", request.output_dir,
                  "--array-cache-root", request.array_cache_root,
                  "--arm", request.arm,
                  "--seed", str(request.seed),
                  "--device", request.device,
                  "--batch-size", str(request.batch_size),
                  "--stage2-steps", str(request.stage2_steps),
                  "--warmup-steps", str(request.warmup_steps),
                  "--parity-tolerance", repr(request.parity_tolerance),
                  "--min-history", str(request.min_history),
                  "--max-wall-seconds", str(request.max_wall_seconds),
                  "--max-rss-mib", str(request.max_rss_mib),
                  "--max-vram-mib", str(request.max_vram_mib),
                  "--max-output-bytes", str(request.max_output_bytes),
                  "--_execute"]
    if request.stage2_validation_rows is not None:
        child_argv += ["--stage2-validation-rows",
                       str(request.stage2_validation_rows)]
    # PERF-1G-S3 measurement contract propagation to the supervised child:
    if request.cache_state is not None:
        child_argv += ["--cache-state", request.cache_state]
    if request.legacy_render_cache is not None:
        child_argv += ["--legacy-render-cache", request.legacy_render_cache]
    if request.cache_adapter_check:
        child_argv += ["--cache-adapter-check"]
    supervision = probe.supervise(
        child_argv,
        max_wall_seconds=request.max_wall_seconds,
        max_rss_mib=request.max_rss_mib,
        poll_interval=0.25,
    )
    print(f"[perf1g] supervisor: status={supervision['status']} "
          f"child_pid={supervision['pid']} exit={supervision['exit_code']} "
          f"reason={supervision['reason']}")
    if supervision["status"] != "completed":
        _write_abort_report(request.output_dir, supervision, kwargs)
        # Propagate the child's documented NON-ZERO code (e.g. 4 for
        # missing GPU evidence); fail-closed: never exit 0 unless the
        # supervision itself completed.
        return _propagate_exit(supervision["status"],
                               supervision["exit_code"])
    return g.EXIT_COMPLETED


if __name__ == "__main__":
    sys.exit(main())
