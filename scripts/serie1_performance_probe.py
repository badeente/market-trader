"""Serie-1 PERF-1A/B performance probe: thin CLI + supervisor entry.

NO auto-start on import: every action happens only inside ``main()`` under
the ``__main__`` guard. This script never measures by itself; the actual
bounded measurement lives in ``market_trader.performance_probe`` and runs
only as a supervised CHILD process of this entry:

  gauge/plan (this process, the SUPERVISOR):
    - validates every argument fail-closed (caps, enums, sample counts),
    - spawns the measurement child with the SAME validated arguments,
    - enforces a hard wall-clock limit + RSS cap with the child's PID
      captured; on overrun it stops ONLY its own child process group,
      documents the abort, and never auto-retries,
    - guarantees a versioned ``performance.json`` (format
      market-trader.serie1-performance.v2 — see probe.REPORT_FORMAT) exists
      in the output dir, even when the child was killed before it could seal
      its own report. Historical v1 reports on disk are never rewritten.

Usage (ap3 torch venv, from the repo root):
  PYTHONPATH=src <ap3>/bin/python scripts/serie1_performance_probe.py \
      --source-run <run-dir> --output-dir <new-private-dir> \
      --arm candles|candles+ema50 --model-seed N \
      --mode warm|cold|compute-only --backend legacy --device cpu|cuda \
      --max-wall-seconds S --max-rss-mib M --max-vram-mib M --max-output-mib M \
      [--sample-count 128] [--batch-size 32] [--warmup-batches 1] [--repeats 3]

A requested-but-unavailable GPU ERRORs (exit code 2); it never silently
falls back to CPU, and a missing GPU measurement is never reported as a
zero-second success. A cuda run sealed WITHOUT genuine collected GPU
evidence fails with the report's documented NON-ZERO exit code
(EXIT_CODE_MISSING_GPU_EVIDENCE = 4) propagated through supervisor and
child — never exit 0 at status=failed. Reports are versioned
(market-trader.serie1-performance.v2); historical v1 reports on disk are
never rewritten.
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

# Supervisor exit codes (documented, stable):
EXIT_VALIDATION = 2     # invalid request / unavailable GPU / identity failure
EXIT_COMPLETED = 0      # measurement completed and sealed
EXIT_FAILED = 1         # measurement ran but failed (technical error)
EXIT_ABORTED = 3        # supervisor stopped the child (wall/RSS/output cap)
# NOTE: a cuda run sealed without genuine GPU evidence carries the report's
# own documented NON-ZERO code (probe.EXIT_CODE_MISSING_GPU_EVIDENCE = 4);
# that code is propagated by child AND supervisor, never replaced by 0.


def _propagate_exit(status: str, code) -> int:
    """Map a supervised/child result to a stable NON-ZERO exit code for any
    non-completed status (fail-closed: status=failed must NEVER exit 0)."""
    if status == "completed":
        return EXIT_COMPLETED
    if status == "aborted":
        return EXIT_ABORTED
    if isinstance(code, int) and not isinstance(code, bool) and code > 0:
        return code
    return EXIT_FAILED


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bounded Serie-1 v2 pipeline performance probe "
                    "(measurement only; never optimizes, never auto-runs "
                    "over the whole cohort).")
    parser.add_argument("--source-run", required=True,
                        help="verified Serie-1 run directory (read-only)")
    parser.add_argument("--output-dir", required=True,
                        help="NEW private output directory (must not exist "
                             "or be empty; created 0700)")
    parser.add_argument("--arm", required=True, choices=("candles", "candles+ema50"))
    parser.add_argument("--model-seed", required=True, type=int)
    parser.add_argument("--mode", required=True,
                        choices=("warm", "cold", "compute-only"))
    parser.add_argument("--backend", required=True, choices=("legacy",),
                        help="'array' arrives only after the PERF-1C "
                             "measurement decision")
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"),
                        help="explicit; an unavailable GPU ERRORs, never "
                             "silently falls back to CPU")
    parser.add_argument("--max-wall-seconds", required=True, type=float)
    parser.add_argument("--max-rss-mib", required=True, type=float)
    parser.add_argument("--max-vram-mib", required=True, type=float)
    parser.add_argument("--max-output-mib", required=True, type=float)
    # Small technical defaults for the later commissioned measurement:
    parser.add_argument("--sample-count", type=int,
                        default=probe.DEFAULT_SAMPLE_COUNT)
    parser.add_argument("--batch-size", type=int,
                        default=probe.DEFAULT_BATCH_SIZE)
    parser.add_argument("--warmup-batches", type=int,
                        default=probe.DEFAULT_WARMUP_BATCHES)
    parser.add_argument("--repeats", type=int, default=probe.DEFAULT_REPEATS)
    # Internal: marks the supervised measurement CHILD (never user-facing).
    parser.add_argument("--_execute", action="store_true", help=argparse.SUPPRESS)
    return parser


def _cli_to_kwargs(args: argparse.Namespace) -> dict:
    return {
        "source_run": args.source_run,
        "output_dir": args.output_dir,
        "arm": args.arm,
        "model_seed": args.model_seed,
        "mode": args.mode,
        "backend": args.backend,
        "device": args.device,
        "max_wall_seconds": args.max_wall_seconds,
        "max_rss_mib": args.max_rss_mib,
        "max_vram_mib": args.max_vram_mib,
        "max_output_mib": args.max_output_mib,
        "sample_count": args.sample_count,
        "batch_size": args.batch_size,
        "warmup_batches": args.warmup_batches,
        "repeats": args.repeats,
    }


def _execute_child(kwargs: dict) -> int:
    """CHILD mode: run the ONE bounded measurement in-process and seal the
    versioned report. Exits with the documented code for its status — a
    cuda run without genuine GPU evidence propagates the report's NON-ZERO
    code (4), never 0."""
    request = probe.validate_probe_request(**kwargs)
    report = probe.run_probe(request)
    status = report["status"]
    print(f"[probe] status={status} reason={report.get('reason')}")
    return _propagate_exit(status, report.get("exit_code"))


def _write_abort_report(output_dir: str, supervision: dict, request_kwargs: dict) -> None:
    """Document a supervisor abort even when the child died before sealing
    its own report. Never fabricates measurements: timings stay null."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(out, 0o700)
    except OSError:
        pass
    report_path = out / "performance.json"
    if report_path.exists():
        return  # the child sealed its own report; keep it untouched
    report = {
        "format": probe.REPORT_FORMAT,
        "status": "aborted",
        "exit_code": supervision["exit_code"],
        "reason": supervision["reason"],
        "started_utc": supervision["started_utc"],
        "finished_utc": supervision["finished_utc"],
        "supervisor": {"pid": supervision["pid"],
                       "child_killed": supervision["child_killed"],
                       "note": "supervisor stopped ONLY its own child process "
                               "group; no auto-retry"},
        "request": {k: v for k, v in request_kwargs.items()},
        "measured": None,
        "projected": {"assumptions": ["aborted before measurement sealed; "
                                      "no estimates produced"],
                      "estimates": {}},
        "resources": {"gpu_measurement": "unavailable",
                      "note": "an aborted/missing GPU measurement is never a "
                              "zero-second success"},
    }
    tmp = report_path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, report_path)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    kwargs = _cli_to_kwargs(args)
    try:
        request = probe.validate_probe_request(**kwargs)
    except probe.ProbeError as exc:
        print(f"[probe] request rejected: {exc}", file=sys.stderr)
        return EXIT_VALIDATION
    # Fail loudly HERE (supervisor side) on an unavailable GPU too, before
    # spending any child process: never a silent CPU fallback.
    try:
        probe.resolve_device(request)
    except probe.ProbeError as exc:
        print(f"[probe] device unavailable: {exc}", file=sys.stderr)
        return EXIT_VALIDATION

    if args._execute:
        return _execute_child(kwargs)

    # SUPERVISOR mode: hard wall limit + RSS cap, captured child PID, own
    # children only, documented abort, no auto-retries.
    output_dir = Path(request.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        print(f"[probe] output dir must be NEW and empty: {output_dir}",
              file=sys.stderr)
        return EXIT_VALIDATION
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(output_dir, 0o700)
    except OSError:
        pass
    child_argv = [sys.executable, str(Path(__file__).resolve()),
                  "--source-run", request.source_run,
                      "--output-dir", request.output_dir,
                      "--arm", request.arm,
                      "--model-seed", str(request.model_seed),
                      "--mode", request.mode,
                      "--backend", request.backend,
                      "--device", request.device,
                      "--max-wall-seconds", str(request.max_wall_seconds),
                      "--max-rss-mib", str(request.max_rss_mib),
                      "--max-vram-mib", str(request.max_vram_mib),
                      "--max-output-mib", str(request.max_output_mib),
                      "--sample-count", str(request.sample_count),
                      "--batch-size", str(request.batch_size),
                      "--warmup-batches", str(request.warmup_batches),
                      "--repeats", str(request.repeats),
                      "--_execute"]
    supervision = probe.supervise(
        child_argv,
        max_wall_seconds=request.max_wall_seconds,
        max_rss_mib=request.max_rss_mib,
        poll_interval=0.25,
    )
    print(f"[probe] supervisor: status={supervision['status']} "
          f"child_pid={supervision['pid']} exit={supervision['exit_code']} "
          f"reason={supervision['reason']}")
    if supervision["status"] != "completed":
        _write_abort_report(request.output_dir, supervision, kwargs)
        # Propagate the child's documented NON-ZERO code (e.g. 4 for missing
        # GPU evidence); fail-closed: status=failed must NEVER exit 0.
        return _propagate_exit(supervision["status"], supervision["exit_code"])
    return EXIT_COMPLETED


if __name__ == "__main__":
    sys.exit(main())
