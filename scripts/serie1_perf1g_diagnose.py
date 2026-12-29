"""Serie-1 PERF-1G-R2 bounded DIAGNOSIS RUNNER — thin CLI entry.

NO auto-start on import: every action happens only inside ``main()`` under
the ``__main__`` guard. This runner WIRES the existing PERF-1G-R2 diagnostic
functions of ``market_trader.perf1g_probe`` (``diagnose_device_conversion``,
``self_comparison_pair``, ``compare_arm_reports``, ``CommonInitialState``)
against the REAL verified Serie-1 source bundle and the PRE-BUILT z-scored
array cache of ONE arm, then emits ONE private versioned JSON diagnosis
report (format ``market-trader.serie1-perf1g-r2-diagnose.v1``):

  (i)   conversion-order isolation — the three float32 /255 conversion
        orders measured SEPARATELY on a REAL uint8 fixture drawn from the
        array cache payload (per-mode internal determinism + pairwise
        deviations with boundary synchronization);
  (ii)  per-backend self-repeatability — Legacy<->Legacy and Array<->Array
        each run TWICE from byte-identical state (fresh optimizer + restored
        RNG) on the SAME fixed batch;
  (iii) cross-backend Legacy-vs-Array comparison at the FIXED tolerance
        (default 0.0 = EXACT; overrides recorded, never silent), interpreted
        SEPARATELY so (i)/(ii)/(iii) are not conflated.

DIAGNOSIS ONLY: no epoch comparison, NO seed sweep, NO full-cache build (a
missing/incompatible cache ABORTS), repeat counts bounded to <= 8, and the
G-R3 minimal fix is NOT implemented here (separate later step). A cuda
request on a CUDA-less host SKIPS cleanly with exit code 2 BEFORE any work;
it is never silently downgraded to CPU, and cpu results are labeled NON-GPU
synthetic evidence. Tiny absolute deviations are reported AS-IS — never
declared benign.

Usage (ap3 torch venv, from the repo root):
  PYTHONPATH=src <ap3>/bin/python scripts/serie1_perf1g_diagnose.py \
      --source-run <serie1-run-dir> --output-dir <new-private-dir> \
      --array-cache-root <root-with-per-arm-caches> \
      --arm candles|candles+ema50 --seed 0 --device cpu|cuda \
      [--batch-size 32] [--repeats 2] [--tolerance 0.0] [--min-history 50]

Intended real-run configuration (accepted as args/env, NOT hardcoded; env
fallbacks shown below may supply the data-path values):
  --device cuda --arm "candles+ema50" --seed 0 --batch-size 32
  --source-run /data/hermes-ai/market-trader/experiments/serie1-20261228T085004Z
  --array-cache-root /data/hermes-ai/market-trader/array-caches-zscore

Documented, stable exit codes (never exit 0 at a non-completed status):
  0  completed (all three diagnosis parts ran, report sealed)
  1  technical failure (documented, no retry)
  2  validation / unavailable device (clean SKIP) / cache missing or REJECTED
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Make the package importable when invoked as a plain script path.
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from market_trader import perf1g_diagnose as d  # noqa: E402
from market_trader import performance_probe as probe  # noqa: E402


def _cli_to_kwargs(args: argparse.Namespace) -> dict:
    return {
        "source_run": args.source_run,
        "output_dir": args.output_dir,
        "arm": args.arm,
        "seed": args.seed,
        "device": args.device,
        "array_cache_root": args.array_cache_root,
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "tolerance": args.tolerance,
        "min_history": args.min_history,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Bounded PERF-1G-R2 DIAGNOSIS runner: isolate WHY the "
                    "legacy-vs-array parity deltas occur (conversion order "
                    "vs residual kernel/update vs per-backend "
                    "self-repeatability). Diagnosis only; the G-R3 fix is "
                    "NOT implemented here.")
    parser.add_argument("--source-run",
                        default=os.environ.get(
                            "SERIE1_PERF1G_R2_SOURCE_RUN"),
                        help="verified Serie-1 run directory (read-only); "
                             "env fallback SERIE1_PERF1G_R2_SOURCE_RUN")
    parser.add_argument("--output-dir", required=True,
                        help="NEW private output directory (must not exist "
                             "or be empty; created 0700)")
    parser.add_argument("--array-cache-root",
                        default=os.environ.get(
                            "SERIE1_PERF1G_R2_ARRAY_CACHE_ROOT"),
                        help="root holding the pre-built per-arm array "
                             "caches (<root>/<arm_with_underscores>/); env "
                             "fallback SERIE1_PERF1G_R2_ARRAY_CACHE_ROOT; a "
                             "missing/incompatible cache ABORTS (never "
                             "auto-build, never legacy fallback)")
    parser.add_argument("--arm",
                        default=os.environ.get("SERIE1_PERF1G_R2_ARM"),
                        choices=tuple(probe.ARMS),
                        help="env fallback SERIE1_PERF1G_R2_ARM")
    parser.add_argument("--seed", type=int,
                        default=int(os.environ.get("SERIE1_PERF1G_R2_SEED",
                                                   "0")),
                        help="model seed (drives the byte-identical common "
                             "initial state); exactly ONE seed — no sweep; "
                             "env fallback SERIE1_PERF1G_R2_SEED")
    parser.add_argument("--device",
                        default=os.environ.get("SERIE1_PERF1G_R2_DEVICE"),
                        choices=("cpu", "cuda"), required=False,
                        help="explicit and REQUIRED; a cuda request on a "
                             "CUDA-less host SKIPS cleanly (exit 2), never "
                             "silently falls back to CPU; env fallback "
                             "SERIE1_PERF1G_R2_DEVICE")
    parser.add_argument("--batch-size", type=int,
                        default=d.DEFAULT_BATCH_SIZE,
                        help="size of the FIXED diagnosis batch built from "
                             "eligible TRAIN rows at deterministic indices")
    parser.add_argument("--repeats", type=int,
                        default=d.DEFAULT_REPEATED_CONVERSION_RUNS,
                        help=f"repetitions per conversion mode "
                             f"(1..{d.MAX_REPEATS}, bounded)")
    parser.add_argument("--tolerance", type=float,
                        default=d.DEFAULT_TOLERANCE,
                        help="cross-backend comparison tolerance FIXED "
                             "BEFORE the run (default 0.0 = EXACT; overrides "
                             "are recorded in the report)")
    parser.add_argument("--min-history", type=int,
                        default=d.DEFAULT_MIN_HISTORY,
                        help="shared eligibility threshold (floored by "
                             "max(ema_periods))")
    args = parser.parse_args(argv)

    try:
        kwargs = _cli_to_kwargs(args)
        request = d.validate_diagnose_request(**kwargs)
    except (probe.ProbeError, TypeError) as exc:
        print(f"[perf1g-r2] request rejected: {exc}", file=sys.stderr)
        return d.EXIT_VALIDATION

    # Fail LOUDLY on an unavailable GPU BEFORE spending any work: a cuda
    # request on a CUDA-less host SKIPS cleanly (exit 2); never a silent
    # CPU downgrade, never a fabricated measurement.
    try:
        d.resolve_device(request.device)
    except probe.ProbeError as exc:
        print(f"[perf1g-r2] SKIPPED: device unavailable — {exc}",
              file=sys.stderr)
        return d.EXIT_VALIDATION

    out = Path(request.output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        print(f"[perf1g-r2] output dir must be NEW and empty: {out}",
              file=sys.stderr)
        return d.EXIT_VALIDATION
    out.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(out, 0o700)
    except OSError:
        pass

    report = d.run_diagnosis(request)
    status = report["status"]
    print(f"[perf1g-r2] status={status} reason={report.get('reason')}")
    code = report.get("exit_code")
    if status == "completed":
        return d.EXIT_COMPLETED
    if isinstance(code, int) and not isinstance(code, bool) and code > 0:
        return code
    return d.EXIT_TECHNICAL_FAILURE


if __name__ == "__main__":
    sys.exit(main())