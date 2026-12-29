"""PERF-1C full-cohort array-cache build (the separate resource step Andreas
approved — "Punkt 2"). Regenerates ALL eligible rows of ONE arm via the
verified ``v2_row_input`` into a compact array/memmap cache, for real
research sweeps.

Bounded; writes only to a NEW private dir under ``--output-root``; read-only
on the source run; no 2025 data; no commit/push. The render is CPU-bound
(~0.135 s/row), so a full arm (~24.7k eligible rows) takes roughly ~55 min.

Usage (ap3 torch venv, repo root):
  PYTHONPATH=src <ap3>/bin/python scripts/serie1_array_cache_build.py \
      --source-run <serie1-run-dir> --output-root <new-private-dir> \
      --arm candles|candles+ema50 [--min-history 50]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from market_trader import performance_probe as probe
from market_trader.cnn_v2_training import (
    V2Cache, _causal_history_count, _cohort_fingerprint,
)
from market_trader.v2_array_cache import build_array_cache

REPORT_FORMAT = "market-trader.serie1-array-cache-build.v1"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a full-cohort array cache for one arm (PERF-1C)")
    parser.add_argument("--source-run", required=True,
                        help="verified Serie-1 run directory (read-only)")
    parser.add_argument("--output-root", required=True,
                        help="NEW private dir for this arm's cache")
    parser.add_argument("--arm", choices=tuple(probe.ARMS), required=True)
    parser.add_argument("--min-history", type=int, default=50)
    args = parser.parse_args(argv)

    out = Path(args.output_root)
    if out.exists() and any(out.iterdir()):
        print(f"[build] output-root must be NEW and empty: {out}",
              file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    try:
        out.chmod(0o700)
    except OSError:
        pass

    source = probe.load_source_bundle(args.source_run, args.arm)
    spec = probe.ARMS[args.arm]
    min_history = max(args.min_history,
                      max((int(p) for p in spec.get("ema_periods", ())),
                          default=0))

    def eligible(rows):
        return [r for r in sorted(rows, key=lambda r: r.decision_at)
                if _causal_history_count(source.candles, r.decision_at)
                >= min_history]

    eligible_train = eligible(source.train)
    eligible_val = eligible(source.validation)
    total = len(eligible_train) + len(eligible_val)
    print(f"[build] arm={args.arm} eligible train={len(eligible_train)} "
          f"validation={len(eligible_val)} total={total}", flush=True)

    # Lazy eligible-row source (cheap: row references, no render here);
    # build_array_cache regenerates every row via v2_row_input.
    src = V2Cache(eligible_train + eligible_val, source.candles, spec,
                  train_count=len(eligible_train), cache_dir=None,
                  cache_key=_cohort_fingerprint(source.candles))

    t0 = time.perf_counter()
    built = build_array_cache(src, spec, str(out),
                              budget={"max_rows": 50_000,
                                      "max_output_bytes": 16 * 1024 * 1024 * 1024},
                              min_history=min_history)
    build_seconds = time.perf_counter() - t0

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    report = {
        "format": REPORT_FORMAT,
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": str(args.source_run),
        "arm": args.arm,
        "min_history": min_history,
        "row_count": built["row_count"],
        "train_count": built["train_count"],
        "identity": built["identity"],
        "build_seconds": round(build_seconds, 1),
        "output_bytes": size,
        "output_dir": str(out),
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                           encoding="utf-8")
    print(f"[build] DONE arm={args.arm} rows={built['row_count']} "
          f"build={build_seconds / 60:.1f}min size={size / 1e9:.2f}GB "
          f"identity={built['identity'][:24]}...", flush=True)
    print(f"[build] report -> {out / 'build_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
