"""PERF-1C A/B benchmark — legacy warm path vs array/memmap warm path.

Measures the warm-path speedup of the compact array cache (v2_array_cache)
over the legacy per-row-pickle + Python-tuple path (cnn_v2_training /
performance_probe) on the SAME bounded sample.

SELF-VALIDATING: before timing, it asserts the array batch equals the legacy
batch EXACTLY on the sample (torch.equal on images/numerics/targets), so a
wrong index mapping or recipe fails loudly instead of reporting a bogus
speedup.

Bounded: small sample; device defaults to cpu (isolates the CPU data
pipeline, which PERF-1A/B measured as the bottleneck — the conversion runs
on CPU regardless of device, only the final H2D transfer differs). The array
cache is built over the SAMPLE only (one-time, timed separately); the
historical render cache is READ-ONLY (the legacy path never writes).

Additive: reuses verified components, modifies nothing existing, no
commit/push, no 2025 data, no auto-start beyond this explicit CLI.

Usage (ap3 torch venv, repo root):
  PYTHONPATH=src <ap3>/bin/python scripts/serie1_ab_benchmark.py \
      --source-run <serie1-run-dir> --output-dir <new-private-dir> \
      [--arm candles+ema50] [--sample-count 128] [--batch-size 32] \
      [--repeats 3] [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from market_trader import performance_probe as probe
from market_trader.cnn_v2_training import (
    V2Cache, _causal_history_count, _cohort_fingerprint,
)
from market_trader.v2_array_cache import build_array_cache, open_array_cache

REPORT_FORMAT = "market-trader.serie1-ab-benchmark.v1"


def _median(values):
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2.0


def _time_pass(fn):
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="PERF-1C A/B warm-path benchmark")
    parser.add_argument("--source-run", required=True,
                        help="verified Serie-1 run directory (read-only)")
    parser.add_argument("--output-dir", required=True,
                        help="NEW private dir (array cache + report)")
    parser.add_argument("--arm", choices=tuple(probe.ARMS), default="candles+ema50")
    parser.add_argument("--sample-count", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args(argv)

    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        print(f"[ab] output-dir must be NEW and empty: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    try:
        out.chmod(0o700)
    except OSError:
        pass

    # ---- source + eligible sample (shared by both paths) -------------------
    source = probe.load_source_bundle(args.source_run, args.arm)
    spec = probe.ARMS[args.arm]
    min_history = max(max((int(p) for p in spec.get("ema_periods", ())),
                          default=0), 50)

    def eligible(rows):
        return [r for r in sorted(rows, key=lambda r: r.decision_at)
                if _causal_history_count(source.candles, r.decision_at) >= min_history]

    eligible_train = eligible(source.train)
    eligible_val = eligible(source.validation)
    selection = probe.select_sample(eligible_train, eligible_val, args.sample_count)
    n = len(selection.indices)

    # ---- LEGACY warm path: historical render cache, READ-ONLY --------------
    cache_dir = Path(args.source_run) / "render-cache" / args.arm
    legacy_cache = V2Cache(eligible_train + eligible_val, source.candles, spec,
                           train_count=len(eligible_train), cache_dir=str(cache_dir),
                           cache_key=_cohort_fingerprint(source.candles))
    adapter = probe.ReadOnlyRenderCache(legacy_cache)

    # ---- ARRAY cache over the SAME sample rows (regenerated) ---------------
    sample_rows = [(eligible_train if e["split"] == "train" else eligible_val)[e["position"]]
                   for e in selection.entries]
    sample_train = sum(1 for e in selection.entries if e["split"] == "train")
    sample_source = V2Cache(sample_rows, source.candles, spec,
                            train_count=sample_train, cache_dir=None,
                            cache_key=_cohort_fingerprint(source.candles))
    array_dir = out / "array-cache"
    t0 = time.perf_counter()
    built = build_array_cache(sample_source, spec, str(array_dir),
                              budget={"max_rows": args.sample_count,
                                      "max_output_bytes": 1024 * 1024 * 1024},
                              min_history=min_history)
    build_seconds = time.perf_counter() - t0
    array_cache = open_array_cache(str(array_dir), built["identity"])

    batches = probe.partition_batches(list(range(n)), args.batch_size)

    def legacy_batch(bpos):
        gidx = [selection.indices[j] for j in bpos]
        return probe.build_batch([adapter.get(g) for g in gidx], spec, args.device)

    # ---- SELF-VALIDATION: array batch == legacy batch, EXACT ---------------
    parity_ok = True
    parity_detail = None
    for bpos in batches:
        leg = legacy_batch(bpos)
        arr = array_cache.batch_tensors(bpos, device=args.device)
        if not torch.equal(leg[0], arr[0]):
            parity_ok, parity_detail = False, "images differ"
            break
        if (leg[1] is None) != (arr[1] is None) or (
                leg[1] is not None and not torch.equal(leg[1], arr[1])):
            parity_ok, parity_detail = False, "numerics differ"
            break
        if not torch.equal(leg[2], arr[2]):
            parity_ok, parity_detail = False, "targets differ"
            break
    if not parity_ok:
        print(f"[ab] PARITY FAILED ({parity_detail}); refusing to report a "
              f"speedup from a mismatched path", file=sys.stderr)
        report = {"format": REPORT_FORMAT, "status": "failed",
                  "reason": f"array/legacy parity failed: {parity_detail}",
                  "parity_verified": False}
        (out / "ab_benchmark.json").write_text(json.dumps(report, indent=2) + "\n",
                                               encoding="utf-8")
        return 1

    # ---- TIMING: legacy warm vs array warm, repeats ------------------------
    def legacy_pass():
        for bpos in batches:
            legacy_batch(bpos)

    def array_pass():
        for bpos in batches:
            array_cache.batch_tensors(bpos, device=args.device)

    # warmup one pass each (excluded from timing)
    legacy_pass()
    array_pass()
    legacy_times = [_time_pass(legacy_pass) for _ in range(args.repeats)]
    array_times = [_time_pass(array_pass) for _ in range(args.repeats)]
    legacy_med = _median(legacy_times)
    array_med = _median(array_times)
    speedup = (legacy_med / array_med) if array_med else None

    report = {
        "format": REPORT_FORMAT,
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": str(args.source_run),
        "arm": args.arm,
        "device": args.device,
        "sample_count": n,
        "batch_size": args.batch_size,
        "batches": len(batches),
        "repeats": args.repeats,
        "min_history": min_history,
        "eligible": {"train": len(eligible_train), "validation": len(eligible_val)},
        "header_counts_raw": source.header_counts,
        "array_cache_identity": built["identity"],
        "array_build_seconds": round(build_seconds, 3),
        "legacy_warm_seconds_per_pass": [round(t, 4) for t in legacy_times],
        "array_warm_seconds_per_pass": [round(t, 4) for t in array_times],
        "legacy_warm_median_seconds": round(legacy_med, 4),
        "array_warm_median_seconds": round(array_med, 4),
        "speedup_legacy_over_array": round(speedup, 3) if speedup else None,
        "parity_verified": True,
        "note": ("warm read+convert path only; array build (render) is separate "
                 "one-time cost; historical cache read-only; conversion on CPU "
                 "regardless of device (only final H2D differs)"),
    }
    (out / "ab_benchmark.json").write_text(json.dumps(report, indent=2) + "\n",
                                           encoding="utf-8")
    print(f"[ab] arm={args.arm} device={args.device} sample={n} "
          f"batch={args.batch_size} repeats={args.repeats}")
    print(f"[ab] parity array==legacy: EXACT (verified)")
    print(f"[ab] array build (one-time render): {build_seconds:.2f}s")
    print(f"[ab] legacy warm median: {legacy_med:.4f}s/pass  "
          f"array warm median: {array_med:.4f}s/pass")
    print(f"[ab] SPEEDUP legacy/array: {speedup:.2f}x" if speedup else "[ab] speedup n/a")
    print(f"[ab] report -> {out / 'ab_benchmark.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
