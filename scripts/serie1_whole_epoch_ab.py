"""PERF-1C whole-epoch A/B — real end-to-end speedup of the array cache.

Andreas approved "Schritt 3": measure the REAL end-to-end (fit+eval) whole-
epoch speedup of the compact array cache over the legacy per-row-pickle path,
not just the isolated input path.

LOW-RISK DESIGN (no new trainer): the array path is PROVEN to produce
bit-identical batches to the legacy path (tests/test_v2_batch_parity.py), so
the model's forward/backward/optimizer/eval compute is IDENTICAL — only the
input cost differs. Therefore:

    whole_epoch = input_pass + compute
    compute     = (real legacy fit whole-epoch time) - (measured legacy input)
    array_epoch = (measured array input) + compute          [parity => same compute]
    speedup     = legacy_epoch / array_epoch

We MEASURE: (a) the full-cohort legacy input pass (train+eval, historical
render cache, read-only), (b) the full-cohort array input pass (ArrayCache),
and (c) a BOUNDED real legacy fit+eval (fit_v2_model + v2_evaluate, verified
code) for the real whole-epoch time. The array whole-epoch is then derived
from measured pieces (parity makes the compute transfer exact). Bounded
epochs (default 2); fail-closed; read-only on all caches; no 2025 data; no
commit/push.

PERF-1E additions (format v2): SETUP costs (source verification/eligibility,
cache open/verify, train-only normalization-stats fit DIAGNOSTIC) are timed
and reported in their OWN section — they never disappear into an alleged
warm-epoch time. The derived whole-epoch number stays explicitly a
PROJECTION (it mixes fit + extra final evaluations + division by epoch
count); it is NOT a measured training speedup. A bounded diagnostic profile
of ``fit_numeric_zscore`` (subset only; stats discarded, never training
stats) is reported when the arm has EMA periods.

Usage (ap3 torch venv, repo root):
  PYTHONPATH=src <ap3>/bin/python scripts/serie1_whole_epoch_ab.py \
      --source-run <serie1-run-dir> --array-cache-dir <arm-cache-dir> \
      --output-dir <new-private-dir> [--arm candles+ema50] \
      [--epochs 2] [--batch-size 32] [--device cpu]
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
    fit_v2_model, v2_evaluate, v2_metrics,
)
from market_trader.v2_array_cache import open_array_cache

REPORT_FORMAT = "market-trader.serie1-whole-epoch-ab.v2"
# v1 reports on disk keep their format and are NEVER rewritten; this v2
# format adds the separate setup section + z-score diagnostic profile.


def _median(values):
    values = sorted(values)
    if not values:
        return None
    mid = len(values) // 2
    return values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2.0


def _time_input_pass(build_one):
    """Time one full ordered pass; build_one(batch_positions) does the work."""
    start = time.perf_counter()
    build_one()
    return time.perf_counter() - start


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="PERF-1C whole-epoch A/B (real end-to-end speedup)")
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--array-cache-dir", required=True,
                        help="this arm's built array-cache dir (from Schritt 2)")
    parser.add_argument("--output-dir", required=True,
                        help="NEW private dir for the report")
    parser.add_argument("--arm", choices=tuple(probe.ARMS), default="candles+ema50")
    parser.add_argument("--epochs", type=int, default=2,
                        help="bounded real legacy fit epochs (default 2)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args(argv)

    if args.epochs < 1:
        print("[we] --epochs must be >= 1", file=sys.stderr)
        return 2
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        print(f"[we] output-dir must be NEW and empty: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    try:
        out.chmod(0o700)
    except OSError:
        pass

    # ---- source + eligible cohort (shared by both paths) -------------------
    setup_phases = {}
    t_setup = time.monotonic()
    source = probe.load_source_bundle(args.source_run, args.arm)
    spec = probe.ARMS[args.arm]
    min_history = max(max((int(p) for p in spec.get("ema_periods", ())),
                          default=0), 50)

    def eligible(rows):
        return [r for r in sorted(rows, key=lambda r: r.decision_at)
                if _causal_history_count(source.candles, r.decision_at)
                >= min_history]

    eligible_train = eligible(source.train)
    eligible_val = eligible(source.validation)
    total = len(eligible_train) + len(eligible_val)
    setup_phases["source_verification_and_eligibility"] = {
        "seconds": round(time.monotonic() - t_setup, 6),
        "method": "verified source-run load (sha256 identities) + independent "
                  "eligibility recount/filter over the full cohort",
    }
    print(f"[we] arm={args.arm} cohort train={len(eligible_train)} "
          f"validation={len(eligible_val)} total={total}", flush=True)

    # ---- BOUNDED DIAGNOSTIC: fit_numeric_zscore cost (PERF-1E) ------------
    # Subset only; the diagnostic stats are DISCARDED inside the profiler and
    # must NEVER be used as full training statistics. If the linear
    # extrapolation looks untenable the verdict says STOP — this script never
    # starts a blind full-cohort fit because of a diagnostic.
    zscore_profile = None
    periods = tuple(int(p) for p in spec.get("ema_periods", ()))
    if periods and eligible_train:
        t_setup = time.monotonic()
        try:
            zscore_profile = probe.profile_fit_numeric_zscore(
                source.candles, eligible_train, periods, spec=spec)
        except ValueError as exc:
            zscore_profile = {"applicable": False,
                              "reason": f"diagnostic fit refused: {exc}"}
        zscore_profile["phase_wall_seconds"] = round(
            time.monotonic() - t_setup, 6)
        setup_phases["normalization_stats_fit_diagnostic"] = {
            "seconds": zscore_profile["phase_wall_seconds"],
            "method": "BOUNDED diagnostic subset fit; stats DISCARDED, never "
                      "training stats",
            "diagnostic_only": True,
        }
        print(f"[we] z-score diagnostic (bounded): "
              f"{zscore_profile.get('subset_rows', '?')} rows, "
              f"extrapolated full fit ~"
              f"{zscore_profile.get('extrapolated_full_fit_seconds_linear', float('nan')):.1f}s "
              f"-> verdict: {zscore_profile.get('verdict') or zscore_profile.get('reason')}",
              flush=True)

    # ---- LEGACY cache (historical render cache, READ-ONLY) -----------------
    t_setup = time.monotonic()
    cache_dir = Path(args.source_run) / "render-cache" / args.arm
    legacy = V2Cache(eligible_train + eligible_val, source.candles, spec,
                     train_count=len(eligible_train), cache_dir=str(cache_dir),
                     cache_key=_cohort_fingerprint(source.candles))
    adapter = probe.ReadOnlyRenderCache(legacy)
    setup_phases["legacy_cache_open"] = {
        "seconds": round(time.monotonic() - t_setup, 6),
        "method": "historical render-cache view construction (read-only)",
    }

    # ---- ARRAY cache (built in Schritt 2; open read-only by identity) ------
    t_setup = time.monotonic()
    manifest = json.loads((Path(args.array_cache_dir) / "manifest.json")
                          .read_text(encoding="utf-8"))
    identity = manifest["identity"]
    array_cache = open_array_cache(args.array_cache_dir, identity)
    if array_cache.row_count != total:
        print(f"[we] array cache row_count {array_cache.row_count} != cohort "
              f"{total}; refusing (stale/mismatched cache)", file=sys.stderr)
        return 1
    setup_phases["array_cache_open_and_verify"] = {
        "seconds": round(time.monotonic() - t_setup, 6),
        "method": "read-only open by manifest identity + row-count verify",
    }

    bs = args.batch_size
    all_positions = list(range(total))
    batches = probe.partition_batches(all_positions, bs)

    # ---- MEASURE full-cohort input passes (legacy vs array) ----------------
    def legacy_input():
        for bpos in batches:
            gidx = [all_positions[j] for j in bpos]
            probe.build_batch([adapter.get(g) for g in gidx], spec, args.device)

    def array_input():
        for bpos in batches:
            array_cache.batch_tensors(bpos, device=args.device)

    legacy_input(); array_input()  # warmup (excluded)
    legacy_input_times = [_time_input_pass(legacy_input) for _ in range(3)]
    array_input_times = [_time_input_pass(array_input) for _ in range(3)]
    i_legacy = _median(legacy_input_times)
    i_array = _median(array_input_times)
    print(f"[we] input pass (full cohort, median of 3): legacy={i_legacy:.2f}s "
          f"array={i_array:.4f}s  ({i_legacy / i_array:.1f}x)", flush=True)

    # ---- BOUNDED REAL legacy fit+eval (real whole-epoch time) --------------
    t0 = time.perf_counter()
    model, info = fit_v2_model(legacy, legacy.train_rows(),
                               legacy.validation_rows(), spec,
                               seed=0, epochs=args.epochs, batch_size=bs,
                               device=args.device)
    points = v2_evaluate(model, legacy, legacy.validation_rows(), spec,
                         batch_size=bs, device=args.device)
    metrics = v2_metrics(points)
    fit_total = time.perf_counter() - t0
    legacy_epoch = fit_total / args.epochs
    print(f"[we] real legacy fit+eval: {args.epochs} epoch(s) in "
          f"{fit_total:.1f}s -> {legacy_epoch:.2f}s/epoch "
          f"(val_mse={metrics['validation_mse']:.6f})", flush=True)

    # ---- DERIVE array whole-epoch via proven parity (same compute) ---------
    compute_per_epoch = legacy_epoch - i_legacy
    array_epoch = i_array + compute_per_epoch
    speedup = legacy_epoch / array_epoch if array_epoch > 0 else None

    report = {
        "format": REPORT_FORMAT,
        "status": "completed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": str(args.source_run),
        "arm": args.arm,
        "device": args.device,
        "cohort": {"train": len(eligible_train), "validation": len(eligible_val),
                   "total": total},
        "batch_size": bs,
        "fit_epochs": args.epochs,
        # PERF-1E: setup costs get their OWN section — counted against the
        # total budget but NEVER folded into an alleged warm-epoch time.
        "setup": {
            "phases": setup_phases,
            "total_seconds": round(sum(p["seconds"]
                                       for p in setup_phases.values()), 6),
            "note": "setup phases are reported separately from measured "
                    "input/fit times; they stay inside the hard total budget",
        },
        "diagnostics": {"fit_numeric_zscore_profile": zscore_profile},
        "measured": {
            "legacy_input_pass_seconds": round(i_legacy, 4),
            "array_input_pass_seconds": round(i_array, 6),
            "input_pass_speedup": round(i_legacy / i_array, 1) if i_array else None,
            "real_legacy_fit_plus_eval_wall_seconds": round(fit_total, 4),
            "real_legacy_wall_per_epoch_projected": round(legacy_epoch, 4),
            "validation_mse": metrics["validation_mse"],
            "zero_return_mse": metrics["zero_return_mse"],
        },
        "derived": {
            "compute_per_epoch_seconds": round(compute_per_epoch, 4),
            "array_whole_epoch_seconds_projected": round(array_epoch, 4),
            "whole_epoch_speedup_projected": round(speedup, 2) if speedup else None,
            "basis": ("parity-proven identical batches => identical compute; "
                      "array_epoch = measured array input + measured compute; "
                      "PROJECTED from measured pieces, not a full array fit"),
            "over_claim_guard": ("the ~2.1x-style whole-epoch figure is a "
                                 "PROJECTION: it mixes the bounded fit, extra "
                                 "final evaluations and division by epoch "
                                 "count (CPU context, parity-derived); it is "
                                 "NOT a measured training speedup. Do not "
                                 "quote it as measured hardware time."),
        },
        "note": ("real bounded legacy fit+eval measured; array whole-epoch "
                 "derived via exact batch-parity (no separate array trainer); "
                 "setup costs reported separately (PERF-1E, format v2)"),
    }
    (out / "whole_epoch_ab.json").write_text(json.dumps(report, indent=2) + "\n",
                                             encoding="utf-8")
    print(f"[we] DERIVED whole-epoch (PROJECTED, not measured training "
          f"speedup): legacy_wall/epoch={legacy_epoch:.2f}s "
          f"array(projected)={array_epoch:.4f}s -> ~{speedup:.1f}x"
          if speedup else "[we] speedup n/a", flush=True)
    print(f"[we] report -> {out / 'whole_epoch_ab.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
