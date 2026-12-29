"""Serie-1 ablation runner: candles vs candles+EMA(50), 3 seeds each.

Builds the research cohort via the established AP7 pipeline steps (Dukascopy
m15 import -> development slice -> open training data -> image cohort), then
runs the v2 recipe for both arms with a SHARED eligibility threshold (decision
A) so the arms are directly comparable. 2025 stays reserved: the development
window excludes _TEST and the test split stays empty.

Results -> private JSON under var/market-trader/experiments/serie1-<ts>/.

Input-backend selection (PERF-1F, env-var style):
  SERIE1_INPUT_BACKEND=legacy|array   (default: legacy)
  SERIE1_ARRAY_CACHE_ROOT=<dir>       REQUIRED when backend=array

* ``legacy`` renders through the lazy V2Cache — whose egress applies the
  CORRECTED train-only z-score (historical RAW pickle render entries are
  served ONLY through this corrected egress path; pre-correction entries stay
  readable and get normalized on read). NOTE: ``performance_probe.
  ReadOnlyRenderCache`` serves RAW values and is NOT the trainer parity
  reference — this runner never uses it.
* ``array`` consumes pre-built compact array caches under
  ``SERIE1_ARRAY_CACHE_ROOT/<arm>/`` (one built cache dir per arm, as
  produced by scripts/serie1_array_cache_build.py). Every cache is opened
  read-only and trust-verified NON-CIRCULARLY against the current cohort
  (row order/splits/eligibility re-derived from the source; numeric semantic
  version + TRAIN-stats record re-fitted and bit-compared). Missing or
  incompatible caches are ERRORS: NO silent legacy fallback, NO automatic
  full-cache build at runner start. A normalized full-cache build is a
  SEPARATE budgeted setup step.

Usage (ap3 torch venv):
  gauge: PYTHONPATH=src <ap3>/bin/python scripts/serie1_ablation.py --gauge
  full:  PYTHONPATH=src <ap3>/bin/python scripts/serie1_ablation.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

from market_trader._dataset_codec import json_bytes
from market_trader.artifacts import DatasetProvenance
from market_trader.cnn_v2_training import (
    INPUT_BACKEND_ARRAY, INPUT_BACKEND_LEGACY, NUMERIC_SEMANTIC_VERSION,
    build_v2_cache, build_v2_cnn_report,
)
from market_trader.dukascopy_import import import_dukascopy_reference, slice_session_dataset
from market_trader.image_training_data import prepare_image_cohort
from market_trader.reference import _START, _VALIDATION, _TEST, _END
from market_trader.reference_pipeline import _json_value, _write_json
from market_trader.storage import save_dataset
from market_trader.training_data import (OPEN_TARGET_NAME, OPEN_TRAINING_DATA_FORMAT,
                                         TrainingConfig, build_open_training_data)
from market_trader.v2_array_cache import open_array_cache, verify_cache_trust

# Paths are env-configurable so the same runner works on the Hermes server and
# on the Nobara PC (different home/users). Defaults are the server locations.
SOURCE_CSV = Path(os.environ.get(
    "SERIE1_SOURCE_CSV",
    "/home/hermes/workspace/var/market-trader/raw/"
    "dukascopy-deuidxeur-2021-2025-v1/"
    "deuidxeur-2021-01-01-2026-01-01-m15-bid-utc.csv"))
OUT_ROOT = Path(os.environ.get(
    "SERIE1_OUT_ROOT", "/home/hermes/workspace/var/market-trader/experiments"))
EPOCHS = 30          # modest first-pass budget (full-batch Adam, lr=1e-2)
SEEDS = (0, 1, 2)
MIN_HISTORY = 50     # shared eligibility threshold = max(ema_periods) across arms
# i5-safe mini-batch: the v2 model keeps 192x192 resolution through the conv
# stack (no early downsampling), so per-sample activations are large; a small
# batch bounds peak RAM on a 3.8GB laptop. Gauge with GAUGE_EPOCHS first.
BATCH_SIZE = 32
GAUGE_EPOCHS = 1
# Training device: 'cpu' (default) or 'cuda' (the PC's ROCm GPU, RX 7900 XTX
# is cuda:0). Set SERIE1_DEVICE=cuda on the PC to train on the GPU.
DEVICE = os.environ.get("SERIE1_DEVICE", "cpu")


def _spec(**over):
    base = dict(n_candles=8, horizon_bars=2, ema_periods=(50,), volume=False,
                ema_init="sma", normalization="train-only-zscore",
                price_scale="window-low-high-exact-rational",
                renderer_version="v2", reduction_version="v2")
    base.update(over)
    return base


ARM_A = _spec(ema_periods=())        # candles only
ARM_B = _spec(ema_periods=(50,))     # candles + EMA(50)


def build_cohort(stage: Path):
    """Mirror the AP7 pipeline build (image_experiment_pipeline L97-135)."""
    stage.mkdir(parents=True, exist_ok=True)
    imported = import_dukascopy_reference(SOURCE_CSV, instrument="deuidxeur",
                                          start=_START, end=_END)
    development = slice_session_dataset(imported.dataset, _START, _TEST)
    if any(bar.close_time > _TEST or bar.available_at >= _TEST
           for bar in development.candles):
        raise ValueError("reserved 2025 candles reached the development window")
    training = build_open_training_data(development,
                                        TrainingConfig(8, 2, _VALIDATION, _TEST),
                                        include_test=False)
    if training.test:
        raise ValueError("test split must remain empty (2025 holdout)")
    origin = DatasetProvenance("Dukascopy DEUIDXEUR bid; complete-session "
                               "research filter", (imported.source,))
    dev_manifest = save_dataset(stage / "development-dataset.json", development,
                                provenance=origin)
    body = {"format": OPEN_TRAINING_DATA_FORMAT, "dataset_id": dev_manifest.dataset_id,
            "dataset_artifact_id": dev_manifest.artifact_id,
            "instrument": development.instrument,
            "interval_microseconds": development.interval // timedelta(microseconds=1),
            "config": asdict(training.config), "feature_names": training.feature_names,
            "target_name": OPEN_TARGET_NAME,
            "splits": {"train": [asdict(r) for r in training.train],
                       "validation": [asdict(r) for r in training.validation],
                       "test": []}}
    training_id = "sha256:" + sha256(json_bytes(body, default=_json_value)).hexdigest()
    training_path = stage / "training-data.json"
    _write_json(training_path, {**body, "training_data_id": training_id})
    cohort = prepare_image_cohort(stage / "development-dataset.json", training_path)
    return cohort, len(training.train), len(training.validation)


def _resolve_input_backend() -> str:
    """SERIE1_INPUT_BACKEND=legacy|array (default legacy). Anything else is
    an ERROR — never a silent default to another backend."""
    backend = os.environ.get("SERIE1_INPUT_BACKEND", INPUT_BACKEND_LEGACY)
    if backend not in (INPUT_BACKEND_LEGACY, INPUT_BACKEND_ARRAY):
        raise SystemExit(
            f"[serie1] SERIE1_INPUT_BACKEND={backend!r} invalid: expected "
            f"'legacy' or 'array'")
    return backend


def _open_verified_arm_cache(arm: str, root: Path, cohort, spec: dict):
    """Open ONE arm's pre-built array cache under ``root/<arm>/`` STRICTLY
    read-only and trust-verify it NON-CIRCULARLY against the current cohort.

    Missing/incompatible caches are hard ERRORS here — NO silent legacy
    fallback, NO automatic full-cache build (a normalized full-cache build is
    a separate budgeted setup step, scripts/serie1_array_cache_build.py)."""
    arm_dir = root / arm.replace("+", "_")
    if not arm_dir.is_dir():
        raise SystemExit(
            f"[serie1] SERIE1_ARRAY_CACHE_ROOT/{arm_dir.name}/ MISSING "
            f"(backend=array). Refusing to fall back to legacy or to build "
            f"a cache automatically — run scripts/serie1_array_cache_build.py "
            f"as a separate budgeted step.")
    manifest_path = arm_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"[serie1] array cache incomplete (no manifest): "
                         f"{arm_dir}")
    import json as _json
    manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
    identity = manifest.get("identity")
    if not isinstance(identity, str) or not identity:
        raise SystemExit(f"[serie1] array cache manifest has no identity: "
                         f"{manifest_path}")
    # Cross-bind to the build-step record when present (ties the cache to the
    # commissioned build, not only to itself).
    build_report = arm_dir / "build_report.json"
    if build_report.is_file():
        recorded = _json.loads(build_report.read_text(encoding="utf-8")) \
            .get("identity")
        if recorded != identity:
            raise SystemExit(
                f"[serie1] array cache identity disagrees with its build "
                f"report ({arm_dir}): {identity[:16]}... vs "
                f"{str(recorded)[:16]}...")
    try:
        opened = open_array_cache(str(arm_dir), identity)
        verify_cache_trust(opened, cohort, spec, min_history=MIN_HISTORY)
    except Exception as exc:  # ArrayCacheError et al. — fail closed
        raise SystemExit(
            f"[serie1] array cache REJECTED for arm {arm!r} ({arm_dir}): "
            f"{type(exc).__name__}: {exc} — no silent legacy fallback")
    return opened


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gauge", action="store_true",
                    help="build cohort + time ONE fit, then stop (no full run)")
    args = ap.parse_args()

    backend = _resolve_input_backend()
    array_root = None
    if backend == INPUT_BACKEND_ARRAY:
        root_env = os.environ.get("SERIE1_ARRAY_CACHE_ROOT", "")
        if not root_env:
            raise SystemExit(
                "[serie1] SERIE1_ARRAY_CACHE_ROOT is REQUIRED when "
                "SERIE1_INPUT_BACKEND=array")
        array_root = Path(root_env)
        if not array_root.is_dir():
            raise SystemExit(f"[serie1] SERIE1_ARRAY_CACHE_ROOT missing/not "
                             f"a directory: {array_root}")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = OUT_ROOT / f"serie1-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    stage = run_dir / "cohort"
    print(f"[serie1] run dir: {run_dir}")
    print(f"[serie1] input backend: {backend}"
          + (f" (array root: {array_root})" if array_root else ""))

    t0 = time.time()
    cohort, n_train, n_val = build_cohort(stage)
    build_s = time.time() - t0
    print(f"[serie1] cohort built in {build_s:.1f}s: train={n_train} validation={n_val}")

    if args.gauge:
        t = time.time()
        gauge_cache = None
        if backend == INPUT_BACKEND_ARRAY:
            gauge_cache = _open_verified_arm_cache("candles+ema50", array_root,
                                                   cohort, ARM_B)
        rep = build_v2_cnn_report(cohort, ARM_B, seed=0, epochs=GAUGE_EPOCHS,
                                  min_history=MIN_HISTORY, batch_size=BATCH_SIZE,
                                  device=DEVICE, cache=gauge_cache,
                                  backend=backend)
        print(f"[gauge] one EMA fit ({GAUGE_EPOCHS} epoch, batch={BATCH_SIZE}) "
              f"in {time.time()-t:.1f}s; "
              f"validation_mse={rep['validation']['validation_mse']:.6f}")
        print(f"[gauge] cohort: train={n_train} validation={n_val} "
              f"(eligible fit used cache train={rep['cohort']['train']})")
        return 0

    results = []
    for arm_name, spec in (("candles", ARM_A), ("candles+ema50", ARM_B)):
        if backend == INPUT_BACKEND_ARRAY:
            # Pre-built compact cache, opened read-only + trust-verified
            # against the current cohort (errors above; never built here).
            arm_inputs = _open_verified_arm_cache(arm_name, array_root,
                                                 cohort, spec)
        else:
            # Build the lazy cache ONCE per arm with an on-disk render cache
            # so the cohort is rendered a single time and reused across all
            # seeds/epochs (rendering is the bottleneck — see
            # SERIE1_RENDERING_FEASIBILITY.md). cache_dir lives under
            # run_dir, i.e. on SERIE1_OUT_ROOT (the big /data partition on
            # the PC), never on the small root partition.
            arm_inputs = build_v2_cache(cohort, spec, min_history=MIN_HISTORY,
                                        cache_dir=run_dir / "render-cache" / arm_name)
        for seed in SEEDS:
            t = time.time()
            rep = build_v2_cnn_report(cohort, spec, seed=seed, epochs=EPOCHS,
                                      min_history=MIN_HISTORY,
                                      batch_size=BATCH_SIZE, cache=arm_inputs,
                                      device=DEVICE, backend=backend)
            dt = time.time() - t
            row = {"arm": arm_name, "seed": seed, "epochs": EPOCHS,
                   "validation_mse": rep["validation"]["validation_mse"],
                   "zero_return_mse": rep["validation"]["zero_return_mse"],
                   "epochs_run": rep["training"]["epochs_run"],
                   "seconds": round(dt, 1), "spec_signature": rep["spec_signature"],
                   "input_backend": backend,
                   "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
                   "array_cache_identity": rep["input_path"]["array_cache_identity"]}
            results.append(row)
            print(f"[serie1] {arm_name} seed={seed}: val_mse="
                  f"{row['validation_mse']:.6f} ({dt:.1f}s)")

    out = run_dir / "results.json"
    _write_json(out, {"format": "market-trader.serie1-results.v1", "epochs": EPOCHS,
                      "seeds": list(SEEDS), "min_history": MIN_HISTORY,
                      "input_backend": backend,
                      "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
                      "cohort": {"train": n_train, "validation": n_val},
                      "results": results})
    # per-arm mean across seeds
    print("\n[serie1] === ablation summary (mean validation MSE over seeds) ===")
    for arm_name in ("candles", "candles+ema50"):
        vals = [r["validation_mse"] for r in results if r["arm"] == arm_name]
        mean = sum(vals) / len(vals)
        print(f"  {arm_name:14s} mean_val_mse={mean:.6f}  per_seed="
              f"{[round(v,6) for v in vals]}")
    print(f"\n[serie1] results -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
