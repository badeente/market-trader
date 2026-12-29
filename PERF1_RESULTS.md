# PERF-1 Results — data-pipeline measurement & optimization (Serie-1 v2)

Work package: measure the Serie-1 v2 input/training pipeline, fix the proven
bottleneck with a compact array/memmap cache, and validate it with exact
parity + benchmarks. Plan (Andreas): `SERIE1_PERFORMANCE_PLAN.md`. Context:
`SERIE1_RESULTS.md`, `SERIE1_RENDERING_FEASIBILITY.md`. Ran 2026-12-28/29 on
the Nobara PC (RX 7900 XTX, ROCm) + the Hermes server.

## TL;DR

- The warm input path was dominated by per-row `torch.tensor(<110k-int tuple>)`
  **batch assembly (~84%)** plus per-row **pickle read (~16%)**; GPU compute
  was trivial (~0.2 ms/batch forward).
- A compact **array/memmap cache** (uint8 RGB CHW images + little-endian
  float64 numeric/targets, read-only memmap) removes BOTH per-row costs with
  **EXACT batch-parity** to the legacy path (bit-for-bit).
- Measured: warm input-path **~634–643× faster**; full-cohort array caches
  built for both arms (24 688 rows each, ~2.74 GB/arm).
- End-to-end (Schritt 3, **CPU** context): derived whole-epoch speedup
  **~2.16×**, because once the input is ~free the (CPU) compute dominates. On
  the GPU the balance differs — see Interpretation.
- Model **quality is unchanged** (parity ⇒ identical predictions/MSE); the
  reported validation_mse difference is a 2-epoch underfit artifact.
- **Separate semantic package (Schritt 1, §5):** the EMA numeric dense input is
  now ACTUALLY train-only z-scored (the spec field
  `normalization="train-only-zscore"` was always declared but never applied). A
  NEW semantic version — NOT comparable to the raw-EMA Serie-1.

## 1. Measurement (PERF-1A/B) — where the time went

Bounded probe on the RX 7900 XTX (sample 128, batch 32):

- **warm:** `batch_assembly` ~84 %, `cache_read_deserialize` ~16 %, forward
  ~0 %. Projected input ~108 s/epoch.
- **cold (render-once):** `rasterize_png_encode` ~46 % + `causal_window`
  ~46 %. Amortized via the render cache (not the per-epoch cost).
- **compute-only:** GPU forward ~0.2 ms/batch ⇒ GPU compute trivial; the
  pipeline (not the GPU) is the bottleneck.
- **Cohort discrepancy CONFIRMED:** `results.json` stores RAW split counts
  (18528 train) but the fit consumed the ELIGIBLE subset after `min_history=50`
  (recount 18496 train + 6192 val = 24688; Δ_train −32). Reported, **not
  repaired** (artifacts frozen).
- **Probe follow-up (not fixed here):** the GPU-evidence gate requires
  `gpu_measurement=="measured"` for cuda runs but the tooling never collects
  it ⇒ cuda runs seal as `failed` despite valid data. A PERF-1A/B tooling
  refinement, deliberately left out of this throughput package.

## 2. Optimization (PERF-1C) — compact array/memmap cache

Additive module `src/market_trader/v2_array_cache.py`:
`build_array_cache` / `open_array_cache` (read-only) / `ArrayCache.read_batch`
+ `batch_tensors`. uint8 `[N,C,H,W]` images, little-endian float64
numeric+targets, read-only memmap, full-identity manifest (sha256 over the
whole body — a changed INNER candle ⇒ different identity), atomic publish
(manifest last; abort ⇒ directory empty), zero-byte memmap avoided for
dim=0, payloads **REGENERATED via the verified `v2_row_input`** (historical
pickles never adopted).

Verification (independent, Parent-Agent): 32 + 16 tests exit 0; **EXACT**
batch-parity vs `cnn_v2_training._batch_tensors` AND
`performance_probe.build_batch` over 3 arm specs (candles / candles+ema50 /
multi-EMA), partial chunk, order-sensitive (duplicates/reorder), whole-cohort
— `torch.equal` + raw bytes + `float.hex()`. **Purely additive** (`git diff`
on cnn_v2_training / image_pixels_v2 / numeric_input / chart_images_v2 /
serie1_ablation empty); regression 214 passed / 4 skipped. No semantic change
(/255 scaling, float32, float64 preserved).

## 3. Benchmarks

### Input-path A/B (sample 128, device cpu)
legacy 0.698 s vs array 0.0011 s per pass ⇒ **~643×**; self-validating parity
EXACT. Array build (one-time render) ≈ legacy render-once cost (no added cost).

### Full-cohort array-cache build (Schritt 2, Nobara PC)

| arm | rows | build | size | identity |
|---|---|---|---|---|
| candles | 24 688 | 2889 s (~48 min) | 2.736 GB | `sha256:b30722a2a982…` |
| candles+ema50 | 24 688 | 3229 s (~54 min) | 2.737 GB | `sha256:4ec13fc45646…` |

Both manifests `complete`; `min_history=50`; regenerated via `v2_row_input`.

### Whole-epoch A/B (Schritt 3, candles+ema50, device cpu, 2 epochs)
- Measured input pass: legacy 148.373 s → array 0.234 s = **634.5×**.
- Real bounded legacy fit+eval: 275.32 s/epoch (CPU); derived compute/epoch
  126.95 s.
- Derived array whole-epoch: 127.18 s ⇒ **~2.16× end-to-end** (CPU context).
  Basis: proven exact batch-parity ⇒ identical compute;
  `array_epoch = measured array input + measured compute` (PROJECTED from
  measured pieces; no separate array trainer was run).
- validation_mse 4.28e-6 vs zero-return baseline 1.92e-6 (2-epoch underfit; a
  PERFORMANCE result, not model quality).

## 4. Interpretation (honest)

- The **INPUT path is ~600× faster** (measured, parity-exact). That is the
  validated win.
- The **end-to-end speedup is context-dependent.** Schritt 3 ran on CPU, where
  compute (~127 s/epoch) dominates once the input is ~free ⇒ only ~2.16×. On
  the **GPU** (the real sweep environment) compute is far cheaper (~0.2
  ms/batch forward), so removing the input bottleneck should yield a much
  larger whole-run speedup — but that GPU-context whole-epoch A/B was **not**
  measured here (Schritt 3 used device=cpu). Treat the GPU-context number as
  a projection, not a measurement.
- **Model quality is unchanged:** exact batch-parity means identical inputs ⇒
  identical predictions/MSE. The array cache is a pure throughput optimization;
  it does not alter the research question, the targets, or the model.
- The 2-epoch validation_mse (4.28e-6 > baseline) merely reflects underfitting
  at 2 epochs — unrelated to the optimization.

## 5. Semantic correction (Schritt 1, 2026-12-29) — EMA numeric is now ACTUALLY train-only z-scored

The v2 spec has declared `normalization="train-only-zscore"` since Phase 1 (it
is part of every arm's `input_signature`), but NO module ever applied it — the
model consumed RAW price-scale EMA values (~tens of thousands). Schritt 1 makes
the behavior match the declaration. This is a deliberate SEPARATE semantic
package (Andreas-approved, "neue Version/Nachweise"), kept out of the throughput
work above.

**What changed (surgical).** New `fit_numeric_zscore(candles, train_rows,
periods, *, spec)` + frozen `NumericZScoreStats` in `cnn_v2_training.py`: per
EMA period, mean and **population std (ddof=0)** are fitted in float64
(`math.fsum`, deterministic) over the **ELIGIBLE TRAIN rows ONLY** and applied
with those same TRAIN stats to EVERY row's numeric (train AND validation) at
packaging time — so validation rows can never influence the stats (**no leakage
by construction**). Applied at `V2Cache.row` egress + the array-cache rebuild;
the RAW producers (`numeric_input.ema_features`, `_ema_vector`, `v2_row_input`)
stay raw by contract. Fails closed: train std == 0, empty eligible-train set, or
any declared normalization mode other than `"train-only-zscore"` raise instead of
dividing by zero / silently passing raw values. The EMA-free arm
(`numeric_input_dim == 0`) is untouched (never fits). Images (/255), targets
(raw forward returns), eligibility, splits, loss/lr/seeds/batch/order/horizon are
unchanged. On-disk render caches keep RAW entries, so pre-correction caches stay
readable and normalize deterministically on read.

**Verification (independent, Parent-Agent).** Scope confined to
`cnn_v2_training.py`, `v2_array_cache.py`, `test_v2_array_cache.py` (+ new
`tests/test_v2_numeric_zscore.py`, `tests/fixtures/frozen_boundary_sha256.json`);
frozen v1 modules + Serie-1 artifacts absent from the diff. In-scope suites:
**159 passed / 5 skipped, exit 0**. RED-first honored. Frozen boundary enforced
by a sha256 baseline + permanent canary tests (all 10 Serie-1 cohort artifacts
byte-identical before/after). Array-cache payloads proven bit-identical to the
legacy `V2Cache.row` egress (`float.hex`) + stats recorded in the manifest
provenance. Re-specced test: `test_v2_array_cache::test_multi_ema_numeric_payload_exact`
(now expects the normalized payload, still bit-exact). Two full-suite failures
(`test_experiment_jobs::test_bounded_owner_stops_hung…`,
`test_ap93_worker::test_fixed_controller…`) are **pre-existing/flaky and
unrelated** (control modules Schritt 1 does not touch; they reproduce on the
clean tree per a git-stash baseline check).

**Comparability & artifacts (important).**

- This is a **NEW SEMANTIC VERSION** of the v2 numeric input. Corrected runs are
  **NOT comparable** to the completed raw-EMA Serie-1 results.
- Previously built **array caches holding raw-EMA numerics are STALE** w.r.t.
  training semantics and would need rebuilding — a separate commissioned step.
  (Pickle **render** caches store raw entries and normalize on read, so they
  remain valid.)
- Deviation noted: `performance_probe.ReadOnlyRenderCache` still serves the
  historical RAW pickle entries un-normalized (it measures warm-render-cache
  read latency — a completed measurement tool, not a training input path); left
  untouched deliberately. A follow-up decision may be wanted if the probe is
  reused for training-relevant measurement.

## 6. Not done / pending (separate approvals)

- GPU-context whole-epoch A/B (the real-sweep end-to-end number).
- Deployment / wiring the array cache into the production sweep runner.
- The probe GPU-evidence-collection refinement.
- Rebuilding the full-cohort array caches under the corrected (z-scored) numeric
  semantics + a corrected control run, when commissioned.

## 7. Reproducibility

- Throughput code (PERF-1A/B/C): `performance_probe.py`,
  `serie1_performance_probe.py`, `v2_array_cache.py`, `serie1_ab_benchmark.py`,
  `serie1_array_cache_build.py`, `serie1_whole_epoch_ab.py` (+ tests
  `test_performance_probe`, `test_v2_array_cache`, `test_v2_batch_parity`).
- Semantic correction (Schritt 1, §5): `cnn_v2_training.py`
  (`fit_numeric_zscore`, `NumericZScoreStats`, `V2Cache.numeric_zscore_stats`) +
  `v2_array_cache.py` (+ tests `test_v2_numeric_zscore`, fixture
  `frozen_boundary_sha256.json`; `test_v2_array_cache` re-specced).
- Artifacts (private, outside git): build reports + `whole_epoch_ab.json` +
  perf-probe reports under `var/market-trader/...`; the array caches live on
  the Nobara PC `/data` (PC shut down after the run).
- Source run: `serie1-20261228T085004Z`. Eligibility `min_history=50` (shared,
  decision A). 2025 stays reserved / untouched.
