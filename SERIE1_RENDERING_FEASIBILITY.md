# Serie-1 Rendering & Run Feasibility

Findings from gauging the Phase-1 v2 ablation on real hardware (27.–28. Dezember
2026). The v2 recipe is **correct and memory-bounded**, but **rendering — not
training or memory — is the dominant cost.** This doc records the measurements
so future runs/sweeps are sized from evidence, not guesswork.

## TL;DR

- **Memory: solved.** The recipe was refactored to be memory-bounded (lazy
  cache + mini-batch + batched eval). Peak RSS ≈ **975 MB** at `batch_size=32`
  — fits the 3.8 GB i5 laptop.
- **Rendering: the bottleneck.** Candle charts are rendered as stdlib
  exact-rational PNGs. That costs **~0.4 s/row on the i5** and still
  **~0.129 s/row on the Ryzen 9 7900X3D**. The full cohort is **24 720 rows**
  (18 528 train + 6 192 validation), so **render-once alone is ~53 min per arm
  even on the PC.**
- **Consequence:** without an on-disk render cache the recipe re-renders every
  epoch → the full Serie-1 would take weeks. With render-once it is hours, and
  a GPU accelerates **training** but **not** rendering.

## Measurements

### Memory (resolved by the memory-bounded refactor)

| situation | peak RSS | verdict |
|---|---|---|
| first full-batch attempt, `batch_size=256`, full-res 192×192 activations | OOM/SIGKILL on 3.8 GB i5 | did not fit |
| memory-bounded recipe, `batch_size=32` | **~975 MB** | fits 3.8 GB i5 with headroom |

The v2 model keeps 192×192 resolution through the conv stack (no early
downsampling), so per-sample activations are large; peak RAM therefore scales
with `batch_size`, not the cohort. `DEFAULT_BATCH_SIZE` must be kept small on
low-RAM machines.

### Rendering speed (the real constraint)

- i5 laptop: one gauge epoch (24 720 rows rendered + trained + evaluated)
  = **11 077 s ≈ 3.1 h**, rendering-dominated.
- Nobara PC (Ryzen 9 7900X3D): one `v2_row_input` render = **0.129 s**
  → extrapolated **~53 min to render the full 24 720-row cohort once**.
- `build_cohort` itself is cheap (i5 ~18 s, PC ~7.8 s); the fit/render is not.

### Run feasibility (Serie-1: 2 arms × 3 seeds × 30 epochs)

| path | render | train | total | notes |
|---|---|---|---|---|
| i5, no disk cache | re-render/epoch | — | **weeks** | infeasible |
| PC CPU + disk cache | ~1.8 h (once/arm) | ~6 h | **~8 h** | feasible, overnight |
| PC + ROCm GPU (7900 XTX) + disk cache | ~1.8 h (CPU) | < ~1 h | **~2–3 h** | GPU speeds train, not render |

## Bug found & fixed during gauging

`build_v2_cnn_report` passed the **full** `cohort.training.train` to
`fit_v2_model`, but the lazy cache holds only the **eligible** rows
(decision A drops rows with `< max(ema_periods)` causal history). The split-count
check crashed on any real cohort with ineligible rows; the synthetic tests missed
it (all-eligible cohorts). Fixed: the cache exposes `train_rows()` /
`validation_rows()` and the report fits/evaluates on those + records the cohort
counts. Regression test added. (Commit `a3b4ba5`.)

## Implications / decisions

- **An on-disk render cache (render-once per arm) is mandatory** for any
  feasible run; correctness never depends on it, but runtime does.
- **Rendering is CPU-bound.** A GPU (ROCm) accelerates training only; the ~53
  min/arm render stays. A faster (e.g. numpy) renderer could cut it but must
  preserve exact-rational determinism — a future optimization, not done yet.
- **Andreas chose the GPU path (ROCm)** for the 7900 XTX to keep the full run
  to ~2–3 h. Prefer the pip `torch` ROCm wheel (bundles the ROCm libs) over a
  full system ROCm install to limit disk use.
- **Disk budget on the PC:** ~19 GB free. torch-ROCm (~2–4 GB) + the per-arm
  render cache (~3–7 GB pickle) must fit; monitor disk during the first run.
- 2025 stays reserved; the shared `min_history=50` eligibility keeps both arms
  comparable.

## Update — GPU run (28. Dezember): the bottleneck moved to the data pipeline

The GPU path (Option C) was actually run on the Nobara PC. Two corrections to
the estimates above fall out of it.

### Setup facts (for the record)

- ROCm via the **pip `torch` wheel** (`torch 2.9.1+rocm6.3`, bundles the ROCm
  libs) — no full system ROCm install. The **RX 7900 XTX (gfx1100, 25.8 GB) is
  `cuda:0`**; the integrated Radeon 610M (gfx1036) is `cuda:1` and stays idle.
  gfx1100 works natively on ROCm 6.3 (no `HSA_OVERRIDE_GFX_VERSION` needed);
  the recipe's cuda-gated test passes on the PC.
- **Disk trap hit and fixed:** the first install filled `/` to **100 %** — the
  torch-ROCm wheel + `pytorch-triton-rocm` + the pip cache together are
  ~12–15 GB against only ~18 GB free on `/`. Fix: put the **venv, `PIP_CACHE_DIR`
  and `TMPDIR` on `/data`** (480 GB, ~421 GB free) and keep only the small repo
  on `/`. `/` never fills again. The per-arm render cache (~5.4 GB pickle/arm,
  ~220 KB/row) also lives on `/data` via `SERIE1_OUT_ROOT`.

### The run is data-pipeline bound, not GPU- or render-bound

Observed mid-run (arm A "candles", seeds 0+1 done):

- `SERIE1_DEVICE=cuda` **is** set and the GPU **is** engaged (card1 holds
  ~1.4 GB VRAM) — but `gpu_busy_percent` is only **~16 %** while the main thread
  sits at **~99.5 % CPU**.
- Root cause: the lazy `V2Cache.row(i)` re-reads its per-row `.pkl` from disk on
  **every** access, and `fit_v2_model` walks all ~24 720 rows **every epoch**
  (30 epochs × 3 seeds ≈ 740 k disk reads per arm-seed). CPU-bound pickle
  deserialization + tensor building starve the GPU, which idles ~84 % of the
  time. Measured pace: **~150 s/epoch**, i.e. ~1.25 h per seed of pure
  train+eval once the render cache is warm.
- **Consequence:** the full Serie-1 at this pace is **~9 h total** (≈ 5.8 h
  remaining after seeds 0–1), *not* the "~2–3 h" in the table above — that row
  assumed GPU-bound training. In reality the **data pipeline dominates**, with
  the 7900 XTX mostly idle.

This refines the earlier finding: rendering was *the* bottleneck on the i5 /
CPU-only path. Once a GPU removes the training-compute cost, the next bottleneck
is the **per-epoch disk-cache re-reads**, not the renderer and not the GPU.

### Optimization identified (pending decision)

Retain the rendered rows **in RAM** (the arm-A render cache — 5.2 GB — is already
on disk and reusable, so **no re-render is needed**) and slice mini-batches from
memory instead of re-reading ~24 720 pkls per epoch. Expected: GPU utilization up,
full run **~2 h instead of ~9 h**, with **identical deterministic results**
(same cache, same seeds — only the loading path changes). Pending Andreas's call:
let the current run finish (~5.8 h more) vs optimize + restart reusing the cached
renders (~2 h).

### Early partial results (arm A "candles", pre-optimization)

| seed | validation_mse | wall | note |
|---|---|---|---|
| 0 | 0.000002 | 7204 s | includes the arm-A render |
| 1 | 0.000002 | 4496 s | render cache hit (no re-render) |

Both candles seeds land at val_mse ≈ 2e-6 (RMS error ~0.14 %, the scale of the
30-min forward-return targets) — a stable near-mean predictor so far. Whether EMA
adds signal needs the `+EMA` arm plus the `zero_return_mse` baseline (reported
separately per B8); neither is available until the run completes.
