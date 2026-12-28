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
