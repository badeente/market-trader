# Serie-1 Results — CNN ablation: candles vs candles+EMA(50)

First real-data ablation of the Phase-1 v2 pipeline on the Nobara PC (RX 7900
XTX, ROCm). Question (contract F2 / B8): **does adding an EMA(50) numeric input
give the CNN any signal beyond the candle images alone?** Run 2026-12-28; see
`SERIE1_RENDERING_FEASIBILITY.md` for the infra/runtime context.

## TL;DR

- **No.** At this first-pass recipe neither arm beats the "predict zero"
  baseline, and **EMA adds no signal** — its mean validation MSE is *worse* than
  candles-alone and less stable (one seed diverged ~7×).
- This is a **first signal, not a final verdict**: 30 epochs very likely
  underfit (the model converges to ≈ mean/zero). The recipe needs tuning before
  concluding the images (or EMA) cannot predict.

## Setup

| item | value |
|---|---|
| instrument / window | deuidxeur, Dukascopy m15 bid, 2021–2024 (2025 reserved holdout, never touched) |
| cohort | 18 528 train / 6 192 validation rows; shared eligibility `min_history=50` (both arms use the identical eligible rows — decision A) |
| target | `forward_return_next_open_to_horizon_close`, horizon 2 (30 min) |
| model | `CnnV2Model`, architecture derived per spec; candle-only RGB image + separate numeric EMA head |
| arms | **A** candles-only (`ema_periods=()`); **B** candles+EMA(50) (`ema_periods=(50,)`) — only the EMA axis differs |
| seeds | 0, 1, 2 (3 per arm = 6 runs) |
| fit | Adam lr=1e-2, MSE loss, 30 epochs, batch_size=32, no shuffle (deterministic) |
| device | ROCm GPU (RX 7900 XTX, cuda:0); run was data-pipeline bound (~10 h wall) |
| primary metric | validation MSE (B8); `zero_return_mse` reported as a separate baseline |

## Results

`zero_return_mse` baseline (predict-0 always = target variance): **1.921087e-06**
(identical for every row — it is a property of the validation targets).

| arm | seed | validation_mse | vs baseline | wall (s) |
|---|---|---|---|---|
| candles | 0 | 1.943888e-06 | +1.2 % | 7204.3 |
| candles | 1 | 1.925902e-06 | +0.25 % | 4496.2 |
| candles | 2 | 1.938511e-06 | +0.9 % | 4501.8 |
| **candles mean** | | **1.936100e-06** | **+0.8 %** | |
| candles+ema50 | 0 | 2.292243e-06 | +19 % | 7540.5 |
| candles+ema50 | 1 | 1.388385e-05 | **+623 %** | 4542.7 |
| candles+ema50 | 2 | 1.921148e-06 | +0.003 % | 4538.1 |
| **candles+ema50 mean** | | **6.032415e-06** | **+214 %** | |

## Analysis

- **Neither arm beats predict-zero.** Every single run's validation MSE is at or
  slightly *above* the 1.921087e-06 baseline. The candles arm is consistently
  ~0.2–1.2 % worse than predicting zero; the model is, at this recipe, essentially
  a zero-predictor — it extracts no generalisable signal from the candle images.
- **EMA does not help.** Mean validation MSE for candles+EMA (6.03e-06) is ~3×
  *worse* than candles-alone (1.94e-06). Two of three EMA seeds (0, 2) sit at
  ≈ baseline; **seed 1 diverged to 1.39e-05 (~7× the baseline)** — so the EMA arm
  is also markedly less stable across seeds.
- The two arms are directly comparable (identical eligible rows, same splits,
  target, seeds, budget, recipe; only the EMA axis differs), per the frozen
  contract.

## Caveats — not a final verdict

- **30 epochs almost certainly underfit.** All runs landing ≈ the zero baseline
  is the signature of a model that has not learned past the mean, not proof that
  the signal is absent. More epochs / a tuned lr / early stopping are needed
  before any "images cannot predict" conclusion.
- **The seed-1 EMA blowup indicates training instability** (lr too high and/or no
  early stopping). A tuned recipe should address this.
- Target/feature engineering (e.g. a better-aligned forward-return target, or
  richer numeric context) may be required; this run tests the raw candle image +
  a single EMA(50) scalar only.

## Reproducibility

- Results artifact: `/data/hermes-ai/market-trader/experiments/serie1-20261228T085004Z/results.json`
  (format `market-trader.serie1-results.v1`; per-run arm/seed/validation_mse/
  zero_return_mse/epochs_run/seconds/spec_signature).
- Arm input signatures (versioned spec → signature):
  - candles: `sha256:f73894f7893d3ba61e32355eb0b7e2bf161085fe3b9ca8c8b3b01b2b4027410d`
  - candles+ema50: `sha256:2680d26dd19cbb001aa866b5bd6968633a341dd722fd9dddb7be6f3aeb4e3fe3`
- Runner: `scripts/serie1_ablation.py`; recipe: `src/market_trader/cnn_v2_training.py`.
- Deterministic: same (spec, seed, epochs, batch_size, device) reproduces identical
  parameters; the data-pipeline-bound runtime (~10 h) is documented in
  `SERIE1_RENDERING_FEASIBILITY.md`.
