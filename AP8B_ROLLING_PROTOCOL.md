# AP8B — bounded rolling development comparison

Status: windows and real-fit budget approved by Andreas on 29 November 2026 in Discord message `1576712622861197497`. Implementation and at most four real fits are authorized under the gates below; this is not a consumed-budget receipt. No permission to access 2025, publish, commit or push is inferred.

## Objective

Compare fixed CNN and tabular MLP references across two chronological expanding-training windows, retaining a separate checkpoint-selection period before each scored period. Demonstrate both the rolling research path and a useful side-by-side report. Use only already sealed 2021–2024 sources. These periods have already informed development: this is retrospective rolling development evidence, NOT an untouched independent final test.

## Proposed windows (UTC, inclusive start / exclusive end)

Window A:
- Fit/scalers: [2021-01-01, 2023-01-01).
- Checkpoint selection / early stopping: [2023-01-01, 2024-01-01).
- Scored forward period: [2024-01-01, 2024-07-01).

Window B:
- Fit/scalers: [2021-01-01, 2024-01-01).
- Checkpoint selection / early stopping: [2024-01-01, 2024-07-01).
- Scored forward period: [2024-07-01, 2025-01-01).

Assign samples by causal decision and target availability, not merely a CSV row timestamp: fitting and checkpoint labels must be available strictly before the following partition boundary. Require complete in-partition forward targets/fills; disclose excluded boundary rows. Historical input lookback across a boundary is permitted only if already observable at the decision time. No 2025 candles, model inputs, labels, exits or evaluation. Do not silently relax a boundary to obtain more samples.

## Models and comparison conditions

- One CNN and one MLP fit per window: at most four new real fits.
- Fixed seed 0, architecture, optimizer and stopping policy from the predeclared AP8A CNN/MLP references; this is not seed or architecture selection.
- Keep the existing causal image/numeric recipes, eight m15 bars, horizon two, long-only fixed quantity one, threshold zero and execution ledger. Representations are not information-equivalent.
- Fit input/target scalers on that window's fit rows only. Checkpoint selection may use only that window's selection period, never its scored period.
- Report all four runs, chronological windows, model/condition differences, forecast error versus zero-return, training histories, simulated trade/cost/drawdown totals and half/baseline/double modeled-cost scenarios. Cost scenarios reuse verified frozen predictions and the existing ledger; they are not new training fits.
- Each window is a distinct flat-start backtest. Do not concatenate reset accounts and claim a continuous rolling portfolio. If a combined continuous portfolio is later requested it needs an explicit transition/execution contract.

## Approved real-fit budget

- Four durable invocation slots maximum; sequential, one training thread.
- Per fit: 1,800 seconds wall, successful measured CPU below 1,200 seconds, address-space limit 2 GiB.
- Aggregate fit wall ceilings: 120 minutes; aggregate successful-fit CPU ceilings: 80 minutes. These are caps, not runtime estimates; implementation/tests/reconstruction/browser QA are separate from optimizer time.
- No silent retry, extra seeds, searches, seed-0 reference retraining outside these four slots, background queue draining or reserved-period access. Failed slots remain consumed pending an explicit further decision.

## Implementation and acceptance gates

The existing CNN artifact/API binds training/validation dates to the AP7/AP8A frozen protocol. Add an explicit versioned rolling protocol rather than monkeypatch dates or reinterpret old artifacts. Preserve all old loaders, references and results.

Before real fits: freeze precise source manifests/cohort and snapshots, strict synthetic RED/GREEN boundary/selection/leakage tests, full suites and independent review. Verify the proposed selection and evaluation periods actually have usable data without opening the reserved source.

After fits: prove actual backend/weights/scalers/checkpoints, reconstruct all scored forecasts from saved models, replay every modeled cost ledger, preserve existing research/site hashes, and verify a separately installed framework-free report path. Use all eligible scored rows; never choose the favorable seed/window after observing results. Provide a side-by-side report and actual desktop/mobile browser checks. Publication/Git and any 2025 final test remain separate decisions.
