# AP8C approved disclosure-completion interfaces

This completes existing approved protocol sections 5/7, not a new experiment. No reserved source reads/hash/evaluation. Two real invocation budgets remain unused. This is the second/final corrective source-review cycle: another failed final review requires stopping for a scope/architecture decision rather than automatic broad patching. Old model/engine contracts and approved two document bytes remain frozen.

## Ownership

- Projection/integration owner: NEW `final_disclosures.py`, `tests/test_final_disclosures.py`, `final_pipeline.py`, `tests/test_final_pipeline.py` (including positive synthetic fixture and adversarial mutations).
- Renderer owner: `final_reporting.py`, `tests/test_final_reporting.py`. Do not edit pipeline/helper/tests owned above.
- Parent: NEW `final_context.py`, `tests/test_final_context.py`, private browser/gold/package/suite drivers and status/docs. No shared source edits.

## Projection helper

`forecast_disclosures(points)->{'months':[{key:'2025-01',row_count,mae,rmse,zero_mae,zero_rmse}x12], 'quarters':[{key:'2025-Q1',...}x4]}`. All rows exact final_analysis validation first; no skip/duplicate/nonfinite. Nonempty slice metrics from all underlying forecasts, NOT averages of monthly RMSE. Empty slices count0, errorsNone. Original primary annual forecast remains unchanged.

`ledger_disclosures(report)->{'quarters':[{quarter:'2025-Q1',trade_count,net_points,reference_points,modeled_cost_points}x4], 'curve':{original_points:int,shown_points:int,sampling:'chronological-bucket-extrema-v1',points:[{source_index:int,at:None|ISOUTC,equity:str,drawdown_points:str,drawdown_fraction:str}...]}}`.

Read actual full account snapshots (including initial None stamp) and derive full running peak before sampling. DDpoints>=0, DDfraction<=0. Quarter net/reference/cost/trades from the same existing continuous ledger/monthly trade totals, not new resets/backtests. Use existing 28-digit Decimal semantics. Deterministic bounded chronological sampling <=512 points preserving first/last and global equity extrema and full-curve maximum DDpoints/DDfraction, ideally bucket-local extrema. State full original count and sampling. No foreign source/engine calls. Tests compare every projected point to independently calculated full accounts/peak and global extrema, reject stale/bool/nonfinite/invalid chronology, ensure no silently hidden unfavorable extrema. Recompute all disclosures in both evaluation and verification from already produced/replayed forecasts/ledgers; coherent resealed curve/quarter/slice mutations must fail canonical study binding. No extra inference or engine path.

Study adds REQUIRED:
- `forecast_breakdowns: {cnn:forecast_disclosures,mlp:...}`
- `trading_disclosures: {cnn:{half:ledger_disclosures,baseline:...,double:...},mlp:...,sma:...}`
- `development_context`: parent helper's `context` (below).

## Parent historical context API

`final_context.load_development_context(runtime_base)->{'context':dict,'originals':dict(alias->Path)}` reads only known old AP8A/B development study/report files and the existing AP8C `before.json` preservation baseline, never raw CSVs/models/inference. Exact paths/hashes checked against baseline.files, actual old format/status/reserved flags and declared development periods. Context format `market-trader.ap8c-development-context.v1`, `entries` list exactly AP8A/AP8B, each `{stage:'AP8A'|'AP8B',period:'2024',role:str,study_sha256:str,report_sha256:str,run_count:int,new_fit_count:4}`, `final_stage:{stage:'AP8C',period:'2025',role:'frozen final evaluation; no outcome-driven tuning'}`. Hex digests without prefix. Historical source roles explained rather than directly ranking different periods.

Exact original aliases/limits to add to `_LIMITS`: `ap8a-development-study.json`16MiB, `ap8a-development-report.html`8MiB, `ap8b-development-study.json`16MiB, `ap8b-development-report.html`8MiB, `development-preservation-baseline.json`2MiB. Bind context in source_inputs and study, merge original aliases before CSV import; all copied originals/replay parity automatically inherit existing verification. Synthetic fixture helper parent supplies `tests.test_final_context.make_synthetic_development_context(tmp_path)` creating these old fake artifacts plus before.json under expected paths. Call it in `synthetic_contract` before return. Parent helper may be incomplete while owner edits; do not mock away this binding.

## Renderer

Require the new fields above; update all positive synthetic study fixtures with coherent disclosures. Add visible forecast month/quarter tables, quarterly continuous-ledger trading totals and real equity AND drawdown charts for all9 scenarios (baseline primary, supporting scenarios/details). Static inline SVG okay, no script/external resources, finite bounded safe coordinates/escaping. Charts/tables contained horizontally with readable axes; native details, complete metadata. Include a bounded sampled-point table per curve so actual DOM QA can reconcile every displayed numeric point. Disclose original vs shown points and that DD calculated from full curve before sampling. Add source-linked AP8A/AP8B/AP8C evidence-role section with historical hashes; do not label development as final or claim cross-year superiority. No fake verified badge before separate receipt. Preserve existing all-nine scenarios and monthly tables.

Parent browser/gold checker will follow renderer captions/rows after handoff. Return exact additional captions/header/order and chart geometry rules. No full suites/resource probes during parallel edits; strict synthetic RED/GREEN/focused tests only.
