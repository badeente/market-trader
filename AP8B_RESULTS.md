# AP8B — bounded rolling development results

Status on 30 November 2026: **AP8B technically accepted and internally published** after Andreas separately approved publication, commit and push in Discord message `1577025138472525866`. The immutable accepted report is served unchanged; producing model/runtime provenance remains fixed. No further fits are authorized. 2025 remains closed. This does not complete the broader AP8 roadmap or establish user-side practical workflow acceptance.

## Frozen scope and provenance

- Protocol: `ap8b-rolling-development-v1`; exact UTC half-open windows and authorization in AP8B_ROLLING_PROTOCOL.md.
- Window A: fit 2021–2022, checkpoint selection 2023, scored forward period January–June 2024. Rows: 12,384 fit / 6,144 selection / 3,072 scored.
- Window B: fit 2021–2023, checkpoint selection January–June 2024, scored forward period July–December 2024. Rows: 18,528 fit / 3,072 selection / 3,120 scored.
- Causal eight-m15-candle lookback, horizon two; fixed CNN and MLP references, seed 0. Training/scalers, checkpoint selection and scored rows are separate. No boundary rows needed exclusion for these actual cohorts; strict boundary rejection is tested synthetically.
- These are retrospective development comparisons, NOT untouched independent final tests. Earlier work already examined 2024. The two backtests start flat separately; no continuous rolling portfolio is claimed. Numeric/image representations are not information-equivalent.
- Producing source identity: `sha256:4dd8348ee6c6dc597daec28fa52af272c5ebe1527e62404445b1a48bf872dac7`; producing runs retain their original pre-commit AP8A Git base and dirty-state metadata. The later closing Git identity is recorded separately from the immutable run artifacts.
- Exact producing scripts, source/test inventory, source artifacts, reference identity and accepted gates are bound in `acceptance/ap8b-20261129-v1/source-accepted.json`. Historical runs retain their original pre-commit provenance.

## Actual scored outcomes

Errors are RMSE of returns in basis points (bp), not trading accuracy. Zero means the zero-return comparator. Net results are simulated index points per fixed unit, NOT euros or portfolio percentage returns. Standard execution uses the predeclared spread/slippage/commission; half and double cost scenarios are also retained in every run.

- A / CNN: RMSE **12.849545 bp** versus zero **12.853810 bp**; baseline net **−1001.721 points**, **455 trades**. Six epochs, selected checkpoint 1.
- A / MLP: RMSE **12.868014 bp** versus zero **12.853810 bp**; baseline net **−1218.105 points**, **945 trades**. Twenty epochs, selected checkpoint 15.
- B / CNN: RMSE **14.789848 bp** versus zero **14.784562 bp**; baseline net **−573.891 points**, **381 trades**. Six epochs, selected checkpoint 1.
- B / MLP: RMSE **14.788497 bp** versus zero **14.784562 bp**; baseline net **−1641.184 points**, **945 trades**. Twenty epochs, selected checkpoint 14.

All four standard-cost outcomes are negative. The small A/CNN forecast-error improvement over zero does not establish a useful trading edge. No architecture/seed/window was selected as a profitable winner, and no independent generalization or significance claim follows from this study.

## Execution and fit budget

Exactly four durable invocation claims, four completed runs and no automatic retries. All individual limits passed: wall below 1800 seconds, measured successful CPU below 1200 seconds and address-space cap 2048 MiB. Single-thread CPU training, float64; no GPU or other queue draining.

- A / CNN: `run-9beeadcfbd304e4bb38a4ff2457d1dcb`.
- A / MLP: `run-b9b0411d60364b0db9d8506ba8c60e82`.
- B / CNN: `run-2ad2aaf43562474aa3d6992fcbc89c1e`.
- B / MLP: `run-e53f3fad42864b5caea03c4b4a34bf32`.

Aggregate exact-child envelopes: **1007.8384551461786 seconds wall**, **1004.3553260000001 seconds CPU**. This is worker pipeline time, NOT optimizer-only timing, and excludes implementation, tests, aggregate installed-core reconstruction and browser QA. Do not consume more slots to attach a final Git identity.

## Verified gates and honest failure history

Private evidence paths below are relative to `/home/hermes/workspace/var/market-trader/`.

- Complete frozen suites: core **1,823 passed / 26 optional skips**, Torch **1,849 passed / zero skips**, each with 148 subtests. Receipt `acceptance/ap8b-20261129-v1/suites.json` binds exact source/test inventory and successful exits.
- An earlier core suite failed in an existing one-second process test; isolated rerun passed. A subsequent core full suite passed, but the Torch full suite exposed ESRCH during the old test's `/proc/<dead pid>/stat` read. A narrow test-only RED/GREEN correction handles ProcessLookupError alongside FileNotFoundError, waits for actual worker exit before regression injection, and does not hide PermissionError. Five focused controller-death tests and independent review passed; both complete suites were then rerun successfully on the corrected frozen test inventory. Failed/interrupted logs remain preserved; no production job semantics or deadlines were relaxed.
- Initial reviews found an unbound selected-checkpoint history loss and a late-bound monthly table generator. Both were fixed with coherent negative tests and exact rendered-row assertions, followed by complete implementation review. Selected selection MSE is bound to reconstructed saved-checkpoint predictions; monthly table rows are eagerly materialized.
- Operational review additionally required exact envelope/test/script inventories, source additions/removals checks, exact review receipt bindings and inherited lock identity/flock validation. Final review passed; **41 actual synthetic process/resource/gate tests** and a separate inherited-child lock-validation probe passed. Receipt `envelope-operational-v2.json` supersedes the preserved historical envelope.
- Application/package identity: **54 files** match the accepted wheel; SHA256 `26d5c17e309bd947ef5ec37a6d1f6aa84400c3efed642a80d33d0c18c51ffe14`. The separately installed core environment has neither Torch nor NumPy.
- Independent actual-artifact review **passed 213 checks**, with no discrepancies: four claims/ownership/sequential resource envelopes, actual model/scaler/history metadata and boundaries, 24,720 source targets, 18,432 selection predictions, 12,384 scored predictions, all 12 ledgers (16,356 fills, 52,644 source-marked account snapshots) and 144 monthly projections. It performed no inference, training, engine replay or tests; full model-to-prediction and strategy decision reconstruction remain the separate parent installed-core gate. Receipt `qa/ap8b-actual-artifact-review-20261130.json`, SHA256 `104c6dce53c33aa788284f40b1f86b1458e5e22d5480e349eb277428d124021d`.
- Preservation review: **639 existing files**, active-release pointer, live service-unit hash and four actual HTTP bodies unchanged. No website publication, service update/restart, commit or push.

## Final local acceptance

The separately installed framework-free verifier **passed**, reconstructing all four saved models' selection/scored predictions, train-only scalers, selected checkpoint loss, source-derived score datasets and all twelve complete cost ledgers. Torch/NumPy were absent and actively blocked. All 52 registry files and four claims remained unchanged; no new fits occurred. Reconstruction wall time was 617.778553746175 seconds, separate from fit timing. Receipt: `acceptance/ap8b-20261129-v1/installed-verification.json`.

- Immutable study/report: `studies/ap8b-rolling-development-20261129-v1/`.
- `study.json` SHA256: `6b7c7d592edc4474900382051e3a8311079bb3b1bc5e644fed0561caea18ac29`.
- `report.html` SHA256: `bc036f1996ffc07f78529ee7cd0a57ff3af8373cbd16400ceac6be1d4e2b70b5`.
- Actual study browser QA: **33 checks passed / 18 captures**, desktop 1440px and mobile 390/320px, all rendered table cells reconciled against the study, all four run details exercised by native keyboard, no active/external content or browser errors. Evidence `qa/ap8b-real-browser-20261130/verification.json`. Parent inspected actual desktop overview, 320px overview and 390px costs screenshots.
- Presentation limits: high-precision columns and long captions/identifiers remain dense. Wide tables scroll inside their own areas on phones and sometimes desktop; not every column is visible simultaneously. This is technical/visual QA, not Andreas' acceptance of workflow usefulness. No renderer edits were made after source freeze.
- Final read-only preservation check reverified all **639 prior files and four live HTTP bodies**, service active, unit and active-release pointer unchanged, four claims unchanged. No publication/Git operation or reserved-period evaluation.
- Final acceptance receipt `acceptance/ap8b-20261129-v1/local-acceptance.json` binds eight evidence hashes, exact study/report hashes, consumed budget, preservation and publication/user-acceptance limitations.

## Internal publication — 30 November 2026

The preceding local-only statements describe the original research acceptance snapshot. Andreas subsequently approved publishing the accepted result plus commit/push in Discord message `1577025138472525866`.

- Live report: `http://10.10.1.136:8086/reports/ap8b-rolling-development-20261130.html`, linked from the existing `/reports` gallery. AP8B remains a standalone study; it is not silently projected into the older AP2–AP7 selectable-run API.
- Published the exact accepted 46,800-byte HTML, SHA256 `bc036f1996ffc07f78529ee7cd0a57ff3af8373cbd16400ceac6be1d4e2b70b5`; immutable original study/report and all numerical values unchanged. No regeneration or new training.
- Live HTTP body equality, gallery href, GET/HEAD, health, overview/API and existing reports checked. Raw JSON, traversal, foreign Host and POST requests rejected. Service remains enabled and privately bound to `10.10.1.136:8086`; the actual LAN/VPN rules and all prior routes are unchanged.
- **33 live browser checks / 18 captures passed** at 1440/390/320px, including all rendered table cells, all four native-keyboard details, containment and no external-resource/browser errors. Parent inspected actual live desktop and 320px overview screenshots. Existing high-precision/table-scroll limitations remain; no fresh user-side workflow acceptance is implied.
- Second LAN host `10.10.1.20` fetched HTTP 200 with exact byte/hash equality. This is not a fresh VPN-client route test.
- Publication inventory: **694 existing study/registry/report files** unchanged; four fit claims unchanged. Active release, service unit and PID unchanged. Pure static publication required no serving-wheel replacement or restart. Accepted research code is delivered in Git/the separately installed checked wheel; the viewer remains the existing read-only runtime.
- Private publication evidence: `acceptance/ap8b-publication-20261130/` (`before.json`, `publication.json`, staged-source verification and final Git readback); live browser receipt: `qa/ap8b-live-browser-20261130/verification.json`. Closing Git SHA is stored outside its own commit to avoid self-reference.

User-side practical workflow acceptance, further research and any reserved-year access remain separate decisions. Publication/Git approval does not authorize additional fits or completing the independent final-test stage.
