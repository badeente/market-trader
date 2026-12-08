# AP8C working status

## Authorization

Andreas approved implementation, one controlled reserved-year evaluation and one distinct verification invocation in Discord `1578295280422490193` on 4 December 2026. **Zero real fits.** Each invocation: wall <=3600s, successful CPU <2400s, address-space2048MiB, single thread, exclusive durable claim, no automatic retry or budget transfer. Verification cannot complete/replace a failed research run. Git/publication were not authorized by that original approval. Andreas subsequently authorized commit and push in Discord `1579886021305442426`; publication/deployment remain unauthorized.

The approved protocol bytes are immutable:
- `AP8C_FINAL_PROTOCOL.md`: SHA256 `9660d9e957ecc0bd0a11390a2d58c0f60edffe3d3e194133f9c953ad34b116f3`.
- `AP8C_REFERENCE_MODELS.json`: SHA256 `2ad6402944baaa4162e5cb0f08be6c15c998197e9265986c21e97c0d726ca540`.

Their preparation-time proposal flags are historical. The separate approval receipt authorizes execution after the gates; do not rewrite the approved files to update flags.

## Current deployment — 8 December 2026

- Commit/push completed at `5bf16211485a3c55658f4bfdf0bfc11b1a4883e6`; remote `main` and clean tree verified in private `acceptance/ap8c-git-closure/closure.json`. Historical receipts remain unchanged; documented test-only EOF normalization is bound separately.
- Andreas authorized internal deployment in Discord `1579889279964946473`. Published exact accepted AP8C report bytes plus a separate current-status HTML entry and exact copies of the AP8A/AP8B historical HTML references. No serving-wheel change/restart, no new fits/evaluation/replay, no JSON/model/raw publication.
- Live entry: `http://10.10.1.136:8086/reports/ap8c-abschluss-20261208.html`; exact original: `/reports/ap8c-final-20261204.html`. Existing report gallery links verified through real browser navigation.
- Live report QA: 150 checks / 38 captures at 1440/390/320 px; all 44 tables / 12,678 cells and 18 charts / 4,568 vertices per viewport reconciled. Companion/gallery navigation: 11 checks / six captures. Selected actual live screenshots inspected. A new companion headline overflow at 320px was corrected and its failed attempt retained; original report unchanged.
- Eight read-only route checks from the approved second LAN host match server-local bodies. All 729 prepublication study/registry/report files preserved; service PID `120595`, unit and active-release.txt unchanged. No fresh user VPN-device test claimed.
- Evidence: `var/market-trader/acceptance/ap8c-publication-20261208/publication-accepted.json` and `qa/ap8c-live-browser-20261208/`. Earlier local acceptance and Git closure remain historical receipts, not rewritten as live proofs.
- Private JSON links inside immutable report are intentionally unavailable on the HTML-only site; they remain usable in the supplied local ZIP. This is a standalone study in the gallery, not an AP8 extension to the AP2–AP7 selectable-run API.
- Remaining roadmap decisions: practical end-to-end workbench acceptance, deliberately deferred browser training/job control, and explicit AP8 overall conclusion/next research hypothesis. No automatic new fits, hardware/data expansion or reuse of observed 2025 as untouched test.

## Authorized Git closure

- Andreas confirmed report understandability in Discord `1579885416729940149`; this is not a profitability claim or acceptance of the entire workbench workflow.
- Commit/push authorized separately in Discord `1579886021305442426`. Close only the accepted AP8C application, tests, approved protocol/snapshot and documentation. No publication/deployment or further research is authorized.
- Closing verification compares all staged application bytes with the accepted wheel and source/tests with recorded suite/review inventories, runs fresh focused synthetic tests and reviews the complete staged diff. Preserve immutable research provenance; no new fit/evaluation/replay is needed.
- Git whitespace gate found and removed exactly one extra EOF newline from `tests/test_final_pipeline.py`; accepted-original bytes are retained in the private closure evidence, with AST equality and fresh focused tests required. Application bytes/source identity are unchanged. Historical full-suite/seal receipts remain unchanged and apply to their original test inventory, not the normalized test bytes; this is a documented Git-only formatting delta, not a reseal or another research invocation.
- Actual closing commit, remote readback and Git-gate evidence are recorded outside the checkout under `var/market-trader/acceptance/ap8c-git-closure/`; do not insert a self-referential commit hash into the immutable study or this commit.

## Local technical acceptance completed — 6 December 2026

- Actual report passed real Chromium QA at 1440/390/320 px: 150 layout/interaction checks, 38 screenshots; eight native keyboard disclosure groups, contained table/chart scrolling, no browser errors/external resources/global page overflow. Parent visually inspected selected real desktop/mobile captures.
- Independent saved-study presentation oracle reconciled all 44 tables, 2,567 body rows / 12,678 exact cells and 18 charts / 4,568 vertices per viewport. Five oracle/checker unit tests passed, eight targeted real-DOM mutations rejected. Supplemental checks cover 44 headers, chart axis extrema/midpoint/date labels and 14 narrative boundaries per view; deliberate wrong-axis label rejected.
- Preservation proof passed all 695 baseline-listed files and four HTTP response hashes; current service active/running, unit hash, Git HEAD and active-release.txt content match baseline. Release pointer is a regular text file, not a symlink; no symlink-preservation claim. Existing worktree remains uncommitted.
- Durable local acceptance: `var/market-trader/acceptance/ap8c-20261204-v1/local-acceptance.json`, SHA256 `f2621837adce37cdc052d2b40dc3d37ff953c17947c40a1214b664ebf48e7909`. Parent revalidated both phase receipts and original bundle inventories before final receipt publication; no research reruns or fits.
- QA evidence: `var/market-trader/qa/ap8c-final-review-20261206/`. Delivery ZIP: `AP8C-gepruefter-Bericht.zip` (nine exact-readback-verified members), open `START.html` after extraction. Original report/study and historical evidence copies unchanged; companion summary supplies current verification/acceptance status without altering the report's historical 'Unverified until parent receipt' warning.
- Technical acceptance is complete, not user acceptance or publication. Andreas' personal acceptance, any internal publication and commit/push/deploy remain separate; none was performed. No profitable model advantage established by the negative baseline-cost results. No further research authorized.

## Historical evaluation and verification completed — 5 December 2026

- Andreas confirmed launch in Discord `1578803938524668068`. Serial controller chain `proc_4f19b7e1b539` exited zero. Exactly one evaluation and one separate verification claim are consumed; neither phase may be retried implicitly.
- Both durable `*-finished.json` receipts re-read and validated with `controller.verify_finished`, including failure precedence, exact bundle inventories and worker/envelope/seal bindings. Current seal also revalidated with `verify_accepted`.
- Evaluation: wall 216.27622276893817 s, user/system CPU 215.597635 / 0.298081 s, peak RSS 166036 KiB, return code zero. Verification: wall 224.8621433461085 s, user/system CPU 224.21308 / 0.303072 s, peak RSS 171448 KiB, return code zero. Both within approved per-invocation limits; real fits zero.
- Immutable evaluation bundle: `/home/hermes/workspace/var/market-trader/studies/ap8c-final-20261204-v1/`, including `study.json`, `report.html`, original source/model bindings, forecasts and nine ledgers. Verification bundle: private proof root `verification/`.
- Verification status `passed`: full same-code replay plus separately implemented forecast/source-backed ledger arithmetic audit; nine ledgers audited. Decimal summaries exact, forecast float abs/rel tolerance 1e-14/1e-12. Replay alone is not independent correctness.
- 6,168 scored forecasts per model. Baseline-cost net simulated points: CNN -1176.242 (742 trades), MLP -2724.566 (1443 trades), SMA -1328.970 (1265 trades). CNN and MLP also negative at half/double costs. No-trade remains zero. These results do not demonstrate a profitable model advantage; do not outcome-tune or rerun the reserved year.
- Forecast MAE vs zero comparator: CNN slightly worse, MLP slightly better; do not equate this small forecast difference with trading profitability.
- NOT full AP8C final acceptance yet: expanded report DOM QA at desktop/390px/320px, reviewed replacement for old 20-table presentation projection, preservation of earlier research/service/site, final acceptance receipt and local report delivery remain outstanding. No commit/push/deploy/publication performed.

## Historical pre-opening acceptance sealed — 5 December 2026

This section supersedes the historical checkpoint below; no real phase has started.

- Full suites on exact source identity `sha256:ba5af709daee516a8974a02f9e693c3220222c1fff9ce4e04b6d58119eb53301`: core 2,560 passed / 26 optional skips, Torch 2,586 passed; each includes 148 passing subtests. `suites.json` records actual completed serial commands and source/runtime provenance.
- Fresh isolated noneditable wheel proof passed: all 61 application files match source/wheel/installed bytes, framework imports blocked. Current `package.json` supersedes archived prior-source proof.
- Final independent source review `deleg_c9721f07` passed without blockers after disclosure corrections; focused suite 737 passed. Independent operational review `deleg_d46c6808` passed without pre-opening blockers, including actual suite/package/private-test logs and inventories.
- Fresh private gate/process suite passed 27 tests, exit zero; retained full streams and current six-file/source inventories in sibling tooling `private-final-v1.json`. Actual kernel receipt matches the six private files; original retained probe logs are now hashed in the operational envelope. The preflight test runner alone is NOT kernel-log attestation.
- Created `envelope-operational-v3.json`, `review.json`, and `source-accepted.json`. Re-read durable seal and passed `verify_accepted` against current inventories, receipts, approval, original models and source-declaration metadata (not CSV contents).
- Seal SHA256: `496c1f5f51d23f086538b9e54e6baa58a719d79315097c4f9dcb64f88302b16e`. Builder and review summaries are in sibling tooling `seal_preflight_v1.py` / `final-independent-reviews-v1.json`. Review summaries transcribe runtime-delivered verdicts; live transcripts may abbreviate tool output.
- No evaluation/verification claims created, no reserved CSV reads/hashes, no fits, no commit/push/deploy. Parent promised to ask Andreas before the evaluation launch; wait for that confirmation.
- Final report acceptance remains outstanding: historical browser smoke is NOT acceptance of the expanded report. Replace/review old 20-table `report_gold.py` projection before actual desktop/390px/320px DOM QA. No change to sealed production/private-six-file inventories is authorized implicitly; changes there invalidate corresponding evidence.
- After confirmation: validate seal again, one evaluation only, then the separate verification only on successful evaluation; actual browser QA, preservation and final acceptance remain required. No implicit retries.

## Historical checkpoint — 4 December 2026

- Exact approved hashes bound in `var/market-trader/acceptance/ap8c-20261204-v1/approval.json`.
- Preservation baseline: 695 existing study/registry/report files, four live HTTP bodies, active viewer release/unit and Git head in `before.json`.
- Existing development references/model manifests/source rows verified with the accepted reference-pair path; same 18,528 training/6,192 selection rows. Independently recomputed train-only CNN target scaling and all MLP input/target scalers match exactly. Receipt `development-preflight.json`.
- The five-module implementation passed **441 synthetic tests** on the prior reviewed source. The scheduled-exit availability defect is fixed; old engine/APIs unchanged. The final read-only source review then found approved report coverage incomplete (quarterly breakdowns and equity/drawdown trajectories); source acceptance remains **failed/pending**, not passed. `review-round2.json` preserves both verdicts. The second/final corrective source cycle completes those already approved disclosures and binds AP8A/AP8B historical roles; another failed final source review requires a user scope/architecture decision.
- The in-flight core full-suite attempt (`proc_7a3d40bd106a`) was explicitly stopped with descendants before these edits. It produced no accepted suite receipt; no real invocation claim was consumed. New full suites/package proof require a fresh exact freeze after parallel owners finish.
- Private failure evidence now overrides any finished marker, and suite/package receipts require explicit completed-command/runtime/log/parity semantics. Pytest's successful subtest-summary syntax is accepted with a RED/GREEN regression; failed subtests still reject.
- Private unit tests: **27 passed**. Actual isolated kernel probes passed approved caps/single-thread settings, inherited lock validation, exact wait4, CPU/address-space bounds, TERM/KILL wall limit, optimized rejection and parent death. Evidence under sibling `ap8c-tooling-20261204/kernel-v1.json`.
- On the prior source, a real wheel was installed noneditably into the isolated core runtime; **59 application files** matched source/wheel/installed bytes, actual installed import origin checked, Torch/NumPy absent and top-level/submodule imports demonstrably blocked. Original failed probe logs and passing `package.json` remain historical evidence only; new source requires a new wheel/install/probe receipt.
- Static operational/evidence-builder review passed; fresh source-review acceptance is pending. Full core/Torch suites will run sequentially after the disclosure source freeze, with before/after inventories and actual runtime provenance. No reserved data may open until both suites/reviews and the fresh exact envelope/seal pass.
- Static report checker passed **33 synthetic browser checks / 18 captures**, including deliberate wrong-cell, hidden-row and global-overflow rejection. These are synthetic checker evidence, NOT real final-year acceptance.
- Private phase/resource/gate scripts are frozen for review; real reserved-source phases remain blocked. Full suites run only after owners finished, with no concurrent process stress.
- At this checkpoint, **no reserved source CSV opened or hashed, no real 2025 inference/metrics, no evaluation or verification invocation consumed**. Before resuming, inspect actual durable claims/processes/receipts; this checkpoint can become historical. No implicit retries.

## Required remaining gates

1. Finish integration and synthetic positive/adversarial tests, complete-scope whitespace/static gate; freeze production and private execution files.
2. Full suites serial, independent source/operational review, actual process/resource tests serial, separate installed framework-free wheel matching every application file, synthetic report/browser checker acceptance.
3. Bind exact complete source/test/private inventories and suite/review/envelope/package/development-preflight/approval receipt hashes; source-accepted seal before any reserved source read/hash. Revalidate in controller and worker; inherited expected exclusive lock/parent-death/limits.
4. One `evaluation` claim before child launch/source opening; no fitting. Validate declared raw source SHA/size and original models; produce both forecasts, nine shared-engine ledgers, complete study/report outside old artifacts.
5. One separate `verification` claim after successful evaluation only. Same-source/model deterministic inference/engine replay plus independently implemented arithmetic/source-backed numerical checks, both coverage types disclosed. No modifications to accepted evaluation bundle or extra research attempts.
6. Actual report DOM numbers and desktop/mobile screenshots, unchanged prior research/service/site, final receipt binding each evidence hash and deliver local artifact. Publication, commit/push and future research remain separate.

Private proof root: `/home/hermes/workspace/var/market-trader/acceptance/ap8c-20261204-v1`. Proposed immutable study root: `/home/hermes/workspace/var/market-trader/studies/ap8c-final-20261204-v1`. Proposed minimal runtime: `/home/hermes/workspace/.venvs/market-trader-ap8c-core`; verify actual creation/bytes/framework absence before use.
