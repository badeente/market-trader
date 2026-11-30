# AP8B working status

## Approved scope

AP8B_ROLLING_PROTOCOL.md defines two expanding-fit chronological windows, one CNN and one MLP per window, seed 0. Maximum four real fits, each wall <=1800s, successful CPU <1200s and 2048MiB address-space. No 2025 or automatic retries. All four fit slots are consumed. Publication, commit and push were subsequently separately approved in Discord message `1577025138472525866`; this authorizes closure only, not further training.

## Current state — 30 November 2026

- Four rolling modules and tests implemented additively; old model APIs unchanged.
- Independent complete implementation review passed for source ID `sha256:4dd8348ee6c6dc597daec28fa52af272c5ebe1527e62404445b1a48bf872dac7`.
- Final revised private gate review passed; exact suite inventories, receipt/script bindings, inherited lock identity/flock and controller/worker revalidation are enforced.
- Fresh private process/resource/gate check: 41 passed; separate actual inherited-child lock validator probe passed. Receipt: `envelope-operational-v2.json`.
- Core full resumed suite passed. Torch full resumed suite failed in the existing controller-death test while reading a vanishing `/proc/<pid>/stat`: ProcessLookupError (ESRCH) was not caught alongside FileNotFoundError. A test-only RED/GREEN fix adds exactly that disappearance case; regression waits for the actual worker to exit and checks permission errors are not hidden. Focused controller-death checks: five passed. No production queue behavior changed.
- Fresh complete frozen suites passed: core **1,823 passed / 26 optional skips**, Torch **1,849 passed / no skips**, each 148 subtests. Their exact inventories are bound in `suites.json` and the reviewed source seal.
- **All four real fits completed successfully; all four invocation slots are consumed. Do not relaunch or fit again.** The controller receipt is `fits-finished.json`, with exact run IDs, worker receipts and wait4 CPU/wall/memory envelopes. Total worker wall 1007.8384551461786s, CPU 1004.3553260000001s; all individual limits passed. No 2025 access.
- **Local AP8B technical acceptance complete.** Final review and `source-accepted.json` are verified. Separately installed framework-free full inference/12-ledger reconstruction passed with unchanged 52 registry files and four claims; actual-artifact review passed 213 checks; actual report browser QA passed 33 checks with 18 captures and parent screenshot inspection. `local-acceptance.json` binds all eight evidence receipts. All baseline 639 files/four HTTP bodies preserved; no 2025, publication or Git operations. Results, hashes, limitations and remaining decisions: [AP8B_RESULTS.md](AP8B_RESULTS.md).

- **Internally published after separate closure approval:** `/reports/ap8b-rolling-development-20261130.html` on `http://10.10.1.136:8086`, also in the report gallery. Live byte equality, second LAN host and 33 live browser checks/18 captures passed. All 694 existing study/registry/report files, four claims, service unit/PID and release pointer unchanged; no restart or serving-wheel replacement. Closing Git identity and remote readback are recorded privately under `acceptance/ap8b-publication-20261130/`. No new fits/2025 access; user's practical workflow acceptance remains open.

## Durable execution and evidence

Private directory: `/home/hermes/workspace/var/market-trader/acceptance/ap8b-20261129-v1`.

- Full-suite driver: `run_suites_procfix.py`; logs `core-full-procfix.log`, `torch-full-procfix.log`; successful completion exclusively creates `suites.json`.
- Private API/schema instructions: `OPERATIONAL_GATE_V2.md`; gates `envelope-operational-v2.json`, final `review.json`, and `source-accepted.json` must be current and passing.
- Existing history: `initial-reviews.json`, `resumed-reviews.json`, `operational-final-review.json`, previous failed/interrupted logs; retain these honestly.
- `seal_gate.py` checks source, refs, cohort counts and exact passed receipts before exclusive source acceptance.
- Completed controller phase: `controller.py` owned four sequential durable slots; **do not rerun** now that its registry and all four claims exist.
- Actual research registry target: `experiments/ap8b-rolling-20261129-v1`; exact source paths and profile are sealed, never guess or reread 2025 raw sources.
- After successful four fits: `verify_installed.py` uses the separately installed framework-free package, reconstructs all selection/scored predictions and twelve cost ledgers, and creates the study outside existing artifacts; browser driver `browser.mjs` compares every actual report cell at desktop/390/320px.
- Preserve current immutable research, viewer release and live site; no website/Git changes inferred from training approval.

The local `market-trader-ap8b-core` environment and package identity must be verified before use rather than assumed from a past environment name. The package receipt records 54 application files and wheel SHA256 `26d5c17e309bd947ef5ec37a6d1f6aa84400c3efed642a80d33d0c18c51ffe14`. Check actual environment inventory to locate the installed matching wheel.
