# AP9.3 — bounded queue control (implementation, not acceptance)

Authorization: Discord `1584224660126564543`, following local AP9.2 commit
`249281cef2ddadef3d7acf22040217b1cbcc45be`. No commit/push/deployment, listener,
permanent unit, real-data import or fit is part of this implementation. AP9.4 is
disabled. Independent review, serial full suites, installed-package and browser
acceptance remain separate parent-owned gates.

## Stage and private layout

`CONTROL_STAGE="AP9.3"` enables queue-only operations while
`CONTROL_TRAINING_ENABLED` and `CONTROL_WORKER_ENABLED` must **both remain false**.
App construction never starts a controller, worker or subprocess. AP9.1 remains
lazy/read-only; AP9.2 imports only its draft storage, not the queue adapter.

A pre-existing absolute owned 0700 `CONTROL_WORK_ROOT` contains `queue/`, `runs/`
and the admission lock. `CONTROL_STATE_ROOT` must be a separate pre-existing 0700
directory (for example `work/state/`), containing only `state.sqlite3` and its
DELETE journal. Do not put queue/runs inside the state directory. Original
approved registries must not overlap the work root. DraftStore's inode-pinning,
finite transactions, FULL synchronization and private-file rules are retained.
Same UID is explicitly **not a sandbox**.

The actual-source network policy is unchanged: exactly VPN `10.6.0.0/24`, or
that subnet followed by approved LAN `10.10.1.0/24`. Host, Origin, global header
CSRF, strict bounded JSON, response security headers and the socket guard remain
unchanged. No forwarded-identity shortcut is added. Viewer 8086 and closed Control
port 8087 are not operated by this work.

## HTTP and UI

All API routes use `/control/api/v1`, the existing `data`/sanitized `error` envelope,
and existing protection on every request.

* `POST /jobs`: exact `draft_id`, `review_sha256`, true `acknowledged`, canonical
  lowercase hyphenated UUID4 `idempotency_key`. Returns 202 only after durable
  intent linkage, full queue snapshot publication and reconciliation. Exact
  canonical JSON payload replay returns 200 with the same submission/job mapping;
  a different payload under the same key returns 409 `idempotency_conflict`.
* One confirmed submission per `draft_id` is enforced server-side (a `draft_id`
  column with a partial UNIQUE index over non-rejected intents; legacy rows are
  backfilled from their exact stored payload at startup, oldest first). A **different**
  key for an already-submitted draft returns 409 `draft_already_submitted` before any
  admission/allocation (this covers deleted browser storage and a second tab). Exact
  same-key replay is still resolved first.
* A failure *before allocation could begin* (finite `QueueBusy`, AP5 `_prepare`
  failure, admission rejection) retires the durable intent as terminal `rejected`
  (see Lock order and crash semantics). The failing request returns 409
  `submission_rejected` (admission rejections keep their own code, e.g. 429
  `queue_quota`); every later same-key replay returns the same 409
  `submission_rejected`. Rejected keys never retry, never count toward the 2 slots,
  never block reconcile/controller/other keys and do not hold the draft (a new key may
  be confirmed). They stay in the 1000-mapping/20-per-day ledgers.
* Known mappings resolve **before** draft expiry, context, daily/mapping, storage
  and slot admission. The bounded global mutation-rate guard may still return
  429; SQLite contention may return bounded 503. Reuse the same key after either,
  never infer non-submission or manufacture a new key after a lost response. (A
  503 is returned only when no intent exists yet, e.g. admission-lock or SQLite
  contention before the intent commit.)
* `GET /jobs?limit=25&cursor=0`: at most 100 metadata projections per page; bounded
  cursor 0..1000 and a `next_cursor` or null. Unknown/duplicate query parameters
  and invalid bounds return 400. Each single-job/status response verifies bounded
  immutable queue metadata, **not completed artifact history**. The ledger itself
  is capped at 1000 entries. No raw error, registry path, log or payload is public.
* `GET /jobs/{job_id}` exposes state, timestamps, fixed budget, real accounted CPU
  when available, timestamp-derived elapsed time, cancellation request and null
  result. Damaged/missing linked snapshots project `unresolved`, not a usable job.
* `POST /jobs/{job_id}/cancel` accepts only `{}`: queued becomes cancelled;
  running records a cancellation request, leaving actual termination to its
  controller. Terminal states remain terminal. Its metadata-only read avoids
  completed-run traversal, including a completion racing with cancellation.
* `GET /jobs/{job_id}/result` is always 409 `result_not_ready` in AP9.3.

The preview has an explicit unchecked budget acknowledgment. Served external JS
persists and reads back the complete acknowledged payload/key **before** sending.
It retains keys on failure, offers an explicit same-payload retry and has a
standalone `/control/jobs` recovery page. Missing/corrupt/unavailable browser
storage never silently replaces a stored key; immediately before creating a key it
re-reads storage (a second tab reuses the key the first created). If browser
storage was deleted, a new key for the same draft now gets the server's 409
`draft_already_submitted` (UI: fixed sanitized text pointing to `/control/jobs`).
On 409 `submission_rejected` the spent stored key is removed and a new explicit
confirmation is needed. Server mappings survive browser loss. `refresh()` uses a
request sequence token: manual refresh, next-page, cancel and timer refreshes may
overlap, but only the newest response renders; the 120-poll bound is unchanged. DOM text uses `textContent`,
not HTML injection. Polling is sequential, bounded to 120 five-second polls per
explicit refresh session, with finite 15-second requests; a hidden page
suspends polling and a bounded `visibilitychange` handler resumes it once
(the poll cap is intentionally not reset), otherwise recovery is manual.
Node harness execution is not desktop/mobile visual browser acceptance.

## Admission and quotas

Budgets are fixed: one active controller host-wide; at most two waiting jobs
including reservations; 20 new mappings per UTC day; 1000 retained mappings;
30 total mutations per minute; work-root logical bytes below 10 GiB; at least
2 GiB available filesystem bytes before new admission. When the approved parent
still has to be imported, its actual size (capped at the 128 MiB import budget) is
reserved in both checks: used + import < 10 GiB and free >= 2 GiB + import, so the
caps hold after the copy (boundary-tested at exactly 10 GiB-1 / 10 GiB). Per-job AP5 budgets remain
wall 300 seconds, CPU 180 seconds (native hard cleanup cap 181), address space
4096 MiB, maximum 20 epochs, MLP plus the existing Ridge control. Address space
is not reserved physical RAM. Root inventory includes directories and is also
bounded to 100000 entries/depth 16. No automatic mapping deletion/retry.

An ambiguous reserved/allocating entry blocks **all new execution/admission**,
not just its own replacement. This conservative policy is stricter than using
up the remaining free queue slot and prioritizes no double allocation/training.
The supported AP5 submit path rejects the marked AP9 queue unless supplied its
admission guard **and** pre-publication allocation callback. Direct legacy CLI
submissions into that queue are not supported.

The approved historical parent is copied only on a new submit, into the new work
registry. Copying is bounded/no-follow, regular files only, new independent
inodes, private modes, fsynced files/directories and atomic final rename. Original
and copy are checked against the same approved config/manifest pins before and
after publication. A partial import is preserved and blocks retry. No hardlinks,
original overwrites, automatic parent approval, source CSV read or fitting occurs
in import. All implementation tests use synthetic parents; the real parent has
**not** been copied by this work.

## Lock order and crash semantics

Submission: outer `.admission.lock` -> AP5 `.queue.lock` -> short DraftStore
RLock/SQLite `BEGIN IMMEDIATE` transaction. No SQLite transaction/RLock is held
while entering either filesystem lock. AP5 preflight occurs outside its queue
critical section; the browser admission guard and allocation callback run inside
that existing section. HTTP never opens the queue lock and recursively calls an
API that would re-acquire it. **HTTP/admission** queue waits are finite (default
1 second, `QueueBusy`); SQLite setup and in-process waits remain finite (250 ms).
The **controller and its worker child** wait indefinitely (`timeout=None`) only
for durable state they own: stale recovery, post-reap settlement/transition and
`_link_run`, and the worker child's own `read_job`. An HTTP holder can never
make them abandon that state or leave an unsettled running job. **Live child
monitoring is distinct** (`work_jobs` poll loop): it checks the monotonic
`min(wall_seconds, total_seconds)` deadline before each read and bounds every
queue-lock wait to a short slice (≤ 25 ms, never beyond the remaining
deadline); `QueueBusy` there is finite contention and the loop continues — it
is never a supervision failure and never an unbounded wait while the child is
alive. Durable settlement after the owned child has been stopped and reaped may
still wait on the queue lock. If any
supervision step still fails, the owned child group is stopped and reaped, the record
is settled `failed` with the fixed text `worker supervision failed`, and the
controller raises a sanitized `ValueError` (never a stale `running` record with a
dead child). `work_jobs` must be called from the long-lived main thread (parent-death
signal semantics).

Controller (calls the reconciliation hook **once per iteration**, not per history
entry; confirmation verification hashes current code once per controller run and
reads each distinct copied parent once per call, so work no longer grows
quadratically with up to 1000 retained rows): fixed host `.training.lock` -> queue `.worker.lock` -> `.queue.lock`
-> short SQLite transaction. Its pre-execution reconciliation does **not** enter
the outer admission lock: doing so would invert submission's lock order. HTTP
owns no worker/host lock and never calls `work_jobs`, even for recovery/status.

1. Immutable acknowledged intent is committed as `reserved` before job allocation.
2. AP5 allocates a unique directory, fsyncs the queue root, then invokes its
   callback before writing config/submission/queued state. The callback commits
   the job ID and `allocating` state in SQLite.
3. AP5 durably publishes snapshots/job, then reconciliation verifies immutable
   config/budget/parent/registry/key bindings and adopts that same ID as `queued`.
4. A response is sent only after publication verification. Event append failure
   does not erase the authoritative published record. AP5 legacy batches without
   a callback retain their prior exception rollback behavior.

**Pre-allocation failure (rejected state).** After the durable `reserved` insert,
`admission` returning marks the point where AP5 may `mkdir`. Any exception before that
point provably allocated nothing under the held admission lock, so the intent is
updated `reserved`->`rejected` (guarded by `job_id IS NULL`; if even that update
fails the row stays `reserved` and blocks, fail closed). `rejected` is terminal:
there is no retry and no second allocation for that key (no delete, mapping and
payload identity are retained). Any failure *after* admission returned (mkdir,
queue-root fsync, callback, publication) is ambiguous and keeps blocking exactly as
before; replay still never re-allocates. A crash (process death) between the
intent commit and the callback is also retained as ambiguous `reserved`.
Operators have no automatic resolution tool for ambiguous rows.

Reconciliation independently enumerates **every allocated job directory**, not
AP5 `_list` (which historically skips missing job.json). Missing/corrupt records,
orphan directories, missing ledger links or unmatched payload identities block
execution; nothing is deleted or reallocated. Reserved-without-ID, directory
creation-before-callback, callback-before-publication, publication-before-ack and
ack loss are distinct retained states. Same-key replay may expose an unresolved
submission with null job ID; it never creates another allocation. This is not a
power-loss distributed exactly-once transaction across SQLite and filesystems.

Before execution the controller also verifies the retained confirmation digest,
exact payload/config binding, unchanged source/assets inventory and approved
copied-parent pins. Accepted jobs need not retain live draft TTL: expiry does not
cancel a durable submission. Frozen Control dependency/runtime provenance is
preserved, not silently rewritten to the intentionally different training runtime.

## Explicit finite worker

Entry: fixed training Python
`/home/hermes/workspace/.venvs/market-trader-ap3/bin/python -m market_trader.control_worker --approval-config PRIVATE_JSON`.
No unit is installed and this command is **not** an execution approval. A private,
canonical AP5-style bounded JSON configuration must have exactly `approved` (true),
`work_root`, `state_root`, `parent_catalog`. It is only for a separately approved
operator invocation, never an HTTP parameter. Wrong interpreter/optimized Python
is rejected. The inspected package must be installed separately in that runtime
before operation; this task did not install/change the training environment.

`main` sanitizes every ordinary `Exception` subclass (including `DraftError`,
import, runtime and SQLite failures) to the fixed one-line stderr failure and
exit 1 (no traceback/paths); `KeyboardInterrupt`, `SystemExit` and other
`BaseException`s are never caught, and imports that can fail ordinarily are
inside the guarded scope. A finite invocation calls native AP5 `work_jobs(max_jobs=1,total_seconds=330)`
after reconciliation. Its environment is replaced by the fixed minimal PATH,
locale, scratch and one-thread/CPU-only variables; the scrubbed `HOME` is the
account database home (`pwd.getpwuid(os.getuid()).pw_dir`), never the caller's
`HOME` environment value; no provider credentials,
CSRF secret, arbitrary PYTHONPATH or optimizer flags reach the child. AP5 retains
its existing native limits, cooperative TERM / bounded KILL escalation,
wait4-owned resource evidence, parent-death SIGKILL and durable pre-publication
run linkage. Committed verified completions still win over late cancel requests.

All supported AP5 and AP9 controller entry points now acquire one fixed
`<account-home>/.local/state/market-trader/.training.lock` — the default root is
the account database home (`pwd.getpwuid(os.getuid()).pw_dir`), **not** the
caller's `HOME` environment — so differing `HOME` values for one account still
share exactly one lease, not only a per-queue lock. Both
host and queue lease FDs are inherited by the fixed child, whose `cwd` is
explicitly the trusted current package parent (`Path(__file__).resolve().parent.parent`,
source `src/` or installed `site-packages/`), never the caller's cwd, so `-m
market_trader.experiment_job_worker` cannot resolve a caller-chosen shadow
package. The controller closes
rather than unlocks them; a surviving child retains exclusion. The child validates
regular owned single-link inode identity, inherited exclusive fdinfo flock and
independent contention without acquiring/upgrading its inherited lease. Only the
controller reaps its child. A trusted Python-only host-lease-root override exists
for synthetic isolation; production CLI/AP9 expose no such option. Arbitrary
manual code run by the same UID remains outside this operational exclusion, not
technically sandboxed.

## Evidence and true blockers

Private RED/GREEN and focused outputs are under
`/home/hermes/workspace/var/market-trader/acceptance/ap93-20261220/`.
The source checkout must be tested with `PYTHONPATH=src`: the Control environment
also contains an older installed wheel. An initial missing-stage RED against
that older installed copy is retained and separately labeled; implementation
GREEN runs explicitly target the checkout. Node PATH is pinned to the supplied
26.12.1 executable. No full suites or competing reviewer jobs were run here.

**Legacy test adaptation (user-approved, `tests/test_experiment_jobs.py` only).**
The observer's exact `pass_fds` assertion became `(WORKER_FD, HOST_FD)` and the
direct internal-worker launch in `test_cooperative_worker_persists_exact_termination`
now acquires an isolated host lease (own tmp root, `MARKET_TRADER_HOST_FD/LOCK`,
`pass_fds=(worker_fd, host_fd)`); the controller/probe calls of the observer-based
tests pass isolated `host_lease_root`s so they do not contend on
`~/.local/state/market-trader`. No other assertion/tuple/bound was touched; before/
after SHA-256 and the unified diff are in `fix1/`. The other ~20 `work_jobs` calls in
that module still use the real host lease and are serial-only.

Real invalid-input and FIFO lifecycle tests run under the fixed training Python
without modifying its environment/install: trusted test cwd is this checkout's
`src/`, while the controller removes PYTHONPATH. They execute no real fit and do
not establish installed-wheel equivalence. Actual parent registry/data, private
acceptance catalogs, QA SQLite and model payloads were not used as fixtures.

## Focused delivery verification

Checkout-source commands use `PYTHONPATH=src`, the specified scratch TMPDIR,
pinned Node PATH and `python -W error -m pytest -q -rs`.

* Core delivery: **37 passed, 24 optional-Control skips**, 16.62 s; new AP9.3
  regression modules plus existing variants and AP9 contract tests.
* Control delivery: **46 passed, no skips**, 165.68 s; all new queue/worker,
  native FIFO, submission/crash/quota/status/UI modules plus the exact legacy
  metadata-validation node described below.
* Separate unchanged native AP5 selection: **8 passed, 65 deselected**, 16.39 s;
  fixed-worker invalid input, native limits/CPU, wall timeout and controller death.
* Shared-lease legacy observer and direct-worker failures were deliberately
  exercised and retained in `07-native-focused.log` and
  `legacy-direct-worker-blocker.log`. They are **not passes**.

Earlier broader focused Control runs remain failed receipts: one had **433 pass,
1 fail, 1 skip** (legacy metadata fixture's token GET returned parent-integrity
409; cause not established, exact node subsequently passed unchanged). A second
had **435 pass, 1 fail** (parallel admission contention). A new deterministic
real-lock RED demonstrated 409 on lock timeout; the narrow fix distinguishes
retryable finite `QueueBusy` as sanitized 503 while preserving the original key.
The final delivery selection verifies that fix. Neither partial broad run is
relabeled a passing compatibility/full-suite receipt. No third broad acceptance
cycle was launched; the parent owns independent review and complete acceptance.

Graphify was refreshed code-only with backends disabled: 16 re-extracted and
173 unchanged code files, 3174 nodes / 10843 edges / 123 communities; extraction,
cluster-only and scoped queue/controller query all exited zero. Documentation
and unsupported files are outside graph coverage; jobs.js yielded no AST symbols.
The report/HTML remain ignored local artifacts, not browser-verified delivery.

This document is implementation guidance and explicit limits, not an AP9.3
acceptance receipt. Genuine network/device, browser/package and full-suite
acceptance remain pending; AP9.4/results, GPU and real fits remain out of scope.

## Fix cycle 1 (review findings) — status

Private proof: `.../acceptance/ap93-20261220/fix1/` (RED logs `01-`..`04-`, GREEN
`05-`..`12-`, legacy before/after SHA-256 and diff). Fixed with RED-first tests:
reserved-row brick after pre-allocation failure; finite lock timeout reaching the
controller/worker (+ robust supervision settlement); per-draft server guard and UI
messages; once-per-iteration reconciliation and bounded verification; `refresh()`
sequence token and key re-read; `_copy_parent` fd leak; import-byte reservation;
`DraftError` sanitization; authorization ID; legacy lease adaptation.

**Retained, not fixed here (honest limits):** `os.stat_result` equality TOCTOU in
import (fail-closed, may leave a staging dir that blocks that parent), unlisted
extra files in a parent run dir are copied unverified (same-UID trust), the
transient false-`unresolved` window between intent commit and admission seen by a
concurrently starting controller (fail-closed, operator retry), `_capacity()` walks
the live work root without the queue lock (vanished entries -> 409, misleading but
non-damaging), `submit_jobs` still runs full completed-run verification under the
queue lock and `listing()` issues one read per item (bounded <=100), admission lock
is held during import so replays can 503, no multi-process (non-thread) race test and
no arbitrary-instruction/power-loss crash test. Earlier failed receipts (433/1 and
435/1 broad runs, legacy blockers) remain failed receipts. This is not an acceptance
statement. Three items formerly listed as retained here have since been corrected
and are documented in the validation-fix section below: the host lease root no
longer derives from `$HOME` (it now derives from the account database
`pwd.getpwuid(os.getuid()).pw_dir`), the controller child no longer inherits the
caller cwd (its cwd is now explicitly the trusted package parent), and bounded
`visibilitychange` resume **is** implemented in the served `jobs.js` (single
resume on becoming visible; the 120-poll cap is intentionally not reset).

Fix-cycle-1 focused receipts (serial, checkout source, `-W error`): Control, 17
modules (all AP9.3, contract/network/transport/preflight/drafts/web/help):
**522 passed**, 527.8 s. Core, same modules: **31 passed, 31 optional-Control
skips**. Full `tests/test_experiment_jobs.py` (Core): **73 passed**, 77.7 s. Graphify
code-only refresh: 3225 nodes, 114 communities, exit 0. Legacy file SHA-256
`e5ef4c7a...e0df9` -> `67f898c5...e020`.

## Validation fixes (2026-12-21 findings) — implementation, not acceptance

Parent-owned planning/tests/review; implementation limited to
`experiment_jobs.py`, `control_worker.py`, `control_static/jobs.js` and this
document. The parent-authored regressions ran RED first
(`acceptance/ap93-findings-20261221T085503Z/red.result.json`: 12 failed, 6
green controls, retained). **No GREEN claim is made here**; verification is a
parent gate. Bounded changes implemented:

* **F0 — live-monitoring deadline under queue contention.** The `work_jobs`
  child-monitoring loop now checks the monotonic `min(wall, total)` deadline
  before each queue read, waits at most a short slice (≤ 25 ms, also capped by
  the remaining deadline) for `.queue.lock`, and treats `QueueBusy` as finite
  contention/continue — never as a supervision failure. Owned `wait4` reaping,
  the 0.5 s TERM grace, hard KILL escalation, inherited host/queue leases and
  completed-wins settlement are unchanged. Durable settlement after the child
  is stopped and reaped may still wait on the queue lock (`timeout=None`); the
  live loop never does. No new watchdog thread, service, or cap relaxation.
* **W3 — canonical account lease and scrubbed HOME.** The default host lease
  root and the controller's scrubbed `HOME` both derive from
  `pwd.getpwuid(os.getuid()).pw_dir`, not the caller's `HOME` environment, so
  two `HOME` values for one account share one lease. The Python-only
  `host_lease_root` override is preserved; no CLI/HTTP override added.
* **W9 — trusted child cwd.** The fixed child's `cwd` is explicitly
  `Path(__file__).resolve().parent.parent` (source `src/` or installed
  `site-packages/`), never the caller's cwd; interpreter, `-m` worker module,
  env and `pass_fds` are unchanged.
* **W2 — CLI sanitization.** `control_worker.main` catches every ordinary
  `Exception` subclass (imports live inside the guarded scope) to the fixed
  one-line stderr failure + exit 1; `KeyboardInterrupt`/`SystemExit`/other
  `BaseException`s are never caught.
* **W1/W10 — served JS.** `rejected` joins the terminal polling set; a generic
  (non-CSRF) cancel error re-enables the explicit cancel button without
  automatic retry, refresh, re-key or unbounded polling. CSRF behavior and the
  120-poll/sequence caps are unchanged.
* **Queue low2 — latent capacity preflight order.** The legacy 32-queued
  capacity check now runs before the admission callback inside the same queue
  lock (after the managed-bridge requirement), so a capacity failure cannot
  leave a durable external reservation. **Latent prevention only**: with AP9
  admission capped at two queued jobs the branch is currently unreachable; this
  is not an active exploit fix.

### Honest limits (retained, not fixable in userspace here)

* **Kernel D-state / unreapable child.** A child stuck in uninterruptible
  sleep (D-state) cannot be guaranteed to exit or be reaped within any finite
  wall bound. Ownership is retained: the controller keeps the inherited leases
  and exclusive reap duty, never signals a reaped PID, and never drops the
  lease to "free" the host. There is **no universal finite wall-clock
  guarantee** for settlement in that case; fail-closed retention is the design.
* **Pinned CPython `_waitpid_lock`.** Owned `wait4` reaping relies on the
  current pinned CPython's `Popen._waitpid_lock` attribute. Any interpreter
  runtime upgrade requires re-running the native lifecycle smoke tests
  (reap ownership, exclusive wait, rusage evidence) against the new runtime
  before production use; subprocess internals are not rewritten.
* **Reserved crash / operator triage (read-only, no mutating tool).** If a
  crash leaves an ambiguous `reserved`/`allocating` intent: freeze new
  admission, retain the private evidence, verify no worker or controller owns
  the queue, and do not mutate, delete or retry the ambiguous intent. Recovery
  requires an explicit, separately reviewed decision; ambiguous allocations
  remain blocked. No mutating recovery tool exists or is planned in this
  increment.
