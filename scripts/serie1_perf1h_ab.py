"""Serie-1 PERF-1H whole-epoch Legacy-vs-Array A/B: thin CLI + supervisor.

NO auto-start on import: every action happens only inside ``main()`` under
the ``__main__`` guard. This script never measures by itself; the actual
preflight/calibration/budget-gated A/B measurement lives in
``market_trader.perf1h_ab`` and runs only as a supervised CHILD process of
this entry:

  gauge/plan (this process, the SUPERVISOR):
    - validates every argument fail-closed (mode MANDATORY — a missing
      --mode is NEVER a default run; fixed recipe arm/seed/batch/epochs;
      caps),
    - resolves the requested device LOUDLY here: a cuda request on a
      CUDA-less host SKIPS cleanly with a NON-ZERO exit code and never
      spawns a child that would silently fall back to CPU,
    - spawns the measurement child with the SAME validated arguments,
    - enforces a hard wall-clock limit + RSS cap with the child's PID
      captured; on overrun it stops ONLY its own child process group,
      documents the abort, and never auto-retries,
    - guarantees a versioned ``perf1h_ab.json`` (format
      market-trader.serie1-perf1h-ab.v1) exists in the output dir even
      when the child was killed before it could seal its own report.
      Historical reports on disk are never rewritten.

Usage (ap3 torch venv, from the repo root):
  PYTHONPATH=src <ap3>/bin/python scripts/serie1_perf1h_ab.py \
      --source-run <serie1-run-dir> \
      --legacy-render-cache <pre-built-dir> \
      --array-cache-dir <arm-cache-dir> \
      --output-dir <new-private-dir> \
      --mode calibrate-only|paired-epoch \
      --device cuda --cache-state warm \
      --max-wall-seconds S --max-rss-mib M --max-vram-mib M \
      --max-output-bytes B \
      [--arm candles+ema50] [--seed 0] [--batch-size 32] [--epochs 1] \
      [--min-history 50] [--expected-train-rows 18496] \
      [--expected-validation-rows 6192]

PERF-1H contract (PERF1H_EXECUTION_PLAN.md): ``--mode`` is MANDATORY
(``calibrate-only`` | ``paired-epoch``); there is NO implicit default run.
``--cache-state warm`` binds the LEGACY backend to the PRE-BUILT render
cache (strictly read-only; single-pass train-only normalization; fail-closed
preflight — no re-render/write/auto-build). The recipe is FIXED: arm
``candles+ema50``, seed 0, batch size 32, exactly ONE full epoch per backend
in the order Legacy → Array through the EXISTING trainer. Deviating values
are refused, never silently accepted. ``calibrate-only`` completing is
expressly NOT an H acceptance; a CPU/mock run is never GPU acceptance.

Intended real-run configuration (accepted as args, NOT hardcoded; separate
explicit approval required before ANY real run):
  --device cuda --mode paired-epoch
  --source-run /data/hermes-ai/market-trader/experiments/serie1-20261228T085004Z
  --legacy-render-cache .../render-cache/candles+ema50
  --array-cache-dir /data/hermes-ai/market-trader/array-caches-zscore/candles_ema50

Documented, stable exit codes (never exit 0 at a non-completed status):
  0  completed (for paired-epoch: ALL gates passed AND h_acceptance_passed)
  1  technical failure (documented, no retry)
  2  validation / unavailable device / cache missing or REJECTED
  3  stopped at a gate (budget refusal / parity / cap violation)
  4  a cuda run sealed WITHOUT genuine collected GPU evidence
     (perf1g_probe.EXIT_CODE_MISSING_GPU_EVIDENCE propagated by child AND
     supervisor)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

# Make the package importable when invoked as a plain script path.
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from market_trader import perf1h_ab as h  # noqa: E402
from market_trader import performance_probe as probe  # noqa: E402

# Supervisor exit codes mirror market_trader.perf1h_ab (documented, stable):
# EXIT_COMPLETED=0, EXIT_TECHNICAL_FAILURE=1, EXIT_VALIDATION=2,
# EXIT_STOPPED=3, EXIT_CODE_MISSING_GPU_EVIDENCE=4.


def _propagate_exit(status: str, code) -> int:
    """Map a supervised/child result to a stable NON-ZERO exit code for any
    non-completed status (fail-closed: status=failed must NEVER exit 0)."""
    if status == "completed":
        return h.EXIT_COMPLETED if not (isinstance(code, int)
                                         and not isinstance(code, bool)
                                         and code > 0) else code
    if status == "aborted":
        return h.EXIT_STOPPED
    if isinstance(code, int) and not isinstance(code, bool) and code > 0:
        return code
    return h.EXIT_TECHNICAL_FAILURE


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PERF-1H REAL whole-epoch Legacy-vs-Array A/B harness "
                    "(measurement only; NEVER optimizes; a real run needs "
                    "separate explicit approval of paths/hardware/mode/caps).")
    # Data paths (all REQUIRED; never hardcoded):
    parser.add_argument("--source-run", required=True,
                        help="verified Serie-1 run directory (read-only)")
    parser.add_argument("--legacy-render-cache", required=True,
                        help="PRE-BUILT per-row legacy render-cache directory "
                             "consumed STRICTLY read-only (warm contract); "
                             "missing/incomplete/wrong-source entries ABORT: "
                             "never re-render, never write, never auto-build")
    parser.add_argument("--array-cache-dir", required=True,
                        help="this arm's pre-built array-cache directory "
                             "(open_array_cache + NON-CIRCULAR "
                             "verify_cache_trust); missing/incompatible => "
                             "ABORT, never auto-build, never legacy fallback")
    parser.add_argument("--output-dir", required=True,
                        help="NEW private output directory (must not exist "
                             "or be empty; created 0700)")
    # Mode: MANDATORY, no implicit default run:
    parser.add_argument("--mode", required=True, choices=h.MODES,
                        help="REQUIRED: 'calibrate-only' (stop after the "
                             "calibration+budget report; completed means "
                             "calibration ONLY, NEVER an H acceptance) or "
                             "'paired-epoch' (full epochs ONLY with a "
                             "pre-approved scope+caps and a passing budget "
                             "gate)")
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"),
                        help="explicit and REQUIRED; a cuda request on a "
                             "CUDA-less host SKIPS cleanly (exit 2), never "
                             "silently falls back to CPU")
    parser.add_argument("--cache-state", required=True, choices=("warm",),
                        help="explicit measurement contract: 'warm' binds "
                             "the LEGACY backend to the PRE-BUILT render "
                             "cache (strictly read-only, single-pass "
                             "train-only normalization)")
    # Fixed recipe (contract §1): accepted ONLY with these exact values:
    parser.add_argument("--arm", default=h.FIXED_ARM,
                        help=f"FIXED: {h.FIXED_ARM} (deviations refused)")
    parser.add_argument("--seed", type=int, default=h.FIXED_SEED,
                        help=f"FIXED: {h.FIXED_SEED} (deviations refused)")
    parser.add_argument("--batch-size", type=int, default=h.FIXED_BATCH_SIZE,
                        help=f"FIXED: {h.FIXED_BATCH_SIZE} (deviations "
                             "refused)")
    parser.add_argument("--epochs", type=int, default=h.FIXED_EPOCHS,
                        help=f"FIXED: {h.FIXED_EPOCHS} full epoch per "
                             "backend (no additional epochs)")
    parser.add_argument("--min-history", type=int, default=50,
                        help="shared eligibility threshold (floored by "
                             "max(ema_periods))")
    parser.add_argument("--expected-train-rows", type=int,
                        default=h.KNOWN_COHORT_TRAIN_ROWS,
                        help="runtime cohort recount MUST confirm this; "
                             "deviation => STOP (never silently adapt)")
    parser.add_argument("--expected-validation-rows", type=int,
                        default=h.KNOWN_COHORT_VALIDATION_ROWS,
                        help="runtime cohort recount MUST confirm this; "
                             "deviation => STOP (never silently adapt)")
    # Caps: command-line arguments, fixed BEFORE the run, enforced
    # fail-closed (no unbounded defaults — all REQUIRED):
    parser.add_argument("--max-wall-seconds", required=True, type=float)
    parser.add_argument("--max-rss-mib", required=True, type=float)
    parser.add_argument("--max-vram-mib", required=True, type=float)
    parser.add_argument("--max-output-bytes", required=True, type=int)
    # Internal: marks the supervised measurement CHILD (never user-facing).
    parser.add_argument("--_execute", action="store_true",
                        help=argparse.SUPPRESS)
    return parser


def _cli_to_kwargs(args: argparse.Namespace) -> dict:
    return {
        "source_run": args.source_run,
        "legacy_render_cache": args.legacy_render_cache,
        "array_cache_dir": args.array_cache_dir,
        "output_dir": args.output_dir,
        "mode": args.mode,
        "device": args.device,
        "arm": args.arm,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "min_history": args.min_history,
        "expected_train_rows": args.expected_train_rows,
        "expected_validation_rows": args.expected_validation_rows,
        "max_wall_seconds": args.max_wall_seconds,
        "max_rss_mib": args.max_rss_mib,
        "max_vram_mib": args.max_vram_mib,
        "max_output_bytes": args.max_output_bytes,
    }


def _execute_child(kwargs: dict) -> int:
    """CHILD mode: run the ONE capped, budget-gated A/B in-process and seal
    the versioned report. Exits with the documented code for its status."""
    request = h.validate_ab_request(**kwargs)
    report = h.run_ab(request)
    status = report["status"]
    print(f"[perf1h] status={status} reason={report.get('reason')} "
          f"h_acceptance_passed={report.get('h_acceptance_passed')}")
    return _propagate_exit(status, report.get("exit_code"))


def _write_abort_report(output_dir: str, supervision: dict,
                        request_kwargs: dict, *, telemetry=None,
                        progress=None,
                        telemetry_findings=None) -> None:
    """Document a supervisor abort even when the child died before sealing
    its own report (§H-M2). LINKS the LAST DURABLE progress markers and the
    memory trace/maxima into the report; never fabricates measurements:
    timings stay null, an EXISTING child-sealed partial report is NEVER
    overwritten, completed phases are reported SEPARATELY from the UNKNOWN
    remainder, missing/broken markers stay 'unknown', and the observation
    interval + possible lag are stated WITHOUT claiming an exact peak cause.
    A supervisor abort is NEVER a misleading success and NEVER an H
    acceptance. §H-MR1/MR2: the report is built from the LAST ALREADY
    PERSISTED progress + memory snapshot; the snapshot's age/sequence and
    the CURRENT cap reason may be logged AFTER the kill, but NO fresh
    measurement is ever claimed for the dead/capture-blocked child, and any
    additional mandatory-telemetry findings are reported ADDITIONALLY —
    they never overwrite the primary (cap) abort reason."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(out, 0o700)
    except OSError:
        pass
    report_path = out / h.REPORT_FILE
    if report_path.exists():
        return  # the child sealed its own report; keep it untouched
    tel = telemetry if isinstance(telemetry, dict) else {}
    prog = progress if isinstance(progress, dict) else {}
    prog_state = prog.get("state", "missing")
    markers_ok = prog_state == "ok"
    latest = (prog.get("latest") or {}) if markers_ok else {}
    last_phase = latest.get("phase") or "unknown"
    last_backend = latest.get("backend") or "unknown"
    completed = (list(prog.get("completed_phases") or [])
                 if markers_ok else [])
    if markers_ok:
        remainder = (
            "unknown — the supervised child was stopped externally; work "
            f"AFTER the last durable marker ({last_phase!r}) may or may not "
            "have been reached and is NOT claimed here. The phases listed "
            "under completed_phases ARE durable evidence; everything beyond "
            "them stays UNKNOWN.")
    else:
        remainder = (
            f"unknown — NO usable durable progress markers survived (state "
            f"{prog_state!r}); NOTHING about the executed work is claimed, "
            "not even partially. Completed-phase evidence: none available.")

    def _num(value):
        return value if isinstance(value, (int, float)) and \
            not isinstance(value, bool) else "unavailable"

    interval = _num(tel.get("status_interval_seconds"))
    rollup = _num(tel.get("rollup_interval_seconds"))
    # §H-MR1: log the LAST PERSISTED snapshot's age/sequence AFTER the kill
    # (plain post-hoc bookkeeping — never a fresh measurement claim).
    last_rec = tel.get("last_record") if isinstance(tel, dict) else None
    snap_age = "unavailable"
    if isinstance(last_rec, dict):
        mono = last_rec.get("t_monotonic")
        if isinstance(mono, (int, float)) and not isinstance(mono, bool):
            snap_age = round(max(time.monotonic() - float(mono), 0.0), 3)
    observation = {
        "status_interval_seconds": interval,
        "rollup_interval_seconds": rollup,
        "memory_trace_file": tel.get("trace_file"),
        "trace_lines_sampled": _num(tel.get("lines")),
        "last_persisted_snapshot_age_seconds_at_report": snap_age,
        "last_persisted_snapshot_note": (
            "age/sequence refer to the LAST ALREADY-PERSISTED memory "
            "snapshot at report time; NO fresh measurement is claimed for "
            "the dead or capture-blocked child, and the last peak-phase "
            "remains at most an observation-interval envelope — never a "
            "proven cause."),
        "max_vm_hwm_kib_observed": _num(tel.get("max_vm_hwm_kib")),
        "max_vm_rss_kib_observed": _num(tel.get("max_vm_rss_kib")),
        "current_vs_high_water_note": (
            "VmRSS = current residency AT the sample time; VmHWM = "
            "high-water mark since child start — they are named SEPARATELY "
            "and never merged. The ENFORCEMENT decision came from the "
            "supervisor's own unchanged VmHWM-based cap poll, NOT from this "
            "diagnosis sampler."),
        "lag_note": (
            "Samples were taken at the stated observation INTERVAL; the "
            "true peak may lie BETWEEN two samples, so only an "
            "interval-bounded envelope is claimable. NO exact peak cause "
            "or peak time is asserted from sampling alone — the last "
            "durable marker bounds the localization, the interval bounds "
            "the uncertainty."),
    }
    report = {
        "format": h.REPORT_FORMAT,
        "package": "PERF-1H",
        "status": "aborted",
        "exit_code": supervision["exit_code"],
        "reason": supervision["reason"],
        "started_utc": supervision["started_utc"],
        "finished_utc": supervision["finished_utc"],
        "mode": request_kwargs.get("mode"),
        "h_acceptance_passed": False,
        "h_acceptance": {"passed": False, "reasons": [
            "supervisor abort: never an H acceptance (§4)"]},
        "supervisor": {"pid": supervision["pid"],
                       "child_killed": supervision["child_killed"],
                       "note": "supervisor stopped ONLY its own child "
                               "process group; no auto-retry"},
        "request": {k: v for k, v in request_kwargs.items()},
        "execution": {
            "phases_completed": [],
            "partially_executed": "unknown — the supervised child was "
                                  "stopped externally; sub-steps may or may "
                                  "not have completed, and this report does "
                                  "NOT claim otherwise",
            "supervisor_abort": True,
            "primary_error": supervision["reason"],
            "note": ("a supervisor abort is never a success: status=aborted "
                     "with a NON-ZERO exit code, and no measurement is "
                     "claimed"),
        },
        "backends": {b: {"completion": "unknown_supervisor_abort"}
                     for b in h.BACKEND_ORDER},
        "parity": None,
        "speedup": None,
        "gpu_evidence": {
            "collected": False,
            "collection_status": "never_attempted_by_this_report",
            "collection_error": None,
            "note": ("the supervisor cannot collect GPU evidence for a dead "
                     "child; collected=false here is a flow consequence of "
                     "the abort, NOT proof of a GPU defect"),
        },
        "resources": {"gpu_measurement": "unavailable",
                      "note": "an aborted/missing GPU measurement is never "
                              "a zero-second success"},
        "abort_diagnostics": {
            "primary_abort_reason": supervision.get("reason"),
            "supervisor_exit_code": supervision.get("exit_code"),
            "mandatory_telemetry_findings": (
                list(telemetry_findings) if telemetry_findings else []),
            "telemetry_findings_note": (
                "ADDITIONAL mandatory-telemetry findings (§H-MR2); they "
                "are NEVER allowed to overwrite the primary abort reason "
                "above (a cap violation stays PRIMARY)."),
            "caps_in_force": {
                "max_rss_mib": request_kwargs.get(
                    "max_rss_mib", "unavailable"),
                "max_wall_seconds": request_kwargs.get(
                    "max_wall_seconds", "unavailable"),
                "max_vram_mib": request_kwargs.get(
                    "max_vram_mib", "unavailable"),
                "max_output_bytes": request_kwargs.get(
                    "max_output_bytes", "unavailable"),
            },
            "observed_value": {
                "sampled_max_vm_hwm_kib": _num(tel.get("max_vm_hwm_kib")),
                "sampled_max_vm_rss_kib": _num(tel.get("max_vm_rss_kib")),
                "note": ("high-water/current observations come from the "
                         "DIAGNOSIS sampler (flushed memory.jsonl); the "
                         "abort itself was decided by the supervisor's "
                         "unchanged enforcement poll"),
            },
            "time_utc": {
                "supervisor_started": supervision.get("started_utc"),
                "supervisor_finished": supervision.get("finished_utc"),
                "last_durable_marker_utc": (latest.get("utc")
                                            if markers_ok else "unknown"),
            },
            "last_observed_phase": last_phase,
            "last_observed_backend": last_backend,
            "progress_marker_state": prog_state,
            "completed_phases": completed,
            "remainder": remainder,
            "observation": observation,
            "no_fabrication": (
                "status=aborted with a NON-ZERO exit code is KEPT; no H "
                "seal, no retroactive GPU/parity/speedup evidence is "
                "invented after an external kill"),
        },
    }
    tmp = report_path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, report_path)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    kwargs = _cli_to_kwargs(args)
    try:
        request = h.validate_ab_request(**kwargs)
    except (probe.ProbeError, TypeError) as exc:
        print(f"[perf1h] request rejected: {exc}", file=sys.stderr)
        return h.EXIT_VALIDATION
    # Fail LOUDLY here (supervisor side) on a missing/invalid device or an
    # unavailable GPU BEFORE spending any child process: a cuda request on
    # a CUDA-less host SKIPS cleanly (exit 2); never a silent CPU fallback.
    try:
        h.resolve_device(request.device)
    except probe.ProbeError as exc:
        print(f"[perf1h] SKIPPED: device unavailable — {exc}",
              file=sys.stderr)
        return h.EXIT_VALIDATION

    if args._execute:
        return _execute_child(kwargs)

    # SUPERVISOR mode: hard wall limit + RSS cap, captured child PID, own
    # children only, documented abort, no auto-retries. §H-MR1/MR2: the
    # memory sampler is MANDATORY diagnosis telemetry for this harness —
    # it is registered as a behaviour-neutral supervisor observer with
    # ``observer_required=True`` (kill priority: NO blocking diagnostic
    # work between a detected violation and the SIGKILL of the OWN child;
    # a telemetry fault aborts the OWN running job fail closed). It NEVER
    # replaces, relaxes or blocks the hard caps above/below. Its trace is
    # STAGED OUTSIDE the NEW-and-empty-guarded run dir (the child would
    # reject a non-empty dir at startup) and RELOCATED into it afterwards
    # with BOUNDED finalization (no unbounded waiting on the I/O lock).
    output_dir = Path(request.output_dir)
    if output_dir.exists() and (not output_dir.is_dir()
                                or any(output_dir.iterdir())):
        print(f"[perf1h] output dir must be NEW and empty: {output_dir}",
              file=sys.stderr)
        return h.EXIT_VALIDATION
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(output_dir, 0o700)
    except OSError:
        pass
    child_argv = [sys.executable, str(Path(__file__).resolve()),
                  "--source-run", request.source_run,
                  "--legacy-render-cache", request.legacy_render_cache,
                  "--array-cache-dir", request.array_cache_dir,
                  "--output-dir", request.output_dir,
                  "--mode", request.mode,
                  "--device", request.device,
                  "--cache-state", "warm",
                  "--arm", request.arm,
                  "--seed", str(request.seed),
                  "--batch-size", str(request.batch_size),
                  "--epochs", str(request.epochs),
                  "--min-history", str(request.min_history),
                  "--expected-train-rows", str(request.expected_train_rows),
                  "--expected-validation-rows",
                  str(request.expected_validation_rows),
                  "--max-wall-seconds", str(request.max_wall_seconds),
                  "--max-rss-mib", str(request.max_rss_mib),
                  "--max-vram-mib", str(request.max_vram_mib),
                  "--max-output-bytes", str(request.max_output_bytes),
                  "--_execute"]
    # ---- §H-MR2: MANDATORY telemetry init — FAIL CLOSED --------------
    # A failed sampler/staging initialization means a NON-ZERO exit and
    # NO child start; it is NEVER a best-effort warning-and-continue,
    # because the commissioned diagnosis evidence would be lost.
    sampler = None
    stage_dir = None
    try:
        stage_dir = Path(tempfile.mkdtemp(
            prefix=f".{output_dir.name}.memtrace-",
            dir=str(output_dir.parent)))
        sampler = h.MemoryTelemetrySampler(
            stage_dir, progress_dir=str(output_dir),
            budget_bytes=h.telemetry_sub_budget(request.max_output_bytes))
    except Exception as exc:
        if stage_dir is not None:
            try:
                stage_dir.rmdir()
            except OSError:
                pass
        print(f"[perf1h] FAILED: mandatory memory telemetry unavailable "
              f"({type(exc).__name__}: {exc}); refusing to start the "
              "measurement child — the H diagnosis is fail closed "
              "(§H-MR2); caps and recipes unchanged", file=sys.stderr)
        return h.EXIT_TECHNICAL_FAILURE
    supervision = probe.supervise(
        child_argv,
        max_wall_seconds=request.max_wall_seconds,
        max_rss_mib=request.max_rss_mib,
        poll_interval=0.25,
        observer=sampler,
        observer_required=True,
    )
    print(f"[perf1h] supervisor: status={supervision['status']} "
          f"child_pid={supervision['pid']} exit={supervision['exit_code']} "
          f"reason={supervision['reason']}")
    # ---- BOUNDED telemetry finalization (§H-MR1) ----------------------
    # End the sampler WITH the job, move the flushed evidence into the run
    # dir (never overwriting anything already there), and take a summary.
    # Every step is bounded: after an expired join-timeout we NEVER wait
    # unboundedly on the same I/O lock — a busy lock yields an honest
    # partial view plus a visible capture-gap finding. No NEW background
    # jobs are created; already-obtained records are never deleted.
    telemetry_findings = []
    if supervision.get("telemetry_failure"):
        telemetry_findings.append(str(supervision["telemetry_failure"]))
    relocation = None
    try:
        relocation = sampler.relocate_trace(output_dir)
    except Exception as exc:
        relocation = {"moved": False, "staged": str(sampler.trace_path),
                      "error": f"{type(exc).__name__}: {exc}"}
    if relocation.get("error"):
        telemetry_findings.append(
            f"memory-trace relocation failed: {relocation['error']} "
            f"(staged copy kept at {relocation.get('staged')})")
    telemetry_summary = sampler.summary()
    if telemetry_summary.get("cleanup_disrupted"):
        telemetry_findings.append(
            "sampler cleanup was DISRUPTED: the sampler I/O lock stayed "
            "busy past the bounded finalization timeout — a capture gap, "
            "reported honestly, never hidden")
    for err in telemetry_summary.get("errors") or []:
        telemetry_findings.append(str(err))
    post_poll = sampler.poll_failure()
    if post_poll:
        telemetry_findings.append(str(post_poll))
    progress_snapshot = h.read_progress_snapshot(output_dir)
    if stage_dir is not None:
        try:
            stage_dir.rmdir()
        except OSError:
            pass
    if supervision["status"] != "completed":
        # The PRIMARY abort reason (e.g. a cap violation) stays primary;
        # mandatory-telemetry findings are appended ADDITIONALLY.
        _write_abort_report(request.output_dir, supervision, kwargs,
                            telemetry=telemetry_summary,
                            progress=progress_snapshot,
                            telemetry_findings=telemetry_findings)
        # Propagate the child's documented NON-ZERO code (e.g. 4 for
        # missing GPU evidence); fail-closed: never exit 0 unless the
        # supervision itself completed.
        return _propagate_exit(supervision["status"],
                               supervision["exit_code"])
    # ---- §H-MR2 FINAL RE-CHECK ----------------------------------------
    # Child-exit 0 alone is NOT enough: after the child exit AND after
    # telemetry finalization the mandatory diagnosis is re-checked. A
    # write/sub-budget/finalization fault recognized only here must NOT
    # leave a green H report. The child-sealed report and all obtained
    # evidence are PRESERVED (never overwritten/deleted); the supervisor
    # diagnosis failure is secured SEPARATELY with a stable NON-ZERO
    # exit, diagnosis_complete=false and h_acceptance_passed=false.
    if telemetry_findings:
        verdict_path = output_dir / "perf1h_supervisor_verdict.json"
        verdict = {
            "format": "market-trader.serie1-perf1h-supervisor-verdict.v1",
            "package": "PERF-1H",
            "status": "failed",
            "diagnosis_complete": False,
            "h_acceptance_passed": False,
            "exit_code": h.EXIT_TECHNICAL_FAILURE,
            "reason": ("mandatory diagnosis telemetry failed at/after "
                       "finalization (§H-MR2): " + "; ".join(
                           telemetry_findings)),
            "findings": telemetry_findings,
            "child_sealed_report_preserved": True,
            "note": ("the supervised child exited 0 and its own report is "
                     "kept UNTOUCHED, but the JOB-level H success seal is "
                     "REFUSED: the mandated memory-telemetry evidence is "
                     "incomplete. No retry, no fabrication."),
            "finished_utc": probe._utc_now(),
        }
        tmp = verdict_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n",
                       encoding="utf-8")
        os.replace(tmp, verdict_path)
        print(f"[perf1h] FAILED: mandatory diagnosis incomplete after a "
              f"completed child exit — H success seal REFUSED (§H-MR2): "
              + "; ".join(telemetry_findings), file=sys.stderr)
        return h.EXIT_TECHNICAL_FAILURE
    return h.EXIT_COMPLETED


if __name__ == "__main__":
    sys.exit(main())
