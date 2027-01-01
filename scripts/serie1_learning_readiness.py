"""LEARN-1 explicit stage CLI + bounded supervision
(scripts/serie1_learning_readiness.py, CNN_LEARNING_READINESS_PLAN.md).

ONE explicit stage per invocation — ``--stage input|tiny-fit|curves``.
There is NO implicit 'all', NO auto-follow between stages, NO silent CPU
fallback and NO auto-retries. A missing source, an unsupported mode (incl.
cuda without a GPU) or invalid caps FAILS BEFORE any fit work begins.

Public contract (all required):
  --stage {input,tiny-fit,curves}
  --source-run DIR          verified Serie-1 source run directory
  --array-cache-dir DIR     built array cache directory (opened read-only,
                            trust-verified; never rebuilt automatically)
  --output-dir DIR          NEW private output directory for this stage
  --device {cpu,cuda}       cuda WITHOUT a GPU fails closed (no fallback)
  --seed 0                  the LEARN-1 contract pins seed 0
  --max-wall-seconds F      hard wall cap for the supervised child
  --max-rss-mib F           hard RSS cap for the supervised child
  --max-vram-mib F          VRAM cap for the OWN-process torch GPU
                            allocator (installed by the child stage body
                            BEFORE any model/tensor allocation via
                            torch.cuda.set_per_process_memory_fraction +
                            own-counter boundary checks; fail-closed when
                            not installable on cuda; honest N/A on cpu —
                            never a measured zero, never total physical
                            VRAM)
  --max-output-bytes N      total output budget (partial evidence kept)
  [--prior-evidence-dir D]  optional, repeatable: directories searched for
                            FINAL PARENT-COMPLETION proofs
                            (learning_readiness.parent_final.json) of
                            COMPLETED LEARN-1A/1B stages (curves gate;
                            child-only/partial/lookalike reports never
                            count). Without BOTH proofs the curves stage
                            refuses BEFORE any source load/cache open/fit

Supervision model: the public entry validates EVERYTHING first (before the
output directory is even created), then spawns ONE supervised child (this
same script in ``--_internal-worker`` mode) in its OWN process group via
``performance_probe.supervise`` (hard wall limit + RSS cap; on overrun ONLY
the supervisor's own child group is stopped, the abort is documented, no
auto-retry). The child runs the stage body in-process, persists bounded
incremental evidence (``learning_readiness.partial.json``) during the run,
and the parent supervises/seals the FINAL report: LEARN-1R3 writes a
versioned parent-completion report (``learning_readiness.parent_final.json``)
ATOMICALLY, reads it back and verifies it against the returned completion —
a mandatory persistence failure is a NON-ZERO exit that takes precedence
over any worker ``completed``. The child's own report stays on disk as an
EXPLICITLY preliminary measurement. Technical error / cap abort =>
NON-ZERO exit + partial evidence, NEVER a success seal. A fully-measured
NEGATIVE learning finding may exit 0 but never auto-unlocks the EMA
ablation (``ema_ablation_auto_unlock`` is hard-forced False everywhere).

Usage (ap3 torch venv):
  PYTHONPATH=src <ap3>/bin/python scripts/serie1_learning_readiness.py \
      --stage input --source-run ... --array-cache-dir ... --output-dir ... \
      --device cpu --seed 0 --max-wall-seconds 900 --max-rss-mib 6144 \
      --max-vram-mib 4096 --max-output-bytes 268435456

NOTE: the REAL diagnosis stages with their budgets are SEPARATELY approved
later; this runner only wires the explicitly commissioned stage bodies.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

STAGES = ("input", "tiny-fit", "curves")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="serie1_learning_readiness.py",
        description="LEARN-1 bounded learning-readiness stages (explicit, "
                    "one stage per invocation; no implicit 'all', no "
                    "auto-follow, no silent CPU fallback, no auto-retries)")
    ap.add_argument("--stage", required=True, choices=STAGES,
                    help="explicit stage to run (exactly ONE; 'all' is "
                         "rejected)")
    ap.add_argument("--source-run", required=True,
                    help="verified Serie-1 source run directory")
    ap.add_argument("--array-cache-dir", required=True,
                    help="built array cache directory (read-only; never "
                         "rebuilt automatically)")
    ap.add_argument("--output-dir", required=True,
                    help="NEW private output directory for this stage")
    ap.add_argument("--device", required=True, choices=("cpu", "cuda"),
                    help="training/measurement device (cuda without a GPU "
                         "fails closed — no silent CPU fallback)")
    ap.add_argument("--seed", required=True, type=int,
                    help="model seed (the LEARN-1 contract pins seed 0)")
    ap.add_argument("--max-wall-seconds", required=True, type=float,
                    help="hard wall-clock cap for the supervised child")
    ap.add_argument("--max-rss-mib", required=True, type=float,
                    help="hard RSS cap for the supervised child")
    ap.add_argument("--max-vram-mib", required=True, type=float,
                    help="VRAM cap for the OWN-process torch GPU allocator "
                         "(installed before allocations on cuda, fail-closed "
                         "when not installable; honest N/A on cpu)")
    ap.add_argument("--max-output-bytes", required=True, type=int,
                    help="total output budget in bytes (partial evidence "
                         "is kept on abort)")
    ap.add_argument("--prior-evidence-dir", action="append", default=[],
                    metavar="DIR",
                    help="optional repeatable: directory searched for "
                         "COMPLETED LEARN-1A/1B reports (curves gate); "
                         "without evidence the curves stage refuses "
                         "BEFORE any fit")
    ap.add_argument("--_internal-worker", action="store_true",
                    help=argparse.SUPPRESS)  # supervisor-spawned child only
    return ap


def _validate_positive_finite(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise SystemExit(f"{name}: expected a positive finite number, got "
                         f"{value!r}")
    if not (number == number) or number in (float("inf"), float("-inf")) \
            or number <= 0:
        raise SystemExit(f"{name}: expected a positive finite number, got "
                         f"{value!r}")
    return number


def validate_request(args) -> None:
    """Fail-closed validation of EVERY argument BEFORE any work, any child
    spawn and even the output directory is created."""
    if args.stage not in STAGES:
        raise SystemExit(f"--stage {args.stage!r}: explicit stage required "
                         f"(no implicit 'all')")
    if args.seed != 0:
        raise SystemExit(f"--seed {args.seed}: the LEARN-1 contract pins "
                         f"seed 0 (no seed variation in this harness)")
    _validate_positive_finite(args.max_wall_seconds, "--max-wall-seconds")
    _validate_positive_finite(args.max_rss_mib, "--max-rss-mib")
    _validate_positive_finite(args.max_vram_mib, "--max-vram-mib")
    if isinstance(args.max_output_bytes, bool) or \
            not isinstance(args.max_output_bytes, int) or \
            args.max_output_bytes < 1:
        raise SystemExit("--max-output-bytes: expected a positive int")
    # Device support check BEFORE any work: cuda without a GPU fails closed.
    if args.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise SystemExit(
                "--device cuda requested but torch.cuda.is_available() is "
                "False on this host — refusing a silent CPU fallback "
                "(unsupported mode fails BEFORE any fit)")
    source = Path(args.source_run)
    if not source.is_dir():
        raise SystemExit(f"--source-run missing/not a directory: {source} "
                         f"(missing source fails BEFORE any fit)")
    cache = Path(args.array_cache_dir)
    if not cache.is_dir() or not (cache / "manifest.json").is_file():
        raise SystemExit(f"--array-cache-dir missing/incomplete: {cache} "
                         f"(a wrong or missing cache fails BEFORE any fit; "
                         f"it is never rebuilt automatically)")
    if Path(args.output_dir).is_symlink():
        raise SystemExit(f"--output-dir must not be a symlink: "
                         f"{args.output_dir}")


def _dir_bytes(path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                continue
    return total


def _build_parent_final(child_report, result, *, output_dir, max_wall_seconds,
                        max_rss_mib, max_vram_mib, max_output_bytes,
                        output_bytes, source_run, spec_signature, arm, seed,
                        device, supervisor_pid):
    """Build the FINAL, versioned parent-completion report (LEARN-1R3).

    The child report is explicitly a PRELIMINARY measurement: it is embedded
    here as ``child_report`` and never passed off as the final artifact. The
    parent-final carries: configured caps AND observed resource values with
    correct labels (missing measurements are EXPLICITLY missing/N-A — a cap
    is NEVER turned into a fabricated measured peak), own child/process-group
    facts (pid, kill cause, start/end), bounded stdout/stderr evidence,
    identity binding (source/spec/cache/stats) and expected/achieved probe
    coverage from the child measurement.
    """
    child = child_report if isinstance(child_report, dict) else {}
    child_meas = child.get("measurements") or {}
    child_res = child.get("resources") or {}
    completed = (result.get("status") == "completed"
                 and result.get("exit_code") == 0
                 and child.get("execution_status") == "completed"
                 and output_bytes <= (max_output_bytes or float("inf")))
    stage = child.get("stage") if child.get("stage") in ("input", "tiny-fit",
                                                         "curves") \
        else "supervised-child"
    # Observed resources — ONLY what was actually measured/reported by the
    # child; everything else is explicitly missing. NEVER fabricate a peak
    # from a configured cap.
    observed = {
        "output_bytes_captured": output_bytes,
        "vram_limit_record": child_res.get("vram_limit"),
        "vram_observed_snapshot": child_res.get("vram_observed"),
    }
    missing_measurements = [k for k, v in observed.items() if v is None]
    if child.get("resources") in ({}, None):
        missing_measurements.append("child_resources_block")
    # Expected/achieved probe coverage (input stage: geometric probes;
    # tiny-fit stage: fits). Missing => explicitly missing, never invented.
    coverage = child_meas.get("image_probe_coverage")
    if not isinstance(coverage, dict):
        fits = child_meas.get("fits")
        if isinstance(fits, list) and fits:
            coverage = {"kind": "tiny-fit fits",
                        "expected": 3, "achieved": len(fits)}
        else:
            coverage = {"status": "missing",
                        "reason": "no probe-coverage measurement in the "
                                  "child report — explicitly missing, never "
                                  "fabricated"}
    identities = dict(child_meas.get("identities") or {})
    identities["source_run"] = source_run
    identities["spec_signature"] = spec_signature
    # Exit code: the REAL child process outcome governs. A stale/preliminary
    # child report's exit_code can NEVER seal a failed/aborted run as 0.
    if completed:
        exit_code = 0
    elif result.get("status") == "aborted":
        exit_code = lr_EXIT_ABORTED
    elif isinstance(result.get("exit_code"), int) and \
            not isinstance(result.get("exit_code"), bool) and \
            result.get("exit_code") != 0:
        exit_code = int(result["exit_code"])
    else:
        # Child "completed" but without a usable sealed report, or any
        # other technical failure: NON-ZERO, never a success seal.
        exit_code = 2
    final = {
        "format": lr_PARENT_FINAL_FORMAT,
        "parent_final": True,
        "stage": stage,
        "arm": arm,
        "seed": seed,
        "spec_signature": spec_signature,
        "device": device,
        "execution_status": "completed" if completed else (
            "aborted" if result.get("status") == "aborted" else "failed"),
        "status": "completed" if completed else (
            "aborted" if result.get("status") == "aborted" else "failed"),
        "exit_code": exit_code,
        "learning_readiness_passed": (child.get("learning_readiness_passed")
                                      if completed else None),
        "inconclusive": child.get("inconclusive") if completed else None,
        "reason": (child.get("reason") if completed else
                   str(result.get("reason") or
                       "supervised child did not complete")),
        # Hard invariant carried through every sealing path.
        "ema_ablation_auto_unlock": False,
        "caps": {
            "max_wall_seconds": max_wall_seconds,
            "max_rss_mib": max_rss_mib,
            "max_vram_mib": max_vram_mib,
            "max_output_bytes": max_output_bytes,
        },
        "resources": {
            "configured_caps": {
                "max_wall_seconds": max_wall_seconds,
                "max_rss_mib": max_rss_mib,
                "max_vram_mib": max_vram_mib,
                "max_output_bytes": max_output_bytes,
            },
            "observed": observed,
            "missing_measurements": missing_measurements,
            "fabrication_policy": "missing measurements are explicitly "
                                  "missing/N-A; a configured cap is NEVER "
                                  "reported as a measured peak",
        },
        "identities": identities,
        "probe_coverage": coverage,
        "finalization": {
            "supervisor_pid": supervisor_pid,
            "child_pid": result.get("pid"),
            "child_killed": bool(result.get("child_killed")),
            "kill_cause": result.get("reason"),
            "started_utc": result.get("started_utc"),
            "finished_utc": result.get("finished_utc"),
            "work_completed": bool(completed),
            "child_report_state": ("sealed" if completed and child else
                                   ("provisional" if child else "absent")),
            "stdout_evidence": {
                "path": os.path.join(str(output_dir), "worker_transcript.log"),
                "policy": "bounded worker transcript; absence means the "
                          "child produced none (explicitly missing)",
            },
            "auto_retries": 0,
        },
        "child_report": child if child else None,
        "child_report_note": "the embedded child report is a PRELIMINARY "
                             "measurement; THIS parent-final report is the "
                             "authoritative completion artifact",
    }
    return final


# Exit-code/format constants mirrored from market_trader.learning_readiness
# without importing it at module scope (the script is import-light by design;
# the values are pinned here and cross-checked in tests).
lr_EXIT_ABORTED = 3
lr_PARENT_FINAL_FORMAT = "market-trader.learning-readiness.parent-final.v1"


def _vram_enforcement_evidence(child_report, max_vram_mib, device):
    """A-DEVICE-2: derive the parent's VRAM-limiter status ONLY from
    ACTUAL evidence — the child's own sealed resource record. A
    configured method is NOT an installation proof:

    * no cap configured => ``None`` (unchanged semantics);
    * cpu / non-cuda => honest ``not_applicable`` (never a measured zero);
    * cuda WITH a child record whose status is ``installed`` and
      ``enforced`` is True => ``verified_installed`` (evidence-derived);
    * cuda WITHOUT such a record (child died, report absent, record
      missing or not installed) => ``not_verified`` — explicitly the
      configured method only; NO success claim and NO invented precise
      failure phase from the absence.

    Historical parent reports are NEVER rewritten by this function; it
    only shapes FUTURE outputs.
    """
    if max_vram_mib is None:
        return None
    dev = str(device or "")
    if dev and not dev.startswith("cuda"):
        return ("not_applicable: no OWN-process torch GPU allocator on a "
                f"non-cuda device ({dev}); honest N/A — never a measured "
                "zero")
    record = None
    if isinstance(child_report, dict):
        resources = child_report.get("resources")
        if isinstance(resources, dict):
            candidate = resources.get("vram_limit")
            if isinstance(candidate, dict):
                record = candidate
    if record is not None and record.get("status") == "installed" and \
            record.get("enforced") is True:
        return ("verified_installed: the child's own sealed resource record "
                "(child_report.resources.vram_limit) reports "
                "status=installed, enforced=true for device "
                f"{record.get('resolved_device') or record.get('requested_device')}"
                f" at cap {record.get('cap_mib')} MiB; the binding parent "
                "path is resources.observed.vram_limit_record")
    scope = (f"cuda device {dev}" if dev.startswith("cuda")
             else "an unspecified device (none recorded in this supervision "
                  "call)")
    return (f"not_verified: the OWN-process torch GPU allocator limit "
            f"(torch.cuda.set_per_process_memory_fraction + own-counter "
            f"boundary checks) is the CONFIGURED method only for {scope} — "
            "no verified child installation record exists in this report, "
            "so installation is neither claimed nor denied beyond the "
            "recorded evidence; see resources.observed."
            "missing_measurements")


def supervise_stage_command(command, *, output_dir, max_wall_seconds,
                            max_rss_mib, max_vram_mib=None,
                            max_output_bytes=None, poll_interval=0.05,
                            source_run=None, spec_signature=None,
                            arm="candles+ema50", seed=0, device=None):
    """Run ``command`` as ONE supervised child in its OWN process group with
    a hard wall limit and RSS cap (reusing the existing bounded supervisor
    ``performance_probe.supervise`` — its lifecycle fits: only the
    supervisor's OWN child group is stopped on overrun, the abort is
    documented, and there are NO auto-retries). Afterwards the output
    budget is enforced against the captured child output.

    LEARN-1R3: the child's own report is treated EXPLICITLY as a
    preliminary measurement. The FINAL, versioned parent-completion report
    is written ATOMICALLY to ``learning_readiness.parent_final.json`` and
    its on-disk content is READ BACK and verified against the returned
    completion. A mandatory persistence/verification failure yields a
    NON-ZERO exit (never a best-effort swallow) and takes precedence over
    any pre-existing worker ``completed``. Returns ``(final_report,
    exit_code)``.

    Sealing rules: a NON-completed execution (kill/cap/technical failure)
    can NEVER carry a success seal — ``learning_readiness_passed`` stays
    unset and ``ema_ablation_auto_unlock`` is hard-forced False. A fully
    completed child whose own stage report is a measured NEGATIVE finding
    keeps its exit 0 (a finding, not a crash)."""
    from market_trader import learning_readiness as lr
    from market_trader.performance_probe import supervise
    max_wall_seconds = _validate_positive_finite(
        max_wall_seconds, "max_wall_seconds")
    max_rss_mib = _validate_positive_finite(max_rss_mib, "max_rss_mib")
    if max_vram_mib is not None:
        _validate_positive_finite(max_vram_mib, "max_vram_mib")
    if max_output_bytes is not None:
        if isinstance(max_output_bytes, bool) or \
                not isinstance(max_output_bytes, int) or \
                max_output_bytes < 1:
            raise SystemExit("max_output_bytes: expected a positive int")
    result = supervise([str(part) for part in command],
                       max_wall_seconds=max_wall_seconds,
                       max_rss_mib=max_rss_mib,
                       poll_interval=poll_interval)
    output_bytes = _dir_bytes(output_dir) if os.path.isdir(output_dir) else 0
    budget_exceeded = (max_output_bytes is not None
                       and output_bytes > max_output_bytes)
    # Read the child's own sealed stage report IF it produced one — it is a
    # PRELIMINARY measurement, never the final artifact by itself.
    child_report = None
    report_path = Path(output_dir) / "learning_readiness.json"
    if report_path.is_file():
        try:
            body = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(body, dict) and \
                    body.get("format") == lr.REPORT_FORMAT:
                child_report = body
        except (OSError, ValueError):
            child_report = None
    supervision = {
        "child_killed": bool(result.get("child_killed")),
        "pid": result.get("pid"),
        "reason": result.get("reason"),
        "started_utc": result.get("started_utc"),
        "finished_utc": result.get("finished_utc"),
        "wall_cap_seconds": max_wall_seconds,
        "rss_cap_mib": max_rss_mib,
        "vram_cap_mib": max_vram_mib,
        # A-DEVICE-2: evidence-derived limiter status — the configured
        # method is NEVER reported as installed without a real child
        # resource record; cpu stays honest N/A.
        "vram_enforcement": _vram_enforcement_evidence(
            child_report, max_vram_mib, device),
        "output_bytes_captured": output_bytes,
        "output_budget_bytes": max_output_bytes,
        "auto_retries": 0,
    }
    final = _build_parent_final(
        child_report, result, output_dir=output_dir,
        max_wall_seconds=max_wall_seconds, max_rss_mib=max_rss_mib,
        max_vram_mib=max_vram_mib, max_output_bytes=max_output_bytes,
        output_bytes=output_bytes, source_run=source_run,
        spec_signature=spec_signature, arm=arm, seed=seed, device=device,
        supervisor_pid=os.getpid())
    if budget_exceeded:
        final["execution_status"] = "aborted"
        final["exit_code"] = lr.EXIT_CODE_ABORTED
        final["learning_readiness_passed"] = None
        final["reason"] = (f"{final.get('reason')}; output budget exceeded: "
                           f"{output_bytes} bytes > {max_output_bytes} bytes "
                           f"(partial evidence KEPT, no success seal)")
    final["supervision"] = supervision
    # MANDATORY persistence (LEARN-1R3): atomic write + on-disk readback
    # verification. A failure here is a NON-ZERO exit and takes precedence
    # over any pre-existing worker ``completed``.
    final_path = Path(output_dir) / lr.PARENT_FINAL_FILENAME
    try:
        _write_report_atomic(final_path, final)
        readback = json.loads(final_path.read_text(encoding="utf-8"))
        verified = _verify_final_readback(readback, final)
        if not verified:
            raise RuntimeError(
                "parent-final on-disk readback does NOT match the returned "
                "completion (mandatory persistence verification failed)")
        final["finalization_verified"] = {
            "on_disk_readback_matches": True,
            "verified_path": str(final_path),
            "verified_utc": _utc_now_iso(),
        }
        # Re-write WITH the verification marker and verify again so the
        # on-disk content matches the returned completion exactly.
        _write_report_atomic(final_path, final)
        readback2 = json.loads(final_path.read_text(encoding="utf-8"))
        if not _verify_final_readback(readback2, final):
            raise RuntimeError(
                "parent-final re-write readback mismatch after verification "
                "marker injection")
    except (OSError, RuntimeError, ValueError) as exc:
        failed = dict(final)
        failed["execution_status"] = "failed"
        failed["exit_code"] = lr.EXIT_CODE_TECHNICAL
        failed["learning_readiness_passed"] = None
        failed["reason"] = (f"mandatory parent-final persistence failed: "
                            f"{type(exc).__name__}: {exc} — takes precedence "
                            f"over any worker 'completed'")
        try:
            _write_report_atomic(final_path, failed)
        except OSError:
            pass  # the failure exit below is authoritative regardless
        return failed, lr.EXIT_CODE_TECHNICAL
    return final, int(final["exit_code"])


def _write_report_atomic(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True,
                              default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _utc_now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _binding_content_equal(left, right) -> bool:
    """LEARN-1R-S2: TYPE-STRICT deep equality for binding-content comparison.

    * dicts: identical key SETS (key ORDER is presentation, not semantics)
      and pairwise-equal values — a missing key is NEVER equal to a present
      key (not even to a present ``null``);
    * lists: identical length and pairwise-equal items (item order IS
      semantic here);
    * ``bool`` is NEVER equal to an int/float (``True != 1``, ``False != 0``);
    * ``None`` equals nothing else;
    * numbers compare EXACTLY — no blanket float tolerance — and int vs
      float are distinct JSON types (``4096 != 4096.0``);
    * strings compare exactly.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) \
            and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict):
            return False
        if set(left.keys()) != set(right.keys()):
            return False
        return all(_binding_content_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) or isinstance(right, list):
        if not isinstance(left, list) or not isinstance(right, list):
            return False
        if len(left) != len(right):
            return False
        return all(_binding_content_equal(a, b)
                   for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return type(left) is type(right) and left == right
    if type(left) is not type(right):
        return False
    return left == right


def _verify_final_readback(readback, intended) -> bool:
    """LEARN-1R-S2: verify the FULL binding JSON content of the intended
    final report against the actual on-disk readback — NOT a thin header
    whitelist.

    EVERY field of the intended completion is binding content: caps,
    resources (configured caps, observed values/peaks, missing-flags),
    all source/cache/stats/code identities, probe coverage, the embedded
    child measurements, the learning verdict/inconclusive, the terminal
    status and the final-verification fields. NO field is intentionally
    excluded — the writer stamps the payload BEFORE each write, so the
    intended object and the on-disk content must match exactly (the old
    docstring's 'timestamps the writer stamps' exemption was never a real
    divergence: those timestamps are fixed before the write they appear in).

    Comparison rules: key order / whitespace / indentation are presentation
    and ignored; there is NO blanket float tolerance (numbers compare
    exactly, int vs float distinct); missing is never equal to null and
    bool is never equal to int. The intended side is canonicalised through
    the writer's own serialization semantics (``default=str``) so only
    presentation-level conversions — never semantic ones — can differ.
    """
    if not isinstance(readback, dict) or not isinstance(intended, dict):
        return False
    try:
        intended_canonical = json.loads(
            json.dumps(intended, sort_keys=True, default=str))
    except (TypeError, ValueError):
        return False
    return _binding_content_equal(readback, intended_canonical)


def _install_bounded_transcript(output_dir, max_bytes=262144):
    """LEARN-1R3: bounded stdout/stderr evidence for the supervised child.
    The worker tees its own output into ``worker_transcript.log`` (capped;
    once the cap is reached further output is dropped and the truncation is
    recorded IN the log). Best-effort: a transcript failure never masks the
    actual stage decision."""
    try:
        path = Path(output_dir) / "worker_transcript.log"
        path.parent.mkdir(parents=True, exist_ok=True)

        class _Tee:
            def __init__(self, stream, fh):
                self._stream = stream
                self._fh = fh
                self._written = 0
                self._truncated = False

            def write(self, data):
                result = self._stream.write(data)
                try:
                    if self._written < max_bytes:
                        chunk = data[:max_bytes - self._written]
                        self._fh.write(chunk)
                        self._fh.flush()
                        self._written += len(chunk)
                        if len(chunk) < len(data):
                            self._truncated = True
                            self._fh.write(
                                f"\n[transcript truncated at {max_bytes} "
                                f"bytes]\n")
                    elif not self._truncated:
                        self._truncated = True
                        self._fh.write(
                            f"\n[transcript truncated at {max_bytes} "
                            f"bytes]\n")
                except (OSError, ValueError):
                    pass  # transcript is best-effort evidence only
                return result

            def flush(self):
                self._stream.flush()
                try:
                    self._fh.flush()
                except (OSError, ValueError):
                    pass

        fh = open(path, "a", encoding="utf-8", errors="replace")
        sys.stdout = _Tee(sys.__stdout__ or sys.stdout, fh)
        sys.stderr = _Tee(sys.__stderr__ or sys.stderr, fh)
    except (OSError, ValueError):
        pass  # never fatal: the stage decision is authoritative


def _run_worker(args) -> int:
    """INTERNAL child mode: execute exactly ONE stage body in-process with
    the real (separately commissioned) source wiring. Never supervised by
    itself; bounds come from the parent supervisor + stage constants."""
    from market_trader import learning_readiness as lr
    from market_trader.performance_probe import load_source_bundle
    validate_request(args)
    # LEARN-1R3: bounded stdout/stderr evidence for the parent's final
    # report (best-effort; never masks the stage decision).
    _install_bounded_transcript(args.output_dir)

    def source_provider():
        return load_source_bundle(args.source_run, "candles+ema50")

    common = dict(array_cache_dir=args.array_cache_dir,
                  output_dir=args.output_dir, device=args.device,
                  seed=args.seed, max_output_bytes=args.max_output_bytes,
                  # LEARN-1R2: the REAL VRAM limit travels to the stage body
                  # and is installed there BEFORE any model/tensor
                  # allocation (fail-closed; cpu => honest not_applicable).
                  max_vram_mib=args.max_vram_mib)
    try:
        if args.stage == "input":
            report = lr.run_input_stage(source_provider=source_provider,
                                        **common)
        elif args.stage == "tiny-fit":
            report = lr.run_tiny_fit_stage(source_provider=source_provider,
                                           **common)
        else:
            report = lr.run_curves_stage(
                source_run=args.source_run,
                prior_evidence_search_paths=args.prior_evidence_dir,
                on_gate="raise", **common)
    except lr.CapAbortError as exc:
        print(f"[learn1] CAP ABORT (partial evidence kept): {exc}",
              file=sys.stderr)
        return lr.EXIT_CODE_ABORTED
    except lr.LearningReadinessError as exc:
        print(f"[learn1] TECHNICAL/FAIL-CLOSED ERROR: {exc}", file=sys.stderr)
        return lr.EXIT_CODE_TECHNICAL
    except Exception as exc:  # technical error: never a success seal
        print(f"[learn1] UNEXPECTED TECHNICAL ERROR "
              f"({type(exc).__name__}): {exc}", file=sys.stderr)
        return lr.EXIT_CODE_TECHNICAL
    code = lr.report_exit_code(report)
    print(f"[learn1] stage={args.stage} execution_status="
          f"{report.get('execution_status')} passed="
          f"{report.get('learning_readiness_passed')} "
          f"inconclusive={report.get('inconclusive')} exit={code}")
    return code


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    if args._internal_worker:
        return _run_worker(args)
    # Public mode: validate EVERYTHING before any work / dir creation.
    validate_request(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        os.chmod(output_dir, 0o700)
    except OSError:
        pass  # best-effort privacy hardening; never fatal
    command = [sys.executable, str(Path(__file__).resolve()),
               "--stage", args.stage,
               "--source-run", args.source_run,
               "--array-cache-dir", args.array_cache_dir,
               "--output-dir", args.output_dir,
               "--device", args.device,
               "--seed", str(args.seed),
               "--max-wall-seconds", str(args.max_wall_seconds),
               "--max-rss-mib", str(args.max_rss_mib),
               "--max-vram-mib", str(args.max_vram_mib),
               "--max-output-bytes", str(args.max_output_bytes)]
    for evidence_dir in args.prior_evidence_dir:
        command.extend(["--prior-evidence-dir", evidence_dir])
    # The spawned child MUST take the internal worker path, NOT re-enter
    # public mode (which would mkdir(exist_ok=False) on the already-created
    # output dir -> FileExistsError -> fast exit 1 before any stage work).
    command.append("--_internal-worker")
    print(f"[learn1] supervising ONE stage={args.stage!r} child "
          f"(device={args.device}, seed={args.seed}); caps: wall="
          f"{args.max_wall_seconds}s rss={args.max_rss_mib}MiB "
          f"vram={args.max_vram_mib}MiB output={args.max_output_bytes}B")
    # LEARN-1R3/R4: the parent binds the FINAL report to the intended work
    # identities (source run, spec signature, arm, seed, device).
    from market_trader import learning_readiness as _lr_main
    _spec_sig = _lr_main.input_signature(
        _lr_main.validate_spec(_lr_main.ARM_CANDLES_EMA50))
    sealed, exit_code = supervise_stage_command(
        command, output_dir=str(output_dir),
        max_wall_seconds=args.max_wall_seconds,
        max_rss_mib=args.max_rss_mib, max_vram_mib=args.max_vram_mib,
        max_output_bytes=args.max_output_bytes,
        source_run=str(Path(args.source_run).resolve()),
        spec_signature=_spec_sig, arm="candles+ema50", seed=args.seed,
        device=args.device)
    print(f"[learn1] sealed: execution_status="
          f"{sealed.get('execution_status')} exit={exit_code} "
          f"passed={sealed.get('learning_readiness_passed')} "
          f"ema_auto_unlock={sealed.get('ema_ablation_auto_unlock')}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
