"""Shared synthetic AP9.4 fixtures: rich verified run artifacts, never real research data.

Every artifact here is hand-built JSON inside a temporary registry and is verified
through the production registry/queue validators; no loader, fit or network access
is involved. Settlement helpers reuse the production queue/registry lifecycle
functions (the same calls the supervised worker/controller make), only with a
synthetic executor instead of a research pipeline.
"""
from hashlib import sha256
import json
from pathlib import Path


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data):
    return "sha256:" + sha256(data).hexdigest()


BASE_SIGNATURE = {
    "source_sha256": "sha256:" + "a" * 64,
    "costs": {"spread": "2.0"},
    "splits": {
        "train_start": "2023-01-01T00:00:00+00:00",
        "validation_start": "2024-01-01T00:00:00+00:00",
        "test_start": "2025-01-01T00:00:00+00:00",
        "test_end": "2026-01-01T00:00:00+00:00",
    },
    "runtime": {"code_id": "fixture-code"},
}

INCOMPATIBLE_SIGNATURE = {**BASE_SIGNATURE, "costs": {"spread": "3.0"}}

EPOCHS = (("0.50", "0.42"), ("0.31", "0.28"), ("0.22", "0.25"))

ACCOUNTS = (
    ("2024-01-15T00:00:00+00:00", "1000"),
    ("2024-02-15T00:00:00+00:00", "1012"),
    ("2024-03-15T00:00:00+00:00", "995"),
    ("2024-05-15T00:00:00+00:00", "1030"),
    ("2024-07-15T00:00:00+00:00", "1021"),
    ("2024-09-15T00:00:00+00:00", "1044"),
)

MONTHS = [
    {"month": f"2024-{month:02d}", "trade_count": month % 3, "net_points": str(month),
     "reference_points": str(month * 2), "modeled_cost_points": str(month)}
    for month in range(1, 13)
]

PREDICTION_COUNT = 20


def predictions():
    return [{"at": f"2024-01-{day:02d}T00:00:00+00:00",
             "predicted": f"{(10 + index) / 1000:.4f}",
             "actual": f"{(20 + index) / 1000:.4f}"}
            for index, day in enumerate(range(1, PREDICTION_COUNT + 1))]


def expected_example_indices(count, limit):
    """Evenly spaced chronological picks; mirrored independently by the tests."""
    if count <= limit:
        return list(range(count))
    return sorted({round(index * (count - 1) / (limit - 1)) for index in range(limit)})


def rich_payload(**changes):
    """Valid v3 MLP experiment config payload, mirroring the approved-parent shape."""
    from market_trader.experiment_config import ExperimentConfig, experiment_config_payload
    payload = experiment_config_payload(ExperimentConfig(
        2, '<img src=x onerror=alert(1)> & "Referenz"', "private hypothesis", 0,
        Path("/nonexistent/must-not-read.csv"), "sha256:" + "0" * 64, model_kind="mlp"))
    payload["version"] = 3
    payload["model"]["max_epochs"] = 20
    payload.update(changes)
    return payload


def variant_payload(**model_changes):
    base = rich_payload()
    base["model"].update(model_changes)
    return base


def _trading_entry(net_points, trade_count):
    return {"trade_count": trade_count, "net_points": net_points,
            "modeled_cost_points": "1.5", "max_drawdown_points": "2.5",
            "win_fraction": "0.5", "months": [dict(month) for month in MONTHS]}


def rich_summary(signature):
    return {
        "format": "market-trader.ap2-summary.v1",
        "runtime": {"code_id": "fixture-code", "python": "fixture-python", "dependencies": {}},
        "training_rows": 120, "validation_rows": 40, "test_metrics_computed": False,
        "model_report_id": "fixture-model-rich", "training_data_id": "sha256:" + "b" * 64,
        "validation_dataset_id": "fixture-validation",
        "comparison_signature": signature,
        "training": {"first_decision_at": "2023-06-01T00:00:00+00:00",
                     "last_target_available_at": "2023-12-01T00:00:00+00:00", "epochs": 3},
        "validation_forecast": {
            "mlp": {"mae": "0.0123", "rmse": "0.0234"},
            "ridge": {"mae": "0.02", "rmse": "0.03"},
            "zero": {"mae": "0.05", "rmse": "0.06"},
            "row_count": 42,
            "first_decision_at": "2024-01-02T00:00:00+00:00",
            "last_decision_at": "2024-12-20T00:00:00+00:00",
        },
        "trading": {"mlp": _trading_entry("12.5", 4), "ridge": _trading_entry("-3.25", 2),
                    "sma_timed": _trading_entry("0.0", 0)},
    }


def backtest_report():
    return {"format": "market-trader.backtest.v1", "strategy": {"name": "fixture"},
            "execution": {"initial_capital": "1000"},
            "accounts": [{"at": at, "equity": equity} for at, equity in ACCOUNTS]}


def training_history():
    return {"format": "market-trader.mlp-training-history.v1",
            "model_report_id": "fixture-model-rich", "training_data_id": "sha256:" + "b" * 64,
            "epoch_history": [{"epoch": index + 1, "training_mse": train, "validation_mse": validation}
                              for index, (train, validation) in enumerate(EPOCHS)],
            "best_epoch": 2, "stopping_reason": "patience"}


def rich_executor(signature=BASE_SIGNATURE, with_predictions=True, prediction_points=None, equity_multiplier=1):
    """Synthetic executor publishing a complete, checksum-verified artifact directory."""
    def execute(output):
        assert not output.exists(), "registry must leave artifact creation to executor"
        output.mkdir()
        report = backtest_report()
        from decimal import Decimal
        for row in report['accounts']:
            row['equity'] = str(Decimal('1000') + (Decimal(row['equity']) - Decimal('1000')) * equity_multiplier)
        files = {"summary.json": rich_summary(signature), "model.json": {"synthetic": True},
                 "mlp-backtest.json": report,
                 "training-history.json": training_history()}
        if with_predictions:
            points = predictions() if prediction_points is None else prediction_points
            files["validation-predictions.json"] = points
        for name, value in files.items():
            (output / name).write_bytes(encode(value))
        manifest = {"status": "complete",
                    "artifacts": {name: digest((output / name).read_bytes()) for name in files}}
        (output / "manifest.json").write_bytes(encode(manifest))
        return files["summary.json"]
    return execute


def register_rich_run(root, payload=None, signature=BASE_SIGNATURE, parent_id=None, **executor_options):
    from market_trader.experiment_registry import register_run
    return register_run(Path(root), rich_payload() if payload is None else payload,
                        executor=rich_executor(signature, **executor_options), parent_id=parent_id)


def expected_equity_drawdown():
    """Independently recompute the projected curves from the stored fixture accounts."""
    from decimal import Decimal
    initial = Decimal("1000")
    equity, drawdown, peak = [], [], initial
    for at, value in ACCOUNTS:
        amount = Decimal(value)
        peak = max(peak, amount)
        equity.append([at, str(amount - initial)])
        drawdown.append([at, str(amount - peak)])
    return equity, drawdown


def submit_controlled_job(control, payload, parent_run_id, key):
    """Enqueue through the production queue primitive and bind a production-shaped intent row."""
    import time
    from market_trader import experiment_jobs as jobs
    from market_trader.control_jobs import BUDGET
    record = jobs.submit_job(control.queue, control.runs, payload, parent_id=parent_run_id,
                             budget=BUDGET, metadata={"submission_key": key},
                             admission=lambda records: None,
                             on_allocated=lambda directory: None)
    with control.store.connect() as db:
        db.execute("INSERT INTO intents(key,payload,created,day,state,job_id,config_sha256,parent_id,draft_id)"
                   " VALUES (?,?,?,?,?,?,?,?,?)",
                   (key, "{}", time.time(), "2026-12-20", "queued", record["job_id"],
                    record["config_sha256"], parent_run_id, None))
    return record


def _harden_private_modes(directory):
    """Mirror the production service posture (UMask=0077): dirs 0700, files 0600.

    The synthetic executor runs inside the test process, whose ambient umask may be
    looser than the deployed systemd unit; the work-root capacity gate requires every
    entry to be owner-private, exactly as the real controller/worker leaves it.
    """
    import os
    import stat as statmod
    for parent, dirs, files in os.walk(directory):
        for name in dirs:
            path = Path(parent) / name
            if not path.is_symlink():
                os.chmod(path, 0o700)
        for name in files:
            path = Path(parent) / name
            info = path.lstat()
            if statmod.S_ISREG(info.st_mode):
                os.chmod(path, 0o600)
    if not directory.is_symlink():
        os.chmod(directory, 0o700)


def settle_job_naturally(queue, runs_root, job_id, executor):
    """Native queued->running->completed settlement using the production lifecycle calls.

    Mirrors the supervised worker/controller path (transition, register_run with the
    same on_allocated link hook, _settle_run ownership check, final transition) with a
    synthetic executor; no subprocess and no research pipeline are involved. The run
    payload and parent binding are read from the queued job's own durable snapshots,
    exactly like the production controller does, so identity checks stay meaningful.
    """
    from market_trader import experiment_jobs as jobs
    queue = Path(queue)
    payload = jobs._read(queue / job_id / 'config.json')
    with jobs._lock(queue):
        record = jobs._read_job(queue, job_id, verify_run=False)
        parent_id = record['parent_id']
        jobs._transition(queue, record, 'running')
    jobs.registry_api.register_run(runs_root, payload, executor=executor, parent_id=parent_id,
                                   on_allocated=lambda directory: jobs._link_run(queue, job_id, directory.name))
    _harden_private_modes(Path(runs_root))
    with jobs._lock(queue):
        record = jobs._read_job(queue, job_id)
        settled = jobs._settle_run(record, 'synthetic controller settlement')
        return jobs._transition(queue, record, 'completed' if settled else 'interrupted',
                                None if settled else 'synthetic settlement failed')


def fail_job_naturally(queue, runs_root, job_id):
    """Native settlement of a job whose synthetic executor fails mid-run."""
    from market_trader import experiment_jobs as jobs
    queue = Path(queue)
    payload = jobs._read(queue / job_id / 'config.json')
    with jobs._lock(queue):
        record = jobs._read_job(queue, job_id, verify_run=False)
        jobs._transition(queue, record, 'running')

    def failing(output):
        raise ValueError('synthetic executor failure')

    try:
        jobs.registry_api.register_run(runs_root, payload, executor=failing,
                                       parent_id=record['parent_id'],
                                       on_allocated=lambda directory: jobs._link_run(queue, job_id, directory.name))
    except ValueError:
        pass
    _harden_private_modes(Path(runs_root))
    with jobs._lock(queue):
        record = jobs._read_job(queue, job_id)
        return jobs._transition(queue, record, 'failed', 'synthetic executor failure')


def controlled_environment(tmp_path):
    """Core-level JobControl with a rich synthetic reference inside the work registry.

    The catalog entry documents the approved parent outside the work root; the reference
    run the job binds to is registered through the production registry primitive directly
    in ``control.runs`` (the HTTP slice exercises the real bounded _copy_parent import).
    No loader, fit or network access is involved.
    """
    from market_trader.control_drafts import DraftStore
    from market_trader.control_jobs import JobControl
    parents = Path(tmp_path) / 'parents'
    parents.mkdir(mode=0o700)
    record = register_rich_run(parents)
    entry = dict(public_id='synthetic-parent', registry=parents, run_id=record['run_id'],
                 config_sha256=record['config_sha256'], manifest_sha256=record['manifest_sha256'])
    state = Path(tmp_path) / 'state'
    state.mkdir(mode=0o700)
    work = Path(tmp_path) / 'work'
    work.mkdir(mode=0o700)
    control = JobControl(DraftStore(state), work, [entry], {})
    # Mirror the verified work-copy identity without importing the optional
    # Flask adapter into Core tests: catalog and copied reference keep one run id.
    import shutil
    shutil.copytree(parents / record['run_id'], control.runs / record['run_id'])
    _harden_private_modes(control.runs)
    work_reference = record
    work_entry = dict(entry, registry=control.runs, run_id=work_reference['run_id'],
                      config_sha256=work_reference['config_sha256'],
                      manifest_sha256=work_reference['manifest_sha256'])
    return control, work_entry


def oversized_prediction_points(count):
    """Chronologically labelled points used to exercise the example-count cap."""
    return [{"at": f"2024-{(index % 12) + 1:02d}-{(index % 28) + 1:02d}T00:00:00+00:00",
             "predicted": f"{(10 + index) / 1000:.4f}", "actual": f"{(20 + index) / 1000:.4f}"}
            for index in range(count)]
