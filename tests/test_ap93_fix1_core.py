"""AP9.3 fix cycle 1 (Core): controller lock waits, supervision, call counts."""
import ast
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest
from market_trader import experiment_jobs as jobs
from tests.test_ap93_queue_extensions import payload

REAL_POPEN = subprocess.Popen


def sleeper(monkeypatch, seconds, children, on_start=None):
    """Launch a real but trivial child instead of the training worker."""
    def start(command, **kwargs):
        child = REAL_POPEN([sys.executable, '-c', f'import time; time.sleep({seconds})'], **kwargs)
        children.append(child)
        if on_start is not None:
            on_start()
        return child
    monkeypatch.setattr(jobs.subprocess, 'Popen', start)


def host(tmp_path):
    return jobs._root(tmp_path / 'host', create=True)


def hold_lock(queue, seconds):
    held, done = threading.Event(), threading.Event()
    def holder():
        with jobs._lock(queue):
            held.set()
            time.sleep(seconds)
        done.set()
    thread = threading.Thread(target=holder)
    return thread, held, done


def test_http_side_queue_lock_held_over_one_second_does_not_kill_running_job(tmp_path, monkeypatch):
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    thread, held, done = hold_lock(queue, 1.4)
    children = []
    sleeper(monkeypatch, 2.2, children, on_start=thread.start)
    result = jobs.work_jobs(queue, total_seconds=30, host_lease_root=host(tmp_path))
    thread.join(5)
    assert held.is_set() and done.is_set()
    assert result['processed'] == 1
    # Natural exit of the unrelated child; never an interrupted/killed controller.
    assert result['jobs'][0]['status'] == 'failed' and result['jobs'][0]['error'] is None
    assert children[0].returncode == 0
    assert jobs._read_job(queue, job['job_id'], verify_run=False)['status'] == 'failed'


def test_poll_failure_stops_reaps_child_and_settles_record(tmp_path, monkeypatch):
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    children = []
    sleeper(monkeypatch, 30, children)
    def broken(*args, **kwargs):
        raise RuntimeError('boom /private/secret/path')
    monkeypatch.setattr(jobs, 'read_job', broken)
    with pytest.raises(ValueError, match='supervision') as caught:
        jobs.work_jobs(queue, total_seconds=30, host_lease_root=host(tmp_path))
    assert '/private' not in str(caught.value)
    assert children[0].returncode is not None  # stopped AND reaped
    record = jobs._read_job(queue, job['job_id'], verify_run=False)
    assert record['status'] == 'failed' and record['finished_at'] is not None
    assert '/private' not in json.dumps(record)


def test_before_execution_is_called_once_per_iteration_not_per_history_entry(tmp_path, monkeypatch):
    queue = jobs._root(tmp_path / 'queue', create=True)
    history = [dict(job_id='job-%032x' % index, status='completed') for index in range(1000)]
    monkeypatch.setattr(jobs, '_list', lambda directory: history)
    calls = []
    result = jobs.work_jobs(queue, total_seconds=5, host_lease_root=host(tmp_path),
                            before_execution=lambda: calls.append(1))
    assert result['processed'] == 0
    assert len(calls) == 2  # startup recovery + one drain iteration


def test_link_run_waits_past_one_second_for_http_lock_holder(tmp_path):
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    record = jobs._read_job(queue, job['job_id'], verify_run=False)
    jobs._transition(queue, record, 'running')
    thread, held, done = hold_lock(queue, 1.3)
    thread.start()
    assert held.wait(5)
    with pytest.raises((ValueError, OSError)) as caught:  # absent synthetic run dir, not lock timeout
        jobs._link_run(queue, job['job_id'], 'run-' + '1' * 32)
    thread.join(5)
    assert not isinstance(caught.value, jobs.QueueBusy), 'controller/worker link path must not time out'
    assert isinstance(caught.value, FileNotFoundError)


def test_read_job_accepts_controller_wait_but_http_default_stays_finite(tmp_path):
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    thread, held, done = hold_lock(queue, 1.3)
    thread.start()
    assert held.wait(5)
    assert jobs.read_job(queue, job['job_id'], lock_timeout=None)['job_id'] == job['job_id']
    thread.join(5)
    with jobs._lock(queue):
        with pytest.raises(jobs.QueueBusy):
            jobs.read_job(queue, job['job_id'])


def test_worker_read_and_link_paths_use_unbounded_controller_wait():
    source = (Path(__file__).resolve().parents[1] / 'src/market_trader/experiment_job_worker.py').read_text()
    tree = ast.parse(source)
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'read_job':
            found['read_job'] = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
    assert found['read_job'] == {'lock_timeout': None}
    assert '_link_run(queue, args.job_id, directory.name)' in source


def test_controller_main_sanitizes_draft_errors(tmp_path, monkeypatch, capsys):
    from market_trader import control_worker
    from market_trader.control_drafts import DraftError
    config = tmp_path / 'approval.json'
    jobs._write(config, {'approved': True})
    def failing(configuration):
        raise DraftError(409, 'submission_unresolved', '/private/secret/path traceback detail')
    monkeypatch.setattr(control_worker, 'run_once', failing)
    assert control_worker.main(['--approval-config', str(config)]) == 1
    captured = capsys.readouterr()
    assert captured.err == 'Worker not started or unresolved; explicit review required.\n'
    assert captured.out == '' and '/private' not in captured.err
