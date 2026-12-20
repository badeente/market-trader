"""Shared managed host lease and fixed finite controller, no real fits."""
import os
from pathlib import Path
import subprocess
import sys
import time
import pytest
from market_trader import experiment_jobs as jobs
from tests.test_ap93_queue_extensions import payload


def test_shared_host_lease_excludes_other_ap5_queue(tmp_path):
    host = jobs._root(tmp_path / 'host', create=True)
    with jobs._lock(host, '.training.lock', nonblocking=True):
        with pytest.raises(ValueError, match='active'):
            jobs.work_jobs(tmp_path / 'different-queue', total_seconds=1, host_lease_root=host)


def test_inherited_host_lease_retained_after_controller_close(tmp_path):
    host = jobs._root(tmp_path / 'host', create=True)
    with jobs._lock(host, '.training.lock', nonblocking=True) as fd:
        child = subprocess.Popen([sys.executable, '-c',
            'import sys,time; from pathlib import Path; from market_trader.experiment_jobs import validate_lease; '
            'validate_lease(int(sys.argv[1]),Path(sys.argv[2])); print("retained",flush=True); time.sleep(2)',
            str(fd), str(host / '.training.lock')], pass_fds=(fd,), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True)
        assert child.stdout.readline() == b'retained\n'
    try:
        with pytest.raises(ValueError, match='active'):
            jobs.work_jobs(tmp_path / 'queue', total_seconds=1, host_lease_root=host)
    finally:
        child.terminate()
        child.communicate(timeout=4)
    assert jobs.work_jobs(tmp_path / 'queue', total_seconds=1, host_lease_root=host)['processed'] == 0


def test_unlocked_or_unrelated_descriptor_is_not_a_lease(tmp_path):
    host = jobs._root(tmp_path / 'host', create=True)
    target = host / '.training.lock'
    fd = os.open(target, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        with pytest.raises(ValueError):
            jobs.validate_lease(fd, target)
    finally:
        os.close(fd)


def test_fixed_controller_requires_separate_approval_and_fixed_runtime(tmp_path):
    from market_trader.control_worker import run_once, scrubbed_environment, TRAINING_PYTHON
    assert TRAINING_PYTHON == '/home/hermes/workspace/.venvs/market-trader-ap3/bin/python'
    environment = scrubbed_environment()
    for key in ('OPENAI_API_KEY', 'GOOGLE_APPLICATION_CREDENTIALS', 'SECRET_KEY', 'PYTHONPATH', 'PYTHONOPTIMIZE'):
        assert key not in environment
    with pytest.raises(ValueError, match='approval'):
        run_once({'approved': False})
    with pytest.raises(ValueError, match='interpreter'):
        run_once({'approved': True})
