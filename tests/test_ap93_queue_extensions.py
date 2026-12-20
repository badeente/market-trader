"""AP9 admission bridge regressions, entirely synthetic, no training."""
import os
import time
from pathlib import Path

import pytest
from market_trader import experiment_jobs as jobs
from market_trader.experiment_config import ExperimentConfig, experiment_config_payload


def payload(tmp_path):
    return experiment_config_payload(ExperimentConfig(
        1, 'synthetic', 'invalid source', 0, tmp_path / 'absent.csv', 'sha256:' + '0' * 64))


def test_allocation_callback_is_before_publication_inside_admission(tmp_path):
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    observed = []
    def admit(records):
        observed.append(('admit', len(records)))
    def allocated(directory):
        assert directory.is_dir()
        assert not (directory / 'config.json').exists()
        assert not (directory / 'job.json').exists()
        observed.append(('allocated', directory.name))
    record = jobs.submit_job(queue, runs, payload(tmp_path), admission=admit, on_allocated=allocated)
    assert observed == [('admit', 0), ('allocated', record['job_id'])]
    assert jobs.read_job(queue, record['job_id']) == record


def test_callback_failure_preserves_partial_directory_and_never_queues(tmp_path):
    queue = tmp_path / 'queue'
    def interrupted(directory):
        raise RuntimeError('crash at durable mapping')
    with pytest.raises(RuntimeError):
        jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path), on_allocated=interrupted)
    allocated = list(queue.glob('job-*'))
    assert len(allocated) == 1 and not (allocated[0] / 'job.json').exists()


def test_metadata_read_does_not_verify_completed_artifacts(tmp_path, monkeypatch):
    queue = tmp_path / 'queue'
    record = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    record.update(status='completed', run_id='run-' + '1' * 32)
    jobs._write(queue / record['job_id'] / 'job.json', record)
    def forbidden(*args, **kwargs):
        raise AssertionError('full artifact verifier called')
    monkeypatch.setattr(jobs.registry_api, 'read_run', forbidden)
    assert jobs.read_job_metadata(queue, record['job_id'])['status'] == 'completed'


def test_queue_lock_has_finite_wait_in_another_process(tmp_path):
    import subprocess
    import sys
    queue = jobs._root(tmp_path / 'queue', create=True)
    with jobs._lock(queue):
        start = time.monotonic()
        result = subprocess.run([sys.executable, '-c',
            'from pathlib import Path; from market_trader.experiment_jobs import _lock; '
            f'\nwith _lock(Path({str(queue)!r}), timeout=0.1): pass'],
            capture_output=True, timeout=3)
        assert result.returncode != 0 and b'queue lock busy' in result.stderr
        assert time.monotonic() - start < 2
