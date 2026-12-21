"""Parent-authored AP9.3 validation regressions. Real workers, synthetic FIFO only."""
import json
import os
from pathlib import Path
import pwd
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import pytest
from market_trader import experiment_jobs as jobs
from market_trader import control_worker
from tests.test_ap93_queue_extensions import payload
from tests.test_experiment_jobs import _run_bounded_owner


NATIVE = r'''
import errno, json, os, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from market_trader import experiment_jobs as jobs
from market_trader.experiment_config import ExperimentConfig, experiment_config_payload
root=Path(sys.argv[1]); mode=sys.argv[2]
queue=root/'queue'; runs=root/'runs'; fifo=root/'input.fifo'
os.mkfifo(fifo,0o600)
budget={'wall_seconds':8 if mode in ('brief','cancel','total','shadow') else 3,'cpu_seconds':2,'memory_mib':512}
job=jobs.submit_job(queue,runs,experiment_config_payload(ExperimentConfig(1,'synthetic FIFO','never fits',0,fifo,'sha256:'+'0'*64)),budget=budget)
host=jobs._root(root/'host',create=True)
if mode=='shadow':
    shadow=root/'caller-cwd'; (shadow/'market_trader').mkdir(parents=True)
    (shadow/'market_trader'/'__init__.py').write_text('')
    (shadow/'market_trader'/'experiment_job_worker.py').write_text('from pathlib import Path; Path('+repr(str(root/'shadow-executed'))+').write_text("bad")')
    os.chdir(shadow)
raw=jobs.subprocess.Popen; children=[]
def observe(command,**kwargs):
    assert command[:3]==[sys.executable,'-m','market_trader.experiment_job_worker']
    assert len(kwargs['pass_fds'])==2
    child=raw(command,**kwargs); children.append((child,time.monotonic())); return child
jobs.subprocess.Popen=observe
writer=None
try:
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(jobs.work_jobs,queue,max_jobs=1,total_seconds=3 if mode=='total' else 12,host_lease_root=host)
        ready_end=time.monotonic()+3
        while time.monotonic()<ready_end:
            try:
                writer=os.open(fifo,os.O_WRONLY|os.O_NONBLOCK); break
            except OSError as exc:
                if exc.errno!=errno.ENXIO: raise
            if future.done():
                assert not (root/'shadow-executed').exists(), 'worker imported untrusted caller cwd'
                raise AssertionError('fixed worker exited before FIFO readiness: '+repr(future.result()))
            time.sleep(.01)
        assert writer is not None, 'fixed worker never reached synthetic FIFO'
        child,launched=children[0]
        running=jobs.read_job(queue,job['job_id']); assert running['status']=='running' and running['run_id']
        def state():
            try: return (Path('/proc')/str(child.pid)/'stat').read_text().split(') ',1)[1].split()[0]
            except (FileNotFoundError,ProcessLookupError): return 'absent'
        if mode in ('wall','total'):
            with jobs._lock(queue):
                while time.monotonic()<launched+4.25: time.sleep(.01)
                observed=state()
                assert observed=='absent', 'worker not terminated AND reaped while queue lock held beyond deadline: '+observed
                assert child.returncode is not None, 'controller must own the reap before settlement'
                assert not future.done(), 'durable settlement must wait, not bypass the queue lock'
                try:
                    with jobs._lock(host,'.training.lock',nonblocking=True):
                        raise AssertionError('host lease dropped before settlement')
                except ValueError as exc:
                    assert 'active' in str(exc)
        elif mode in ('brief','cancel'):
            with jobs._lock(queue):
                time.sleep(1.35)
                assert state() not in ('absent','Z'), 'brief contention killed a live worker'
                if mode=='cancel':
                    record=jobs._read_job(queue,job['job_id'])
                    record['cancel_requested']=True
                    jobs._write(queue/job['job_id']/'job.json',record)
            if mode=='brief': jobs.cancel_job(queue,job['job_id'])
        elif mode=='shadow':
            assert not (root/'shadow-executed').exists()
            jobs.cancel_job(queue,job['job_id'])
        else:
            while time.monotonic()<launched+4.25: time.sleep(.01)
            assert state()=='absent', 'no-lock control did not terminate/reap by wall deadline'
        result=future.result(timeout=5)
        final=jobs.read_job(queue,job['job_id'])
        expected='cancelled' if mode in ('brief','cancel','shadow') else 'timed_out'
        assert result['processed']==1 and final['status']==expected
        assert final['run_id']==running['run_id']
        assert jobs.registry_api.read_run(runs,final['run_id'])['status']=='failed'
        assert child.returncode is not None and child.child_rusage is not None
        try: os.waitpid(child.pid,os.WNOHANG)
        except ChildProcessError: pass
        else: raise AssertionError('controller did not exclusively reap worker')
        with jobs._lock(host,'.training.lock',nonblocking=True): pass
        print(json.dumps({'mode':mode,'status':final['status'],'owned_reap':True,'linked':True}))
finally:
    if writer is not None: os.close(writer)
'''


@pytest.mark.parametrize('mode', ['none', 'brief', 'wall', 'total', 'cancel', 'shadow'])
def test_native_worker_deadline_lock_and_cwd(tmp_path, mode):
    completed = _run_bounded_owner([sys.executable, '-c', NATIVE, str(tmp_path), mode], timeout=25)
    assert completed.returncode == 0, (completed.stdout + completed.stderr).decode()
    expected = 'cancelled' if mode in ('brief', 'cancel', 'shadow') else 'timed_out'
    assert json.loads(completed.stdout) == dict(mode=mode, status=expected, owned_reap=True, linked=True)


@pytest.mark.parametrize('error', [RuntimeError, ImportError, AttributeError, RecursionError, sqlite3.OperationalError])
def test_worker_cli_sanitizes_all_ordinary_failures(tmp_path, monkeypatch, capsys, error):
    approval = tmp_path / 'approval.json'
    jobs._write(approval, {'approved': True})
    def fail(configuration):
        raise error('/private/secret-path token=synthetic-secret')
    monkeypatch.setattr(control_worker, 'run_once', fail)
    assert control_worker.main(['--approval-config', str(approval)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err == 'Worker not started or unresolved; explicit review required.\n'


@pytest.mark.parametrize('error', [KeyboardInterrupt, SystemExit])
def test_worker_cli_does_not_swallow_process_control(tmp_path, monkeypatch, error):
    approval = tmp_path / 'approval.json'
    jobs._write(approval, {'approved': True})
    def fail(configuration):
        raise error()
    monkeypatch.setattr(control_worker, 'run_once', fail)
    with pytest.raises(error):
        control_worker.main(['--approval-config', str(approval)])


def test_two_home_values_share_account_lease_and_scrubbed_home(tmp_path, monkeypatch):
    canonical = tmp_path / 'account-home'
    canonical.mkdir(mode=0o700)
    monkeypatch.setattr(pwd, 'getpwuid', lambda uid: SimpleNamespace(pw_dir=str(canonical)))
    monkeypatch.setenv('HOME', str(tmp_path / 'home-a'))
    host = jobs.host_lease_root()
    assert host == canonical / '.local/state/market-trader'
    assert control_worker.scrubbed_environment()['HOME'] == str(canonical)
    monkeypatch.setenv('HOME', str(tmp_path / 'home-b'))
    assert jobs.host_lease_root() == host
    assert control_worker.scrubbed_environment()['HOME'] == str(canonical)
    script = r'''
import pwd,sys
from types import SimpleNamespace
from market_trader import experiment_jobs as jobs
pwd.getpwuid=lambda uid:SimpleNamespace(pw_dir=sys.argv[1])
try:
    jobs.work_jobs(jobs.Path(sys.argv[2]),total_seconds=1)
except ValueError as exc:
    assert 'active' in str(exc)
    print('same-account-excluded')
else: raise AssertionError('different HOME bypassed shared lease')
'''
    with jobs._lock(host, '.training.lock', nonblocking=True):
        result = subprocess.run([sys.executable, '-c', script, str(canonical), str(tmp_path / 'other-queue')],
                                env=dict(os.environ, HOME=str(tmp_path / 'home-c')),
                                capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == 'same-account-excluded\n'


def test_legacy_capacity_preflight_runs_before_external_reservation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(jobs, '_list', lambda queue: [{'status': 'queued'} for _ in range(32)])
    with pytest.raises(ValueError, match='capacity'):
        jobs.submit_job(tmp_path / 'queue', tmp_path / 'runs', payload(tmp_path),
                        admission=lambda records: calls.append('reserved'), on_allocated=lambda path: calls.append('allocated'))
    assert calls == [], 'capacity failure must precede durable external intent reservation'
    assert not list((tmp_path / 'queue').glob('job-*'))
