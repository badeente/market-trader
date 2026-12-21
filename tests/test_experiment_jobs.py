"""Synthetic bounded-queue lifecycle tests; no research data fits."""
import copy
import json
import os
import time
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

import pytest


# Capture before cancellation_observer patches shared module attributes. The
# outer owner must never pass through worker-command/signal observers.
_RAW_POPEN = subprocess.Popen
_RAW_KILLPG = os.killpg
_ISOLATED_CONTROLLER_NODE = 'MARKET_TRADER_TEST_CONTROLLER_NODE'


def _run_bounded_owner(command, *, timeout, env=None):
    """Reap only our outer process; worker reaping belongs to its controller."""
    import signal
    # Files, not PIPEs: a descendant inheriting stdout cannot stall EOF reads.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        owner = _RAW_POPEN(command, cwd=Path(__file__).resolve().parents[1],
                           env=env, stdin=subprocess.DEVNULL, stdout=stdout,
                           stderr=stderr, start_new_session=True, close_fds=True)
        try:
            owner.wait(timeout=timeout)
        except BaseException as primary:
            try:
                # Popen.wait can reap during Ctrl-C handling before re-raising.
                # Never signal a PID after ownership has ended through reap.
                if owner.returncode is None:
                    try:
                        _RAW_KILLPG(owner.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass  # Exited but still owned/unreaped.
                    owner.wait(timeout=3)
            except BaseException as cleanup:
                primary.add_note(f'outer owner cleanup also failed: {cleanup!r}')
            if isinstance(primary, subprocess.TimeoutExpired):
                stdout.seek(0)
                stderr.seek(0)
                primary.output, primary.stderr = stdout.read(), stderr.read()
            raise
        stdout.seek(0)
        stderr.seek(0)
        return subprocess.CompletedProcess(command, owner.returncode,
                                           stdout.read(), stderr.read())


def test_owner_interrupt_after_native_reap_never_signals(monkeypatch):
    """Popen.wait may reap while handling Ctrl-C, then re-raise the interrupt."""
    children, signals = [], []
    interrupted = KeyboardInterrupt('controlled interrupt before native wait')
    raw_launch = _RAW_POPEN

    def launch(*args, **kwargs):
        child = raw_launch(*args, **kwargs)
        children.append(child)
        native_wait = child._wait
        first = True

        def interrupt_once(timeout=None):
            nonlocal first
            if first:
                first = False
                native_wait(timeout=3)  # Actual owned reap before interrupt propagation.
                raise interrupted
            return native_wait(timeout=timeout)

        child._wait = interrupt_once
        return child

    monkeypatch.setitem(globals(), '_RAW_POPEN', launch)
    monkeypatch.setitem(globals(), '_RAW_KILLPG', lambda pid, sig: signals.append((pid, sig)))
    try:
        with pytest.raises(KeyboardInterrupt) as caught:
            _run_bounded_owner([sys.executable, '-c', 'pass'], timeout=5)
        assert caught.value is interrupted
        assert len(children) == 1 and children[0].returncode == 0
        with pytest.raises(ChildProcessError):
            os.waitpid(children[0].pid, os.WNOHANG)
        assert signals == [], 'must not signal an already reaped outer owner'
    finally:
        for child in children:
            if child.returncode is None:
                child.kill()
                child.wait(timeout=3)


def _isolated_controller(request):
    """Execute this exact pytest node once under an independently killable owner."""
    node = request.node.nodeid
    guard = os.environ.get(_ISOLATED_CONTROLLER_NODE)
    if guard is not None:
        assert guard == node, 'isolated controller recursion/node mismatch'
        return False
    env = dict(os.environ, **{_ISOLATED_CONTROLLER_NODE: node})
    result = _run_bounded_owner([sys.executable, '-W', 'error', '-m', 'pytest',
                                '-q', '-s', node], timeout=20, env=env)
    print(result.stdout.decode(errors='replace'), end='')
    assert result.returncode == 0, (result.stdout + result.stderr).decode(errors='replace')
    return True


def api():
    from market_trader import experiment_jobs
    return experiment_jobs


@pytest.fixture(autouse=True)
def isolated_default_host_lease(tmp_path, monkeypatch):
    """Legacy default-call tests must never acquire the operator's real lease."""
    jobs = api()
    root = jobs._root(tmp_path / 'test-default-host-lease', create=True)
    monkeypatch.setattr(jobs, 'host_lease_root', lambda: root)


def payload(tmp_path):
    from market_trader.experiment_config import ExperimentConfig, experiment_config_payload
    return experiment_config_payload(ExperimentConfig(1, 'synthetic', 'lifecycle only', 0,
                                      tmp_path / 'invalid.csv', 'sha256:' + '0' * 64))


def test_submit_private_immutable_detached_snapshot(tmp_path):
    jobs = api()
    config = payload(tmp_path)
    submitted = copy.deepcopy(config)
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', config, metadata={'changes': []})
    assert job['status'] == 'queued'
    assert job['budget'] == {'wall_seconds': 300, 'cpu_seconds': 180, 'memory_mib': 4096}
    assert stat.S_IMODE(queue.stat().st_mode) == 0o700
    assert stat.S_IMODE((queue / job['job_id']).stat().st_mode) == 0o700
    config['name'] = 'mutated'
    assert json.loads((queue / job['job_id'] / 'config.json').read_text()) == submitted
    assert jobs.list_jobs(queue) == [job]
    assert jobs.read_job(queue, job['job_id']) == job


def test_cancel_is_request_only_and_events_are_append_only(tmp_path):
    jobs = api()
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    event_path = queue / job['job_id'] / 'events.jsonl'
    before = event_path.read_bytes()
    cancelled = jobs.cancel_job(queue, job['job_id'])
    assert cancelled['cancel_requested'] is True
    assert cancelled['status'] == 'cancelled'
    assert cancelled['run_id'] is None
    assert event_path.read_bytes().startswith(before)
    assert jobs.cancel_job(queue, job['job_id']) == cancelled
    assert [json.loads(line)['event'] for line in event_path.read_text().splitlines()] == ['submitted', 'cancel_requested', 'cancelled']


def test_actual_fixed_module_subprocess_links_failed_run(tmp_path):
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    config = payload(tmp_path)
    Path(config['source_csv']).write_text('invalid synthetic CSV\n')
    job = jobs.submit_job(queue, runs, config)
    result = jobs.work_jobs(queue, max_jobs=1, total_seconds=15)
    assert result['processed'] == 1
    failed = jobs.read_job(queue, job['job_id'])
    assert failed['status'] == 'failed'
    assert failed['started_at'] and failed['finished_at']
    assert failed['run_id'].startswith('run-')
    from market_trader.experiment_registry import read_run
    assert read_run(runs, failed['run_id'])['status'] == 'failed'
    assert [json.loads(line)['event'] for line in (queue / job['job_id'] / 'events.jsonl').read_text().splitlines()] == ['submitted', 'running', 'run_linked', 'failed']


def test_actual_subprocess_wall_timeout_fails_unfinished_run(tmp_path, monkeypatch):
    import threading
    jobs = api()
    original = jobs.subprocess.Popen
    timers = []
    def bounded_launch(*args, **kwargs):
        process = original(*args, **kwargs)
        timer = threading.Timer(4, lambda: process.kill() if process.poll() is None else None)
        timer.start()
        timers.append(timer)
        return process
    monkeypatch.setattr(jobs.subprocess, 'Popen', bounded_launch)
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    config = payload(tmp_path)
    os.mkfifo(config['source_csv'])  # A genuine blocked input, not a fake worker.
    job = jobs.submit_job(queue, runs, config, budget={'wall_seconds': 1})
    start = time.monotonic()
    try:
        jobs.work_jobs(queue, total_seconds=10)
    finally:
        for timer in timers:
            timer.cancel()
    record = jobs.read_job(queue, job['job_id'])
    assert record['status'] == 'timed_out'
    assert time.monotonic() - start < 6  # Includes durable record fsync under parallel test load.
    from market_trader.experiment_registry import read_run
    assert read_run(runs, record['run_id'])['status'] == 'failed'


@pytest.fixture
def cancellation_observer(monkeypatch):
    """Observe real launches/signals; never replace status, wait4 or reaping."""
    import signal
    import subprocess
    import sys
    jobs = api()
    launch, killpg = subprocess.Popen, os.killpg
    observed = {'children': [], 'signals': [], 'worker_code': None, 'worker_args': []}

    def start(command, **kwargs):
        assert command[:3] == [sys.executable, '-m', 'market_trader.experiment_job_worker']
        assert kwargs['start_new_session'] is True
        assert kwargs['close_fds'] is True
        assert kwargs['pass_fds'] == (int(kwargs['env']['MARKET_TRADER_WORKER_FD']),
                                      int(kwargs['env']['MARKET_TRADER_HOST_FD']))
        observed['command'] = list(command)
        if observed['worker_code'] is not None:
            # Trusted test literal only; no production command/config extension.
            command = [sys.executable, '-c', observed['worker_code'],
                       *observed['worker_args'], *command[3:]]
        child = launch(command, **kwargs)
        observed['children'].append(child)
        return child

    def deliver(pid, sig):
        assert len(observed['children']) == 1
        child = observed['children'][0]
        assert pid == child.pid and child.returncode is None
        assert os.getpgid(pid) == pid  # Live owned session, not a persisted PID.
        killpg(pid, sig)
        observed['signals'].append(int(sig))  # Record only successful delivery.

    monkeypatch.setattr(jobs.subprocess, 'Popen', start)
    monkeypatch.setattr(jobs.os, 'killpg', deliver)
    try:
        yield observed
    finally:
        for child in observed['children']:
            if child.returncode is None:
                # Called after controller/fixture ownership has ended. No
                # competing Popen.poll/wait consumes the controller's wait4.
                killpg(child.pid, signal.SIGKILL)
                jobs._wait_owned(child, timeout=3)


def _wait_executor(ready, future):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        value = ready()
        if value is not None:
            return value
        assert not future.done(), 'worker exited before protected executor readiness'
        time.sleep(0.01)
    pytest.fail('worker did not reach protected executor within readiness bound')


def _cancel_with_controller(queue, job, ready):
    from concurrent.futures import ThreadPoolExecutor
    jobs = api()
    host = jobs._root(queue.parent / 'host-lease', create=True)  # isolated host lease
    probe_host = jobs._root(queue.parent / 'host-probe', create=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(jobs.work_jobs, queue, total_seconds=6, host_lease_root=host)
        resource = None
        try:
            resource = _wait_executor(ready, future)
            record = jobs.read_job(queue, job['job_id'])
            assert record['status'] == 'running' and record['run_id']
            with pytest.raises(ValueError, match='worker'):
                jobs.work_jobs(queue, host_lease_root=probe_host)
            jobs.cancel_job(queue, job['job_id'])
            return future.result(timeout=6)
        finally:
            import sys
            primary = sys.exception()
            try:
                # Request-only cleanup; real controller retains exclusive reap.
                if not future.done():
                    jobs.cancel_job(queue, job['job_id'])
                    future.result(timeout=6)
            except BaseException as cleanup:
                if primary is None:
                    raise
                primary.add_note(f'controller cleanup also failed: {cleanup!r}')
            finally:
                if isinstance(resource, int):
                    closing_primary = sys.exception()
                    try:
                        os.close(resource)
                    except BaseException as cleanup:
                        if closing_primary is None:
                            raise
                        closing_primary.add_note(f'FIFO close also failed: {cleanup!r}')


@pytest.mark.parametrize('failure', ['request', 'wait', 'primary'])
def test_controller_cleanup_always_closes_fifo_and_preserves_failure(tmp_path, monkeypatch, failure):
    import concurrent.futures
    import errno
    jobs = api()
    fifo = tmp_path / 'cleanup.fifo'
    os.mkfifo(fifo)
    descriptor = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
    original = RuntimeError('original failure')
    cleanup = RuntimeError('cleanup failure')

    class Future:
        waits = 0
        def done(self):
            return False
        def result(self, timeout):
            self.waits += 1
            raise original if failure == 'wait' and self.waits == 1 else cleanup

    class Pool:
        def __init__(self, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def submit(self, *args, **kwargs):
            return Future()

    calls = []
    def cancel(*args):
        calls.append(True)
        if failure == 'request':
            raise original if len(calls) == 1 else cleanup
    def read(*args):
        if failure == 'primary':
            raise original
        return {'status': 'running', 'run_id': 'synthetic'}
    def excluded(*args, **kwargs):
        raise ValueError('worker excluded')
    monkeypatch.setattr(concurrent.futures, 'ThreadPoolExecutor', Pool)
    monkeypatch.setattr(jobs, 'cancel_job', cancel)
    monkeypatch.setattr(jobs, 'read_job', read)
    monkeypatch.setattr(jobs, 'work_jobs', excluded)
    try:
        with pytest.raises(RuntimeError) as caught:
            _cancel_with_controller(tmp_path, {'job_id': 'synthetic'}, lambda: descriptor)
        assert caught.value is original
        with pytest.raises(OSError) as closed:
            os.fstat(descriptor)
        assert closed.value.errno == errno.EBADF
    finally:
        try:
            os.fstat(descriptor)
        except OSError as error:
            assert error.errno == errno.EBADF
        else:
            os.close(descriptor)


def test_bounded_owner_stops_hung_executor_and_guarded_worker(tmp_path):
    import signal
    import subprocess
    import sys
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    config = payload(tmp_path)
    os.mkfifo(config['source_csv'])
    job = jobs.submit_job(queue, runs, config, budget={'wall_seconds': 20})
    proof = tmp_path / 'owner-ready.json'
    script = '''
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from market_trader import experiment_jobs as jobs
queue, runs, proof = map(Path, sys.argv[1:])
launch = jobs.subprocess.Popen
children = []
def start(*args, **kwargs):
    child = launch(*args, **kwargs)
    children.append(child)
    return child
jobs.subprocess.Popen = start
def control():
    import threading
    try:
        return jobs.work_jobs(queue, total_seconds=25)
    finally:
        # Deterministic owner-thread hang, even if the real controller returns.
        # No worker polling, signalling or reaping is added by this latch.
        threading.Event().wait()
with ThreadPoolExecutor(max_workers=1) as pool:
    future = pool.submit(control)
    deadline = time.monotonic() + 3
    while True:
        records = list(runs.glob('run-*/run.json'))
        if records and json.loads(records[0].read_text())['status'] == 'running':
            break
        assert time.monotonic() < deadline and not future.done()
        time.sleep(0.01)
    proof.write_text(json.dumps({'owner': os.getpid(), 'worker': children[0].pid}))
    # __exit__ now blocks on a real controller, not an artificial mock/reaper.
    raise RuntimeError('force executor shutdown while controller is live')
'''
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        _run_bounded_owner([sys.executable, '-W', 'error', '-c', script,
                            str(queue), str(runs), str(proof)], timeout=5)
    assert time.monotonic() - started < 9  # 5s deadline + 3s owner reap.
    pids = json.loads(proof.read_text())  # Also proves real guard installed.
    with pytest.raises(ChildProcessError):
        os.waitpid(pids['owner'], os.WNOHANG)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pids['worker']}/stat").read_text().split()[2]
        except (FileNotFoundError, ProcessLookupError):
            break
        if state == 'Z':
            break
        time.sleep(0.01)
    else:
        pytest.fail('guarded worker survived independently bounded owner')
    # Only the controller may reap its live worker; parent observes death and
    # lock release, never calls wait4/waitpid on that grandchild.
    with jobs._lock(queue, '.worker.lock', nonblocking=True):
        pass
    assert jobs.read_job(queue, job['job_id'])['status'] == 'running'


def _assert_cancelled_tuple(queue, runs, job, result, observed):
    import signal
    jobs = api()
    record = jobs.read_job(queue, job['job_id'])
    assert result['processed'] == 1 and result['recovered'] == []
    assert result['jobs'] == [record]
    assert record['status'] == 'cancelled' and record['cancel_requested'] is True
    assert record['started_at'] and record['finished_at']
    assert record['budget'] == job['budget']
    assert len(observed['children']) == 1
    child = observed['children'][0]
    assert child.returncode is not None and child.child_rusage is not None
    assert record['termination']['returncode'] == child.returncode
    assert record['termination']['cpu_limit_exhausted'] is False
    assert record['error'] == f'worker exited with status {child.returncode}'
    run = jobs.registry_api.read_run(runs, record['run_id'])
    assert run['run_id'] == record['run_id']
    assert run['config_sha256'] == record['config_sha256'] == job['config_sha256']
    assert run['parent_id'] == record['parent_id'] == job['parent_id']
    assert (runs / run['run_id'] / 'config.json').read_bytes() == (queue / job['job_id'] / 'config.json').read_bytes()
    assert run['status'] == 'failed' and run['finished_at']
    assert not (runs / run['run_id'] / 'artifacts' / 'manifest.json').exists()
    assert jobs.registry_api.list_runs(runs) == [run]
    actual = (run['error']['type'], run['error']['message'], child.returncode, tuple(observed['signals']))
    cooperative = ('JobTerminated', 'controller requested termination', 1, (signal.SIGTERM,))
    escalation = ('JobInterrupted', 'cancelled', -signal.SIGKILL, (signal.SIGTERM, signal.SIGKILL))
    # _settle_run preserves an already-failed record even when TERM grace
    # expires before process exit. Accept only this exact third tuple under
    # the same cancellation/linkage/CPU/owned-signal/reaping evidence.
    persisted_escalation = ('JobTerminated', 'controller requested termination',
                            -signal.SIGKILL, (signal.SIGTERM, signal.SIGKILL))
    assert actual in (cooperative, escalation, persisted_escalation), actual
    assert run['error'] == {'type': actual[0], 'message': actual[1]}
    events = [json.loads(line) for line in (queue / job['job_id'] / 'events.jsonl').read_text().splitlines()]
    assert [event['event'] for event in events] == ['submitted', 'running', 'run_linked', 'cancel_requested', 'cancelled']
    assert events[2]['run_id'] == run['run_id']
    assert result['elapsed_seconds'] < 6
    _assert_reaped_and_released(queue, child)
    print(json.dumps({'cancellation_tuple': actual, 'linked_config_verified': True,
                      'cancelled_job_failed_run': True, 'owned_reap_and_release_verified': True}))
    return actual


def _assert_reaped_and_released(queue, child):
    jobs = api()
    assert child.returncode is not None
    jobs._stop_owned(child)  # Reaped ownership must never signal a reused PID.
    with pytest.raises(ChildProcessError):
        os.waitpid(child.pid, os.WNOHANG)  # Already reaped by the owner.
    assert not Path(f'/proc/{child.pid}').exists()
    with jobs._lock(queue, '.worker.lock', nonblocking=True):
        pass
    assert jobs.work_jobs(queue, total_seconds=2) == {
        'processed': 0, 'jobs': [], 'recovered': [],
        'elapsed_seconds': pytest.approx(0, abs=2)}


def test_actual_running_cancel_and_worker_exclusion(tmp_path, cancellation_observer, request):
    if _isolated_controller(request):
        return
    import errno
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    config = payload(tmp_path)
    os.mkfifo(config['source_csv'])
    job = jobs.submit_job(queue, runs, config, budget={'wall_seconds': 4})

    def fifo_reader_ready():
        try:
            # ENXIO until the real pipeline reader opens inside register_run's
            # protected executor. Keep writer open without bytes through reap:
            # no EOF, synthetic parsing or fit can race cancellation.
            return os.open(config['source_csv'], os.O_WRONLY | os.O_NONBLOCK)
        except OSError as error:
            if error.errno != errno.ENXIO:
                raise
            return None

    result = _cancel_with_controller(queue, job, fifo_reader_ready)
    _assert_cancelled_tuple(queue, runs, job, result, cancellation_observer)
    assert cancellation_observer['worker_code'] is None  # Native fixed module.


# Both literals use the real worker main, safety handler and durable registry.
# Only the executor is replaced: no input data is read and no fit is possible.
_CANCELLATION_WORKER = '''
import sys, time, signal
from pathlib import Path
from market_trader import experiment_registry as registry, experiment_pipeline as pipeline
from market_trader.experiment_job_worker import main
ready, caught, mode = Path(sys.argv.pop(1)), Path(sys.argv.pop(1)), sys.argv.pop(1)
original = registry._transition
def transition(directory, record, status):
    if status == 'failed':
        caught.write_text(record['error']['type'])
        if mode == 'escalation':
            # Force unfinished persistence past the UNCHANGED 0.5s grace.
            time.sleep(2)
    return original(directory, record, status)
registry._transition = transition
def execute(config, output):
    ready.write_text('protected executor; no data or fit')
    while True:
        signal.pause()
pipeline.execute_experiment = execute
raise SystemExit(main())
'''


def test_controller_escalation_settles_exact_linked_run(tmp_path, cancellation_observer, request):
    if _isolated_controller(request):
        return
    import signal
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    ready, caught = tmp_path / 'ready', tmp_path / 'caught'
    cancellation_observer.update(worker_code=_CANCELLATION_WORKER,
                                 worker_args=[str(ready), str(caught), 'escalation'])
    job = jobs.submit_job(queue, runs, payload(tmp_path), budget={'wall_seconds': 4})
    result = _cancel_with_controller(queue, job, lambda: 'ready' if ready.exists() else None)
    actual = _assert_cancelled_tuple(queue, runs, job, result, cancellation_observer)
    assert caught.read_text() == 'JobTerminated'  # Handler ran before KILL.
    assert actual == ('JobInterrupted', 'cancelled', -signal.SIGKILL,
                      (signal.SIGTERM, signal.SIGKILL))


# This fixture tests settlement preservation, NOT the historical signal sender.
# Self-deliver a real TERM in the protected executor, finish the real failed
# transition before readiness, then prevent exit until real controller KILL.
_PERSISTED_CANCELLATION_WORKER = '''
import json, os, signal, sys
from pathlib import Path
from market_trader import experiment_registry as registry, experiment_pipeline as pipeline
from market_trader.experiment_job_worker import main
ready = Path(sys.argv.pop(1))
original = registry._transition
def transition(directory, record, status):
    result = original(directory, record, status)
    if status == 'failed':
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
        assert record['error'] == {'type': 'JobTerminated', 'message': 'controller requested termination'}
        proof = ready.with_suffix('.tmp')
        proof.write_text(json.dumps({'run_id': directory.name, 'worker_pid': os.getpid()}))
        os.replace(proof, ready)  # Publish only AFTER real durable failure.
        while True:
            signal.pause()  # Handler already ignores subsequent controller TERM.
    return result
registry._transition = transition
def execute(config, output):
    os.kill(os.getpid(), signal.SIGTERM)  # Actual safety handler, protected executor.
    raise AssertionError('real cooperative handler did not raise')
pipeline.execute_experiment = execute
raise SystemExit(main())
'''


def test_controller_preserves_persisted_cooperative_failure_during_escalation(
        tmp_path, cancellation_observer, request):
    if _isolated_controller(request):
        return
    import hashlib
    import signal
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    ready = tmp_path / 'persisted-ready.json'
    cancellation_observer.update(worker_code=_PERSISTED_CANCELLATION_WORKER,
                                 worker_args=[str(ready)])
    job = jobs.submit_job(queue, runs, payload(tmp_path), budget={'wall_seconds': 4})
    before = {}

    def persisted_ready():
        if not ready.exists():
            return None
        proof = json.loads(ready.read_text())
        record = jobs.read_job(queue, job['job_id'])
        assert record['status'] == 'running' and record['cancel_requested'] is False
        assert record['run_id'] == proof['run_id']
        assert cancellation_observer['children'][0].pid == proof['worker_pid']
        assert cancellation_observer['signals'] == []  # No controller signal yet.
        path = runs / record['run_id'] / 'run.json'
        run = jobs.registry_api.read_run(runs, record['run_id'])
        assert run['status'] == 'failed' and run['finished_at']
        assert run['error'] == {'type': 'JobTerminated', 'message': 'controller requested termination'}
        before.update(path=path, run=run, raw=path.read_bytes(), identity=path.stat())
        return proof

    result = _cancel_with_controller(queue, job, persisted_ready)
    path, old = before['path'], before['identity']
    after = path.stat()
    assert (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) == (
        old.st_dev, old.st_ino, old.st_size, old.st_mtime_ns)
    assert path.read_bytes() == before['raw']
    assert jobs.registry_api.read_run(runs, before['run']['run_id']) == before['run']
    digest = hashlib.sha256(before['raw']).hexdigest()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    print(json.dumps({'settlement_preservation_not_historical_signal_sender': True,
                      'run_id': before['run']['run_id'], 'run_sha256_before': digest,
                      'run_sha256_after': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'record_identity_before': [old.st_dev, old.st_ino, old.st_size, old.st_mtime_ns],
                      'record_identity_after': [after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns],
                      'controller_signals': cancellation_observer['signals']}))
    actual = _assert_cancelled_tuple(queue, runs, job, result, cancellation_observer)
    assert actual == ('JobTerminated', 'controller requested termination', -signal.SIGKILL,
                      (signal.SIGTERM, signal.SIGKILL))


def test_cooperative_worker_persists_exact_termination(tmp_path, cancellation_observer):
    import signal
    import subprocess
    import sys
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    ready, caught = tmp_path / 'ready', tmp_path / 'caught'
    cancellation_observer.update(worker_code=_CANCELLATION_WORKER,
                                 worker_args=[str(ready), str(caught), 'cooperative'])
    job = jobs.submit_job(queue, runs, payload(tmp_path), budget={'wall_seconds': 4})
    start = time.monotonic()
    # Worker-only persistence fixture: bounded external owner, not a modified
    # production controller grace. Allow real registry fsync to finish before
    # invoking real stale-controller recovery below.
    host = jobs._root(tmp_path / 'host', create=True)  # isolated host lease
    other_host = jobs._root(tmp_path / 'other-host', create=True)
    with jobs._lock(host, '.training.lock', nonblocking=True) as host_fd, \
            jobs._lock(queue, '.worker.lock', nonblocking=True) as worker_fd:
        with jobs._lock(queue):
            jobs._transition(queue, job, 'running')
        env = dict(os.environ, MARKET_TRADER_WORKER_FD=str(worker_fd),
                   MARKET_TRADER_WORKER_PARENT=str(os.getpid()),
                   MARKET_TRADER_HOST_FD=str(host_fd),
                   MARKET_TRADER_HOST_LOCK=str(host / '.training.lock'))
        child = jobs.subprocess.Popen([sys.executable, '-m', 'market_trader.experiment_job_worker',
            '--queue', str(queue), '--job-id', job['job_id']], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
            close_fds=True, pass_fds=(worker_fd, host_fd), env=env)
        try:
            deadline = time.monotonic() + 3
            while not ready.exists() and time.monotonic() < deadline:
                assert child.returncode is None
                time.sleep(0.01)
            assert ready.exists()
            with pytest.raises(ValueError, match='worker'):
                jobs.work_jobs(queue, host_lease_root=other_host)
            record = jobs.cancel_job(queue, job['job_id'])
            os.killpg(child.pid, signal.SIGTERM)
            assert jobs._wait_owned(child, timeout=6) == 1
        finally:
            if child.returncode is None:
                os.killpg(child.pid, signal.SIGKILL)
                jobs._wait_owned(child, timeout=3)
    run = jobs.registry_api.read_run(runs, record['run_id'])
    assert run['run_id'] == record['run_id']
    assert run['config_sha256'] == record['config_sha256'] == job['config_sha256']
    assert run['parent_id'] == record['parent_id'] == job['parent_id']
    assert (runs / run['run_id'] / 'config.json').read_bytes() == (queue / job['job_id'] / 'config.json').read_bytes()
    assert run['status'] == 'failed' and run['finished_at']
    assert run['error'] == {'type': 'JobTerminated', 'message': 'controller requested termination'}
    assert caught.read_text() == 'JobTerminated'
    assert cancellation_observer['signals'] == [signal.SIGTERM]
    assert getattr(child, 'child_rusage', None) is not None
    assert jobs._termination_evidence(child, job['budget'])['cpu_limit_exhausted'] is False
    # There was deliberately no live production controller in this fixture.
    # Real recovery must retain the worker's persisted error, not manufacture
    # a cancelled controller outcome or overwrite it with JobInterrupted.
    assert jobs.read_job(queue, job['job_id'])['cancel_requested'] is True
    recovered = jobs.work_jobs(queue, total_seconds=2, host_lease_root=other_host)
    assert recovered['processed'] == 0 and recovered['jobs'] == []
    assert [r['status'] for r in recovered['recovered']] == ['interrupted']
    assert jobs.registry_api.read_run(runs, record['run_id']) == run
    _assert_reaped_and_released(queue, child)
    assert time.monotonic() - start < 12
    print(json.dumps({'cooperative_error': run['error'], 'worker_exit': child.returncode,
                      'signals': cancellation_observer['signals'], 'linked_config_verified': True,
                      'failed_run_preserved_by_real_recovery': True,
                      'owned_reap_and_release_verified': True}))


def test_queued_cancel_does_not_create_registry(tmp_path):
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    job = jobs.submit_job(queue, runs, payload(tmp_path))
    jobs.cancel_job(queue, job['job_id'])
    result = jobs.work_jobs(queue)
    assert result['processed'] == 0
    assert jobs.read_job(queue, job['job_id'])['status'] == 'cancelled'
    assert not runs.exists()


def test_batch_preflights_all_then_submits_detached_records(tmp_path):
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    config = payload(tmp_path)
    bad = dict(config, unexpected='not allowed')
    with pytest.raises(ValueError):
        jobs.submit_jobs(queue, runs, [{'payload': config}, {'payload': bad}])
    assert not queue.exists()
    records = jobs.submit_jobs(queue, runs, [{'payload': config}, {'payload': dict(config, name='variant')}])
    assert len(records) == 2
    assert {r['job_id'] for r in jobs.list_jobs(queue)} == {r['job_id'] for r in records}


def test_batch_rolls_back_new_directories_on_late_io_error(tmp_path, monkeypatch):
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    original = jobs._write
    writes = 0
    def failing_write(path, value, **kwargs):
        nonlocal writes
        writes += 1
        if writes == 5:
            raise OSError('synthetic disk failure')
        return original(path, value, **kwargs)
    monkeypatch.setattr(jobs, '_write', failing_write)
    with pytest.raises(OSError, match='disk failure'):
        jobs.submit_jobs(queue, runs, [{'payload': payload(tmp_path)}] * 2)
    assert jobs.list_jobs(queue) == []
    assert not list(queue.glob('job-*'))


def test_safety_installs_real_unix_caps_and_cooperative_term(tmp_path):
    import subprocess
    import sys
    from market_trader import experiment_job_worker as worker
    assert hasattr(worker, '_install_safety')
    code = '''
import json, os, resource, signal
from market_trader.experiment_job_worker import _install_safety, JobTerminated
_install_safety({'cpu_seconds': 2, 'memory_mib': 256}, os.getppid())
print(json.dumps([resource.getrlimit(resource.RLIMIT_CPU), resource.getrlimit(resource.RLIMIT_AS)]), flush=True)
try:
    os.kill(os.getpid(), signal.SIGTERM)
except JobTerminated:
    print('cooperative', flush=True)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    limits, message = result.stdout.splitlines()
    assert json.loads(limits) == [[2, 3], [256 * 1024 * 1024, 256 * 1024 * 1024]]
    assert message == 'cooperative'


def test_stale_running_is_interrupted_without_pid_signals_or_retry(tmp_path, monkeypatch):
    jobs = api()
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    path = queue / job['job_id'] / 'job.json'
    record = jobs.read_job(queue, job['job_id'])
    record.update(status='running', pid=os.getpid())  # Deliberately untrusted persisted PID.
    jobs._write(path, record)
    def forbidden(*args, **kwargs):
        pytest.fail('recovery must never signal a persisted PID')
    monkeypatch.setattr(jobs.os, 'killpg', forbidden)
    result = jobs.work_jobs(queue)
    assert result['processed'] == 0
    assert jobs.read_job(queue, job['job_id'])['status'] == 'interrupted'
    assert result['recovered'][0]['job_id'] == job['job_id']


def test_advertised_completion_requires_verified_committed_run(tmp_path):
    jobs = api()
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    record = dict(job, status='completed')
    jobs._write(queue / job['job_id'] / 'job.json', record)
    with pytest.raises(ValueError, match='completed'):
        jobs.read_job(queue, job['job_id'])


def test_cpu_exhaustion_exit_is_timed_out(tmp_path, monkeypatch):
    jobs = api()
    class FinishedCpuWorker:
        returncode = 124
        def __init__(self, *args, **kwargs):
            pass
        def poll(self):
            return 124
        def wait(self, **kwargs):
            return 124
    monkeypatch.setattr(jobs.subprocess, 'Popen', FinishedCpuWorker)
    queue = tmp_path / 'queue'
    jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    assert jobs.work_jobs(queue)['jobs'][0]['status'] == 'timed_out'


@pytest.mark.parametrize('target', ['config.json', 'job.json', 'submission.json', 'events.jsonl', 'directory', 'queue', '.queue.lock', '.worker.lock'])
def test_symlinks_are_rejected_without_touching_targets(tmp_path, target):
    jobs = api()
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    outside = tmp_path / 'outside'
    outside.write_text('DO NOT TOUCH')
    if target == 'queue':
        moved = tmp_path / 'original-queue'
        queue.rename(moved)
        queue.symlink_to(moved, target_is_directory=True)
    elif target == 'directory':
        directory = queue / job['job_id']
        moved = tmp_path / 'original-job'
        directory.rename(moved)
        directory.symlink_to(moved, target_is_directory=True)
    else:
        location = queue / target if target.startswith('.') else queue / job['job_id'] / target
        location.unlink(missing_ok=True)
        location.symlink_to(outside)
    with pytest.raises((ValueError, OSError)):
        if target == '.worker.lock':
            jobs.work_jobs(queue)
        elif target == 'events.jsonl':
            jobs.cancel_job(queue, job['job_id'])
        else:
            jobs.read_job(queue, job['job_id'])
    assert outside.read_text() == 'DO NOT TOUCH'


@pytest.mark.parametrize('metadata', [{'x': float('nan')}, {'x': 'z' * 8192}, {1: 'wrong-key'}, {'x': Path('/x')}])
def test_bounded_strict_metadata_rejected_before_allocation(tmp_path, metadata):
    with pytest.raises((ValueError, TypeError)):
        api().submit_job(tmp_path / 'queue', tmp_path / 'runs', payload(tmp_path), metadata=metadata)
    assert not (tmp_path / 'queue').exists()


def test_snapshot_tamper_duplicate_json_and_public_queue_are_rejected(tmp_path):
    jobs = api()
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    record_path = queue / job['job_id'] / 'job.json'
    original = record_path.read_bytes()
    record_path.write_text('{"status":"queued","status":"completed"}')
    with pytest.raises(ValueError, match='duplicate'):
        jobs.read_job(queue, job['job_id'])
    record_path.write_bytes(original)
    config_path = queue / job['job_id'] / 'config.json'
    config = json.loads(config_path.read_text())
    config['name'] = 'tampered'
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='digest|canonical'):
        jobs.read_job(queue, job['job_id'])
    queue.chmod(0o755)
    with pytest.raises(ValueError, match='private'):
        jobs.list_jobs(queue)


def test_concurrent_batch_capacity_is_atomic(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    jobs = api()
    # fsync timing is orthogonal to flock/capacity correctness.
    monkeypatch.setattr(jobs.os, 'fsync', lambda fd: None)
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    submission = {'payload': payload(tmp_path)}
    for _ in range(7):
        jobs.submit_jobs(queue, runs, [submission] * 4)
    jobs.submit_jobs(queue, runs, [submission] * 2)
    barrier = threading.Barrier(2)
    def submit():
        barrier.wait()
        try:
            return len(jobs.submit_jobs(queue, runs, [submission] * 2))
        except ValueError as error:
            assert 'capacity' in str(error)
            return 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: submit(), range(2)))
    assert sorted(results) == [0, 2]
    assert len(jobs.list_jobs(queue)) == 32
    assert len(list(queue.glob('job-*'))) == 32


@pytest.mark.parametrize('publication', ['allocated', 'running'])
def test_controller_death_kills_real_worker_and_recovers_linked_run(tmp_path, publication):
    import signal
    import subprocess
    import sys
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    config = payload(tmp_path)
    os.mkfifo(config['source_csv'])
    job = jobs.submit_job(queue, runs, config, budget={'wall_seconds': 20})
    # Trusted literal controller fixture. The production child command is
    # still exclusively the fixed module entry point.
    script = '''
import sys
from pathlib import Path
from market_trader import experiment_jobs as jobs
original = jobs.subprocess.Popen
def launch(command, **kwargs):
    if sys.argv[2] == 'allocated':
        # Hold after durable ownership, before config/record publication.
        code = """
import time
from market_trader import experiment_jobs as jobs
from market_trader.experiment_job_worker import main
original = jobs._link_run
def link(*args):
    original(*args)
    time.sleep(30)
jobs._link_run = link
raise SystemExit(main())
"""
        command = [sys.executable, '-c', code, *command[3:]]
    child = original(command, **kwargs)
    print(child.pid, flush=True)
    return child
jobs.subprocess.Popen = launch
jobs.work_jobs(Path(sys.argv[1]), total_seconds=25,
               host_lease_root=jobs._root(Path(sys.argv[1]).parent / 'owner-test-host-lease', create=True))
'''
    controller = subprocess.Popen([sys.executable, '-c', script, str(queue), publication],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    child_pid = None
    try:
        import select
        assert select.select([controller.stdout], [], [], 5)[0]
        child_pid = int(controller.stdout.readline())
        deadline = time.monotonic() + 5
        record = jobs.read_job(queue, job['job_id'])
        def ready(record):
            return record['run_id'] and (publication == 'allocated' or
                (runs / record['run_id'] / 'run.json').exists())
        while not ready(record) and time.monotonic() < deadline:
            time.sleep(0.02)
            record = jobs.read_job(queue, job['job_id'])
        assert ready(record)
        controller.kill()
        controller.wait(timeout=3)
        # Zombie is already dead and cannot fit, retain locks, or receive work.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                status = Path(f'/proc/{child_pid}/stat').read_text().split()[2]
            except (FileNotFoundError, ProcessLookupError):
                break
            if status == 'Z':
                break
            time.sleep(0.02)
        else:
            pytest.fail('worker survived controller death')
        result = jobs.work_jobs(queue, total_seconds=5)
        assert result['processed'] == 0
        assert jobs.read_job(queue, job['job_id'])['status'] == 'interrupted'
        from market_trader.experiment_registry import read_run
        if publication == 'running':
            assert read_run(runs, record['run_id'])['status'] == 'failed'
        else:
            assert not (runs / record['run_id'] / 'run.json').exists()
            assert jobs.registry_api.list_runs(runs) == []
    finally:
        if controller.poll() is None:
            controller.kill()
            controller.wait(timeout=3)
        controller.stdout.close()
        controller.stderr.close()


@pytest.mark.parametrize('gone_error', [ProcessLookupError, FileNotFoundError])
def test_controller_death_proc_stat_disappearance_is_already_exited(tmp_path, monkeypatch, gone_error):
    original = Path.read_text
    observed = []
    def disappearing_stat(path, *args, **kwargs):
        if str(path).startswith('/proc/') and path.name == 'stat':
            # Inject disappearance only once the actual worker is gone; otherwise
            # the fixture itself could falsely skip waiting for inherited locks.
            deadline = time.monotonic() + 3
            while True:
                try:
                    raw = original(path, *args, **kwargs)
                except (FileNotFoundError, ProcessLookupError):
                    break
                if raw.split()[2] == 'Z':
                    break
                assert time.monotonic() < deadline, 'worker did not exit in regression fixture'
                time.sleep(0.01)
            observed.append(str(path))
            raise gone_error('worker vanished during procfs read')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', disappearing_stat)
    test_controller_death_kills_real_worker_and_recovers_linked_run(tmp_path, 'running')
    assert observed


def test_controller_death_proc_stat_permission_error_is_not_hidden(tmp_path, monkeypatch):
    original = Path.read_text
    def denied_stat(path, *args, **kwargs):
        if str(path).startswith('/proc/') and path.name == 'stat':
            raise PermissionError('procfs denied')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', denied_stat)
    with pytest.raises(PermissionError, match='procfs denied'):
        test_controller_death_kills_real_worker_and_recovers_linked_run(tmp_path, 'running')


def _synthetic_completed_run(queue, job):
    jobs = api()
    from market_trader import experiment_registry as registry
    snapshot = jobs._read(queue / job['job_id'] / 'config.json')
    def execute(output):
        jobs._link_run(queue, job['job_id'], output.parent.name)
        output.mkdir()
        summary = {'runtime': {}, 'training_rows': 0, 'validation_rows': 0,
            'test_metrics_computed': False, 'model_report_id': 'synthetic-model',
            'training_data_id': 'synthetic-training', 'validation_dataset_id': 'synthetic-validation',
            'comparison_signature': 'synthetic', 'validation_forecast': {}, 'trading': {}}
        (output / 'summary.json').write_bytes(registry._encode(summary))
        manifest = {'status': 'complete', 'artifacts': {
            'summary.json': registry._digest((output / 'summary.json').read_bytes())}}
        (output / 'manifest.json').write_bytes(registry._encode(manifest))
        return summary
    return registry.register_run(Path(job['registry']), snapshot, executor=execute)


def test_committed_run_wins_over_late_cancel_and_crash_recovery(tmp_path):
    jobs = api()
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    with jobs._lock(queue):
        jobs._transition(queue, job, 'running')
    run = _synthetic_completed_run(queue, job)
    jobs.cancel_job(queue, job['job_id'])
    result = jobs.work_jobs(queue)
    assert result['processed'] == 0
    record = jobs.read_job(queue, job['job_id'])
    assert record['status'] == 'completed'
    assert record['run_id'] == run['run_id']
    before = (queue / job['job_id'] / 'events.jsonl').read_bytes()
    assert jobs.cancel_job(queue, job['job_id']) == record
    assert (queue / job['job_id'] / 'events.jsonl').read_bytes() == before


def test_real_owned_group_escalates_term_to_kill():
    import subprocess
    import sys
    jobs = api()
    child = subprocess.Popen([sys.executable, '-c',
        "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print('ready',flush=True); time.sleep(10)"],
        stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert child.stdout is not None
    try:
        assert child.stdout.readline().strip() == 'ready'
        start = time.monotonic()
        jobs._stop_owned(child)
        assert child.returncode == -9
        assert time.monotonic() - start < 3
        jobs._stop_owned(child)  # Already reaped: must not signal/reuse its PID.
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        child.stdout.close()


def test_total_worker_budget_leaves_later_job_queued(tmp_path):
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    config = payload(tmp_path)
    os.mkfifo(config['source_csv'])
    records = jobs.submit_jobs(queue, runs, [{'payload': config}] * 2)
    result = jobs.work_jobs(queue, max_jobs=2, total_seconds=1)
    assert result['processed'] == 1
    assert result['jobs'][0]['status'] == 'timed_out'
    assert jobs.read_job(queue, records[1]['job_id'])['status'] == 'queued'


@pytest.mark.parametrize('options', [{'max_jobs': True}, {'max_jobs': 0}, {'max_jobs': 33},
                                      {'total_seconds': 0}, {'total_seconds': 3601}, {'total_seconds': 1.5}])
def test_worker_bounds_rejected_before_allocation(tmp_path, options):
    with pytest.raises(ValueError):
        api().work_jobs(tmp_path / 'queue', **options)
    assert not (tmp_path / 'queue').exists()


def test_absolute_cpu_hard_cap_is_never_above_six_hundred(monkeypatch):
    from market_trader import experiment_job_worker as worker
    calls = []
    monkeypatch.setattr(worker, '_parent_guard', lambda pid: None)
    monkeypatch.setattr(worker.signal, 'signal', lambda *args: None)
    monkeypatch.setattr(worker.resource, 'setrlimit', lambda kind, value: calls.append((kind, value)))
    worker._install_safety({'cpu_seconds': 600, 'memory_mib': 8192}, os.getpid())
    assert (worker.resource.RLIMIT_CPU, (600, 600)) in calls


def test_event_hardlinks_are_rejected(tmp_path):
    jobs = api()
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    target = tmp_path / 'not-an-event-log'
    target.write_text('untouched')
    target.chmod(0o600)
    log = queue / job['job_id'] / 'events.jsonl'
    log.unlink()
    os.link(target, log)
    with pytest.raises(ValueError):
        jobs.cancel_job(queue, job['job_id'])
    assert target.read_text() == 'untouched'


def test_snapshot_digest_protects_exact_bytes_not_just_json_values(tmp_path):
    jobs = api()
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path))
    config = queue / job['job_id'] / 'config.json'
    config.write_bytes(config.read_bytes() + b' ')
    with pytest.raises(ValueError, match='digest|canonical'):
        jobs.read_job(queue, job['job_id'])


def test_immutable_metadata_distinguishes_boolean_from_integer(tmp_path):
    jobs = api()
    queue = tmp_path / 'queue'
    job = jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path), metadata={'flag': True})
    job['metadata']['flag'] = 1
    jobs._write(queue / job['job_id'] / 'job.json', job)
    with pytest.raises(ValueError, match='immutable'):
        jobs.read_job(queue, job['job_id'])


def test_real_cpu_limit_interrupts_busy_subprocess():
    import subprocess
    import sys
    code = '''
import os
from market_trader.experiment_job_worker import _install_safety, JobCpuLimit
_install_safety({'cpu_seconds': 1, 'memory_mib': 256}, os.getppid())
try:
    while True:
        pass
except JobCpuLimit:
    print('CPU budget exhausted')
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=8)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'CPU budget exhausted'


def test_invalid_submission_allocates_nothing(tmp_path):
    jobs = api()
    queue = tmp_path / 'queue'
    bad = payload(tmp_path)
    bad['command'] = 'unsafe'
    with pytest.raises((ValueError, TypeError)):
        jobs.submit_job(queue, tmp_path / 'runs', bad)
    assert not queue.exists()
    with pytest.raises((ValueError, FileNotFoundError)):
        jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path), parent_id='run-' + '0' * 32)
    assert not queue.exists()


@pytest.mark.parametrize('budget', [
    {'wall_seconds': True}, {'wall_seconds': 0}, {'wall_seconds': 901},
    {'cpu_seconds': 601}, {'memory_mib': 255}, {'memory_mib': 8193},
    {'command': 'anything'}, {'cpu_seconds': 1.5},
])
def test_strict_budget_before_allocation(tmp_path, budget):
    with pytest.raises((ValueError, TypeError)):
        api().submit_job(tmp_path / 'queue', tmp_path / 'runs', payload(tmp_path), budget=budget)
    assert not (tmp_path / 'queue').exists()


@pytest.mark.parametrize('native', [True, False])
def test_actual_native_cpu_hard_kill_and_unrelated_sigkill(tmp_path, monkeypatch, native):
    import subprocess
    import sys
    jobs = api()
    original = subprocess.Popen
    # Native OpenSSL work cannot dispatch the Python SIGXCPU handler before
    # the hard limit. The other literal fixture is a deliberate non-CPU kill.
    code = '''
import os, hashlib, signal
from market_trader.experiment_job_worker import _install_safety
_install_safety({'cpu_seconds':1,'memory_mib':256},os.getppid())
'''+ ("hashlib.pbkdf2_hmac('sha256', b'a', b'b', 200000000)" if native
       else "os.kill(os.getpid(), signal.SIGKILL)")
    children = []
    def launch(command, **kwargs):
        child = original([sys.executable, '-c', code], **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(jobs.subprocess, 'Popen', launch)
    queue = tmp_path / 'queue'
    jobs.submit_job(queue, tmp_path / 'runs', payload(tmp_path),
                    budget={'cpu_seconds': 1, 'wall_seconds': 12, 'memory_mib': 256})
    record = jobs.work_jobs(queue, total_seconds=15)['jobs'][0]
    assert children[0].returncode == -9
    assert record['status'] == ('timed_out' if native else 'failed')
    evidence = record['termination']
    assert evidence['returncode'] == -9
    assert evidence['cpu_hard_limit_seconds'] == 2
    if native:
        soft, hard = evidence['observed_cpu_limit_seconds']
        assert hard == 2 and 1 <= soft <= hard  # Kernel may advance soft on XCPU.
    assert evidence['cpu_limit_exhausted'] is native
    assert (evidence['user_cpu_seconds'] + evidence['system_cpu_seconds'] >= 1.95) is native


@pytest.mark.parametrize('phase', ['allocated', 'before_pending', 'pending', 'running'])
def test_actual_worker_killed_before_executor_has_durable_owner(tmp_path, monkeypatch, phase):
    import subprocess
    import sys
    jobs = api()
    registry = jobs.registry_api
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    config = payload(tmp_path)
    job = jobs.submit_job(queue, runs, config)
    # An unrelated same-config unfinished run must never be selected by a scan.
    def fail(output):
        raise RuntimeError('unrelated fixture')
    with pytest.raises(RuntimeError):
        registry.register_run(runs, config, executor=fail)
    unrelated = registry.list_runs(runs)[0]
    unrelated['status'] = 'running'
    registry._write_record(runs / unrelated['run_id'], unrelated)
    unrelated_bytes = (runs / unrelated['run_id'] / 'run.json').read_bytes()
    code = '''
import os, signal, sys
from market_trader import experiment_registry as registry, experiment_jobs as jobs
from market_trader.experiment_job_worker import main
phase = sys.argv.pop(1)
original_transition = registry._transition
def transition(directory, record, status):
    if phase == 'before_pending' and status == 'pending':
        os.kill(os.getpid(), signal.SIGKILL)
    original_transition(directory, record, status)
    if status == phase:
        os.kill(os.getpid(), signal.SIGKILL)
registry._transition = transition
original_link = jobs._link_run
def link(*args):
    original_link(*args)
    if phase == 'allocated':
        os.kill(os.getpid(), signal.SIGKILL)
jobs._link_run = link
raise SystemExit(main())
'''
    original = subprocess.Popen
    children = []
    def launch(command, **kwargs):
        child = original([sys.executable, '-c', code, phase, *command[3:]], **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(jobs.subprocess, 'Popen', launch)
    result = jobs.work_jobs(queue, total_seconds=15)
    assert children[0].returncode == -9
    record = result['jobs'][0]
    assert record['status'] == 'failed'
    assert record['run_id'] and record['run_id'] != unrelated['run_id']
    owned = runs / record['run_id']
    if phase in {'allocated', 'before_pending'}:
        # A claimed but unpublished empty directory is deliberately not a run.
        assert not (owned / 'run.json').exists()
        assert (owned / 'config.json').exists() is (phase == 'before_pending')
    else:
        assert registry.read_run(runs, record['run_id'])['status'] == 'failed'
    jobs.work_jobs(queue, total_seconds=2)  # Recovery/draining is idempotent.
    assert (runs / unrelated['run_id'] / 'run.json').read_bytes() == unrelated_bytes
    assert all(r['status'] not in {'pending', 'running'} for r in registry.list_runs(runs)
               if r['run_id'] != unrelated['run_id'])


def test_allocated_job_run_link_is_idempotent_and_cannot_be_reassigned(tmp_path):
    jobs = api()
    queue, runs = tmp_path / 'queue', tmp_path / 'runs'
    job = jobs.submit_job(queue, runs, payload(tmp_path))
    with jobs._lock(queue):
        jobs._transition(queue, job, 'running')
    runs.mkdir(mode=0o700)
    first, other = 'run-' + '1' * 32, 'run-' + '2' * 32
    for run_id in (first, other):
        (runs / run_id).mkdir(mode=0o700)
    jobs._link_run(queue, job['job_id'], first)
    events = (queue / job['job_id'] / 'events.jsonl').read_bytes()
    jobs._link_run(queue, job['job_id'], first)
    assert (queue / job['job_id'] / 'events.jsonl').read_bytes() == events
    with pytest.raises(ValueError, match='eligible'):
        jobs._link_run(queue, job['job_id'], other)
    assert jobs.read_job(queue, job['job_id'])['run_id'] == first
    result = jobs.work_jobs(queue)
    assert result['recovered'][0]['status'] == 'interrupted'
    assert jobs.registry_api.list_runs(runs) == []


@pytest.mark.parametrize('usage,observed,expected', [
    (600.0, (600, 600), True), (10.0, (600, 600), False),
    (600.0, None, False), (600.0, (600, 601), False),
])
def test_hard_cap_equal_soft_requires_actual_usage_and_observed_cap(usage, observed, expected):
    from types import SimpleNamespace
    process = SimpleNamespace(returncode=-9, child_cpu_limit=observed,
                              child_rusage=SimpleNamespace(ru_utime=usage, ru_stime=0.0))
    evidence = api()._termination_evidence(process, {'cpu_seconds': 600})
    assert evidence['cpu_hard_limit_seconds'] == 600
    assert evidence['cpu_limit_exhausted'] is expected
