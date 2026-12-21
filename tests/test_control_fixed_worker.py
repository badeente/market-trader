"""Fixed training-interpreter controller exercised against synthetic invalid input."""
import json
from pathlib import Path
import subprocess
import pytest
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
from tests.test_control_web import approved_parent, get
from tests.test_control_jobs import setup_app, submission, submit, JOBS


def test_fixed_training_controller_scrubs_environment_and_preserves_run_link(tmp_path, approved_parent):
    from market_trader.control_worker import TRAINING_PYTHON
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    result = submit(client, submission(client))
    assert result.status_code == 202
    job_id = result.json['data']['job_id']
    configuration = dict(approved=True, work_root=str(values['CONTROL_WORK_ROOT']),
                         state_root=str(values['CONTROL_STATE_ROOT']),
                         parent_catalog=[{**entry, 'registry': str(entry['registry'])} for entry in values['CONTROL_PARENT_CATALOG']])
    source = Path(__file__).resolve().parents[1] / 'src'
    # The existing training environment is NOT installed/modified. Trusted source
    # cwd makes its fixed child execute this checkout without PYTHONPATH; normal
    # operation requires the separately reviewed installed wheel.
    script = r'''
import json, os, sys
from market_trader import experiment_jobs as jobs
jobs.host_lease_root=lambda:jobs._root(jobs.Path(json.loads(sys.argv[1])['work_root'])/'test-host-lease',create=True)
from market_trader.control_worker import run_once, scrubbed_environment
native=jobs.subprocess.Popen
observed=[]
def launch(command, **kwargs):
    expected=scrubbed_environment()
    actual=kwargs['env']
    assert set(actual)==set(expected)|{'MARKET_TRADER_WORKER_FD','MARKET_TRADER_WORKER_PARENT','MARKET_TRADER_HOST_FD','MARKET_TRADER_HOST_LOCK'}
    assert all(actual[k]==v for k,v in expected.items())
    assert len(kwargs['pass_fds'])==2
    observed.append(True)
    return native(command,**kwargs)
jobs.subprocess.Popen=launch
os.environ['OPENAI_API_KEY']='synthetic-must-not-leak'
os.environ['SECRET_KEY']='synthetic-must-not-leak'
result=run_once(json.loads(sys.argv[1]))
assert result['processed']==1 and len(observed)==1
job=result['jobs'][0]
assert job['status']=='failed' and job['run_id']
run=jobs.registry_api.read_run(jobs.Path(job['registry']),job['run_id'])
assert run['status']=='failed' and run['parent_id']==job['parent_id'] and run['config_sha256']==job['config_sha256']
print(json.dumps({'status':job['status'],'linked':True,'scrubbed':True}))
'''
    completed = subprocess.run([TRAINING_PYTHON, '-c', script, json.dumps(configuration)],
                               cwd=source, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout) == dict(status='failed', linked=True, scrubbed=True)
    public = get(client, JOBS + '/' + job_id).json['data']
    assert public['status'] == 'failed' and public['cpu_seconds'] is not None


def test_http_running_cancel_of_fixed_training_fifo_worker(tmp_path, approved_parent):
    import errno
    import os
    import signal
    import time
    from tests.test_control_web import token, post
    from market_trader.control_worker import TRAINING_PYTHON
    source_fifo = Path(approved_parent[1]['source_csv'])
    os.mkfifo(source_fifo)
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    response = submit(client, submission(client))
    assert response.status_code == 202
    job_id = response.json['data']['job_id']
    configuration = dict(approved=True, work_root=str(values['CONTROL_WORK_ROOT']),
                         state_root=str(values['CONTROL_STATE_ROOT']),
                         parent_catalog=[{**entry, 'registry': str(entry['registry'])} for entry in values['CONTROL_PARENT_CATALOG']])
    script = 'import json,sys; from market_trader import experiment_jobs as jobs; jobs.host_lease_root=lambda:jobs._root(jobs.Path(json.loads(sys.argv[1])["work_root"])/"test-host-lease",create=True); from market_trader.control_worker import run_once; r=run_once(json.loads(sys.argv[1])); print(json.dumps({"status":r["jobs"][0]["status"],"run_id":r["jobs"][0]["run_id"]}))'
    writer = None
    with (tmp_path / 'controller.out').open('wb') as stdout, (tmp_path / 'controller.err').open('wb') as stderr:
        owner = subprocess.Popen([TRAINING_PYTHON, '-c', script, json.dumps(configuration)],
                                 cwd=Path(__file__).resolve().parents[1] / 'src',
                                 stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    writer = os.open(source_fifo, os.O_WRONLY | os.O_NONBLOCK)
                    break
                except OSError as exc:
                    if exc.errno != errno.ENXIO:
                        raise
                assert owner.poll() is None, (tmp_path / 'controller.err').read_text()
                time.sleep(0.02)
            assert writer is not None, 'native training interpreter did not reach FIFO'
            running = get(client, JOBS + '/' + job_id).json['data']
            assert running['status'] == 'running' and running['elapsed_seconds'] >= 0
            cancelled = post(client, JOBS + '/' + job_id + '/cancel', token(client), json={})
            assert cancelled.status_code == 200 and cancelled.json['data']['cancel_requested'] is True
            owner.wait(timeout=10)
            assert owner.returncode == 0, (tmp_path / 'controller.err').read_text()
        finally:
            try:
                if owner.returncode is None:
                    os.killpg(owner.pid, signal.SIGKILL)
                    owner.wait(timeout=4)
            finally:
                if writer is not None:
                    os.close(writer)
    evidence = json.loads((tmp_path / 'controller.out').read_text())
    assert evidence['status'] == 'cancelled' and evidence['run_id'].startswith('run-')
    final = get(client, JOBS + '/' + job_id).json['data']
    assert final['status'] == 'cancelled' and final['cpu_seconds'] is not None


def test_worker_blocks_corrupt_confirmation_without_allocating_run(tmp_path, approved_parent):
    from market_trader.control_drafts import DraftStore
    from market_trader.control_worker import TRAINING_PYTHON
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    result = submit(client, body)
    assert result.status_code == 202
    store = DraftStore(values['CONTROL_STATE_ROOT'])
    with store.connect() as db:
        raw = db.execute('SELECT body FROM drafts WHERE id=?', (body['draft_id'],)).fetchone()[0]
        private = json.loads(raw)
        private['context']['code']['control_jobs.py'] = 'sha256:' + '0' * 64
        db.execute('UPDATE drafts SET body=? WHERE id=?', (json.dumps(private), body['draft_id']))
    configuration = dict(approved=True, work_root=str(values['CONTROL_WORK_ROOT']),
                         state_root=str(values['CONTROL_STATE_ROOT']),
                         parent_catalog=[{**entry, 'registry': str(entry['registry'])} for entry in values['CONTROL_PARENT_CATALOG']])
    script = 'import json,sys; from market_trader import experiment_jobs as jobs; jobs.host_lease_root=lambda:jobs._root(jobs.Path(json.loads(sys.argv[1])["work_root"])/"test-host-lease",create=True); from market_trader.control_worker import run_once; run_once(json.loads(sys.argv[1]))'
    finished = subprocess.run([TRAINING_PYTHON, '-c', script, json.dumps(configuration)],
                              cwd=Path(__file__).resolve().parents[1] / 'src',
                              text=True, capture_output=True, timeout=20)
    assert finished.returncode != 0, 'corrupt confirmation was executed'
    assert len(list((values['CONTROL_WORK_ROOT'] / 'runs').glob('run-*'))) == 1
    assert get(client, JOBS + '/' + result.json['data']['job_id']).json['data']['status'] == 'queued'
