"""Parent-owned HTTP execution-boundary and real served-JS regressions."""
import json
from pathlib import Path
import subprocess
import pytest
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
from tests.test_control_web import approved_parent, get, token, post
from tests.test_control_jobs import setup_app, submission, submit, JOBS


@pytest.mark.parametrize('case,expected', [
    ('terminal', {'terminal': 7, 'active_polling': True}),
    ('cancel', {'cancel_reenabled': True, 'no_auto_retry': True}),
])
def test_served_jobs_script_stops_terminal_polling_and_recovers_cancel(tmp_path, approved_parent, case, expected):
    app, _ = setup_app(tmp_path, approved_parent)
    script = get(app.test_client(), '/control/static/jobs.js')
    assert script.status_code == 200
    result = subprocess.run(['node', str(Path(__file__).with_name('ap93_validation_jobs_js.cjs'))],
                            input=json.dumps({'script': script.text, 'case': case}),
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == expected


def test_all_http_job_actions_are_execution_free(tmp_path, approved_parent, monkeypatch):
    from market_trader import experiment_jobs as jobs
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError('HTTP must never launch or drain workers')
    monkeypatch.setattr(jobs, 'work_jobs', forbidden)
    monkeypatch.setattr(jobs.subprocess, 'Popen', forbidden)
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    accepted = submit(client, body)
    assert accepted.status_code == 202
    job = accepted.json['data']
    assert job['status'] == 'queued'
    replay = submit(client, body)
    assert replay.status_code == 200 and replay.json == accepted.json
    assert get(client, '/control/jobs').status_code == 200
    assert get(client, JOBS).json['data']['items'] == [job]
    assert get(client, JOBS + '/' + job['job_id']).json == accepted.json
    result = get(client, JOBS + '/' + job['job_id'] + '/result')
    assert result.status_code == 409 and result.json['error']['code'] == 'result_not_ready'
    cancelled = post(client, JOBS + '/' + job['job_id'] + '/cancel', token(client), json={})
    assert cancelled.status_code == 200 and cancelled.json['data']['status'] == 'cancelled'
    assert calls == []
    assert len(list((values['CONTROL_WORK_ROOT'] / 'queue').glob('job-*'))) == 1
    assert len(list((values['CONTROL_WORK_ROOT'] / 'runs').glob('run-*'))) == 1  # approved parent copy only
