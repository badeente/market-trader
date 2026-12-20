"""Abrupt process death at durable submission boundaries, synthetic only."""
import json
import subprocess
import sys
import pytest
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
from tests.test_control_web import approved_parent, factory, get
from tests.test_control_jobs import setup_app, submission, submit

CHILD = r'''
import json, os, sys, re
from pathlib import Path
from market_trader.control_web import create_app
from market_trader import experiment_jobs as jobs
from market_trader.control_jobs import JobControl
v=json.loads(Path(sys.argv[1]).read_text()); v['SECRET_KEY']=bytes.fromhex(v['SECRET_KEY'])
app=create_app(v)
point=sys.argv[2]
if point=='intent':
    jobs.submit_job=lambda *a, **k: os._exit(71)
elif point=='callback':
    native=jobs._write
    def write(path,*a,**k):
        if path.name=='config.json': os._exit(71)
        return native(path,*a,**k)
    jobs._write=write
elif point=='publication':
    jobs._event=lambda *a,**k: os._exit(71)
elif point=='ack':
    native=JobControl.submit
    def submit(self,body):
        native(self,body); os._exit(71)
    JobControl.submit=submit
with app.test_client() as c:
    csrf=re.search(r'<meta name="csrf-token" content="([^\"]+)"',c.get('/control/',base_url=v['CONTROL_ORIGIN'],environ_overrides={'REMOTE_ADDR':'10.6.0.4'}).text).group(1)
    c.post('/control/api/v1/jobs',base_url=v['CONTROL_ORIGIN'],environ_overrides={'REMOTE_ADDR':'10.6.0.4'},headers={'Origin':v['CONTROL_ORIGIN'],'X-CSRFToken':csrf},json=json.loads(sys.argv[3]))
raise SystemExit(72)
'''


@pytest.mark.parametrize('point', ['intent', 'callback', 'publication', 'ack'])
def test_process_death_submission_replay_never_reallocates(tmp_path, approved_parent, point):
    from market_trader.control_jobs import JobControl
    from market_trader.control_drafts import DraftError, DraftStore
    app, values = setup_app(tmp_path, approved_parent)
    body = submission(app.test_client())
    values_file = tmp_path / 'values.json'
    serial = dict(values)
    serial['SECRET_KEY'] = serial['SECRET_KEY'].hex()
    serial['CONTROL_STATE_ROOT'] = str(serial['CONTROL_STATE_ROOT'])
    serial['CONTROL_WORK_ROOT'] = str(serial['CONTROL_WORK_ROOT'])
    serial['CONTROL_PARENT_CATALOG'] = [{**e, 'registry': str(e['registry'])} for e in serial['CONTROL_PARENT_CATALOG']]
    values_file.write_text(json.dumps(serial))
    result = subprocess.run([sys.executable, '-c', CHILD, str(values_file), point, json.dumps(body)],
                            capture_output=True, timeout=20)
    assert result.returncode == 71, result.stderr.decode()
    root = values['CONTROL_WORK_ROOT']
    before = sorted(p.name for p in (root / 'queue').glob('job-*'))
    restarted = factory()(values).test_client()
    replay = submit(restarted, body)
    assert replay.status_code == 200, replay.text
    controller = JobControl(DraftStore(values['CONTROL_STATE_ROOT']), root, values['CONTROL_PARENT_CATALOG'], values)
    if point in {'intent', 'callback'}:
        assert replay.json['data']['status'] == 'unresolved'
        with pytest.raises(DraftError, match='Aufnahme'):
            controller.reconcile()
    else:
        assert replay.json['data']['status'] == 'queued'
        assert len(controller.reconcile()) == 1
    assert sorted(p.name for p in (root / 'queue').glob('job-*')) == before
