"""AP9 exact limits, corrupt allocations and replay-first ordering."""
import json
from uuid import uuid4
import pytest
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
from tests.test_control_web import approved_parent, get, token, post
from tests.test_control_jobs import setup_app, submission, submit, JOBS
from market_trader.control_drafts import DraftStore


def test_known_mapping_precedes_expiry_context_slots_and_storage(tmp_path, approved_parent, monkeypatch):
    from market_trader.control_drafts import DraftError
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    original = submit(client, body)
    assert original.status_code == 202
    state = DraftStore(values['CONTROL_STATE_ROOT'])
    with state.connect() as db:
        db.execute('UPDATE drafts SET expires=0')
    def no_space(self):
        raise DraftError(429, 'storage_quota', 'No new storage')
    monkeypatch.setattr(DraftStore, '_capacity', no_space)
    replay = submit(client, body)
    assert replay.status_code == 200 and replay.json == original.json


def test_two_queue_slots_and_cancel_frees_slot(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    bodies = [submission(client) for _ in range(3)]
    first, second = [submit(client, b) for b in bodies[:2]]
    assert first.status_code == second.status_code == 202
    full = submit(client, bodies[2])
    assert full.status_code == 429 and full.json['error']['code'] == 'queue_quota'
    assert post(client, JOBS + '/' + first.json['data']['job_id'] + '/cancel', token(client), json={}).status_code == 200
    assert submit(client, bodies[2]).status_code == 202
    assert len(list((values['CONTROL_WORK_ROOT'] / 'queue').glob('job-*'))) == 3


@pytest.mark.parametrize('kind', ['missing', 'corrupt', 'orphan'])
def test_all_allocations_reconciled_and_corruption_blocks_new_work(tmp_path, approved_parent, kind):
    from market_trader.control_jobs import JobControl
    from market_trader.control_drafts import DraftError
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    original = submit(client, body).json['data']
    queue = values['CONTROL_WORK_ROOT'] / 'queue'
    record = queue / original['job_id'] / 'job.json'
    if kind == 'missing':
        record.unlink()
    elif kind == 'corrupt':
        record.write_text('{}')
    else:
        (queue / ('job-' + 'e' * 32)).mkdir(mode=0o700)
    before = sorted(p.name for p in queue.glob('job-*'))
    control = JobControl(DraftStore(values['CONTROL_STATE_ROOT']), values['CONTROL_WORK_ROOT'], values['CONTROL_PARENT_CATALOG'], values)
    with pytest.raises(DraftError):
        control.reconcile()
    next_body = submission(client)
    result = submit(client, next_body)
    assert result.status_code == 409 and result.json['error']['code'] == 'submission_unresolved'
    assert sorted(p.name for p in queue.glob('job-*')) == before


@pytest.mark.parametrize('key', [str(uuid4()).upper(), '0' * 32, '00000000-0000-1000-8000-000000000000', '', None, True])
def test_only_canonical_uuid4_is_accepted(tmp_path, approved_parent, key):
    app, values = setup_app(tmp_path, approved_parent)
    body = submission(app.test_client())
    result = submit(app.test_client(), dict(body, idempotency_key=key))
    assert result.status_code == 422
    assert not list((values['CONTROL_WORK_ROOT'] / 'queue').glob('job-*'))


@pytest.mark.parametrize('query', ['limit=0', 'limit=101', 'cursor=-1', 'limit=1&limit=2', 'other=1', 'cursor=nan'])
def test_status_pagination_strictly_bounded(tmp_path, approved_parent, query):
    app, _ = setup_app(tmp_path, approved_parent)
    assert get(app.test_client(), JOBS + '?' + query).status_code == 400


def test_public_status_reports_actual_cpu_and_elapsed_not_secret_metadata(tmp_path, approved_parent):
    from market_trader import experiment_jobs as jobs
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    result = submit(client, submission(client)).json['data']
    path = values['CONTROL_WORK_ROOT'] / 'queue' / result['job_id'] / 'job.json'
    record = jobs._read(path)
    record.update(status='failed', started_at='2026-12-20T01:00:00+00:00', finished_at='2026-12-20T01:00:03+00:00',
                  termination={'user_cpu_seconds': 1.25, 'system_cpu_seconds': 0.75})
    jobs._write(path, record)
    public = get(client, JOBS + '/' + result['job_id']).json['data']
    assert public['cpu_seconds'] == 2.0 and public['elapsed_seconds'] == 3.0
    record['started_at'] = '/private/secret'
    jobs._write(path, record)
    response = get(client, JOBS + '/' + result['job_id'])
    assert '/private/secret' not in response.text
    assert response.json['data']['status'] == 'unresolved'


def test_completed_cancel_uses_metadata_not_registry_artifacts(tmp_path, approved_parent, monkeypatch):
    from market_trader import experiment_jobs as jobs
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    result = submit(client, submission(client)).json['data']
    path = values['CONTROL_WORK_ROOT'] / 'queue' / result['job_id'] / 'job.json'
    record = jobs._read(path)
    record.update(status='completed', run_id='run-' + 'f' * 32)
    jobs._write(path, record)
    def forbidden(*args, **kwargs):
        raise AssertionError('no full artifact traversal in HTTP')
    monkeypatch.setattr(jobs.registry_api, 'read_run', forbidden)
    response = post(client, JOBS + '/' + result['job_id'] + '/cancel', token(client), json={})
    assert response.status_code == 200 and response.json['data']['status'] == 'completed'


@pytest.mark.parametrize('count,day,code', [(20, 'today', 'daily_quota'), (1000, 'old', 'mapping_quota')])
def test_exact_durable_ledger_budgets_and_replay_first(tmp_path, approved_parent, count, day, code):
    import time
    from datetime import datetime, timezone
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    original = submit(client, body)
    new_body = submission(client)
    store = DraftStore(values['CONTROL_STATE_ROOT'])
    date = datetime.now(timezone.utc).date().isoformat() if day == 'today' else '2000-01-01'
    # Synthetic durable reservations are legitimate consumed mappings, not
    # executable jobs. A full table/day must reject before any allocation.
    with store.connect() as db:
        db.executemany('INSERT INTO intents(key,payload,created,day,state,job_id,config_sha256,parent_id) VALUES (?,?,?,?,?,?,?,?)',
                       [(str(uuid4()), '{}', time.time(), date, 'reserved', None, None, None) for _ in range(count - 1)])
    result = submit(client, new_body)
    assert result.status_code == 429 and result.json['error']['code'] == code
    replay = submit(client, body)
    assert replay.status_code == 200 and replay.json == original.json
    assert len(list((values['CONTROL_WORK_ROOT'] / 'queue').glob('job-*'))) == 1


def test_ten_gib_work_root_rejects_sparse_synthetic_allocation(tmp_path, approved_parent):
    import os
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    path = values['CONTROL_WORK_ROOT'] / 'sparse-budget'
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.ftruncate(fd, 10 * 1024**3)
    finally:
        os.close(fd)
    result = submit(client, body)
    assert result.status_code == 429 and result.json['error']['code'] == 'storage_quota'
    assert not list((values['CONTROL_WORK_ROOT'] / 'queue').glob('job-*'))


def test_two_gib_free_space_is_checked_on_work_filesystem(tmp_path, approved_parent, monkeypatch):
    import os
    from types import SimpleNamespace
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    native = os.statvfs
    def space(path):
        if Path(path) == values['CONTROL_WORK_ROOT']:
            return SimpleNamespace(f_bavail=2 * 1024**3 - 1, f_frsize=1)
        return native(path)
    from pathlib import Path
    monkeypatch.setattr(os, 'statvfs', space)
    result = submit(client, body)
    assert result.status_code == 429 and result.json['error']['code'] == 'storage_quota'
    assert not list((values['CONTROL_WORK_ROOT'] / 'queue').glob('job-*'))
