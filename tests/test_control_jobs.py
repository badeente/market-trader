"""AP9.3 vertical submission HTTP slice: synthetic parent, no worker/fit."""
import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4
import pytest
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
from tests.test_control_web import approved_parent, config, factory, get, token, post, files
from tests.test_control_drafts import request_payload

JOBS = '/control/api/v1/jobs'


def setup_app(tmp_path, approved_parent):
    root = tmp_path / 'work'
    root.mkdir(mode=0o700, exist_ok=True)
    state = root / 'state'
    state.mkdir(mode=0o700, exist_ok=True)
    values = config(tmp_path, CONTROL_STAGE='AP9.3', CONTROL_STATE_ROOT=state,
                    CONTROL_WORK_ROOT=root, CONTROL_PARENT_CATALOG=[approved_parent[0]])
    return factory()(values), values


def submission(client):
    draft = post(client, '/control/api/v1/drafts', token(client), json=request_payload())
    assert draft.status_code == 201, draft.text
    public = draft.json['data']
    return dict(draft_id=public['draft_id'], review_sha256=public['review_sha256'],
                acknowledged=True, idempotency_key=str(uuid4()))


def submit(client, body):
    return post(client, JOBS, token(client), json=body)


def test_submit_replay_restart_conflict_and_queued_cancel(tmp_path, approved_parent):
    before = files(approved_parent[0]['registry'])
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    result = submit(client, body)
    assert result.status_code == 202, result.text
    job = result.json['data']
    assert job['status'] == 'queued' and job['job_id'].startswith('job-')
    restarted = factory()(values).test_client()
    replay = submit(restarted, body)
    assert replay.status_code == 200 and replay.json == result.json
    conflict = submit(restarted, dict(body, acknowledged=False))
    assert conflict.status_code == 409 and conflict.json['error']['code'] == 'idempotency_conflict'
    assert len(list((values['CONTROL_WORK_ROOT'] / 'queue').glob('job-*'))) == 1
    assert get(client, JOBS + '/' + job['job_id']).json == result.json
    listing = get(client, JOBS + '?limit=1').json['data']
    assert listing['items'] == [job] and listing['next_cursor'] is None
    cancelled = post(client, JOBS + '/' + job['job_id'] + '/cancel', token(client), json={})
    assert cancelled.status_code == 200 and cancelled.json['data']['status'] == 'cancelled'
    assert get(client, JOBS + '/' + job['job_id'] + '/result').json['error']['code'] == 'result_not_ready'
    assert files(approved_parent[0]['registry']) == before
    copied = values['CONTROL_WORK_ROOT'] / 'runs' / approved_parent[0]['run_id']
    assert copied.is_dir()
    for path in copied.rglob('*'):
        if path.is_file():
            original = approved_parent[0]['registry'] / path.relative_to(copied.parent)
            assert path.read_bytes() == original.read_bytes()
            assert path.stat().st_ino != original.stat().st_ino and path.stat().st_nlink == 1
    for private in (str(tmp_path), 'source_csv', 'registry', 'traceback'):
        assert private not in result.text


def test_parallel_same_key_lost_ack_allocates_once(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    body = submission(app.test_client())
    def request(_):
        return submit(app.test_client(), body)
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(request, range(4)))
    assert all(r.status_code in {200, 202, 503} for r in responses)
    assert sum(r.status_code == 202 for r in responses) == 1
    # Finite SQLite contention is explicitly allowed; replay the same key,
    # never manufacture a replacement submission after an uncertain response.
    responses = [submit(app.test_client(), body) if r.status_code == 503 else r for r in responses]
    assert all(r.status_code in {200, 202} for r in responses)
    assert len({r.json['data']['job_id'] for r in responses}) == 1
    assert len(list((values['CONTROL_WORK_ROOT'] / 'queue').glob('job-*'))) == 1


def test_finite_admission_lock_contention_is_retryable_without_new_key(tmp_path, approved_parent):
    from market_trader import experiment_jobs as jobs
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    with jobs._lock(values['CONTROL_WORK_ROOT'], '.admission.lock'):
        response = submit(client, body)
    assert response.status_code == 503, response.text
    assert response.json['error']['code'] == 'state_unavailable'
    assert not list((values['CONTROL_WORK_ROOT'] / 'queue').glob('job-*'))
    admitted = submit(client, body)
    assert admitted.status_code == 202
    replay = submit(client, body)
    assert replay.status_code == 200 and replay.json == admitted.json


def test_managed_queue_rejects_unguarded_legacy_submit_and_drain(tmp_path, approved_parent):
    from market_trader import experiment_jobs as jobs
    app, values = setup_app(tmp_path, approved_parent)
    body = submission(app.test_client())
    assert submit(app.test_client(), body).status_code == 202
    root = values['CONTROL_WORK_ROOT']
    with pytest.raises(ValueError, match='managed queue'):
        jobs.submit_job(root / 'queue', root / 'runs', approved_parent[1])
    with pytest.raises(ValueError, match='managed queue'):
        jobs.work_jobs(root / 'queue', total_seconds=1)
