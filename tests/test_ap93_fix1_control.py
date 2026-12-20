"""AP9.3 fix cycle 1 (Control): pre-allocation rejection, draft guard, limits."""
import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
from tests.test_control_web import approved_parent, get, token, post
from tests.test_control_jobs import setup_app, submission, submit, JOBS
from market_trader import experiment_jobs as jobs
from market_trader import control_jobs
from market_trader.control_drafts import DraftError, DraftStore
from market_trader.control_jobs import JobControl

GIB = 1024**3


def control_for(values):
    return JobControl(DraftStore(values['CONTROL_STATE_ROOT']), values['CONTROL_WORK_ROOT'],
                      values['CONTROL_PARENT_CATALOG'], values)


def intent(values, key):
    with DraftStore(values['CONTROL_STATE_ROOT']).connect() as db:
        return db.execute('SELECT state, job_id FROM intents WHERE key=?', (key,)).fetchone()


def job_dirs(values):
    return sorted(p.name for p in (values['CONTROL_WORK_ROOT'] / 'queue').glob('job-*'))


@pytest.mark.parametrize('kind,status,code', [('busy', 409, 'submission_rejected'),
                                              ('prepare', 409, 'submission_rejected'),
                                              ('admission', 429, 'queue_quota')])
def test_pre_allocation_failure_is_terminal_rejection_that_never_blocks(
        tmp_path, approved_parent, monkeypatch, kind, status, code):
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    failed, other, again = submission(client), submission(client), submission(client)
    state = {'submit': 0, 'prepare': 0}
    real_submit, real_prepare = jobs.submit_job, jobs._prepare
    def submit_job(*args, **kwargs):
        state['submit'] += 1
        if state['submit'] == 1 and kind == 'busy':
            raise jobs.QueueBusy('queue lock busy')
        if state['submit'] == 1 and kind == 'admission':
            raise DraftError(429, 'queue_quota', 'quota')
        return real_submit(*args, **kwargs)
    def prepare(*args, **kwargs):
        state['prepare'] += 1
        if state['prepare'] == 1 and kind == 'prepare':
            raise ValueError('copied parent unreadable /private/path')
        return real_prepare(*args, **kwargs)
    monkeypatch.setattr(jobs, 'submit_job', submit_job)
    monkeypatch.setattr(jobs, '_prepare', prepare)
    result = submit(client, failed)
    assert result.status_code == status and result.json['error']['code'] == code, result.text
    assert '/private' not in result.text
    assert tuple(intent(values, failed['idempotency_key'])) == ('rejected', None)
    assert job_dirs(values) == []
    calls = dict(state)
    replay = [submit(client, failed) for _ in range(2)]
    assert [r.status_code for r in replay] == [409, 409]
    assert all(r.json['error']['code'] == 'submission_rejected' for r in replay)
    assert replay[0].json == replay[1].json and state == calls  # no second admission/allocation attempt
    assert submit(client, dict(failed, acknowledged=False)).json['error']['code'] == 'idempotency_conflict'
    admitted = submit(client, other)
    assert admitted.status_code == 202, admitted.text
    assert len(control_for(values).reconcile()) == 1  # rejected row is not unresolved
    listing = get(client, JOBS + '?limit=10').json['data']['items']
    assert [item['status'] for item in listing] == ['rejected', 'queued']
    assert listing[0]['job_id'] is None and '/private' not in json.dumps(listing)
    # The rejected key does not hold the draft: exactly one new job per draft.
    assert submit(client, dict(failed, idempotency_key=str(uuid4()))).status_code == 202
    assert len(job_dirs(values)) == 2
    with DraftStore(values['CONTROL_STATE_ROOT']).connect() as db:
        assert db.execute('SELECT count(*) FROM intents').fetchone()[0] == 3


def test_failure_after_allocation_start_stays_blocking_and_never_reallocates(tmp_path, approved_parent, monkeypatch):
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    first, second = submission(client), submission(client)
    def allocate(*args, **kwargs):
        raise OSError('disk failure after admission returned')
    monkeypatch.setattr(jobs, '_allocate', allocate)
    failed = submit(client, first)
    assert failed.status_code == 409 and failed.json['error']['code'] == 'submission_unresolved'
    assert tuple(intent(values, first['idempotency_key'])) == ('reserved', None)
    monkeypatch.undo()
    blocked = submit(client, second)
    assert blocked.status_code == 409 and blocked.json['error']['code'] == 'submission_unresolved'
    replay = submit(client, first)
    assert replay.status_code == 200 and replay.json['data']['status'] == 'unresolved'
    assert job_dirs(values) == []


def test_second_key_for_same_draft_is_rejected_without_allocation(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    original = submit(client, body)
    assert original.status_code == 202
    # Deleted localStorage / second tab: a fresh valid key for the same draft.
    second = submit(client, dict(body, idempotency_key=str(uuid4())))
    assert second.status_code == 409 and second.json['error']['code'] == 'draft_already_submitted'
    assert 'job-' not in second.text and str(tmp_path) not in second.text
    assert len(job_dirs(values)) == 1
    with DraftStore(values['CONTROL_STATE_ROOT']).connect() as db:
        assert db.execute('SELECT count(*) FROM intents').fetchone()[0] == 1
    replay = submit(client, body)  # exact key replay still first
    assert replay.status_code == 200 and replay.json == original.json


def test_draft_guard_covers_legacy_rows_created_before_the_column(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    assert submit(client, body).status_code == 202
    with DraftStore(values['CONTROL_STATE_ROOT']).connect() as db:
        db.execute('DROP INDEX IF EXISTS intents_open_draft')
        db.execute('ALTER TABLE intents DROP COLUMN draft_id')
    restarted = JobControl(DraftStore(values['CONTROL_STATE_ROOT']), values['CONTROL_WORK_ROOT'],
                           values['CONTROL_PARENT_CATALOG'], values)  # compatible creation/ALTER + backfill
    with pytest.raises(DraftError) as caught:
        restarted.submit(dict(body, idempotency_key=str(uuid4())))
    assert caught.value.code == 'draft_already_submitted'
    assert len(job_dirs(values)) == 1


def test_database_uniqueness_is_the_draft_guard_even_if_check_is_bypassed(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    assert submit(client, body).status_code == 202
    with pytest.raises(DraftError) as caught:  # store maps sqlite IntegrityError
        with DraftStore(values['CONTROL_STATE_ROOT']).connect() as db:
            db.execute("INSERT INTO intents(key,payload,created,day,state,job_id,config_sha256,parent_id,draft_id) VALUES (?,?,?,?,?,?,?,?,?)",
                       (str(uuid4()), '{}', 1.0, '2026-01-01', 'reserved', None, None, None, body['draft_id']))
    assert isinstance(caught.value.__cause__, __import__('sqlite3').IntegrityError)


def test_confirmation_verification_is_bounded_with_a_thousand_history_rows(tmp_path, approved_parent, monkeypatch):
    import time
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    for _ in range(2):
        assert submit(client, submission(client)).status_code == 202
    store = DraftStore(values['CONTROL_STATE_ROOT'])
    with store.connect() as db:
        db.executemany("INSERT INTO intents(key,payload,created,day,state,job_id,config_sha256,parent_id) VALUES (?,?,?,?,?,?,?,?)",
                       [(str(uuid4()), '{}', time.time(), '2000-01-01', 'rejected', None, None, None) for _ in range(997)])
    control = control_for(values)
    counts = {'code': 0, 'parent': 0}
    real_code, real_read = control_jobs.source_identity, jobs.registry_api.read_run
    def code():
        counts['code'] += 1
        return real_code()
    def read(*args, **kwargs):
        counts['parent'] += 1
        return real_read(*args, **kwargs)
    monkeypatch.setattr(control_jobs, 'source_identity', code)
    monkeypatch.setattr(jobs.registry_api, 'read_run', read)
    with jobs._lock(control.queue):
        records, bad = control.reconcile_locked()
        assert not bad and len(records) == 2
        control.verify_confirmations_locked(records)
        control.verify_confirmations_locked(records)
    assert counts == {'code': 1, 'parent': 2}  # code hashed once per run, parent once per call


def test_copy_closes_source_fd_when_destination_open_fails(tmp_path, approved_parent, monkeypatch):
    app, values = setup_app(tmp_path, approved_parent)
    control = control_for(values)
    entry = values['CONTROL_PARENT_CATALOG'][0]
    real, sources = os.open, []
    def fake(path, flags, *args, **kwargs):
        text = str(path)
        if flags & os.O_CREAT and '.import-' in text:
            raise OSError(errno.ENOSPC, 'injected')
        fd = real(path, flags, *args, **kwargs)
        if text.startswith(str(entry['registry'])) and flags & os.O_NONBLOCK:
            sources.append(fd)
        return fd
    monkeypatch.setattr(os, 'open', fake)
    with pytest.raises(OSError):
        control._copy_parent(entry)
    monkeypatch.undo()
    assert sources
    with pytest.raises(OSError):
        os.fstat(sources[-1])  # closed, not leaked


def tree_size(root):
    total = 0
    for child in Path(root).iterdir():
        info = child.lstat()
        total += info.st_size
        if child.is_dir():
            total += tree_size(child)
    return total


def source_bytes(entry):
    return sum(p.stat().st_size for p in (entry['registry'] / entry['run_id']).rglob('*') if p.is_file())


@pytest.mark.parametrize('delta,status', [(0, 202), (1, 429)])
def test_import_bytes_are_reserved_in_ten_gib_root_check(tmp_path, approved_parent, monkeypatch, delta, status):
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    entry = values['CONTROL_PARENT_CATALOG'][0]
    reserve = source_bytes(entry)
    assert 0 < reserve < 128 * 1024**2
    sparse = values['CONTROL_WORK_ROOT'] / 'sparse-budget'
    fd = os.open(sparse, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    original = JobControl._capacity
    def adjust(self, *args):
        os.ftruncate(fd, 0)
        used = tree_size(values['CONTROL_WORK_ROOT'])
        os.ftruncate(fd, 10 * GIB - reserve - 1 + delta - used)  # root total + import == 10GiB - 1 + delta
        return original(self, *args)
    monkeypatch.setattr(JobControl, '_capacity', adjust)
    try:
        result = submit(client, body)
    finally:
        os.close(fd)
    assert result.status_code == status, result.text
    if status == 429:
        assert result.json['error']['code'] == 'storage_quota' and job_dirs(values) == []


@pytest.mark.parametrize('shortfall,status', [(0, 202), (1, 429)])
def test_import_bytes_are_reserved_in_two_gib_free_space_check(tmp_path, approved_parent, monkeypatch, shortfall, status):
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    reserve = source_bytes(values['CONTROL_PARENT_CATALOG'][0])
    native = os.statvfs
    def space(path):
        if Path(path) == values['CONTROL_WORK_ROOT']:
            return SimpleNamespace(f_bavail=2 * GIB + reserve - shortfall, f_frsize=1)
        return native(path)
    monkeypatch.setattr(os, 'statvfs', space)
    result = submit(client, body)
    assert result.status_code == status, result.text
