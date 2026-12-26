"""AP9.7: human-readable job labels — draft name + change summary on public items.

Server contract: a submitted job's public item carries the draft name and a
plain-JSON single-change summary; reconcile accepts both legacy (submission_key
only) and extended metadata; invalid label data degrades to None, never crashes.
Legacy jobs without name metadata recover the name from their own bounded
canonical config record (read-only fallback).
"""
import os
import pytest
from uuid import uuid4
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
from market_trader.control_drafts import DraftStore
from market_trader.control_jobs import BUDGET, JobControl
from tests.test_control_web import approved_parent, get, post, token
from tests.test_control_jobs import setup_app, submission, submit, JOBS
from tests.test_control_drafts import request_payload


def _wire_changes(public_changes):
    return [{k: c[k] for k in ('field', 'left', 'right')} for c in public_changes]


def test_submit_status_and_listing_carry_name_and_change_summary(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    draft = post(client, '/control/api/v1/drafts', token(client), json=request_payload())
    assert draft.status_code == 201, draft.text
    public_draft = draft.json['data']
    result = submit(client, dict(draft_id=public_draft['draft_id'],
                                 review_sha256=public_draft['review_sha256'],
                                 acknowledged=True, idempotency_key=str(uuid4())))
    assert result.status_code == 202, result.text
    data = result.json['data']
    job_id = data['job_id']
    assert data['name'] == request_payload()['name'] == 'Variant'
    assert data['changes'] == _wire_changes(public_draft['changes'])
    assert len(data['changes']) == 1
    assert data['changes'][0]['field'] == 'model.learning_rate'
    # Values must stay plain JSON scalars (no Decimal leaking into canonical records).
    for entry in data['changes']:
        assert type(entry['left']) in (str, int, float, list)
        assert type(entry['right']) in (str, int, float, list)
    one = get(client, JOBS + '/' + job_id).json['data']
    assert one['name'] == 'Variant' and one['changes'] == data['changes']
    listing = get(client, JOBS).json['data']
    assert any(i['job_id'] == job_id and i['name'] == 'Variant' for i in listing['items'])


def test_matches_accepts_legacy_and_extended_metadata_but_not_mismatch(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    control = JobControl(DraftStore(values['CONTROL_STATE_ROOT']), values['CONTROL_WORK_ROOT'],
                         [approved_parent[0]], values)
    job_id = 'job-' + 'a' * 32  # shape only; _matches compares fields, not existence
    row = ('key-1', b'identity', 123.0, '2026-12-25', 'queued', job_id, 'sha-1', 'run-1')
    base = dict(job_id=job_id, config_sha256='sha-1', parent_id='run-1',
                registry=str(control.runs), budget=BUDGET)
    legacy = dict(base, metadata={'submission_key': 'key-1'})
    extended = dict(base, metadata={'submission_key': 'key-1', 'name': 'Variant',
                                    'changes': [{'field': 'model.learning_rate',
                                                 'left': 0.001, 'right': '0.002'}]})
    assert control._matches(row, legacy)
    assert control._matches(row, extended)
    assert not control._matches(row, dict(base, metadata={'submission_key': 'key-2'}))
    assert not control._matches(row, dict(base, metadata='not-a-dict'))


def test_public_degrades_invalid_label_data_to_none(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    control = JobControl(DraftStore(values['CONTROL_STATE_ROOT']), values['CONTROL_WORK_ROOT'],
                         [approved_parent[0]], values)
    job_id = 'job-' + 'b' * 32
    row = ('key-1', b'identity', 123.0, '2026-12-25', 'queued', job_id, 'sha-1', 'run-1')
    record = dict(job_id=job_id, status='queued',
                  created_at='2026-12-25T10:00:00+00:00', started_at=None, finished_at=None,
                  cancel_requested=False, termination={},
                  metadata={'submission_key': 'key-1', 'name': 12345, 'changes': 'nope'})
    public = control._public(row, record)
    assert public['name'] is None and public['changes'] is None
    record2 = dict(record, metadata={'submission_key': 'key-1', 'name': 'Fine',
                                     'changes': [{'field': 'model.batch_size',
                                                  'left': 128, 'right': 256}]})
    public2 = control._public(row, record2)
    assert public2['name'] == 'Fine'
    assert public2['changes'] == [{'field': 'model.batch_size', 'left': 128, 'right': 256}]


def test_legacy_job_name_recovered_from_own_config_record(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    control = JobControl(DraftStore(values['CONTROL_STATE_ROOT']), values['CONTROL_WORK_ROOT'],
                         [approved_parent[0]], values)
    job_id = 'job-' + 'c' * 32
    job_dir = control.queue / job_id
    job_dir.mkdir(mode=0o700, parents=True)
    from market_trader import experiment_registry as registry_api
    config_path = job_dir / 'config.json'
    config_path.write_bytes(registry_api._encode({'name': 'Weight decay von 0.0001 auf 0.001', 'seed': 7}))
    os.chmod(config_path, 0o600)
    row = ('key-1', b'identity', 123.0, '2026-12-25', 'completed', job_id, 'sha-1', 'run-1')
    record = dict(job_id=job_id, status='completed',
                  created_at='2026-12-25T10:00:00+00:00', started_at=None, finished_at=None,
                  cancel_requested=False, termination={},
                  metadata={'submission_key': 'key-1'})  # legacy: no name in metadata
    public = control._public(row, record)
    assert public['name'] == 'Weight decay von 0.0001 auf 0.001'
    assert public['changes'] is None
    # A corrupt config record degrades to None, never crashes.
    config_path.write_bytes(b'not canonical json')
    public2 = control._public(row, record)
    assert public2['name'] is None
    # A missing job directory degrades to None as well.
    import shutil
    shutil.rmtree(job_dir)
    public3 = control._public(row, record)
    assert public3['name'] is None


def test_legacy_name_recovery_fail_closed_and_precedence(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    control = JobControl(DraftStore(values['CONTROL_STATE_ROOT']), values['CONTROL_WORK_ROOT'],
                         [approved_parent[0]], values)
    job_id = 'job-' + 'd' * 32
    job_dir = control.queue / job_id
    job_dir.mkdir(mode=0o700, parents=True)
    config_path = job_dir / 'config.json'
    from market_trader import experiment_registry as registry_api
    row = ('key-1', b'identity', 123.0, '2026-12-25', 'completed', job_id, 'sha-1', 'run-1')
    legacy = dict(job_id=job_id, status='completed',
                  created_at='2026-12-25T10:00:00+00:00', started_at=None, finished_at=None,
                  cancel_requested=False, termination={},
                  metadata={'submission_key': 'key-1'})

    # A deeply nested but under-size-limit config must not raise RecursionError
    # out of _public (review AP9.7b blocker); it degrades to None. 1200-deep
    # empty arrays are valid JSON (json.loads accepts) but exceed the recursive
    # _json_value walk's stack, raising RecursionError inside jobs._read.
    config_path.write_bytes(b'[' * 1200 + b']' * 1200)
    os.chmod(config_path, 0o600)
    assert control._public(row, legacy)['name'] is None

    # Invalid metadata name + valid config recovers the config name.
    config_path.write_bytes(registry_api._encode({'name': 'Recovered name', 'seed': 1}))
    os.chmod(config_path, 0o600)
    bad_meta = dict(legacy, metadata={'submission_key': 'key-1', 'name': 999})
    assert control._public(row, bad_meta)['name'] == 'Recovered name'

    # Valid metadata name wins; the config is not consulted (precedence).
    good_meta = dict(legacy, metadata={'submission_key': 'key-1', 'name': 'Metadata name'})
    config_path.write_bytes(registry_api._encode({'name': 'Config name', 'seed': 1}))
    os.chmod(config_path, 0o600)
    assert control._public(row, good_meta)['name'] == 'Metadata name'


def test_hypothesis_exposed_and_recovered(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    control = JobControl(DraftStore(values['CONTROL_STATE_ROOT']), values['CONTROL_WORK_ROOT'],
                         [approved_parent[0]], values)
    job_id = 'job-' + 'e' * 32
    job_dir = control.queue / job_id
    job_dir.mkdir(mode=0o700, parents=True)
    from market_trader import experiment_registry as registry_api
    config_path = job_dir / 'config.json'
    config_path.write_bytes(registry_api._encode({'name': 'N', 'hypothesis': 'Gröserer batch was passiert?', 'seed': 1}))
    os.chmod(config_path, 0o600)
    row = ('key-1', b'identity', 123.0, '2026-12-25', 'completed', job_id, 'sha-1', 'run-1')
    # Legacy job (no metadata name/hypothesis): both recovered from the config record.
    legacy = dict(job_id=job_id, status='completed',
                  created_at='2026-12-25T10:00:00+00:00', started_at=None, finished_at=None,
                  cancel_requested=False, termination={}, metadata={'submission_key': 'key-1'})
    public = control._public(row, legacy)
    assert public['name'] == 'N'
    assert public['hypothesis'] == 'Gröserer batch was passiert?'
    # Metadata hypothesis wins over config; invalid hypothesis degrades to None.
    meta_h = dict(legacy, metadata={'submission_key': 'key-1', 'name': 'N', 'hypothesis': 'From metadata'})
    assert control._public(row, meta_h)['hypothesis'] == 'From metadata'
    bad_h = dict(legacy, metadata={'submission_key': 'key-1', 'name': 'N', 'hypothesis': 12345})
    config_path.write_bytes(registry_api._encode({'name': 'N', 'hypothesis': 'Config hypo', 'seed': 1}))
    os.chmod(config_path, 0o600)
    # invalid metadata hypothesis falls through to the config recovery
    assert control._public(row, bad_h)['hypothesis'] == 'Config hypo'
    # record-None projection carries hypothesis=None
    none_public = control._public(row)
    assert none_public['hypothesis'] is None


def test_submit_carries_hypothesis_in_metadata(tmp_path, approved_parent):
    app, values = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    draft = post(client, '/control/api/v1/drafts', token(client), json=request_payload())
    assert draft.status_code == 201, draft.text
    public_draft = draft.json['data']
    result = submit(client, dict(draft_id=public_draft['draft_id'],
                                 review_sha256=public_draft['review_sha256'],
                                 acknowledged=True, idempotency_key=str(uuid4())))
    assert result.status_code == 202, result.text
    data = result.json['data']
    assert data['name'] == request_payload()['name']
    assert data['hypothesis'] == request_payload()['hypothesis']
