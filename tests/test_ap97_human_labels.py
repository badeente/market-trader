"""AP9.7: human-readable job labels — draft name + change summary on public items.

Server contract: a submitted job's public item carries the draft name and a
plain-JSON single-change summary; reconcile accepts both legacy (submission_key
only) and extended metadata; invalid label data degrades to None, never crashes.
"""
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
