"""AP9.2 synthetic HTTP/storage tests; no data, fits or listeners."""
import json
import os
from pathlib import Path

import pytest

pytest.importorskip('flask')
pytest.importorskip('flask_wtf')

from tests.test_control_web import approved_parent, config, factory, get, token, post, files

DRAFTS = '/control/api/v1/drafts'


def setup_app(tmp_path, approved_parent):
    entry, payload = approved_parent
    root = tmp_path / 'control-state'
    if not root.exists():
        root.mkdir(mode=0o700)
    values = config(tmp_path, CONTROL_STAGE='AP9.2', CONTROL_STATE_ROOT=root,
                    CONTROL_PARENT_CATALOG=[entry])
    return factory()(values), values, payload


def request_payload(**overrides):
    return dict(parent_id='synthetic-parent', name='Variant', hypothesis='Smaller learning rate',
                changes={'model.learning_rate': '0.002'}, **overrides)


def create(client, body=None):
    return post(client, DRAFTS, token(client), json=request_payload() if body is None else body)


def test_create_frozen_revision_survives_app_restart_without_registry_writes(tmp_path, approved_parent):
    entry, _ = approved_parent
    before = files(entry['registry'])
    app, values, payload = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    result = create(client)
    assert result.status_code == 201, result.text
    draft = result.json['data']
    assert draft['changes'] == [dict(field='model.learning_rate', left='0.001', right='0.002', category='training')]
    assert draft['parent_id'] == 'synthetic-parent'
    assert draft['budget'] == dict(wall_seconds=300, cpu_seconds=180, memory_mib=4096, max_epochs=20,
                                   models=['mlp', 'ridge_control'])
    assert draft['expires_at'] - draft['created_at'] == 900
    assert draft['review_sha256'].startswith('sha256:')
    assert len(draft['review_sha256']) == 71
    url = DRAFTS + '/' + draft['draft_id']
    assert get(client, url).json == result.json
    restarted = factory()(values).test_client()
    assert get(restarted, url).json == result.json
    assert files(entry['registry']) == before
    assert not (values['CONTROL_STATE_ROOT'] / 'queue').exists()
    for private in (str(tmp_path), 'source_csv', 'canonical_config', 'registry'):
        assert private not in result.text
    db = values['CONTROL_STATE_ROOT'] / 'state.sqlite3'
    assert db.is_file() and db.stat().st_mode & 0o777 == 0o600
    assert get(client, '/control/healthz').json['data'] == dict(stage='AP9.2', read_only=False,
                                                            training_enabled=False, worker_enabled=False)


@pytest.mark.parametrize('changes', [
    {}, {'model.learning_rate': '0.002', 'model.max_epochs': 10},
    {'source_csv': '/etc/passwd'}, {'model.patience': 1},
    {'model.learning_rate': '0.0010'}, {'model.weight_decay': '0.00010'},
    {'model.learning_rate': 0.002}, {'model.learning_rate': True},
    {'model.learning_rate': '0,002'}, {'model.learning_rate': 'NaN'},
    {'model.learning_rate': 'Infinity'}, {'model.learning_rate': '1e-3'},
    {'model.learning_rate': '0.000001'}, {'model.learning_rate': '0.02'},
    {'model.weight_decay': '-0.01'}, {'model.weight_decay': '0.11'},
    {'model.max_epochs': True}, {'model.max_epochs': 10.0},
    {'model.max_epochs': 0}, {'model.max_epochs': 21},
    {'model.batch_size': 16}, {'model.batch_size': 64.0},
    {'model.layers': [4, 8, 4, True]}, {'model.layers': [4, 8, 4, 1.0]},
    {'model.layers': [4, 16, 8, 1]}, {'model.layers': [4, 2, 1]}, [], None,
])
def test_exact_one_scientific_change_strict_types_numeric_noop(tmp_path, approved_parent, changes):
    app, _, _ = setup_app(tmp_path, approved_parent)
    body = request_payload()
    body['changes'] = changes
    result = create(app.test_client(), body)
    assert result.status_code == 422, result.text
    assert result.json['error']['code'] == 'invalid_draft'


@pytest.mark.parametrize('field,value', [
    ('name', ''), ('name', ' '), ('name', 'x' * 101), ('name', 7),
    ('hypothesis', 'x' * 501), ('hypothesis', '\n'), ('name', 'bad\x00text'),
    ('hypothesis', 'bad\x7ftext'), ('hypothesis', 'bad\x85text'),
    ('name', '\ud800'), ('parent_id', []), ('parent_id', True),
])
def test_metadata_validation(tmp_path, approved_parent, field, value):
    app, _, _ = setup_app(tmp_path, approved_parent)
    body = request_payload()
    body[field] = value
    assert create(app.test_client(), body).status_code == 422


@pytest.mark.parametrize('field', ['name', 'hypothesis', 'parent_id', 'changes'])
def test_missing_request_fields(tmp_path, approved_parent, field):
    app, _, _ = setup_app(tmp_path, approved_parent)
    body = request_payload()
    del body[field]
    assert create(app.test_client(), body).status_code == 422


def test_extras_unknown_parent_and_valid_choices(tmp_path, approved_parent):
    app, _, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = request_payload()
    body['source_csv'] = '/etc/passwd'
    assert create(client, body).status_code == 422
    body = request_payload()
    body['parent_id'] = 'unknown'
    assert create(client, body).status_code == 404
    for field, value, category in [('model.layers', [4, 8, 4, 1], 'model'),
                                    ('model.max_epochs', 1, 'training'),
                                    ('model.batch_size', 32, 'training'),
                                    ('model.weight_decay', '0', 'training'),
                                    ('model.learning_rate', '0.0100', 'training')]:
        body = request_payload()
        body['changes'] = {field: value}
        response = create(client, body)
        assert response.status_code == 201, response.text
        assert response.json['data']['changes'][0]['category'] == category
    assert response.json['data']['changes'][0]['right'] == '0.01'


@pytest.mark.parametrize('change', ['parent', 'dependency', 'runtime', 'policy', 'ttl', 'removed_parent'])
def test_frozen_context_is_rechecked_not_rebased(tmp_path, approved_parent, monkeypatch, change):
    import importlib.metadata
    import sys
    import market_trader.control_drafts as drafts
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    response = create(client)
    assert response.status_code == 201
    saved = response.json['data']
    assert saved['context']['source_identity'] == 'declaration_only_not_read'
    assert saved['context']['sha256'].startswith('sha256:')
    url = DRAFTS + '/' + saved['draft_id']
    if change == 'parent':
        entry, _ = approved_parent
        (entry['registry'] / entry['run_id'] / 'artifacts/model.json').write_bytes(b'tamper')
    elif change == 'dependency':
        original = importlib.metadata.version
        monkeypatch.setattr(importlib.metadata, 'version', lambda name: original(name) + '.changed')
    elif change == 'runtime':
        monkeypatch.setattr(sys, 'version', sys.version + ' changed')
    elif change == 'policy':
        app.config['CONTROL_ORIGIN'] = 'http://other.test:8087'
    elif change == 'removed_parent':
        values['CONTROL_PARENT_CATALOG'] = []
        client = factory()(values).test_client()
    else:
        monkeypatch.setattr(drafts.time, 'time', lambda: saved['expires_at'])
    if change == 'policy':
        response = client.get(url, base_url='http://other.test:8087', environ_overrides={'REMOTE_ADDR': '10.6.0.4'})
    else:
        response = get(client, url)
    assert response.status_code == 409, response.text
    assert str(tmp_path) not in response.text


def test_distinct_revisions_and_private_hash_binding(tmp_path, approved_parent):
    from market_trader.control_drafts import digest
    import sqlite3
    app, values, payload = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    a = create(client).json['data']
    b = create(client).json['data']
    assert a['draft_id'] != b['draft_id'] and a['review_sha256'] != b['review_sha256']
    db = sqlite3.connect(values['CONTROL_STATE_ROOT'] / 'state.sqlite3')
    try:
        private = json.loads(db.execute('SELECT body FROM drafts WHERE id=?', (a['draft_id'],)).fetchone()[0])
        assert private['canonical_config']['source_csv'] == payload['source_csv']
        assert private['canonical_config']['model']['learning_rate'] == '0.002'
        review = private['public'].pop('review_sha256')
        assert digest(private) == review
        # Coherent SQLite edits still cannot silently change a reviewed preview.
        private['public']['review_sha256'] = review
        private['public']['name'] = 'forged'
        db.execute('UPDATE drafts SET body=? WHERE id=?', (json.dumps(private), a['draft_id']))
        db.commit()
    finally:
        db.close()
    assert get(client, DRAFTS + '/' + a['draft_id']).status_code == 409


def test_damaged_parent_post_returns_conflict(tmp_path, approved_parent):
    app, _, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    csrf = token(client)
    entry, _ = approved_parent
    (entry['registry'] / entry['run_id'] / 'config.json').write_bytes(b'{}')
    assert post(client, DRAFTS, csrf, json=request_payload()).status_code == 409


@pytest.mark.parametrize('damage', ['missing', 'public', 'symlink', 'ancestor_link', 'repo', 'reports',
                                  'db_public', 'db_link', 'db_hardlink', 'db_fifo', 'db_directory',
                                  'db_large', 'journal_link', 'journal_public', 'wal', 'extra', 'foreign'])
def test_private_storage_fails_closed_before_writes(tmp_path, approved_parent, monkeypatch, damage):
    root = tmp_path / 'state'
    root.mkdir(mode=0o700)
    db = root / 'state.sqlite3'
    db.touch(mode=0o600)
    if damage == 'missing':
        db.unlink()
        root.rmdir()
    elif damage == 'public':
        root.chmod(0o750)
    elif damage in ('symlink', 'ancestor_link'):
        link = tmp_path / 'link'
        link.symlink_to(root if damage == 'symlink' else tmp_path, target_is_directory=True)
        root = link if damage == 'symlink' else link / 'state'
    elif damage == 'repo':
        (tmp_path / '.git').mkdir()
    elif damage == 'reports':
        root = tmp_path / 'var/market-trader/reports/state'
        root.mkdir(parents=True, mode=0o700)
    elif damage == 'db_public':
        db.chmod(0o640)
    elif damage == 'db_link':
        db.unlink()
        db.symlink_to(tmp_path / 'never-open')
    elif damage == 'db_hardlink':
        os.link(db, tmp_path / 'db-alias')
    elif damage in ('db_fifo', 'db_directory'):
        db.unlink()
        os.mkfifo(db, 0o600) if damage == 'db_fifo' else db.mkdir()
    elif damage == 'db_large':
        with db.open('ab') as stream:
            stream.truncate(16 * 1024**2 + 1)
    elif damage == 'journal_link':
        (root / 'state.sqlite3-journal').symlink_to(tmp_path / 'never-open')
    elif damage == 'journal_public':
        (root / 'state.sqlite3-journal').touch(mode=0o644)
    elif damage == 'wal':
        (root / 'state.sqlite3-wal').touch(mode=0o600)
    elif damage == 'extra':
        (root / 'unapproved').touch()
    else:
        uid = os.getuid()
        monkeypatch.setattr(os, 'getuid', lambda: uid + 1)
    values = config(tmp_path, CONTROL_STAGE='AP9.2', CONTROL_STATE_ROOT=root)
    with pytest.raises(ValueError):
        factory()(values)


def test_live_quota_and_expiry_transactional_across_restart(tmp_path, approved_parent, monkeypatch):
    import market_trader.control_drafts as drafts
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    first = create(client).json['data']
    for _ in range(19):
        assert create(client).status_code == 201
    assert create(client).status_code == 429
    client = factory()(values).test_client()
    assert create(client).status_code == 429
    monkeypatch.setattr(drafts.time, 'time', lambda: first['created_at'] + 1000)
    assert create(client).status_code == 201
    assert get(client, DRAFTS + '/' + first['draft_id']).status_code == 409


def test_global_rate_quota_includes_invalid_and_disabled_mutations_persists(tmp_path, approved_parent, monkeypatch):
    import market_trader.control_drafts as drafts
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    csrf = token(client)
    now = drafts.time.time()
    for i in range(30):
        path = DRAFTS if i % 2 else '/control/api/v1/jobs'
        result = post(client, path, csrf, json={})
        assert result.status_code == (422 if i % 2 else 409)
    assert post(client, DRAFTS, csrf, json=request_payload()).status_code == 429
    client = factory()(values).test_client()
    assert create(client).status_code == 429
    monkeypatch.setattr(drafts.time, 'time', lambda: now + 61)
    assert create(client).status_code == 201


@pytest.mark.parametrize('damage', ['db_mode', 'db_replace', 'root_replace', 'journal_link', 'disk', 'locked'])
def test_runtime_storage_revalidation_and_bounded_wait(tmp_path, approved_parent, monkeypatch, damage):
    import sqlite3
    import time
    import market_trader.control_drafts as drafts
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    saved = create(client).json['data']
    root = values['CONTROL_STATE_ROOT']
    db = root / 'state.sqlite3'
    held = None
    if damage == 'db_mode':
        db.chmod(0o644)
    elif damage == 'db_replace':
        raw = db.read_bytes()
        db.unlink()
        db.write_bytes(raw)
        db.chmod(0o600)
    elif damage == 'root_replace':
        root.rename(root.with_name('old-state'))
        root.mkdir(mode=0o700)
    elif damage == 'journal_link':
        (root / 'state.sqlite3-journal').symlink_to(tmp_path / 'never-open')
    elif damage == 'disk':
        monkeypatch.setattr(drafts.os, 'statvfs', lambda path: type('Disk', (), {'f_bavail': 1, 'f_frsize': 1})())
    else:
        held = sqlite3.connect(db)
        held.execute('BEGIN EXCLUSIVE')
    start = time.monotonic()
    try:
        result = post(client, DRAFTS, token(client), json=request_payload())
        assert result.status_code in (409, 429, 503), result.text
        assert str(tmp_path) not in result.text
        assert time.monotonic() - start < 3
    finally:
        if held is not None:
            held.rollback()
            held.close()


def test_form_external_script_and_durable_escaped_preview(tmp_path, approved_parent):
    app, values, payload = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    page = get(client)
    assert 'AP9.2' in page.text
    assert '<form id="draft-form"' in page.text
    assert 'id="draft-name"' in page.text and 'maxlength="100"' in page.text
    assert 'id="draft-hypothesis"' in page.text and 'maxlength="500"' in page.text
    assert '<script src="/control/static/drafts.js" defer></script>' in page.text
    assert "script-src 'self'" in page.headers['Content-Security-Policy']
    assert 'unsafe-inline' not in page.headers['Content-Security-Policy']
    assert 'aria-live="polite"' in page.text
    assert 'Training starten' in page.text and 'disabled' in page.text
    body = request_payload()
    body['name'] = '<img src=x onerror=alert(1)>'
    body['hypothesis'] = '<script>alert(1)</script>'
    result = create(client, body)
    assert result.status_code == 201
    saved = result.json['data']
    assert saved['reference']['fixed']['seed'] == payload['seed']
    assert saved['reference']['settings']['model.learning_rate'] == '0.001'
    assert 'historisch' in saved['warning'].lower()
    preview_url = '/control/drafts/' + saved['draft_id']
    assert result.headers['Location'] == preview_url
    preview = get(factory()(values).test_client(), preview_url)
    assert preview.status_code == 200
    for text in ('&lt;img src=x', '&lt;script&gt;', saved['review_sha256'], 'Ridge',
                 '300', '180', '4096', 'Feste Einstellungen', '0.002', '0.001'):
        assert text in preview.text
    assert '<img src=x' not in preview.text and '<script>alert' not in preview.text
    assert str(tmp_path) not in preview.text and 'source_csv' not in preview.text
    assert get(client, '/control/drafts/unknown').status_code == 404


@pytest.mark.parametrize('raw,normalized', [('0,00200', '0.002'), ('0.002', '0.002'), ('0,002.1', None)])
def test_external_js_json_fetch_and_comma_normalization(tmp_path, approved_parent, raw, normalized):
    import subprocess
    app, _, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    parents = get(client, '/control/api/v1/parents').json
    saved = create(client).json
    script = get(client, '/control/static/drafts.js')
    assert script.status_code == 200
    assert 'innerHTML' not in script.text and 'eval(' not in script.text
    harness = Path(__file__).with_name('control_drafts_js_harness.cjs')
    result = subprocess.run(['node', str(harness)], input=json.dumps(dict(script=script.text,
        parents=parents, draft=saved, raw=raw, normalized=normalized)), text=True,
        capture_output=True, timeout=10, check=False)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    if normalized is not None:
        assert output['request']['headers']['X-CSRFToken'] == 'test-csrf-token'
        assert output['request']['headers']['Content-Type'] == 'application/json'
        body = json.loads(output['request']['body'])
        assert body['changes'] == {'model.learning_rate': normalized}
        assert create(client, body).status_code == 201
        assert output['link'] == '/control/drafts/' + saved['data']['draft_id']
    else:
        assert output['request'] is None
        assert output['status']


def test_storage_cannot_be_nested_in_original_registry(tmp_path, approved_parent):
    entry, _ = approved_parent
    nested = entry['registry'] / 'never-control'
    nested.mkdir(mode=0o700)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_STAGE='AP9.2', CONTROL_STATE_ROOT=nested,
                         CONTROL_PARENT_CATALOG=[entry]))
    assert not list(nested.iterdir())


def test_source_code_inventory_changes_invalidate_drafts(tmp_path, approved_parent, monkeypatch):
    import market_trader.control_drafts as drafts
    app, _, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    saved = create(client).json['data']
    # Replace the inventory root with a synthetic installed source tree, not live files.
    source = tmp_path / 'venv/lib/site-packages/market_trader'
    source.mkdir(parents=True)
    (source / 'control_drafts.py').write_text('# another build\n')
    monkeypatch.setattr(drafts, '__file__', str(source / 'control_drafts.py'))
    assert get(client, DRAFTS + '/' + saved['draft_id']).status_code == 409


def test_incoherent_public_projection_rejected_even_with_recomputed_hash(tmp_path, approved_parent):
    import sqlite3
    from market_trader.control_drafts import digest
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    saved = create(client).json['data']
    db = sqlite3.connect(values['CONTROL_STATE_ROOT'] / 'state.sqlite3')
    try:
        body = json.loads(db.execute('SELECT body FROM drafts WHERE id=?', (saved['draft_id'],)).fetchone()[0])
        body['public']['name'] = 'inconsistent public projection'
        del body['public']['review_sha256']
        body['public']['review_sha256'] = digest(body)
        db.execute('UPDATE drafts SET body=? WHERE id=?', (json.dumps(body), saved['draft_id']))
        db.commit()
    finally:
        db.close()
    assert get(client, DRAFTS + '/' + saved['draft_id']).status_code == 409


def test_concurrent_live_draft_admission_is_atomic(tmp_path, approved_parent):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    import sqlite3
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    for _ in range(19):
        assert create(client).status_code == 201
    clients = [factory()(values).test_client(), factory()(values).test_client()]
    tokens = [token(c) for c in clients]
    barrier = Barrier(2)
    def submit(i):
        barrier.wait(timeout=5)
        return post(clients[i], DRAFTS, tokens[i], json=request_payload()).status_code
    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = sorted(pool.map(submit, range(2)))
    # Finite lock contention may fail closed with 503; it must not over-admit.
    assert statuses in ([201, 429], [201, 503])
    db = sqlite3.connect(values['CONTROL_STATE_ROOT'] / 'state.sqlite3')
    try:
        assert db.execute('SELECT count(*) FROM drafts').fetchone()[0] == 20
    finally:
        db.close()
    assert create(client).status_code == 429


def test_ap92_security_boundary_and_zero_execution_imports(tmp_path, approved_parent, monkeypatch):
    import builtins
    import io
    entry, payload = approved_parent
    before = files(entry['registry'])
    original_import = builtins.__import__
    forbidden = {'subprocess', 'torch', 'numpy', 'experiment_jobs', 'experiment_control',
                 'experiment_job_worker', 'experiment_pipeline', 'training_environment', 'image_experiment_pipeline'}
    def guarded_import(name, *args, **kwargs):
        assert not set(name.split('.')) & forbidden, 'execution/backend import: ' + name
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded_import)
    for owner in (builtins, io, os):
        original_open = owner.open
        def guarded_open(path, *args, _open=original_open, **kwargs):
            if not isinstance(path, int):
                assert str(path) != payload['source_csv'], 'raw CSV access'
            return _open(path, *args, **kwargs)
        monkeypatch.setattr(owner, 'open', guarded_open)
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    csrf = token(client)
    assert post(client, DRAFTS, csrf, json=request_payload()).status_code == 201
    assert post(client, DRAFTS, csrf, origin='null', json=request_payload()).status_code == 403
    assert post(client, DRAFTS, json=request_payload()).status_code == 403
    assert post(client, DRAFTS, csrf, data='{"x":1,"x":2}', content_type='application/json').status_code == 400
    assert post(client, DRAFTS, csrf, data='{}', content_type='application/x-www-form-urlencoded').status_code == 415
    assert post(client, DRAFTS, csrf, data='x' * 8193, content_type='application/json').status_code == 413
    for path in ('/control/api/v1/jobs', '/control/api/v1/jobs/unknown/cancel'):
        assert post(client, path, csrf, json={}).status_code == 409
    for path in ('/control/', '/control/static/drafts.js', '/control/drafts/unknown', '/control/healthz'):
        assert client.get(path, base_url='http://control.test:8087', environ_overrides={'REMOTE_ADDR': '127.0.0.1'}).status_code == 403
        assert client.get(path, base_url='http://evil.test:8087', environ_overrides={'REMOTE_ADDR': '10.6.0.4'}).status_code == 400
    assert files(entry['registry']) == before
    assert {p.name for p in values['CONTROL_STATE_ROOT'].iterdir()} == {'state.sqlite3'}


@pytest.mark.parametrize('exact', ['0.0000001', '0.0000001000000000000000000000000000000000000001'])
def test_small_weight_decay_http_preserves_exact_canonical_snapshot(tmp_path, approved_parent, exact):
    import sqlite3
    from decimal import Decimal
    from market_trader.experiment_config import experiment_config_from_payload, experiment_config_payload
    entry, _ = approved_parent
    before = files(entry['registry'])
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = request_payload()
    body['changes'] = {'model.weight_decay': exact}
    result = create(client, body)
    assert result.status_code == 201, result.text
    saved = result.json['data']
    assert saved['changes'] == [dict(field='model.weight_decay', left='0.0001', right=exact, category='training')]
    db = sqlite3.connect(values['CONTROL_STATE_ROOT'] / 'state.sqlite3')
    try:
        private = json.loads(db.execute('SELECT body FROM drafts WHERE id=?', (saved['draft_id'],)).fetchone()[0])
    finally:
        db.close()
    canonical = private['canonical_config']
    assert canonical['model']['weight_decay'] == str(Decimal(exact))
    assert experiment_config_payload(experiment_config_from_payload(canonical)) == canonical
    url = DRAFTS + '/' + saved['draft_id']
    assert get(client, url).json == result.json
    assert get(factory()(values).test_client(), url).json == result.json
    assert files(entry['registry']) == before
    assert {p.name for p in values['CONTROL_STATE_ROOT'].iterdir()} == {'state.sqlite3'}


def test_inherited_canonical_small_decimal_is_not_http_syntax(tmp_path, approved_parent):
    from market_trader.experiment_registry import register_run
    from tests.test_experiment_registry import synthetic_executor
    _, payload = approved_parent
    payload['version'] = 3
    payload['model']['weight_decay'] = '1E-7'
    root = tmp_path / 'small-parent'
    record = register_run(root, payload, executor=synthetic_executor)
    entry = dict(public_id='synthetic-parent', registry=root, run_id=record['run_id'],
                 config_sha256=record['config_sha256'], manifest_sha256=record['manifest_sha256'])
    before = files(root)
    app, values, _ = setup_app(tmp_path, (entry, payload))
    client = app.test_client()
    result = create(client)
    assert result.status_code == 201, result.text
    url = DRAFTS + '/' + result.json['data']['draft_id']
    assert get(factory()(values).test_client(), url).json == result.json
    body = request_payload()
    body['changes'] = {'model.weight_decay': '0.000000100000'}
    assert create(client, body).status_code == 422  # Numeric no-op, not string comparison.
    for value in ('1E-7', '1e-7', '0,0000002', True, 0.0000002):
        body['changes'] = {'model.weight_decay': value}
        assert create(client, body).status_code == 422  # HTTP remains strict.
    exact = '0.0000001000000000000000000000000000000000000001'
    body['changes'] = {'model.weight_decay': exact}
    changed = create(client, body)
    assert changed.status_code == 201, changed.text
    assert changed.json['data']['changes'][0] == dict(
        field='model.weight_decay', left='1E-7', right=exact, category='training')
    url = DRAFTS + '/' + changed.json['data']['draft_id']
    assert get(factory()(values).test_client(), url).json == changed.json
    assert files(root) == before
    assert {p.name for p in values['CONTROL_STATE_ROOT'].iterdir()} == {'state.sqlite3'}


@pytest.mark.parametrize('field,padded,trimmed', [
    ('name', ' Variant ', 'Variant'),
    ('hypothesis', ' Hypothesis ', 'Hypothesis'),
    ('name', '\u2003Änderung\u2003', 'Änderung'),
    ('hypothesis', '\u00a0Präzise Hypothese\u00a0', 'Präzise Hypothese'),
])
def test_metadata_padding_is_trimmed_in_public_and_frozen_config(tmp_path, approved_parent, field, padded, trimmed):
    import sqlite3
    from market_trader.experiment_config import experiment_config_from_payload, experiment_config_payload
    entry, _ = approved_parent
    before = files(entry['registry'])
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = request_payload()
    body[field] = padded
    result = create(client, body)
    assert result.status_code == 201, result.text
    saved = result.json['data']
    assert saved[field] == trimmed
    db = sqlite3.connect(values['CONTROL_STATE_ROOT'] / 'state.sqlite3')
    try:
        private = json.loads(db.execute('SELECT body FROM drafts WHERE id=?', (saved['draft_id'],)).fetchone()[0])
    finally:
        db.close()
    assert private['request'][field] == private['canonical_config'][field] == private['public'][field] == trimmed
    canonical = private['canonical_config']
    assert experiment_config_payload(experiment_config_from_payload(canonical)) == canonical
    url = DRAFTS + '/' + saved['draft_id']
    assert get(client, url).json == result.json
    assert get(factory()(values).test_client(), url).json == result.json
    assert files(entry['registry']) == before
    assert {p.name for p in values['CONTROL_STATE_ROOT'].iterdir()} == {'state.sqlite3'}


def test_decimal_precision_is_not_rounded_into_a_noop(tmp_path, approved_parent):
    app, _, _ = setup_app(tmp_path, approved_parent)
    body = request_payload()
    exact = '0.0010000000000000000000000000000000000001'
    body['changes'] = {'model.learning_rate': exact}
    result = create(app.test_client(), body)
    assert result.status_code == 201, result.text
    assert result.json['data']['changes'][0]['right'] == exact


def test_decimal_negative_zero_is_numeric_noop(tmp_path, approved_parent):
    from market_trader.experiment_registry import register_run
    from tests.test_experiment_registry import synthetic_executor
    _, payload = approved_parent
    payload['model']['weight_decay'] = '0'
    root = tmp_path / 'zero-parent'
    record = register_run(root, payload, executor=synthetic_executor)
    entry = dict(public_id='synthetic-parent', registry=root, run_id=record['run_id'],
                 config_sha256=record['config_sha256'], manifest_sha256=record['manifest_sha256'])
    app, _, _ = setup_app(tmp_path, (entry, payload))
    body = request_payload()
    body['changes'] = {'model.weight_decay': '-0.0000'}
    assert create(app.test_client(), body).status_code == 422


def test_inherited_out_of_selection_is_not_silently_repaired(tmp_path, approved_parent):
    from market_trader.experiment_registry import register_run
    from tests.test_experiment_registry import synthetic_executor
    _, payload = approved_parent
    payload['model']['batch_size'] = 16
    root = tmp_path / 'outside-selection-parent'
    record = register_run(root, payload, executor=synthetic_executor)
    entry = dict(public_id='synthetic-parent', registry=root, run_id=record['run_id'],
                 config_sha256=record['config_sha256'], manifest_sha256=record['manifest_sha256'])
    app, _, _ = setup_app(tmp_path, (entry, payload))
    result = create(app.test_client())
    assert result.status_code == 422
    assert 'Referenzwert' in result.json['error']['message']
    assert 'model.batch_size' in result.json['error']['message']


@pytest.mark.parametrize('damage', ['extra_public', 'extra_private', 'wrong_id', 'wrong_expiry', 'oversized', 'malformed'])
def test_damaged_storage_never_leaks_arbitrary_projection(tmp_path, approved_parent, damage):
    import sqlite3
    from market_trader.control_drafts import digest
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    saved = create(client).json['data']
    db = sqlite3.connect(values['CONTROL_STATE_ROOT'] / 'state.sqlite3')
    try:
        body = json.loads(db.execute('SELECT body FROM drafts WHERE id=?', (saved['draft_id'],)).fetchone()[0])
        if damage == 'extra_public':
            body['public']['source_csv'] = '/PRIVATE-MUST-NOT-LEAK'
        elif damage == 'extra_private':
            body['unexpected'] = True
        elif damage == 'wrong_id':
            body['public']['draft_id'] = 'draft-' + '0' * 32
        elif damage == 'wrong_expiry':
            db.execute('UPDATE drafts SET expires=0 WHERE id=?', (saved['draft_id'],))
        del body['public']['review_sha256']
        body['public']['review_sha256'] = digest(body)
        raw = json.dumps(body)
        if damage == 'oversized':
            db.execute('PRAGMA ignore_check_constraints=ON')
            raw += ' ' * 131073
        elif damage == 'malformed':
            raw = '{'
        db.execute('UPDATE drafts SET body=? WHERE id=?', (raw, saved['draft_id']))
        db.commit()
    finally:
        db.close()
    result = get(client, DRAFTS + '/' + saved['draft_id'])
    assert result.status_code == 409, result.text
    assert 'PRIVATE-MUST-NOT-LEAK' not in result.text


def test_inode_guard_cleanup_does_not_drop_other_connection_sqlite_locks(tmp_path):
    import gc
    import sqlite3
    import subprocess
    import sys
    from market_trader.control_drafts import DraftStore
    root = tmp_path / 'state'
    root.mkdir(mode=0o700)
    store = DraftStore(root)
    db = sqlite3.connect(root / 'state.sqlite3')
    try:
        db.execute('BEGIN IMMEDIATE')
        del store
        gc.collect()  # Another app's store can be finalized while this one writes.
        probe = subprocess.run([sys.executable, '-W', 'error', '-c',
            "import sqlite3,sys; db=sqlite3.connect(sys.argv[1],timeout=0.05);\n"
            "try:\n db.execute('BEGIN IMMEDIATE'); print('UNLOCKED')\n"
            "except sqlite3.OperationalError:\n print('LOCKED')\n"
            "finally:\n db.close()", str(root / 'state.sqlite3')],
            text=True, capture_output=True, timeout=5, check=False)
        assert probe.returncode == 0, probe.stderr
        assert probe.stdout.strip() == 'LOCKED'
    finally:
        db.rollback()
        db.close()


def test_sqlite_full_is_bounded_quota_and_rollback_preserves_drafts(tmp_path, approved_parent):
    from market_trader.control_drafts import DraftError, DraftStore
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    saved = create(client).json['data']
    store = DraftStore(values['CONTROL_STATE_ROOT'])
    with pytest.raises(DraftError) as error:
        with store.connect() as db:
            assert db.execute('PRAGMA synchronous').fetchone()[0] == 2
            assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'delete'
            assert db.execute('PRAGMA max_page_count').fetchone()[0] == 4096
            db.execute('CREATE TABLE too_large (value BLOB)')
            db.execute('INSERT INTO too_large VALUES (zeroblob(16777216))')
    assert error.value.status == 429
    assert get(client, DRAFTS + '/' + saved['draft_id']).status_code == 200


def test_unsupported_method_cannot_write_rate_state_without_csrf(tmp_path, approved_parent):
    from tests.test_control_web import ORIGIN, PEER
    app, values, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    token(client)
    db = values['CONTROL_STATE_ROOT'] / 'state.sqlite3'
    before = db.read_bytes()
    result = client.open(DRAFTS, method='TRACE', base_url=ORIGIN, environ_overrides=PEER,
                         headers={'Origin': ORIGIN}, data='{}', content_type='application/json')
    assert result.status_code == 405
    assert db.read_bytes() == before
