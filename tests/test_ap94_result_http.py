"""AP9.4 HTTP slice: stage gating, verified projection transport, boundaries, no leaks.

Synthetic rich parent only; settlement reuses the native queue/registry lifecycle with a
synthetic executor. No worker subprocess, no fit, no network listener.
"""
import json
from pathlib import Path
from uuid import uuid4

import pytest
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')

from tests.test_control_web import ORIGIN, PEER, approved_parent, config, factory, get, token, post
from tests.test_control_drafts import request_payload
from tests.ap94_fixtures import (
    BASE_SIGNATURE, INCOMPATIBLE_SIGNATURE, fail_job_naturally, rich_executor,
    rich_payload, settle_job_naturally,
)

JOBS = '/control/api/v1/jobs'


def rich_parent(tmp_path):
    """Catalog entry over a rich synthetic parent run (numeric projection capable)."""
    from market_trader.experiment_registry import register_run
    from tests.ap94_fixtures import register_rich_run
    root = tmp_path / 'rich-parents'
    record = register_rich_run(root)
    return dict(public_id='synthetic-rich-parent', registry=root, run_id=record['run_id'],
                config_sha256=record['config_sha256'], manifest_sha256=record['manifest_sha256']), record


def setup_stage(tmp_path, stage, parent=None):
    root = tmp_path / 'work'
    root.mkdir(mode=0o700, exist_ok=True)
    state = root / 'state'
    state.mkdir(mode=0o700, exist_ok=True)
    values = config(tmp_path, CONTROL_STAGE=stage, CONTROL_STATE_ROOT=state,
                    CONTROL_WORK_ROOT=root,
                    CONTROL_PARENT_CATALOG=[parent] if parent else [])
    return factory()(values), values


def submit_job(client, parent_entry):
    draft = post(client, '/control/api/v1/drafts', token(client), json=dict(
        parent_id=parent_entry['public_id'], name='Variant', hypothesis='Smaller learning rate',
        changes={'model.learning_rate': '0.002'}))
    assert draft.status_code == 201, draft.text
    public = draft.json['data']
    body = dict(draft_id=public['draft_id'], review_sha256=public['review_sha256'],
                acknowledged=True, idempotency_key=str(uuid4()))
    result = post(client, JOBS, token(client), json=body)
    assert result.status_code == 202, result.text
    return result.json['data']['job_id']


def settled_app(tmp_path, signature=BASE_SIGNATURE):
    parent, _ = rich_parent(tmp_path)
    app, values = setup_stage(tmp_path, 'AP9.4', parent)
    client = app.test_client()
    job_id = submit_job(client, parent)
    queue = Path(values['CONTROL_WORK_ROOT']) / 'queue'
    runs = Path(values['CONTROL_WORK_ROOT']) / 'runs'
    settle_job_naturally(queue, runs, job_id, rich_executor(signature))
    return app, values, client, job_id, queue, runs


def test_ap94_stage_accepted_and_reported(tmp_path):
    parent, _ = rich_parent(tmp_path)
    app, values = setup_stage(tmp_path, 'AP9.4', parent)
    health = get(app.test_client(), '/control/healthz')
    assert health.status_code == 200 and health.json['data']['stage'] == 'AP9.4'
    assert health.json['data']['training_enabled'] is False
    assert health.json['data']['worker_enabled'] is False


def test_completed_job_result_projects_over_http(tmp_path):
    app, values, client, job_id, queue, runs = settled_app(tmp_path)
    response = get(client, f'{JOBS}/{job_id}/result')
    assert response.status_code == 200, response.text
    data = response.json['data']
    assert data['job_id'] == job_id and data['status'] == 'completed'
    assert data['comparison']['compatible'] is True
    assert data['comparison']['parameter_differences'] == [
        {'field': 'model.learning_rate', 'left': '0.001', 'right': '0.002'}]
    assert data['runs']['variant']['metrics']['net_points'] == '12.5'
    assert data['runs']['variant']['monthly'][0]['month'] == '2024-01'
    assert data['runs']['variant']['training']['best_epoch'] == 2
    assert data['runs']['variant']['curves']['equity'][0] == ['2024-01-15T00:00:00+00:00', '0']
    assert len(data['runs']['variant']['examples']['points']) <= 12
    text = response.text
    for forbidden in (str(tmp_path), str(values['CONTROL_WORK_ROOT']), 'source_csv',
                      'Traceback', '/nonexistent', 'must-not-read'):
        assert forbidden not in text
    # Public status projection carries the result reference under AP9.4.
    public = get(client, f'{JOBS}/{job_id}').json['data']
    assert public['result'] == {'comparison_url': f'/control/api/v1/jobs/{job_id}/result'}


def test_incompatible_signature_warns_over_http_without_winner(tmp_path):
    _, _, client, job_id, _, _ = settled_app(tmp_path, signature=INCOMPATIBLE_SIGNATURE)
    data = get(client, f'{JOBS}/{job_id}/result').json['data']
    assert data['comparison']['compatible'] is False
    assert any('vergleichbar' in warning for warning in data['comparison']['warnings'])
    dumped = json.dumps(data, ensure_ascii=False).lower()
    assert 'winner' not in dumped and 'gewinner' not in dumped and 'rangfolge gebildet' in dumped


def test_queued_cancelled_failed_are_not_candidates_over_http(tmp_path):
    parent, _ = rich_parent(tmp_path)
    app, values = setup_stage(tmp_path, 'AP9.4', parent)
    client = app.test_client()
    queue = Path(values['CONTROL_WORK_ROOT']) / 'queue'
    runs = Path(values['CONTROL_WORK_ROOT']) / 'runs'
    # Queued: not ready.
    queued_id = submit_job(client, parent)
    queued = get(client, f'{JOBS}/{queued_id}/result')
    assert queued.status_code == 409
    assert queued.json['error']['code'] == 'result_not_ready'
    assert queued.json['error']['message'] == 'Ergebnis noch nicht verfügbar; Auftrag läuft oder Zuordnung bleibt offen.'
    # Cancelled: visible, never a candidate.
    cancelled_id = submit_job(client, parent)
    cancelled = post(client, f'{JOBS}/{cancelled_id}/cancel', token(client), json={})
    assert cancelled.status_code == 200 and cancelled.json['data']['status'] == 'cancelled'
    refused = get(client, f'{JOBS}/{cancelled_id}/result')
    assert refused.status_code == 409
    assert refused.json['error']['message'] == 'Fehlgeschlagener oder abgebrochener Lauf ist kein Vergleichskandidat.'
    # Failed natively: visible in status, refuses a result.
    failed_id = submit_job(client, parent)
    fail_job_naturally(queue, runs, failed_id)
    assert get(client, f'{JOBS}/{failed_id}').json['data']['status'] == 'failed'
    refused_failed = get(client, f'{JOBS}/{failed_id}/result')
    assert refused_failed.status_code == 409
    assert refused_failed.json['error']['message'] == 'Fehlgeschlagener oder abgebrochener Lauf ist kein Vergleichskandidat.'
    # Tampering after completion fails closed over HTTP too.
    completed_id = submit_job(client, parent)
    settle_job_naturally(queue, runs, completed_id, rich_executor(BASE_SIGNATURE))
    record = json.loads((queue / completed_id / 'job.json').read_text())
    summary = runs / record['run_id'] / 'artifacts' / 'summary.json'
    summary.write_bytes(summary.read_bytes().replace(b'"12.5"', b'"99.9"'))
    tampered = get(client, f'{JOBS}/{completed_id}/result')
    assert tampered.status_code == 409
    assert tampered.json['error']['message'] == 'Gespeicherte Ergebnis-Artefakte sind beschädigt oder nicht verifizierbar.'
    assert str(tmp_path) not in tampered.text


def test_unknown_and_malformed_job_ids_over_http(tmp_path):
    parent, _ = rich_parent(tmp_path)
    app, _ = setup_stage(tmp_path, 'AP9.4', parent)
    client = app.test_client()
    missing = get(client, f'{JOBS}/job-{"0" * 32}/result')
    assert missing.status_code == 404 and missing.json['error']['code'] == 'not_found'
    malformed = get(client, f'{JOBS}/job-ZZZ/result')
    assert malformed.status_code == 400 and malformed.json['error']['code'] == 'invalid_request'
    assert set(malformed.json) == {'error'}


def test_boundary_guards_still_apply_to_result_route(tmp_path):
    parent, _ = rich_parent(tmp_path)
    app, _ = setup_stage(tmp_path, 'AP9.4', parent)
    client = app.test_client()
    denied_peer = client.get(f'{JOBS}/job-{"0" * 32}/result', base_url=ORIGIN,
                             environ_overrides={'REMOTE_ADDR': '127.0.0.1'})
    assert denied_peer.status_code == 403 and denied_peer.json['error']['code'] == 'source_forbidden'
    denied_host = client.get(f'{JOBS}/job-{"0" * 32}/result', base_url=ORIGIN,
                             environ_overrides=PEER, headers={'Host': 'evil.test:8087'})
    assert denied_host.status_code == 400 and denied_host.json['error']['code'] == 'invalid_host'
    response = get(client, f'{JOBS}/job-{"0" * 32}/result')
    assert response.headers['Cache-Control'] == 'no-store'
    assert response.headers['X-Content-Type-Options'] == 'nosniff'
    assert "frame-ancestors 'none'" in response.headers['Content-Security-Policy']


def test_ap93_stage_keeps_result_disabled(tmp_path):
    """Regression guard: the AP9.3 phase must not leak AP9.4 projections."""
    parent, _ = rich_parent(tmp_path)
    app, values = setup_stage(tmp_path, 'AP9.3', parent)
    client = app.test_client()
    job_id = submit_job(client, parent)
    queue = Path(values['CONTROL_WORK_ROOT']) / 'queue'
    runs = Path(values['CONTROL_WORK_ROOT']) / 'runs'
    settle_job_naturally(queue, runs, job_id, rich_executor(BASE_SIGNATURE))
    response = get(client, f'{JOBS}/{job_id}/result')
    assert response.status_code == 409
    assert response.json['error']['code'] == 'result_not_ready'
    assert response.json['error']['message'] == 'Ergebnisvergleich erst in AP9.4 verfügbar.'
    public = get(client, f'{JOBS}/{job_id}').json['data']
    assert public['result'] is None


def test_ap94_results_js_renders_projection_safely(tmp_path):
    """Serve the real results.js and execute it against the AP9.4 projection shape."""
    from tests.test_ap94_result_consumer import capture_consumer
    captured = capture_consumer(tmp_path)
    import subprocess
    harness = Path(__file__).with_name('ap94_results_js_harness.cjs')
    completed = subprocess.run(['node', str(harness)],
                               input=json.dumps({'script': captured['script'], 'responses': captured['responses']}),
                               text=True, capture_output=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == {'rendered': True, 'incompatible_warned': True,
                                            'error_state': True, 'empty_state': True}


def test_ap94_jobs_page_serves_results_ui_assets(tmp_path):
    parent, _ = rich_parent(tmp_path)
    app, _ = setup_stage(tmp_path, 'AP9.4', parent)
    client = app.test_client()
    page = get(client, '/control/jobs')
    assert page.status_code == 200
    assert 'results.js' in page.text
    assert 'id="ap94-results"' in page.text
    asset = get(client, '/control/static/results.js')
    assert asset.status_code == 200 and 'Ergebnis' in asset.text
    css = get(client, '/control/static/drafts.css')
    assert '.ap94-result' in css.text
    (tmp_path / 'ap93').mkdir(mode=0o700, exist_ok=True)
    ap93_app, _ = setup_stage(tmp_path / 'ap93', 'AP9.3', parent)
    ap93_page = get(ap93_app.test_client(), '/control/jobs')
    assert 'results.js' not in ap93_page.text
