"""AP9.4 core slice: result projection exclusively from checksum-verified work-registry artifacts.

Synthetic fixtures and native lifecycle calls only; no fits, loaders, workers or network.
These tests run without Flask (Core environment) and define the public projection contract:
RESULT-01 (validated derivation, incompatibility warnings, never a winner) plus the
roadmap requirements (parameter diff and comparison basis always visible, bounded
chronological examples, failed/cancelled runs are not candidates).
"""
import json
import re
from decimal import Decimal

import pytest

from market_trader import experiment_jobs as jobs
from market_trader.control_drafts import DraftError
from market_trader.control_results import (
    MESSAGE_NOT_CANDIDATE, MESSAGE_NOT_READY, MESSAGE_UNVERIFIABLE, project_result,
)
from tests.ap94_fixtures import (
    ACCOUNTS, BASE_SIGNATURE, EPOCHS, INCOMPATIBLE_SIGNATURE, MONTHS, controlled_environment,
    expected_equity_drawdown, expected_example_indices, fail_job_naturally,
    oversized_prediction_points, predictions, rich_executor, rich_payload,
    settle_job_naturally, submit_controlled_job, variant_payload,
)

RUN_ID_RE = re.compile(r'run-[0-9a-f]{32}')
JOB_ID_RE = re.compile(r'job-[0-9a-f]{32}')


def _settled(tmp_path, *, signature=BASE_SIGNATURE, learning_rate='0.002', points=None):
    """Submit one controlled job over the rich synthetic parent and settle it natively."""
    control, entry = controlled_environment(tmp_path)
    record = submit_controlled_job(control, variant_payload(learning_rate=learning_rate),
                                   entry['run_id'], 'ap94-key')
    job_id = record['job_id']
    settle_job_naturally(control.queue, control.runs, job_id,
                         rich_executor(signature, prediction_points=points))
    return control, entry, job_id


def _all_keys(value, found=None):
    found = set() if found is None else found
    if isinstance(value, dict):
        for key, item in value.items():
            found.add(str(key).lower())
            _all_keys(item, found)
    elif isinstance(value, list):
        for item in value:
            _all_keys(item, found)
    return found


def test_projection_numbers_match_verified_artifacts(tmp_path):
    control, entry, job_id = _settled(tmp_path)
    payload = project_result(control, job_id)

    assert payload['job_id'] == job_id and payload['status'] == 'completed'
    assert JOB_ID_RE.fullmatch(payload['job_id'])
    assert RUN_ID_RE.fullmatch(payload['integrity']['variant_run_id'])
    assert payload['integrity']['reference_run_id'] == entry['run_id']

    variant, reference = payload['runs']['variant'], payload['runs']['reference']
    # Metric cards independently recomputed from the fixture decimals.
    assert variant['metrics_by_model']['mlp'] == {'mae_bp': str(Decimal('0.0123') * 10000),
                                                  'rmse_bp': str(Decimal('0.0234') * 10000)}
    assert variant['metrics']['net_points'] == '12.5' and variant['metrics']['trade_count'] == 4
    assert variant['monthly'] == MONTHS
    # Loss curves (training history of both compared sides come from stored artifacts).
    assert variant['training']['history'] == [
        {'epoch': index + 1, 'training_mse': train, 'validation_mse': valid}
        for index, (train, valid) in enumerate(EPOCHS)]
    assert variant['training']['best_epoch'] == 2 and variant['training']['stopping_reason'] == 'patience'
    # Shared equity/drawdown curves, independently recomputed from stored accounts.
    equity, drawdown = expected_equity_drawdown()
    assert variant['curves']['equity'] == equity and variant['curves']['drawdown'] == drawdown
    assert variant['curves']['source_count'] == len(ACCOUNTS) and variant['curves']['sampled'] is False
    assert reference['curves']['equity'] == equity  # identical fixture accounts on both sides
    # Comparison basis and parameter diff are always present.
    assert payload['comparison']['compatible'] is True
    assert 'vergleichbar' in payload['comparison']['basis']
    assert payload['comparison']['parameter_differences'] == [
        {'field': 'model.learning_rate', 'left': '0.001', 'right': '0.002'}]
    # The 20-point fixture exceeds the 12-point example bound: only sampling notices,
    # never comparison or winner claims, may appear at the top level.
    assert payload['comparison']['warnings'] == []
    assert payload['warnings'] and all('Beispiel' in warning for warning in payload['warnings'])


def test_chronological_examples_are_bounded_and_validated(tmp_path):
    control, _, job_id = _settled(tmp_path)
    payload = project_result(control, job_id)
    points = predictions()
    examples = payload['runs']['variant']['examples']
    indexes = expected_example_indices(len(points), 12)
    assert examples['sampled'] is True and examples['source_count'] == len(points)
    assert [point['at'] for point in examples['points']] == [points[index]['at'] for index in indexes]
    assert examples['points'][0]['predicted'] == points[indexes[0]]['predicted']
    assert examples['points'][-1]['actual'] == points[indexes[-1]]['actual']


def test_missing_verified_artifact_fails_closed(tmp_path):
    control, _, job_id = _settled(tmp_path)
    run_dir = control.runs / jobs.read_job_metadata(control.queue, job_id)['run_id']
    (run_dir / 'artifacts' / 'validation-predictions.json').unlink()
    with pytest.raises(DraftError) as caught:
        project_result(control, job_id)
    assert caught.value.status == 409 and caught.value.code == 'result_not_ready'
    assert caught.value.message == MESSAGE_UNVERIFIABLE


def test_incompatible_signatures_warn_and_never_select_a_winner(tmp_path):
    control, _, job_id = _settled(tmp_path, signature=INCOMPATIBLE_SIGNATURE)
    payload = project_result(control, job_id)
    assert payload['comparison']['compatible'] is False
    assert 'nicht direkt vergleichbar' in payload['comparison']['basis']
    assert any('vergleichbar' in warning for warning in payload['comparison']['warnings'])
    forbidden = {'winner', 'gewinner', 'best_run', 'ranking', 'rank', 'selected', 'optimal', 'preferred'}
    assert not (forbidden & _all_keys(payload))
    dumped = json.dumps(payload, ensure_ascii=False).lower()
    assert 'winner' not in dumped and 'gewinner' not in dumped
    # The parameter diff stays visible even for incompatible comparisons.
    assert payload['comparison']['parameter_differences'] == [
        {'field': 'model.learning_rate', 'left': '0.001', 'right': '0.002'}]


def test_tampered_artifact_fails_closed_without_partial_data(tmp_path):
    control, _, job_id = _settled(tmp_path)
    run_dir = control.runs / jobs.read_job_metadata(control.queue, job_id)['run_id']
    summary = run_dir / 'artifacts' / 'summary.json'
    summary.write_bytes(summary.read_bytes().replace(b'"12.5"', b'"13.5"'))
    with pytest.raises(DraftError) as caught:
        project_result(control, job_id)
    assert caught.value.status == 409 and caught.value.code == 'result_not_ready'
    assert caught.value.message == MESSAGE_UNVERIFIABLE


def test_queued_and_cancelled_runs_are_not_candidates(tmp_path):
    control, entry, _ = _settled(tmp_path)
    queued = submit_controlled_job(control, variant_payload(learning_rate='0.003'),
                                   entry['run_id'], 'ap94-queued')
    with pytest.raises(DraftError) as caught:
        project_result(control, queued['job_id'])
    assert caught.value.status == 409 and caught.value.code == 'result_not_ready'
    assert caught.value.message == MESSAGE_NOT_READY

    cancelled = submit_controlled_job(control, variant_payload(learning_rate='0.004'),
                                      entry['run_id'], 'ap94-cancel')
    jobs.cancel_job(control.queue, cancelled['job_id'])
    assert control.status(cancelled['job_id'])['status'] == 'cancelled'  # still visible
    with pytest.raises(DraftError) as caught:
        project_result(control, cancelled['job_id'])
    assert caught.value.status == 409 and caught.value.code == 'result_not_ready'
    assert caught.value.message == MESSAGE_NOT_CANDIDATE


def test_failed_run_is_visible_but_refuses_a_result(tmp_path):
    control, entry = controlled_environment(tmp_path)
    record = submit_controlled_job(control, variant_payload(learning_rate='0.005'),
                                   entry['run_id'], 'ap94-failed')
    fail_job_naturally(control.queue, control.runs, record['job_id'])
    assert control.status(record['job_id'])['status'] == 'failed'  # visible, per contract
    with pytest.raises(DraftError) as caught:
        project_result(control, record['job_id'])
    assert caught.value.status == 409 and caught.value.code == 'result_not_ready'
    assert caught.value.message == MESSAGE_NOT_CANDIDATE


def test_unknown_and_malformed_identifiers(tmp_path):
    control, _ = controlled_environment(tmp_path)
    with pytest.raises(DraftError) as caught:
        project_result(control, 'job-' + '0' * 32)
    assert caught.value.status == 404 and caught.value.code == 'not_found'
    with pytest.raises(ValueError):
        project_result(control, '../../etc/passwd')


def test_binding_corruption_is_refused(tmp_path):
    control, _, job_id = _settled(tmp_path)
    with control.store.connect() as db:
        db.execute("UPDATE intents SET config_sha256='sha256:'||upper(hex(randomblob(16))) WHERE job_id=?",
                   (job_id,))
    with pytest.raises(DraftError) as caught:
        project_result(control, job_id)
    assert caught.value.status == 409 and caught.value.code == 'result_not_ready'
    assert caught.value.message == MESSAGE_NOT_READY


def test_completed_job_without_run_link_is_refused(tmp_path):
    control, _, job_id = _settled(tmp_path)
    record_path = control.queue / job_id / 'job.json'
    record = jobs._read(record_path)
    record['status'] = 'completed'
    record['run_id'] = None
    jobs._write(record_path, record)
    with pytest.raises(DraftError) as caught:
        project_result(control, job_id)
    # A completed claim without its verified run link is inconsistent state, never
    # projected and never presented as merely pending.
    assert caught.value.status == 409 and caught.value.code == 'result_not_ready'
    assert caught.value.message == MESSAGE_UNVERIFIABLE


def test_projection_is_read_only_and_deterministic(tmp_path):
    control, _, job_id = _settled(tmp_path)
    before = {str(path.relative_to(control.root)): (path.stat().st_size, path.stat().st_mtime_ns)
              for path in control.root.rglob('*') if path.is_file()}
    first = project_result(control, job_id)
    second = project_result(control, job_id)
    after = {str(path.relative_to(control.root)): (path.stat().st_size, path.stat().st_mtime_ns)
             for path in control.root.rglob('*') if path.is_file()}
    assert first == second
    assert before == after  # no writes, no state churn: crash-safe and replayable


def test_public_payload_contains_no_paths_tracebacks_or_secrets(tmp_path):
    control, _, job_id = _settled(tmp_path, points=oversized_prediction_points(400))
    payload = project_result(control, job_id)
    dumped = json.dumps(payload, ensure_ascii=False)
    for forbidden in (str(tmp_path), str(control.root), 'must-not-read', 'Traceback',
                      'source_csv', '/nonexistent', str(control.store.root)):
        assert forbidden not in dumped
    # Oversized example sources stay bounded and flagged.
    examples = payload['runs']['variant']['examples']
    assert examples['source_count'] == 400 and len(examples['points']) <= 12
    assert any('Beispiel' in warning for warning in payload['warnings'])


def test_thin_legacy_reference_fails_closed(tmp_path):
    """A reference whose artifacts predate the rich shape cannot be projected numerically."""
    control, _ = controlled_environment(tmp_path)
    from tests.test_experiment_registry import synthetic_executor
    thin = jobs.registry_api.register_run(control.runs, rich_payload(), executor=synthetic_executor)
    submitted = submit_controlled_job(control, variant_payload(learning_rate='0.002'),
                                      thin['run_id'], 'ap94-thin')
    settle_job_naturally(control.queue, control.runs, submitted['job_id'], rich_executor(BASE_SIGNATURE))
    with pytest.raises(DraftError) as caught:
        project_result(control, submitted['job_id'])
    # A thin reference cannot be projected numerically; the endpoint fails closed.
    assert caught.value.status == 409 and caught.value.code == 'result_not_ready'
