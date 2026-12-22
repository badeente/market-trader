"""Independent AP9.4 review regressions; checksum-consistent synthetic artifacts only."""
import json
from pathlib import Path
import pytest
from market_trader import experiment_jobs as jobs
from market_trader import experiment_registry as registry
from market_trader import control_results as results
from market_trader.control_drafts import DraftError
from tests.ap94_fixtures import encode, digest, rich_payload
from tests.test_ap94_result_projection import _settled


def rewrite(control, job_id, name, mutate):
    meta = jobs.read_job_metadata(control.queue, job_id)
    directory = control.runs / meta['run_id']
    target = directory / 'artifacts' / name
    payload = json.loads(target.read_text())
    mutate(payload)
    raw = encode(payload)
    target.write_bytes(raw)
    manifest_path = directory / 'artifacts/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['artifacts'][name] = digest(raw)
    manifest_raw = encode(manifest)
    manifest_path.write_bytes(manifest_raw)
    record_path = directory / 'run.json'
    record = json.loads(record_path.read_text())
    record['manifest_sha256'] = digest(manifest_raw)
    if name == 'summary.json':
        record['summary'] = registry._selected_summary(payload)
    record_path.write_bytes(encode(record))
    # Prove this is a coherent, completed stored run, not corrupt-byte rejection.
    assert registry.read_run(control.runs, meta['run_id'])['status'] == 'completed'


def rejected(control, job_id):
    with pytest.raises(DraftError) as caught:
        results.project_result(control, job_id)
    assert caught.value.status == 409 and caught.value.message == results.MESSAGE_UNVERIFIABLE


@pytest.mark.parametrize('source', ['relative.csv', '/a/../b.csv', '/a/./b.csv', '/a//b.csv', '/a/b.csv/', '/a/\x00b.csv', '//nonexistent/must-not-read.csv'])
def test_lexical_config_validation_rejects_noncanonical_paths_without_lookup(monkeypatch, source):
    from market_trader.experiment_config import experiment_config_from_payload
    payload = rich_payload(source_csv=source)
    def forbidden(*args, **kwargs):
        raise AssertionError('lexical configuration validation accessed filesystem')
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'resolve', forbidden)
        patch.setattr(Path, 'stat', forbidden)
        patch.setattr(Path, 'lstat', forbidden)
        with pytest.raises(ValueError):
            experiment_config_from_payload(payload, resolve_source=False)


def test_lexical_config_validation_preserves_full_schema_validation():
    from market_trader.experiment_config import experiment_config_from_payload, experiment_config_payload
    payload = rich_payload()
    assert experiment_config_payload(experiment_config_from_payload(payload, resolve_source=False)) == payload
    for field in ('execution', 'training', 'source_sha256'):
        altered = dict(payload)
        altered.pop(field)
        with pytest.raises(ValueError):
            experiment_config_from_payload(altered, resolve_source=False)


def test_default_config_validation_still_resolves_source(monkeypatch):
    from market_trader.experiment_config import experiment_config_from_payload
    payload = rich_payload()
    seen = []
    def resolve(path, *args, **kwargs):
        seen.append(str(path))
        return path
    monkeypatch.setattr(Path, 'resolve', resolve)
    experiment_config_from_payload(payload)
    assert seen == [payload['source_csv']]


def test_result_projection_never_resolves_or_stats_source_path(tmp_path, monkeypatch):
    control, _, job_id = _settled(tmp_path)
    source = '/nonexistent/must-not-read.csv'
    original_resolve, original_stat, original_lstat = Path.resolve, Path.stat, Path.lstat
    seen = []
    def guard(original):
        def call(path, *args, **kwargs):
            if str(path) == source:
                seen.append(original.__name__)
                raise AssertionError('display projection touched source CSV pathname')
            return original(path, *args, **kwargs)
        return call
    for name, original in [('resolve', original_resolve), ('stat', original_stat), ('lstat', original_lstat)]:
        monkeypatch.setattr(Path, name, guard(original))
    assert results.project_result(control, job_id)['status'] == 'completed'
    assert seen == []


@pytest.mark.parametrize('bad', ['naive', 'reversed', 'offset-reversed', 'undated-middle', 'date-only'])
def test_checksum_consistent_curve_chronology_is_rejected(tmp_path, bad):
    control, _, job_id = _settled(tmp_path)
    def mutate(report):
        rows = report['accounts']
        if bad == 'naive':
            rows[0]['at'] = '2024-01-15T00:00:00'
        elif bad == 'reversed':
            rows.reverse()
        elif bad == 'offset-reversed':
            rows[0]['at'] = '2024-01-15T00:00:00+00:00'
            rows[1]['at'] = '2024-01-15T01:00:00+02:00'
        elif bad == 'undated-middle':
            rows[1]['at'] = None
        else:
            rows[0]['at'] = '2024-01-15'
    rewrite(control, job_id, 'mlp-backtest.json', mutate)
    rejected(control, job_id)


def test_curves_accept_offset_chronology_and_single_undated_initial_account(tmp_path):
    control, _, job_id = _settled(tmp_path)
    def mutate(report):
        report['accounts'][0]['at'] = '2024-01-15T01:00:00+02:00'
        report['accounts'][1]['at'] = '2024-01-15T00:00:00+00:00'
        report['accounts'].insert(0, {'at': None, 'equity': '1000'})
    rewrite(control, job_id, 'mlp-backtest.json', mutate)
    payload = results.project_result(control, job_id)['runs']['variant']
    assert payload['curves']['equity'][0] == [None, '0']
    assert payload['curves']['equity'][1][0] == '2024-01-15T01:00:00+02:00'
    assert any('no timestamp' in warning for warning in payload['warnings'])


@pytest.mark.parametrize('bad', ['text', 'month13', 'month00', 'year0000', 'negative-cost', 'duplicate', 'reversed'])
def test_checksum_consistent_invalid_months_and_costs_are_rejected(tmp_path, bad):
    control, _, job_id = _settled(tmp_path)
    def mutate(summary):
        rows = summary['trading']['mlp']['months']
        if bad == 'negative-cost':
            rows[0]['modeled_cost_points'] = '-0.01'
        elif bad == 'duplicate':
            rows[1]['month'] = rows[0]['month']
        elif bad == 'reversed':
            rows.reverse()
        else:
            rows[0]['month'] = {'text': 'not-a-month', 'month13': '2024-13', 'month00': '2024-00', 'year0000': '0000-01'}[bad]
    rewrite(control, job_id, 'summary.json', mutate)
    rejected(control, job_id)


def test_months_do_not_invent_gaps_and_keep_signed_net_and_reference(tmp_path):
    control, _, job_id = _settled(tmp_path)
    def mutate(summary):
        rows = summary['trading']['mlp']['months']
        del rows[1]
        rows[0]['net_points'] = '-1'
        rows[0]['reference_points'] = '-2'
        rows[0]['modeled_cost_points'] = '0'
    rewrite(control, job_id, 'summary.json', mutate)
    rows = results.project_result(control, job_id)['runs']['variant']['monthly']
    assert len(rows) == 11 and [r['month'] for r in rows[:2]] == ['2024-01', '2024-03']
    assert rows[0]['net_points'] == '-1' and rows[0]['reference_points'] == '-2'
