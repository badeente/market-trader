"""Actual submit HTTP must ignore unrelated outer siblings, not unsafe rewrites."""
import os
import pytest
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
from market_trader import control_web as web
from tests.test_ap94_ancestor_identity import shared_base, create_sibling, reject_mutation, observe_owners, closed
from tests.test_ap94_result_http import rich_parent, setup_stage, submit_job


@pytest.mark.parametrize('stage', ['AP9.3', 'AP9.4'])
@pytest.mark.parametrize('kind', ['file', 'directory'])
def test_submit_ignores_unrelated_changes_above_registry(tmp_path, monkeypatch, stage, kind):
    shared, base = shared_base(tmp_path)
    parent, _ = rich_parent(base)
    app, _ = setup_stage(base, stage, parent)
    owners = observe_owners(monkeypatch, web._ParentReader)
    original = web._ParentReader.revalidate
    changed = []
    def revalidate(reader):
        paths = [os.readlink('/proc/self/fd/' + str(c[0])) for c in reader.captures]
        if not changed and any('/.verify-run-' in p for p in paths):
            create_sibling(shared, kind)
            changed.append(True)
        return original(reader)
    monkeypatch.setattr(web._ParentReader, 'revalidate', revalidate)
    job_id = submit_job(app.test_client(), parent)
    assert job_id.startswith('job-') and changed == [True]
    closed(owners)


def capture_parent(root, record):
    return web._bounded_parent({'registry': root, 'run_id': record['run_id'],
                                'config_sha256': record['config_sha256'],
                                'manifest_sha256': record['manifest_sha256']})


@pytest.mark.parametrize('mutation', ['ancestor-replaced', 'ancestor-symlink', 'ancestor-mode', 'registry-entry', 'run-entry', 'captured-file'])
def test_parent_still_rejects_identity_and_bundle_generation_changes(tmp_path, monkeypatch, mutation):
    reject_mutation(tmp_path, monkeypatch, web, capture_parent, mutation)
