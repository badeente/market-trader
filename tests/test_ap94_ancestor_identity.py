"""Synthetic ancestor identity versus verified-bundle generation regressions."""
import errno
import os
from pathlib import Path
import pytest
from market_trader import control_results as results
from market_trader.control_drafts import DraftError
from tests.ap94_fixtures import register_rich_run
from tests.test_ap94_result_projection import _settled


def shared_base(tmp_path):
    shared = tmp_path / 'shared-ancestor'
    shared.mkdir(mode=0o700)
    base = shared / 'case'
    base.mkdir(mode=0o700)
    return shared, base


def create_sibling(shared, kind):
    sibling = shared / 'unrelated-entry'
    if kind == 'directory':
        sibling.mkdir(mode=0o700)
    else:
        sibling.write_text('unrelated sibling, never an artifact')


def observe_owners(monkeypatch, cls):
    owned = []
    original = cls.__init__
    def initialize(reader):
        original(reader)
        owned.append(reader.fds)
    monkeypatch.setattr(cls, '__init__', initialize)
    return owned


def closed(owned):
    assert owned and all(owned), 'must observe real acquired descriptors'
    for handles in owned:
        for fd in handles:
            with pytest.raises(OSError) as caught:
                os.fstat(fd)
            assert caught.value.errno == errno.EBADF


@pytest.mark.parametrize('kind', ['file', 'directory'])
def test_result_ignores_unrelated_changes_above_registry(tmp_path, monkeypatch, kind):
    shared, base = shared_base(tmp_path)
    control, _, job_id = _settled(base)
    owners = observe_owners(monkeypatch, results._SnapshotReader)
    original = results._SnapshotReader.revalidate
    changed = []
    def revalidate(reader):
        if not changed:
            create_sibling(shared, kind)
            changed.append(True)
        return original(reader)
    monkeypatch.setattr(results._SnapshotReader, 'revalidate', revalidate)
    payload = results.project_result(control, job_id)
    assert payload['runs']['variant']['metrics']['net_points'] == '12.5'
    assert payload['comparison']['compatible'] is True and changed == [True]
    assert len(owners) == 2
    closed(owners)


def reject_mutation(tmp_path, monkeypatch, module, capture, mutation):
    """Use a real complete run, mutate at final revalidation, never bypass it."""
    shared, base = shared_base(tmp_path)
    root = base / 'registry'
    record = register_rich_run(root)
    cls = module._ParentReader if hasattr(module, '_ParentReader') else module._SnapshotReader
    owners = observe_owners(monkeypatch, cls)
    original = cls.revalidate
    mutations = []
    def revalidate(reader):
        assert not mutations
        mutations.append(mutation)
        if mutation in ('ancestor-replaced', 'ancestor-symlink'):
            saved = tmp_path / 'original-shared'
            shared.rename(saved)
            if mutation == 'ancestor-symlink':
                shared.symlink_to(saved, target_is_directory=True)
            else:
                shared.mkdir(mode=0o700)
        elif mutation == 'ancestor-mode':
            shared.chmod(0o750)
        elif mutation == 'registry-entry':
            (root / 'unrelated-entry-inside-verified-registry').write_text('must reject')
        elif mutation == 'run-entry':
            (root / record['run_id'] / 'new-run-entry').write_text('must reject')
        elif mutation == 'captured-file':
            path = root / record['run_id'] / 'config.json'
            path.write_bytes(path.read_bytes() + b' ')
        else:
            raise AssertionError('unknown mutation')
        return original(reader)
    monkeypatch.setattr(cls, 'revalidate', revalidate)
    with pytest.raises((ValueError, DraftError, OSError)):
        capture(root, record)
    assert mutations == [mutation]
    closed(owners)


def capture_result(root, record):
    snapshot = results._capture_run(root, record['run_id'], config_pin=record['config_sha256'],
                                    manifest_pin=record['manifest_sha256'])
    try:
        snapshot['reader'].revalidate()
        return snapshot['record']
    finally:
        snapshot['reader'].close()


@pytest.mark.parametrize('mutation', ['ancestor-replaced', 'ancestor-symlink', 'ancestor-mode', 'registry-entry', 'run-entry', 'captured-file'])
def test_result_still_rejects_identity_and_bundle_generation_changes(tmp_path, monkeypatch, mutation):
    reject_mutation(tmp_path, monkeypatch, results, capture_result, mutation)
