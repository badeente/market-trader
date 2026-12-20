"""Installed-style CLI phase reporting; synthetic parents, no listener or fit."""
import json
import os

import pytest

pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
pytest.importorskip('waitress')

from tests.test_control_web import approved_parent, config


@pytest.mark.parametrize('stage', ['AP9.1', 'AP9.2'])
def test_cli_check_reports_configured_stage_without_listener(tmp_path, approved_parent, monkeypatch, capsys, stage):
    from market_trader import control_server
    entry, _ = approved_parent
    secret = tmp_path / 'csrf-secret'
    secret.write_bytes(os.urandom(48))
    secret.chmod(0o600)
    state = tmp_path / 'private-control'
    if stage == 'AP9.2':
        state.mkdir(mode=0o700)
    values = config(tmp_path, TESTING=False, CONTROL_STAGE=stage,
                    CONTROL_ORIGIN='http://10.10.1.136:8087',
                    CONTROL_STATE_ROOT=state, CONTROL_PARENT_CATALOG=[entry],
                    SECRET_KEY_FILE=str(secret))
    values.pop('SECRET_KEY')
    path = tmp_path / 'configuration.json'
    path.write_text(json.dumps(values, default=str))
    path.chmod(0o600)

    def no_listener(*args, **kwargs):
        pytest.fail('CLI --check must not open a listener')

    monkeypatch.setattr(control_server, 'create_control_server', no_listener)
    assert control_server.main(['--config', str(path), '--check']) == 0
    captured = capsys.readouterr()
    assert not captured.err
    assert json.loads(captured.out) == {
        'stage': stage, 'read_only': stage == 'AP9.1', 'listener_opened': False,
    }
    assert not (state / 'queue').exists()
    assert not (state / 'runs').exists()
    if stage == 'AP9.1':
        assert not state.exists()
