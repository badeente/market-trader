"""Approved LAN/VPN policies: synthetic peers, not real LAN/VPN acceptance."""
import re

import pytest

pytest.importorskip('flask')
pytest.importorskip('flask_wtf')

from tests.test_control_web import approved_parent, config, factory, files
from tests.test_control_drafts import request_payload

VPN = ['10.6.0.0/24']
LAN_VPN = ['10.6.0.0/24', '10.10.1.0/24']
ORIGIN = 'http://10.10.1.136:8087'


@pytest.mark.parametrize('stage', ['AP9.1', 'AP9.2'])
@pytest.mark.parametrize('networks,peer', [
    (VPN, '10.6.0.4'), (LAN_VPN, '10.6.0.4'), (LAN_VPN, '10.10.1.20'),
])
def test_approved_app_policy_reaches_only_its_stage(tmp_path, approved_parent, stage, networks, peer):
    entry, _ = approved_parent
    before = files(entry['registry'])
    state = tmp_path / 'control-state'
    state.mkdir(mode=0o700)
    app = factory()(config(tmp_path, CONTROL_STAGE=stage, CONTROL_ORIGIN=ORIGIN,
                           CONTROL_ALLOWED_NETWORKS=networks, CONTROL_STATE_ROOT=state,
                           CONTROL_PARENT_CATALOG=[entry]))
    client = app.test_client()
    def request(method, path, **kwargs):
        return client.open(path, method=method, base_url=ORIGIN,
                           environ_overrides={'REMOTE_ADDR': peer}, **kwargs)
    page = request('GET', '/control/')
    assert page.status_code == 200
    csrf = re.search(r'<meta name="csrf-token" content="([^"]+)"', page.text).group(1)
    headers = {'Origin': ORIGIN, 'X-CSRFToken': csrf}
    response = request('POST', '/control/api/v1/drafts', headers=headers, json=request_payload())
    if stage == 'AP9.2':
        assert response.status_code == 201, response.text
        draft_id = response.json['data']['draft_id']
        assert request('GET', '/control/api/v1/drafts/' + draft_id).json == response.json
    else:
        assert response.status_code == 409
        assert response.json['error']['code'] == 'phase_disabled'
        assert not list(state.iterdir())
    for path in ['/control/api/v1/jobs', '/control/api/v1/jobs/unknown/cancel']:
        denied = request('POST', path, headers=headers, json={})
        assert denied.status_code == 409
        assert denied.json['error']['code'] == 'phase_disabled'
    assert app.config['CONTROL_TRAINING_ENABLED'] is app.config['CONTROL_WORKER_ENABLED'] is False
    assert files(entry['registry']) == before
    assert not list(state.rglob('job-*')) and not (state / 'queue').exists()


@pytest.mark.parametrize('networks', [VPN, LAN_VPN])
@pytest.mark.parametrize('peer', ['203.0.113.1', '127.0.0.1', '127.42.0.8', '10.10.2.20',
                                 '10.6.1.4', '192.168.1.2', '::ffff:10.10.1.20', 'garbage'])
@pytest.mark.parametrize('path', ['/control/', '/control/healthz', '/control/static/control.css', '/unknown'])
def test_policy_rejects_unapproved_actual_peer_despite_forwarded_spoof(tmp_path, networks, peer, path):
    app = factory()(config(tmp_path, CONTROL_ALLOWED_NETWORKS=networks))
    response = app.test_client().get(path, base_url='http://control.test:8087',
        environ_overrides={'REMOTE_ADDR': peer},
        headers={'X-Forwarded-For': '10.10.1.20', 'Forwarded': 'for=10.6.0.4'})
    assert response.status_code == 403
    assert response.json['error']['code'] == 'source_forbidden'


@pytest.mark.parametrize('networks', [
    [], ['10.10.1.0/24'], ['0.0.0.0/0'], ['10.0.0.0/8'],
    ['10.6.0.0/24', '10.10.0.0/16'], ['10.6.0.0/24', '10.10.1.0/25'],
    ['10.6.0.0/24', '10.10.2.0/24'], ['10.6.0.0/24', '127.0.0.0/8'],
    ['10.10.1.0/24', '10.6.0.0/24'], ['10.6.0.0/24', '10.10.1.0/24', '10.6.0.0/24'],
    ['10.6.0.0/24', '10.10.1.1/24'], '10.6.0.0/24', None,
])
def test_app_rejects_every_policy_except_two_exact_ordered_lists(tmp_path, networks):
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_ALLOWED_NETWORKS=networks))


def test_legacy_policy_still_denies_home_lan(tmp_path):
    app = factory()(config(tmp_path, CONTROL_ALLOWED_NETWORKS=VPN))
    response = app.test_client().get('/control/', base_url='http://control.test:8087',
        environ_overrides={'REMOTE_ADDR': '10.10.1.20'}, headers={'X-Forwarded-For': '10.6.0.4'})
    assert response.status_code == 403


@pytest.mark.parametrize('failure,code', [('host', 'invalid_host'), ('origin', 'origin_forbidden'),
                                         ('csrf', 'csrf_failed')])
def test_allowed_lan_does_not_bypass_browser_guards(tmp_path, failure, code):
    app = factory()(config(tmp_path, CONTROL_ALLOWED_NETWORKS=LAN_VPN, CONTROL_ORIGIN=ORIGIN))
    client = app.test_client()
    peer = {'REMOTE_ADDR': '10.10.1.20'}
    page = client.get('/control/', base_url=ORIGIN, environ_overrides=peer)
    csrf = re.search(r'<meta name="csrf-token" content="([^"]+)"', page.text).group(1)
    headers = {'Origin': ORIGIN, 'X-CSRFToken': csrf}
    if failure == 'host':
        peer['HTTP_HOST'] = 'attacker.invalid:8087'
        headers['X-Forwarded-Host'] = '10.10.1.136:8087'
    elif failure == 'origin':
        headers['Origin'] = 'http://attacker.invalid'
    else:
        headers['X-CSRFToken'] = 'invalid'
    response = client.post('/control/api/v1/drafts', base_url=ORIGIN,
                           environ_overrides=peer, headers=headers, json={})
    assert response.status_code == (400 if failure == 'host' else 403)
    assert response.json['error']['code'] == code


@pytest.mark.parametrize('networks', [VPN, LAN_VPN])
def test_production_transport_accepts_only_reviewed_policies_without_binding(monkeypatch, networks):
    pytest.importorskip('waitress')
    from market_trader import control_server
    seen = []
    class BeforeBind(Exception):
        pass
    def constructor(app, **kwargs):
        seen.append(kwargs)
        raise BeforeBind
    monkeypatch.setattr(control_server, '_VPNServer', constructor)
    with pytest.raises(BeforeBind):
        control_server.create_control_server(lambda e, s: [], allowed_networks=tuple(networks))
    assert tuple(str(n) for n in seen[0]['allowed_networks']) == tuple(networks)
    assert seen[0]['adj'].host == '10.10.1.136'
    assert seen[0]['adj'].port == 8087
    assert seen[0]['adj'].threads == 2
    assert seen[0]['adj'].trusted_proxy is None
    assert seen[0]['adj'].max_request_body_size == 8193
    assert seen[0]['adj'].max_request_header_size == 8193


@pytest.mark.parametrize('networks', [
    ['10.10.1.0/24'], ['0.0.0.0/0'], ['10.0.0.0/8'],
    ['10.6.0.0/24', '10.10.0.0/16'], ['10.6.0.0/24', '10.10.1.0/25'],
    ['10.6.0.0/24', '10.10.2.0/24'], ['10.6.0.0/24', '127.0.0.0/8'],
    ['10.10.1.0/24', '10.6.0.0/24'], ['10.6.0.0/24', '10.10.1.0/24', '10.6.0.0/24'],
])
def test_production_transport_rejects_unapproved_policies_before_binding(monkeypatch, networks):
    pytest.importorskip('waitress')
    from market_trader import control_server
    def forbidden(*args, **kwargs):
        pytest.fail('unapproved policy reached listener construction')
    monkeypatch.setattr(control_server, '_VPNServer', forbidden)
    with pytest.raises(ValueError):
        control_server.create_control_server(lambda e, s: [], allowed_networks=tuple(networks))


@pytest.mark.parametrize('networks,peer,allowed', [
    (VPN, '10.6.0.4', True), (VPN, '10.10.1.20', False),
    (LAN_VPN, '10.6.0.4', True), (LAN_VPN, '10.10.1.20', True),
    (LAN_VPN, '203.0.113.1', False), (LAN_VPN, '127.0.0.1', False),
    (LAN_VPN, '127.42.0.8', False), (LAN_VPN, '10.10.2.20', False),
    (LAN_VPN, '10.6.1.4', False), (LAN_VPN, '::ffff:10.10.1.20', False),
])
def test_socket_policy_before_channel_allocation_with_synthetic_peer(monkeypatch, networks, peer, allowed):
    """Real loopback socket/channel lifecycle, synthetic accept address; not LAN proof."""
    import socket
    pytest.importorskip('waitress')
    from waitress.server import TcpWSGIServer
    from market_trader.control_server import create_control_server
    calls = []
    server = create_control_server(lambda e, s: calls.append(e) or [],
        bind='127.0.0.1', port=0, testing=True, allowed_networks=tuple(networks))
    original_accept = TcpWSGIServer.accept
    accepted = []
    def synthetic_peer(self):
        conn, _ = original_accept(self)
        accepted.append(conn)
        return conn, (peer, 1234)
    monkeypatch.setattr(TcpWSGIServer, 'accept', synthetic_peer)
    try:
        with socket.create_connection(('127.0.0.1', int(server.effective_port)), timeout=2) as client:
            client.sendall(b'GET /control/ HTTP/1.1\r\nHost: local\r\n'
                           b'X-Forwarded-For: 10.10.1.20\r\nForwarded: for=10.6.0.4\r\n\r\n')
            server.handle_accept()
            assert len(server.active_channels) == int(allowed)
            assert server.rejected_connections == int(not allowed)
            assert not calls
            if not allowed:
                assert accepted[0].fileno() == -1
    finally:
        server.close()
    assert not server.active_channels and not server._map
    assert not server.task_dispatcher.threads
    assert not server.task_dispatcher.queue


@pytest.mark.parametrize('stage', ['AP9.1', 'AP9.2'])
@pytest.mark.parametrize('networks', [VPN, LAN_VPN])
@pytest.mark.parametrize('check_only', [False, True])
def test_production_cli_passes_validated_policy_to_transport(tmp_path, approved_parent, monkeypatch,
                                                          capsys, stage, networks, check_only):
    import json
    pytest.importorskip('waitress')
    from market_trader import control_server
    secret = tmp_path / 'secret'
    secret.write_bytes(__import__('os').urandom(32))
    secret.chmod(0o600)
    state = tmp_path / 'state'
    state.mkdir(mode=0o700)
    entry, _ = approved_parent
    values = config(tmp_path, TESTING=False, CONTROL_STAGE=stage, CONTROL_ORIGIN=ORIGIN,
                    CONTROL_ALLOWED_NETWORKS=networks, CONTROL_PARENT_CATALOG=[entry],
                    CONTROL_STATE_ROOT=state, SECRET_KEY_FILE=str(secret))
    values.pop('SECRET_KEY')
    path = tmp_path / 'private.json'
    path.write_text(json.dumps(values, default=str))
    path.chmod(0o600)
    events = []
    class Transport:
        def run(self):
            events.append('run')
        def close(self):
            events.append('close')
    def create(app, **kwargs):
        assert not check_only, '--check opened transport'
        assert app.testing is False and app.debug is False
        assert app.config['CONTROL_ALLOWED_NETWORKS'] == networks
        assert app.config['CONTROL_TRAINING_ENABLED'] is app.config['CONTROL_WORKER_ENABLED'] is False
        assert kwargs == {'allowed_networks': tuple(networks)}
        events.append('construct')
        return Transport()
    monkeypatch.setattr(control_server, 'create_control_server', create)
    args = ['--config', str(path)] + (['--check'] if check_only else [])
    assert control_server.main(args) == 0
    captured = capsys.readouterr()
    assert not captured.err
    if check_only:
        assert json.loads(captured.out) == dict(stage=stage, read_only=stage == 'AP9.1', listener_opened=False)
        assert events == []
    else:
        assert events == ['construct', 'run', 'close']
