"""Real loopback socket tests; positive loopback allowance is TESTING-only, not VPN proof."""
import importlib.util
import socket
import threading
import time

import pytest

pytest.importorskip("waitress", reason="optional AP9 control dependencies not installed")


def start_server(app, **kwargs):
    assert importlib.util.find_spec("market_trader.control_server") is not None, "AP9 socket transport missing"
    from market_trader.control_server import create_control_server
    server = create_control_server(app, bind="127.0.0.1", port=0, testing=True, **kwargs)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, thread


def close_server(server, thread):
    server.close()
    thread.join(timeout=3)
    assert not thread.is_alive()


def test_disallowed_socket_never_allocates_http_channel_or_calls_wsgi():
    calls, channels = [], []
    def app(environ, start_response):
        calls.append(environ)
        start_response("200 OK", [("Content-Type", "text/plain")])
        return [b"should not run"]
    server, thread = start_server(app)
    original = server.channel_class
    def recorded(*args, **kwargs):
        channels.append(True)
        return original(*args, **kwargs)
    server.channel_class = recorded
    try:
        with socket.create_connection(("127.0.0.1", int(server.effective_port)), timeout=2) as client:
            client.sendall(b"GET /control/ HTTP/1.1\r\nHost: local\r\nX-Forwarded-For: 10.6.0.4\r\n\r\n")
            try:
                data = client.recv(1024)
            except ConnectionResetError:
                data = b""
        assert data == b""
        assert channels == calls == []
        assert server.rejected_connections == 1
    finally:
        close_server(server, thread)


def exchange(server, raw):
    with socket.create_connection(("127.0.0.1", int(server.effective_port)), timeout=3) as client:
        client.sendall(raw)
        chunks = []
        while True:
            try:
                data = client.recv(65536)
            except ConnectionResetError:
                return b"".join(chunks)
            if not data:
                return b"".join(chunks)
            chunks.append(data)


@pytest.mark.parametrize("extra", [
    b"Content-Length: 0\r\nTransfer-Encoding: chunked\r\n",
    b"Host: another.invalid\r\n",
    b"Content-Length: 1\r\nContent-Length: 1\r\n",
    b"Transfer-Encoding: chunked\r\n",
    b"X-Folded: first\r\n second\r\n",
    b"Content_Length: 0\r\n",
    b"Content-Length: invalid\r\n",
])
def test_ambiguous_framing_is_rejected_before_wsgi(extra):
    calls = []
    def app(environ, start_response):
        calls.append(True)
        start_response("200 OK", [("Content-Type", "text/plain")])
        return [b"application called"]
    server, thread = start_server(app, allowed_networks=("127.0.0.1/32",))
    try:
        raw = b"POST /control/ HTTP/1.1\r\nHost: local\r\n" + extra + b"Connection: close\r\n\r\n0\r\n\r\n"
        response = exchange(server, raw)
        assert response.split(b" ", 2)[1] == b"400", response[:200]
        assert not calls
    finally:
        close_server(server, thread)


def test_slow_header_has_absolute_connection_deadline():
    calls = []
    def app(environ, start_response):
        calls.append(True)
        start_response("200 OK", [])
        return [b"unexpected"]
    server, thread = start_server(app, allowed_networks=("127.0.0.1/32",))
    server.connection_max_seconds = 0.1  # Speed up the same absolute-age mechanism.
    try:
        with socket.create_connection(("127.0.0.1", int(server.effective_port)), timeout=3) as client:
            client.sendall(b"G")
            try:
                data = client.recv(1024)
            except ConnectionResetError:
                data = b""
            assert data == b""
        assert not calls
    finally:
        close_server(server, thread)


@pytest.mark.parametrize("extra,status", [
    (b"Content-Length: 8193\r\n", b"413"),
    (b"X-Big: " + b"a" * 9000 + b"\r\n", b"431"),
])
def test_transport_limits_reject_without_application(extra, status):
    calls = []
    def app(environ, start_response):
        calls.append(True)
        start_response("200 OK", [])
        return [b"unexpected"]
    server, thread = start_server(app, allowed_networks=("127.0.0.1/32",))
    try:
        response = exchange(server, b"POST /control/ HTTP/1.1\r\nHost: local\r\n" + extra + b"Connection: close\r\n\r\n")
        assert response.split(b" ", 2)[1] == status
        assert not calls
        assert server.adj.threads == 2
        assert server.adj.channel_request_lookahead == 0
        assert server.adj.channel_timeout == 10
        assert server.adj.inbuf_overflow == 8192
    finally:
        close_server(server, thread)


def test_allowed_test_socket_preserves_actual_peer_and_clears_forwarded_identity():
    seen = []
    def app(environ, start_response):
        seen.append((environ["REMOTE_ADDR"], environ.get("HTTP_X_FORWARDED_FOR")))
        start_response("200 OK", [("Content-Type", "text/plain")])
        return [b"test peer"]
    server, thread = start_server(app, allowed_networks=("127.0.0.1/32",))
    try:
        response = exchange(server, b"GET /control/ HTTP/1.1\r\nHost: local\r\nX-Forwarded-For: 10.6.0.4\r\nConnection: close\r\n\r\n")
        assert response.split(b" ", 2)[1] == b"200"
        assert seen == [("127.0.0.1", None)]
    finally:
        close_server(server, thread)


def test_testing_bind_and_production_policy_cannot_be_broadened():
    from market_trader.control_server import create_control_server
    app = lambda environ, start_response: []
    with pytest.raises(ValueError):
        create_control_server(app, bind="0.0.0.0", testing=True)
    with pytest.raises(ValueError):
        create_control_server(app, allowed_networks=("127.0.0.1/32",))
    with pytest.raises(ValueError):
        create_control_server(app, bind="127.0.0.1")
    with pytest.raises(ValueError):
        create_control_server(app, bind="127.0.0.1", port=True, testing=True)


def test_connection_admission_has_a_finite_channel_limit():
    server, thread = start_server(lambda e, s: [], allowed_networks=("127.0.0.1/32",))
    clients = []
    try:
        for _ in range(17):
            clients.append(socket.create_connection(("127.0.0.1", int(server.effective_port)), timeout=2))
        deadline = time.monotonic() + 1
        while len(server.active_channels) < 16 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(server.active_channels) == 16
        assert server.adj.backlog == 16
    finally:
        for client in clients:
            client.close()
        close_server(server, thread)



def test_private_config_file_is_bounded_strict_and_owner_only(tmp_path):
    from market_trader import control_server
    assert hasattr(control_server, "read_private_config"), "private CLI config reader missing"
    path = tmp_path / "control.json"
    path.write_text('{"CONTROL_STAGE":"AP9.1"}')
    path.chmod(0o600)
    assert control_server.read_private_config(path) == {"CONTROL_STAGE": "AP9.1"}
    path.chmod(0o644)
    with pytest.raises(ValueError):
        control_server.read_private_config(path)
    path.chmod(0o600)
    path.write_text('{"CONTROL_STAGE":"AP9.1","CONTROL_STAGE":"other"}')
    with pytest.raises(ValueError):
        control_server.read_private_config(path)
    path.write_text(' ' * 17000)
    with pytest.raises(ValueError):
        control_server.read_private_config(path)
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        control_server.read_private_config(link)



def test_cli_rejects_testing_configuration_without_binding(tmp_path, capsys):
    from market_trader import control_server
    assert hasattr(control_server, "main"), "dedicated control CLI missing"
    path = tmp_path / "private.json"
    path.write_text('{"TESTING":true,"CONTROL_ORIGIN":"http://10.10.1.136:8087"}')
    path.chmod(0o600)
    assert control_server.main(["--config", str(path), "--check"]) == 2
    captured = capsys.readouterr()
    assert "Invalid control configuration" in captured.err
    assert str(path) not in captured.err



def test_exact_8192_byte_body_is_admitted_by_transport():
    seen = []
    def app(environ, start_response):
        data = environ["wsgi.input"].read(int(environ["CONTENT_LENGTH"]))
        seen.append(len(data))
        start_response("200 OK", [])
        return [b"bounded"]
    server, thread = start_server(app, allowed_networks=("127.0.0.1/32",))
    try:
        raw = (b"POST /control/ HTTP/1.1\r\nHost: local\r\nContent-Length: 8192\r\nConnection: close\r\n\r\n"
               + b" " * 8190 + b"{}")
        response = exchange(server, raw)
        assert response.split(b" ", 2)[1] == b"200", response[:250]
        assert seen == [8192]
    finally:
        close_server(server, thread)


@pytest.mark.parametrize("size,status", [(8192, b"200"), (8193, b"431")])
def test_exact_header_byte_boundary(size, status):
    def app(environ, start_response):
        start_response("200 OK", [])
        return [b"bounded"]
    server, thread = start_server(app, allowed_networks=("127.0.0.1/32",))
    try:
        prefix = b"GET /control/ HTTP/1.1\r\nHost: local\r\nX-Pad: "
        suffix = b"\r\nConnection: close\r\n\r\n"
        raw = prefix + b"a" * (size - len(prefix) - len(suffix)) + suffix
        assert len(raw) == size
        response = exchange(server, raw)
        assert response.split(b" ", 2)[1] == status, response[:250]
    finally:
        close_server(server, thread)



def test_active_output_shutdown_closes_iterable_and_worker_threads():
    entered, closed = threading.Event(), threading.Event()
    def app(environ, start_response):
        start_response("200 OK", [("Content-Type", "text/plain")])
        def output():
            try:
                entered.set()
                for _ in range(1024):
                    yield b"x" * 16384
            finally:
                closed.set()
        return output()
    server, thread = start_server(app, allowed_networks=("127.0.0.1/32",))
    client = socket.create_connection(("127.0.0.1", int(server.effective_port)), timeout=2)
    client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    try:
        client.sendall(b"GET /control/ HTTP/1.1\r\nHost: local\r\n\r\n")
        assert entered.wait(1)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if any(c.total_outbufs_len >= 65536 for c in tuple(server.active_channels.values())):
                break
            time.sleep(.01)
        close_server(server, thread)
        assert closed.wait(.5), "active WSGI output iterable leaked after shutdown"
        assert not server.task_dispatcher.threads
    finally:
        client.close()
        close_server(server, thread)



def test_bind_failure_does_not_leak_dispatcher_threads():
    from market_trader.control_server import create_control_server
    server, thread = start_server(lambda e, s: [], allowed_networks=("127.0.0.1/32",))
    before = {t.ident for t in threading.enumerate()}
    try:
        with pytest.raises(OSError):
            create_control_server(lambda e, s: [], bind="127.0.0.1", port=int(server.effective_port),
                                  testing=True, allowed_networks=("127.0.0.1/32",))
        assert {t.ident for t in threading.enumerate()} == before
    finally:
        close_server(server, thread)


def test_closing_accept_never_admits_an_allowed_peer(monkeypatch):
    from ipaddress import ip_network
    from market_trader.control_server import _VPNServer
    from waitress.server import TcpWSGIServer

    server = object.__new__(_VPNServer)
    server.allowed_networks = (ip_network("10.6.0.0/24"),)
    server.active_channels = {}
    server.rejected_connections = 0
    server._control_closing = True
    accepted, peer = socket.socketpair()
    monkeypatch.setattr(TcpWSGIServer, "accept", lambda self: (accepted, ("10.6.0.4", 1234)))
    try:
        assert server.accept() is None, "closing transport admitted an allowed peer"
        assert accepted.fileno() == -1, "accepted socket escaped shutdown cleanup"
        assert not server.active_channels
    finally:
        accepted.close()
        peer.close()


@pytest.mark.parametrize("attempt", range(5))
def test_close_waits_for_complete_channel_allocation(monkeypatch, attempt):
    from market_trader.control_server import create_control_server

    entered, resume = threading.Event(), threading.Event()
    closing, closed = threading.Event(), threading.Event()
    allocated, accepted, errors, calls = [], [], [], []
    server = create_control_server(lambda e, s: calls.append(e) or [],
                                   bind="127.0.0.1", port=0, testing=True,
                                   allowed_networks=("127.0.0.1/32",))
    original = server.channel_class
    listener = server.socket

    def paused_constructor(owner, conn, *args, **kwargs):
        accepted.append(conn)
        entered.set()
        assert resume.wait(2), "test failed to release channel construction"
        channel = original(owner, conn, *args, **kwargs)
        allocated.append(channel)
        return channel

    def run():
        try:
            server.run()
        except BaseException as error:
            errors.append(error)

    def close():
        closing.set()
        try:
            server.close()
        except BaseException as error:
            errors.append(error)
        finally:
            closed.set()

    monkeypatch.setattr(server, "channel_class", paused_constructor)
    thread = threading.Thread(target=run, daemon=True)
    closer = threading.Thread(target=close, daemon=True)
    thread.start()
    client = socket.create_connection(("127.0.0.1", int(server.effective_port)), timeout=2)
    try:
        assert entered.wait(1), "accept did not reach channel constructor"
        closer.start()
        assert closing.wait(1)
        # A close that drains only the pre-constructor snapshot returns here.
        premature_close = closed.wait(.1)
        resume.set()
        closer.join(3)
        thread.join(3)
        assert not errors
        assert not server.active_channels, "channel registered after the close drain"
        assert not server._map, "socket-map entries survived shutdown"
        assert allocated and all(not c.connected for c in allocated)
        assert accepted and all(conn.fileno() == -1 for conn in accepted)
        assert listener.fileno() == -1
        assert not server.task_dispatcher.threads
        assert not server.task_dispatcher.queue
        assert not thread.is_alive() and not closer.is_alive()
        assert not premature_close, "close returned before complete channel allocation"
        assert not server.accepting
        assert not calls
    finally:
        resume.set()
        client.close()
        if closer.ident is not None:
            closer.join(3)
        server.close()
        thread.join(3)


def test_close_rejects_late_completed_request_on_existing_channel(monkeypatch):
    from market_trader.control_server import create_control_server

    entered, resume = threading.Event(), threading.Event()
    errors, calls = [], []
    server = create_control_server(lambda e, s: calls.append(e) or [],
                                   bind="127.0.0.1", port=0, testing=True,
                                   allowed_networks=("127.0.0.1/32",))
    accepted, peer = socket.socketpair()
    channel = server.channel_class(server, accepted, ("127.0.0.1", 1234),
                                   server.adj, map=server._map)
    original_add_task = server.add_task

    def paused_add_task(task):
        assert task is channel
        assert len(channel.requests) == 1 and channel.requests[0].completed
        entered.set()
        assert resume.wait(3), "test failed to release completed-request enqueue"
        original_add_task(task)

    def receive():
        try:
            channel.received(b"GET /control/ HTTP/1.1\r\nHost: local\r\n\r\n")
        except BaseException as error:
            errors.append(error)

    monkeypatch.setattr(server, "add_task", paused_add_task)
    receiver = threading.Thread(target=receive, daemon=True)
    try:
        assert len(server.task_dispatcher.threads) == 2
        receiver.start()
        assert entered.wait(1), "inherited received did not complete and enqueue request"
        server.close()  # Real dispatcher shutdown, while received holds requests_lock.
        assert not server.task_dispatcher.threads
        assert not server.task_dispatcher.queue
        resume.set()
        receiver.join(3)
        assert not receiver.is_alive(), "late enqueue deadlocked with close"
        assert not errors
        queue_size = len(server.task_dispatcher.queue)
        worker_count = len(server.task_dispatcher.threads)
        assert queue_size == 0, f"orphan queue after close: queue={queue_size} workers={worker_count}"
        assert worker_count == 0
        assert not calls
        assert not channel.connected and accepted.fileno() == -1
        assert not server.active_channels and not server._map
    finally:
        resume.set()
        if receiver.ident is not None:
            receiver.join(3)
        server.close()
        peer.close()
        accepted.close()


def test_close_waits_for_inflight_enqueue_then_drains_completed_request(monkeypatch):
    from market_trader.control_server import create_control_server

    entered, resume = threading.Event(), threading.Event()
    closing, closed, release_workers = threading.Event(), threading.Event(), threading.Event()
    errors, calls, cancelled = [], [], []
    server = create_control_server(lambda e, s: calls.append(e) or [],
                                   bind="127.0.0.1", port=0, testing=True,
                                   allowed_networks=("127.0.0.1/32",))
    accepted, peer = socket.socketpair()
    channel = server.channel_class(server, accepted, ("127.0.0.1", 1234),
                                   server.adj, map=server._map)
    dispatcher = server.task_dispatcher
    original_add_task = dispatcher.add_task
    original_set_thread_count = dispatcher.set_thread_count
    original_cancel = channel.cancel
    worker_entered = [threading.Event(), threading.Event()]

    class OccupiedWorker:
        def __init__(self, ready):
            self.ready = ready

        def service(self):
            self.ready.set()
            if not release_workers.wait(3):
                errors.append(AssertionError("test failed to release occupied worker"))

    def paused_dispatch(task):
        assert task is channel
        assert len(channel.requests) == 1 and channel.requests[0].completed
        entered.set()  # Inside server.add_task, before inherited queue insertion.
        assert resume.wait(3), "test failed to release dispatcher enqueue"
        original_add_task(task)

    def stop_then_release(count):
        original_set_thread_count(count)
        if count == 0:
            # Real shutdown has published stop_count before either worker returns.
            release_workers.set()

    def cancel():
        cancelled.append(channel)
        original_cancel()

    def receive():
        try:
            channel.received(b"GET /control/ HTTP/1.1\r\nHost: local\r\n\r\n")
        except BaseException as error:
            errors.append(error)

    def close():
        closing.set()
        try:
            server.close()
        except BaseException as error:
            errors.append(error)
        finally:
            closed.set()

    receiver = threading.Thread(target=receive, daemon=True)
    closer = threading.Thread(target=close, daemon=True)
    try:
        for ready in worker_entered:
            original_add_task(OccupiedWorker(ready))
            assert ready.wait(1), "dispatcher worker did not start"
        monkeypatch.setattr(dispatcher, "add_task", paused_dispatch)
        monkeypatch.setattr(dispatcher, "set_thread_count", stop_then_release)
        monkeypatch.setattr(channel, "cancel", cancel)
        receiver.start()
        assert entered.wait(1)
        closer.start()
        assert closing.wait(1)
        premature_close = closed.wait(.1)
        resume.set()
        receiver.join(3)
        closer.join(3)
        assert not receiver.is_alive() and not closer.is_alive(), "enqueue/close deadlocked"
        assert not errors
        assert not premature_close, "close passed an in-flight dispatcher enqueue"
        assert cancelled == [channel], "pre-close queued request escaped real shutdown drain"
        assert not dispatcher.queue and not dispatcher.threads
        assert not channel.requests and not channel.connected
        assert not calls
        assert accepted.fileno() == -1
        assert not server.active_channels and not server._map
    finally:
        resume.set()
        release_workers.set()
        if receiver.ident is not None:
            receiver.join(3)
        if closer.ident is not None:
            closer.join(3)
        server.close()
        peer.close()
        accepted.close()
