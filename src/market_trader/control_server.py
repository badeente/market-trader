"""Pinned Waitress transport with socket admission before HTTPChannel allocation.

This module is optional: the existing report viewer never imports it. No worker,
queue, model framework or browser-selected command is involved.
"""
from importlib.metadata import version
from ipaddress import ip_address, ip_network
import time
import errno
from threading import Lock, RLock

from waitress import wasyncore
from waitress.adjustments import Adjustments
from waitress.server import TcpWSGIServer
from waitress.task import ThreadedTaskDispatcher
from waitress.channel import HTTPChannel
from waitress.parser import HTTPRequestParser, ParsingError


class _StrictParser(HTTPRequestParser):
    def parse_header(self, header_plus):
        names = []
        for line in header_plus.split(b"\r\n")[1:]:
            if not line:
                continue
            if line.startswith((b" ", b"\t")):
                raise ParsingError("Obsolete folded headers are not supported")
            name = line.partition(b":")[0].lower()
            if b"_" in name:
                raise ParsingError("Ambiguous header name")
            names.append(name)
        if b"transfer-encoding" in names:
            raise ParsingError("Transfer encoding is not supported by this control API")
        if names.count(b"host") > 1 or names.count(b"content-length") > 1:
            raise ParsingError("Duplicate framing header")
        super().parse_header(header_plus)


class _StrictChannel(HTTPChannel):
    parser_class = _StrictParser

    def __init__(self, *args, **kwargs):
        self.control_created_at = time.monotonic()
        super().__init__(*args, **kwargs)


VPN_NETWORKS = ("10.6.0.0/24",)
LAN_VPN_NETWORKS = VPN_NETWORKS + ("10.10.1.0/24",)
BIND = "10.10.1.136"
PORT = 8087


class _VPNServer(TcpWSGIServer):
    channel_class = _StrictChannel
    connection_max_seconds = 30

    def __init__(self, application, *, allowed_networks, **kwargs):
        self._control_admission_lock = RLock()
        self._control_task_lock = Lock()
        self.allowed_networks = allowed_networks
        self.rejected_connections = 0
        self._control_closing = False
        super().__init__(application, **kwargs)

    def handle_accept(self):
        # Waitress registers the channel AFTER accept() returns. Shutdown must
        # serialize with that complete operation, not just socket admission.
        with self._control_admission_lock:
            if not self._control_closing:
                super().handle_accept()

    def accept(self):
        """Base handle_accept allocates its channel only after this returns."""
        accepted = super().accept()
        if accepted is None:
            return None
        conn, addr = accepted
        try:
            permitted = any(ip_address(addr[0]) in net for net in self.allowed_networks)
        except (ValueError, TypeError):
            permitted = False
        if self._control_closing or not permitted or len(self.active_channels) >= 16:
            self.rejected_connections += 1
            conn.close()
            return None
        return accepted

    def maintenance(self, now):
        for channel in tuple(self.active_channels.values()):
            if time.monotonic() - channel.control_created_at >= self.connection_max_seconds:
                channel.will_close = True
        super().maintenance(now)

    def run(self):
        try:
            super().run()
        except OSError as error:
            # Closing the listening socket from the owning supervisor/test
            # thread can wake select with EBADF. Never swallow other faults.
            if not self._control_closing or error.errno != errno.EBADF:
                raise

    def add_task(self, task):
        # received/service hold requests_lock here. Never acquire admission or
        # channel locks: close releases this gate before closing any outbuf.
        with self._control_task_lock:
            if not self._control_closing:
                return super().add_task(task)
        task.cancel()  # Waitress 3.0.2 cancellation acquires no channel locks.

    def close(self):
        with self._control_admission_lock:
            # Publish shutdown atomically with the full dispatcher enqueue.
            with self._control_task_lock:
                self._control_closing = True
            self.accepting = False
            for channel in tuple(getattr(self, "active_channels", {}).values()):
                channel.handle_close()  # Notify blocked WSGI output writers.
            if getattr(self, "trigger", None) is not None:
                super().close()
        # Workers may need to finish transport callbacks: never join them
        # while holding the admission lock.
        dispatcher = getattr(self, "task_dispatcher", None)
        if dispatcher is not None:
            dispatcher.shutdown(cancel_pending=True, timeout=1)


def create_control_server(application, *, bind=BIND, port=PORT,
                          allowed_networks=VPN_NETWORKS, testing=False):
    """Create, but do not run, one explicit IPv4 listener.

    TESTING-only loopback fixtures may change the peer allowlist. There is no CLI
    option for that escape hatch. It must not be used as evidence of actual VPN.
    """
    if version("waitress") != "3.0.2":
        raise ValueError("Transport requires the reviewed Waitress 3.0.2 implementation")
    if type(testing) is not bool or type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("Invalid transport configuration")
    try:
        address = ip_address(bind)
        networks = tuple(ip_network(n, strict=True) for n in allowed_networks)
    except (ValueError, TypeError) as error:
        raise ValueError("Invalid explicit IPv4 configuration") from error
    if address.version != 4 or not networks or any(n.version != 4 for n in networks):
        raise ValueError("Only explicit IPv4 networks are permitted")
    if testing:
        if not address.is_loopback:
            raise ValueError("Test transport must bind only loopback")
    elif (bind != BIND or port != PORT
          or tuple(allowed_networks) not in (VPN_NETWORKS, LAN_VPN_NETWORKS)):
        raise ValueError("Production bind, port and approved private policies are fixed")
    if not testing and getattr(application, "testing", False):
        raise ValueError("Testing application cannot use production transport")
    adj = Adjustments(
        host=bind, port=port, ipv4=True, ipv6=False, threads=2,
        trusted_proxy=None, clear_untrusted_proxy_headers=True,
        # Waitress 3.0.2 rejects lengths >= its value; public limits are inclusive.
        max_request_header_size=8193, max_request_body_size=8193,
        connection_limit=18, backlog=16, recv_bytes=8192,
        inbuf_overflow=8192, outbuf_overflow=65536, outbuf_high_watermark=65536,
        channel_timeout=10, cleanup_interval=1, asyncore_loop_timeout=1,
        channel_request_lookahead=0, expose_tracebacks=False, ident="MarketTraderControl",
    )
    # Defer thread creation until bind succeeds. Never leak threads on bind errors.
    dispatcher = ThreadedTaskDispatcher()
    socket_map = {}
    try:
        server = _VPNServer(application, allowed_networks=networks, adj=adj,
                            map=socket_map, dispatcher=dispatcher, _start=False)
        dispatcher.set_thread_count(2)
        server.accept_connections()
        return server
    except BaseException:
        dispatcher.shutdown(cancel_pending=True, timeout=1)
        wasyncore.close_all(socket_map, ignore_all=True)
        raise


def read_private_config(path):
    """Load a small strict JSON object; never follow links or read a FIFO."""
    import os
    import stat
    from pathlib import Path
    from market_trader.experiment_registry import _check_path, _decode
    path = _check_path(Path(path))
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1
                or info.st_size > 16384):
            raise ValueError("Control configuration must be a private bounded regular file")
        data = stream.read(16385)
    if len(data) > 16384:
        raise ValueError("Control configuration exceeds size limit")
    try:
        config = _decode(data)
    except (ValueError, RecursionError, UnicodeError) as error:
        raise ValueError("Invalid strict control configuration") from error
    if type(config) is not dict:
        raise ValueError("Control configuration must be an object")
    return config


def main(argv=None):
    """Explicit separate command; never installed/started as a service here."""
    import argparse
    import json
    import sys
    parser = argparse.ArgumentParser(prog="market-trader-control")
    parser.add_argument("--config", required=True, help="Private owner-only JSON configuration")
    parser.add_argument("--check", action="store_true", help="Validate only, without opening a listener")
    args = parser.parse_args(argv)
    server = None
    try:
        config = read_private_config(args.config)
        if (config.get("TESTING", False) is not False
                or config.get("DEBUG", False) is not False
                or config.get("CONTROL_ORIGIN") != f"http://{BIND}:{PORT}"
                or config.get("CONTROL_TRAINING_ENABLED", False) is not False
                or config.get("CONTROL_WORKER_ENABLED", False) is not False):
            raise ValueError("Production safety policy cannot be overridden")
        from market_trader.control_web import create_app
        app = create_app(config)
        if args.check:
            stage = app.config["CONTROL_STAGE"]
            print(json.dumps({"stage": stage, "read_only": stage == "AP9.1", "listener_opened": False}))
            return 0
        server = create_control_server(app, allowed_networks=tuple(app.config["CONTROL_ALLOWED_NETWORKS"]))
        server.run()
        return 0
    except (OSError, ValueError, ImportError):
        print("Invalid control configuration or missing optional control dependencies", file=sys.stderr)
        return 2
    finally:
        if server is not None:
            server.close()


if __name__ == "__main__":
    raise SystemExit(main())
