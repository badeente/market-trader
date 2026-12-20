"""AP9.1 in-process boundary tests: synthetic artifacts, never fits or sockets."""
import importlib.util
import os
import re
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("flask_wtf")

ORIGIN = "http://control.test:8087"
PEER = {"REMOTE_ADDR": "10.6.0.4"}


def config(tmp_path, **overrides):
    return {"TESTING": True, "SECRET_KEY": os.urandom(32),
            "CONTROL_STAGE": "AP9.1", "CONTROL_ORIGIN": ORIGIN,
            "CONTROL_ALLOWED_NETWORKS": ["10.6.0.0/24"],
            "CONTROL_STATE_ROOT": tmp_path / "never-created",
            "CONTROL_PARENT_CATALOG": [], "CONTROL_TRAINING_ENABLED": False,
            "CONTROL_WORKER_ENABLED": False, "WTF_CSRF_ENABLED": True, **overrides}


def factory():
    assert importlib.util.find_spec("market_trader.control_web") is not None, "Missing AP9.1 factory"
    from market_trader.control_web import create_app
    return create_app


@pytest.fixture
def app(tmp_path):
    return factory()(config(tmp_path))


def get(client, path="/control/", **kwargs):
    response = client.get(path, base_url=ORIGIN, environ_overrides=PEER, **kwargs)
    response.get_data()  # Capture streaming assets before closing their WSGI iterable.
    response.close()
    return response


def token(client):
    response = get(client)
    assert response.status_code == 200
    return re.search(r'<meta name="csrf-token" content="([^"]+)"', response.text).group(1)


def test_readonly_page_health_headers_and_cookie(tmp_path):
    app = factory()(config(tmp_path))
    assert not app.debug
    assert "csrf" in app.extensions
    client = app.test_client()
    page = get(client)
    assert page.status_code == 200
    for text in ("AP9.1", "Nur lesend", "Kein Training", "Referenz", "Einstellungen", "Auswahl"):
        assert text in page.text
    assert '<meta name="csrf-token"' in page.text
    assert '<script' not in page.text and 'style=' not in page.text
    cookie = page.headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/control/" in cookie
    assert "Domain=" not in cookie and "Secure" not in cookie
    for path in ("/control/", "/control/healthz", "/control/api/v1/parents", "/control/static/control.css", "/missing"):
        result = get(client, path)
        assert result.headers["Cache-Control"] == "no-store"
        assert result.headers["X-Content-Type-Options"] == "nosniff"
        assert result.headers["X-Frame-Options"] == "DENY"
        assert "frame-ancestors 'none'" in result.headers["Content-Security-Policy"]
        assert "unsafe-inline" not in result.headers["Content-Security-Policy"]
        assert "Access-Control-Allow-Origin" not in result.headers
    assert get(client, "/control/healthz").json["data"]["stage"] == "AP9.1"
    assert get(client, "/control/api/v1/parents").json == {"data": []}
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize("path", ["/control/", "/control/healthz", "/control/static/control.css", "/unknown"])
@pytest.mark.parametrize("peer", ["127.0.0.1", "10.10.1.20", "::ffff:10.6.0.4", "garbage", "10.6.1.1"])
def test_entire_app_requires_actual_vpn_peer(app, path, peer):
    response = app.test_client().get(path, base_url=ORIGIN,
        environ_overrides={"REMOTE_ADDR": peer},
        headers={"X-Forwarded-For": "10.6.0.4", "Forwarded": "for=10.6.0.4"})
    assert response.status_code == 403
    assert response.json["error"]["code"] == "source_forbidden"


@pytest.mark.parametrize("host", ["evil.test:8087", "CONTROL.TEST:8087", "control.test", "control.test:8087."])
def test_host_is_exact_not_forwarded(app, host):
    response = app.test_client().get("/control/", base_url=ORIGIN,
        environ_overrides={**PEER, "HTTP_HOST": host},
        headers={"X-Forwarded-Host": "control.test:8087"})
    assert response.status_code == 400
    assert response.json["error"]["code"] == "invalid_host"


@pytest.mark.parametrize("path,status,code", [
    ("/control/api/v1/drafts/unknown", 404, "not_found"),
    ("/control/api/v1/parents/unknown", 404, "not_found"),
    ("/control/api/v1/jobs", 409, "phase_disabled"),
    ("/control/api/v1/jobs/unknown", 409, "phase_disabled"),
    ("/control/api/v1/jobs/unknown/result", 409, "phase_disabled"),
    ("/control/api/v1/files?path=/etc/passwd", 404, "not_found"),
])
def test_read_errors_are_uniform(app, path, status, code):
    response = get(app.test_client(), path)
    assert response.status_code == status
    assert set(response.json) == {"error"}
    assert set(response.json["error"]) == {"code", "message"}
    assert response.json["error"]["code"] == code

MUTATIONS = ["/control/api/v1/drafts", "/control/api/v1/jobs", "/control/api/v1/jobs/unknown/cancel"]


def post(client, path, csrf=None, origin=ORIGIN, **kwargs):
    headers = {} if origin is None else {"Origin": origin}
    if csrf is not None:
        headers["X-CSRFToken"] = csrf
    return client.post(path, base_url=ORIGIN, environ_overrides=PEER, headers=headers, **kwargs)


@pytest.mark.parametrize("path", MUTATIONS)
@pytest.mark.parametrize("origin", [None, "null", "http://attacker.invalid", ORIGIN + "/", "http://CONTROL.test:8087"])
def test_negative_origin_isolated_with_valid_csrf(app, path, origin):
    client = app.test_client()
    csrf = token(client)
    legitimate = post(client, path, csrf, json={})
    assert legitimate.status_code == 409
    assert legitimate.json["error"]["code"] == "phase_disabled"
    denied = post(client, path, csrf, origin, json={})
    assert denied.status_code == 403
    assert denied.json["error"]["code"] == "origin_forbidden"


@pytest.mark.parametrize("path", MUTATIONS)
@pytest.mark.parametrize("csrf", [None, "invalid"])
def test_csrf_required_before_phase(app, path, csrf):
    client = app.test_client()
    token(client)
    response = post(client, path, csrf, json={})
    assert response.status_code == 403
    assert response.json["error"]["code"] == "csrf_failed"


@pytest.mark.parametrize("body,kind,status,code", [
    ('{"x":1,"x":2}', "application/json", 400, "invalid_json"),
    ('{"x":NaN}', "application/json", 400, "invalid_json"),
    ('{"x":Infinity}', "application/json", 400, "invalid_json"),
    ('{"x":1e9999}', "application/json", 400, "invalid_json"),
    ('[]', "application/json", 400, "invalid_json"),
    ('{} trailing', "application/json", 400, "invalid_json"),
    (b'"\xff"', "application/json", 400, "invalid_json"),
    ('{}', "text/plain", 415, "unsupported_media_type"),
    ('csrf_token=x', "application/x-www-form-urlencoded", 415, "unsupported_media_type"),
    ('{"x":"' + 'x' * 8192 + '"}', "application/json", 413, "body_too_large"),
    ('{}', "application/json; charset=latin-1", 415, "unsupported_media_type"),
])
def test_mutation_bounded_strict_json_after_guards(app, body, kind, status, code):
    client = app.test_client()
    csrf = token(client)
    response = post(client, MUTATIONS[0], csrf, data=body, content_type=kind)
    assert response.status_code == status
    assert response.json["error"]["code"] == code
    # Invalid Origin / missing CSRF must win even over malformed/huge input.
    denied = post(client, MUTATIONS[0], csrf, "null", data=body, content_type=kind)
    assert denied.status_code == 403 and denied.json["error"]["code"] == "origin_forbidden"
    denied = post(client, MUTATIONS[0], data=body, content_type=kind)
    assert denied.status_code == 403 and denied.json["error"]["code"] == "csrf_failed"




@pytest.mark.parametrize("override", [
    {"CONTROL_TRAINING_ENABLED": True}, {"CONTROL_WORKER_ENABLED": True},
    {"CONTROL_TRAINING_ENABLED": 0}, {"CONTROL_STAGE": "AP9.2"},
    {"WTF_CSRF_ENABLED": False}, {"WTF_CSRF_CHECK_DEFAULT": False},
    {"WTF_CSRF_METHODS": []}, {"WTF_CSRF_HEADERS": []},
    {"DEBUG": True}, {"PROPAGATE_EXCEPTIONS": True}, {"TRUSTED_HOSTS": ["*"]},
    {"CONTROL_ALLOWED_NETWORKS": ["0.0.0.0/0"]},
    {"CONTROL_ALLOWED_NETWORKS": ["10.6.0.0/24", "127.0.0.0/8"]},
    {"MAX_CONTENT_LENGTH": 999999}, {"SESSION_COOKIE_DOMAIN": ".test"},
    {"SOURCE_CSV": "/etc/passwd"}, {"CONTROL_REGISTRY": "/etc"},
    {"SECRET_KEY": "weak"}, {"SECRET_KEY": b"short"}, {"TESTING": 1},
])
def test_forbidden_config_cannot_weaken_guards_even_testing(tmp_path, override):
    with pytest.raises(ValueError):
        factory()(config(tmp_path, **override))


@pytest.mark.parametrize("origin", [None, "", "http://CONTROL.test:8087", "http://control.test:08087",
    "http://control.test:8087/", "http://u:p@control.test:8087", "http://control.test:8087?q=1",
    "http://control.test:8087#x", "ftp://control.test:8087", "http://control.test:999999",
    "http://control.test:8087\n", "http://*.test:8087"])
def test_origin_must_be_explicit_canonical(tmp_path, origin):
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_ORIGIN=origin))


@pytest.mark.parametrize("missing", ["CONTROL_ORIGIN", "CONTROL_ALLOWED_NETWORKS", "CONTROL_STAGE",
                                      "CONTROL_TRAINING_ENABLED", "CONTROL_WORKER_ENABLED", "CONTROL_PARENT_CATALOG"])
def test_required_config_is_not_guessed(tmp_path, missing):
    values = config(tmp_path)
    values.pop(missing)
    with pytest.raises(ValueError):
        factory()(values)


def production_config(tmp_path, **overrides):
    values = config(tmp_path, TESTING=False, **overrides)
    values.pop("SECRET_KEY", None)
    return values


def test_production_missing_secret_fails_closed(tmp_path):
    with pytest.raises(ValueError):
        factory()(production_config(tmp_path))
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize("damage", ["missing", "world_readable", "group_readable", "symlink", "ancestor_symlink", "directory", "short", "foreign_owner", "inside_repo"])
def test_secret_file_is_private_owned_regular_external_no_symlinks(tmp_path, monkeypatch, damage):
    secret = tmp_path / "secret"
    secret.write_bytes(os.urandom(32))
    secret.chmod(0o600)
    if damage == "missing":
        secret.unlink()
    elif damage == "world_readable":
        secret.chmod(0o604)
    elif damage == "group_readable":
        secret.chmod(0o640)
    elif damage == "symlink":
        link = tmp_path / "link"
        link.symlink_to(secret)
        secret = link
    elif damage == "ancestor_symlink":
        link = tmp_path / "dir-link"
        link.symlink_to(tmp_path, target_is_directory=True)
        secret = link / "secret"
    elif damage == "directory":
        secret = tmp_path
    elif damage == "short":
        secret.write_bytes(b"short")
    elif damage == "foreign_owner":
        actual_uid = os.getuid()
        monkeypatch.setattr(os, "getuid", lambda: actual_uid + 1)
    elif damage == "inside_repo":
        secret = Path(__file__).resolve()
    with pytest.raises(ValueError):
        factory()(production_config(tmp_path, SECRET_KEY_FILE=secret))


def test_production_rejects_direct_secret_and_empty_catalog(tmp_path):
    secret = tmp_path / "secret"
    secret.write_bytes(os.urandom(32))
    secret.chmod(0o600)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, TESTING=False, SECRET_KEY_FILE=secret))
    with pytest.raises(ValueError):
        factory()(production_config(tmp_path, SECRET_KEY_FILE=secret))




@pytest.fixture
def approved_parent(tmp_path):
    from market_trader.experiment_config import ExperimentConfig, experiment_config_payload
    from market_trader.experiment_registry import register_run
    from tests.test_experiment_registry import synthetic_executor
    payload = experiment_config_payload(ExperimentConfig(
        2, '<img src=x onerror=alert(1)> & "Referenz"', "private hypothesis", 0,
        tmp_path / "must-not-read.csv", "sha256:" + "0" * 64, model_kind="mlp"))
    payload["version"] = 3
    payload["model"]["max_epochs"] = 20
    root = tmp_path / "parents"
    record = register_run(root, payload, executor=synthetic_executor)
    entry = dict(public_id="synthetic-parent", registry=root, run_id=record["run_id"],
                 config_sha256=record["config_sha256"], manifest_sha256=record["manifest_sha256"])
    return entry, payload


def files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_approved_parent_projection_escaping_and_zero_writes(tmp_path, approved_parent, monkeypatch):
    entry, payload = approved_parent
    before = files(tmp_path)
    # Any raw source open is a test failure even though the fixture source does not exist.
    old_open = os.open
    def guarded_open(path, *args, **kwargs):
        assert Path(path) != Path(payload["source_csv"]), "raw source access forbidden"
        return old_open(path, *args, **kwargs)
    monkeypatch.setattr(os, "open", guarded_open)
    app = factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))
    client = app.test_client()
    result = get(client, "/control/api/v1/parents")
    assert result.status_code == 200
    parent, = result.json["data"]
    assert set(parent) == {"public_id", "label", "integrity", "settings", "fixed", "allowed_changes"}
    assert parent["public_id"] == "synthetic-parent"
    assert parent["label"] == payload["name"] and parent["integrity"] == "verified"
    assert parent["settings"]["model.learning_rate"] == "0.001"
    assert parent["fixed"]["seed"] == 0
    assert parent["fixed"]["training.lookback_bars"] == 8
    assert set(parent["allowed_changes"]) == {"model.learning_rate", "model.weight_decay", "model.max_epochs", "model.batch_size", "model.layers"}
    assert str(tmp_path) not in result.text
    for forbidden in ("registry", "run_id", "config_sha256", "manifest_sha256", "source_csv", "hypothesis", "runtime", "weights"):
        assert forbidden not in result.text
    page = get(client)
    assert '<img src=x' not in page.text
    assert '&lt;img src=x onerror=alert(1)&gt;' in page.text
    assert "0.001" in page.text and "20" in page.text
    csrf = token(client)
    for path in MUTATIONS:
        assert post(client, path, csrf, json={}).status_code == 409
    assert files(tmp_path) == before
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize("damage", ["config_pin", "manifest_pin", "config_bytes", "artifact", "missing_artifact", "pending", "invalid_config", "ridge", "symlink"])
def test_parent_must_be_completed_validated_and_pinned(tmp_path, approved_parent, damage):
    import json
    from hashlib import sha256
    entry, payload = approved_parent
    directory = entry["registry"] / entry["run_id"]
    if damage == "config_pin":
        entry["config_sha256"] = "sha256:" + "1" * 64
    elif damage == "manifest_pin":
        entry["manifest_sha256"] = "sha256:" + "1" * 64
    elif damage == "config_bytes":
        (directory / "config.json").write_bytes(b"{}")
    elif damage == "artifact":
        (directory / "artifacts/model.json").write_bytes(b"corrupt")
    elif damage == "missing_artifact":
        (directory / "artifacts/model.json").unlink()
    elif damage == "pending":
        path = directory / "run.json"
        value = json.loads(path.read_text())
        value["status"] = "pending"
        path.write_text(json.dumps(value))
    elif damage in {"invalid_config", "ridge"}:
        if damage == "invalid_config":
            payload["model"]["learning_rate"] = "not-a-decimal"
        else:
            payload["model"] = {"kind": "ridge", "alpha": "0.1"}
        raw = json.dumps(payload).encode()
        (directory / "config.json").write_bytes(raw)
        entry["config_sha256"] = "sha256:" + sha256(raw).hexdigest()
        path = directory / "run.json"
        value = json.loads(path.read_text())
        value["config_sha256"] = entry["config_sha256"]
        path.write_text(json.dumps(value))
    elif damage == "symlink":
        link = tmp_path / "parent-link"
        link.symlink_to(entry["registry"], target_is_directory=True)
        entry["registry"] = link
    before = files(tmp_path)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))
    assert files(tmp_path) == before


def test_parent_tamper_after_startup_fails_closed_without_private_errors(tmp_path, approved_parent):
    entry, _ = approved_parent
    app = factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))
    (entry["registry"] / entry["run_id"] / "artifacts/model.json").write_bytes(b"corrupt")
    before = files(tmp_path)
    for path in ("/control/", "/control/api/v1/parents"):
        response = get(app.test_client(), path)
        assert response.status_code == 409
        assert response.json["error"]["code"] == "parent_integrity_failed"
        assert str(tmp_path) not in response.text and "Traceback" not in response.text
    assert files(tmp_path) == before


@pytest.mark.parametrize("change", ["extra", "missing", "malformed_run", "malformed_pin", "duplicate_id", "unsafe_id"])
def test_catalog_schema_is_private_exact_and_ids_unique(tmp_path, approved_parent, change):
    entry, _ = approved_parent
    catalog = [entry]
    if change == "extra":
        entry["label"] = "unverified override"
    elif change == "missing":
        entry.pop("manifest_sha256")
    elif change == "malformed_run":
        entry["run_id"] = "../escape"
    elif change == "malformed_pin":
        entry["manifest_sha256"] = "SHA256:" + "A" * 64
    elif change == "duplicate_id":
        catalog.append(dict(entry))
    elif change == "unsafe_id":
        entry["public_id"] = '<img src=x>'
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_PARENT_CATALOG=catalog))


def test_valid_production_secret_and_synthetic_pinned_catalog(tmp_path, approved_parent):
    entry, _ = approved_parent
    secret = tmp_path / "secret"
    secret.write_bytes(os.urandom(48))
    secret.chmod(0o600)
    before = files(tmp_path)
    app = factory()(production_config(tmp_path, SECRET_KEY_FILE=secret, CONTROL_PARENT_CATALOG=[entry]))
    assert app.config["SECRET_KEY"] == secret.read_bytes()
    assert get(app.test_client()).status_code == 200
    assert files(tmp_path) == before





def test_unexpected_error_is_generic_json_even_testing(app):
    @app.get("/control/private-error")
    def private_error():
        raise RuntimeError("SECRET /private/path traceback not public")
    response = get(app.test_client(), "/control/private-error")
    assert response.status_code == 500
    assert response.json["error"]["code"] == "internal_error"
    assert "SECRET" not in response.text and "private/path" not in response.text
    assert response.headers["Cache-Control"] == "no-store"


def test_control_has_no_execution_database_or_numeric_backend_imports(tmp_path, approved_parent, monkeypatch):
    import ast
    import builtins
    import io
    entry, payload = approved_parent
    forbidden = {"subprocess", "sqlite3", "numpy", "torch", "experiment_jobs", "experiment_control",
                 "experiment_job_worker", "experiment_pipeline", "image_experiment_pipeline"}
    create = factory()
    source = Path(__file__).resolve().parents[1] / "src/market_trader/control_web.py"
    for node in ast.walk(ast.parse(source.read_text())):
        names = ([node.module] if isinstance(node, ast.ImportFrom)
                 else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
        assert all(not (set(name.split(".")) & forbidden) for name in names if name)
    original_import = builtins.__import__
    def guarded_import(name, *args, **kwargs):
        assert not (set(name.split(".")) & forbidden), "forbidden runtime import: " + name
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded_import)
    for owner, attribute in ((builtins, "open"), (io, "open"), (os, "open")):
        original = getattr(owner, attribute)
        def guard(path, *args, _original=original, **kwargs):
            if not isinstance(path, int):
                assert Path(path) != Path(payload["source_csv"]), "raw source opened"
            return _original(path, *args, **kwargs)
        monkeypatch.setattr(owner, attribute, guard)
    before = files(tmp_path)
    client = create(config(tmp_path, CONTROL_PARENT_CATALOG=[entry])).test_client()
    csrf = token(client)
    for path in ("/control/healthz", "/control/api/v1/parents", "/control/static/control.css"):
        assert get(client, path).status_code == 200
    for path in MUTATIONS:
        assert post(client, path, csrf, json={}).status_code == 409
    assert files(tmp_path) == before


def test_csrf_requires_bound_cookie_header_and_expires(app, monkeypatch):
    import time
    import itsdangerous.timed
    client = app.test_client()
    csrf = token(client)
    assert post(client, MUTATIONS[0], csrf, json={}).status_code == 409
    # The token from another browser cannot be used without its bound session cookie.
    other = app.test_client()
    assert post(other, MUTATIONS[0], csrf, json={}).status_code == 403
    # A form-field token is deliberately insufficient; only the browser header is accepted.
    response = post(client, MUTATIONS[0], data={"csrf_token": csrf})
    assert response.status_code == 403 and response.json["error"]["code"] == "csrf_failed"
    now = time.time()
    monkeypatch.setattr(itsdangerous.timed.time, "time", lambda: now + 1801)
    response = post(client, MUTATIONS[0], csrf, json={})
    assert response.status_code == 403 and response.json["error"]["code"] == "csrf_failed"


def test_mutation_accepts_exact_body_limit_but_never_writes(app):
    client = app.test_client()
    csrf = token(client)
    body = b'{"x":"' + b'x' * (8192 - len(b'{"x":""}')) + b'"}'
    assert len(body) == 8192
    assert post(client, MUTATIONS[0], csrf, data=body, content_type="application/json").status_code == 409
    response = post(client, MUTATIONS[0], csrf, data=body + b' ', content_type="application/json")
    assert response.status_code == 413 and response.json["error"]["code"] == "body_too_large"





def test_secret_file_cannot_hide_repo_location_with_dot_segments(tmp_path, approved_parent, monkeypatch):
    import market_trader.control_web as web
    entry, _ = approved_parent
    # Model a repository in the temporary tree without touching real checkout files.
    pretend_repo = tmp_path / "checkout"
    module = pretend_repo / "src/market_trader/control_web.py"
    module.parent.mkdir(parents=True)
    secret = pretend_repo / "private-key"
    secret.write_bytes(os.urandom(32))
    secret.chmod(0o600)
    outside = tmp_path / "outside"
    outside.mkdir()
    disguised = outside / ".." / "checkout" / "private-key"
    monkeypatch.setattr(web, "__file__", str(module))
    with pytest.raises(ValueError):
        factory()(production_config(tmp_path, SECRET_KEY_FILE=disguised, CONTROL_PARENT_CATALOG=[entry]))


def test_get_does_not_parse_mutation_json(app):
    result = app.test_client().open("/control/healthz", method="GET", base_url=ORIGIN,
        environ_overrides=PEER, data='{"x":NaN}', content_type="text/plain")
    assert result.status_code == 200


@pytest.mark.parametrize("location", ["git_dir", "git_file", "reports", "hardlink", "fifo"])
def test_installed_layout_secret_rejects_protected_locations(tmp_path, monkeypatch, location):
    import market_trader.control_web as web
    installed = tmp_path / "venv/lib/site-packages/market_trader/control_web.py"
    monkeypatch.setattr(web, "__file__", str(installed))
    root = tmp_path / "separate"
    root.mkdir()
    if location == "git_dir":
        (root / ".git").mkdir()
    elif location == "git_file":
        (root / ".git").write_text("gitdir: /not-opened")
    elif location == "reports":
        root = root / "var/market-trader/reports"
        root.mkdir(parents=True)
    secret = root / "secret"
    if location == "fifo":
        os.mkfifo(secret, 0o600)
    else:
        secret.write_bytes(os.urandom(32))
        secret.chmod(0o600)
    if location == "hardlink":
        os.link(secret, root / "alias")
    with pytest.raises(ValueError):
        web._secret_file(secret)


@pytest.mark.parametrize("metadata", ["config.json", "run.json", "artifacts/manifest.json"])
def test_parent_metadata_size_rejected_before_decode(tmp_path, approved_parent, metadata):
    entry, _ = approved_parent
    path = entry["registry"] / entry["run_id"] / metadata
    # Valid JSON with oversized whitespace: no large allocation or raw CSV access.
    with path.open("ab") as stream:
        stream.truncate(262145)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))


def test_parent_pin_rejected_before_any_artifact_open(tmp_path, approved_parent, monkeypatch):
    entry, _ = approved_parent
    entry["config_sha256"] = "sha256:" + "1" * 64
    original = os.open
    def guarded(path, *args, **kwargs):
        if not isinstance(path, int):
            assert "artifacts" not in Path(path).parts, "artifact opened before config pin"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(os, "open", guarded)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))


@pytest.mark.parametrize("cap,value", [("_CONFIG_LIMIT", 1), ("_RECORD_LIMIT", 1),
    ("_MANIFEST_LIMIT", 1), ("_SUMMARY_LIMIT", 1), ("_ARTIFACT_LIMIT", 1),
    ("_TOTAL_LIMIT", 1), ("_ENTRY_LIMIT", 1), ("_DEPTH_LIMIT", 0)])
def test_control_parent_enforces_resource_caps(tmp_path, approved_parent, monkeypatch, cap, value):
    import market_trader.control_web as web
    entry, _ = approved_parent
    monkeypatch.setattr(web, cap, value, raising=False)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))


@pytest.mark.parametrize("metadata", ["config.json", "run.json", "artifacts/manifest.json"])
def test_oversized_metadata_is_never_read(tmp_path, approved_parent, monkeypatch, metadata):
    entry, _ = approved_parent
    path = entry["registry"] / entry["run_id"] / metadata
    with path.open("ab") as stream:
        stream.truncate(262145)
    target = path.stat().st_ino
    original = os.read
    def guarded(fd, size):
        assert os.fstat(fd).st_ino != target, "oversized metadata read"
        assert 0 < size <= 65536, "unbounded read"
        return original(fd, size)
    monkeypatch.setattr(os, "read", guarded)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))


def test_manifest_pin_rejected_before_inventory_or_artifact_reads(tmp_path, approved_parent, monkeypatch):
    entry, _ = approved_parent
    entry["manifest_sha256"] = "sha256:" + "1" * 64
    import json
    path = entry["registry"] / entry["run_id"] / "run.json"
    record = json.loads(path.read_text())
    record["manifest_sha256"] = entry["manifest_sha256"]
    path.write_text(json.dumps(record))
    def forbidden(*args, **kwargs):
        pytest.fail("inventory visited before manifest pin")
    monkeypatch.setattr(os, "scandir", forbidden)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))


@pytest.mark.parametrize("extra", ["empty_tree", "files", "sparse_artifact"])
def test_unexpected_tree_is_rejected_without_opening_extra_content(tmp_path, approved_parent, monkeypatch, extra):
    entry, _ = approved_parent
    output = entry["registry"] / entry["run_id"] / "artifacts"
    if extra == "empty_tree":
        for index in range(300):
            (output / ("extra-" + str(index))).mkdir()
    elif extra == "files":
        for index in range(300):
            (output / ("extra-" + str(index))).touch()
    else:
        with (output / "model.json").open("ab") as stream:
            stream.truncate(32 * 1024 * 1024 + 1)
    original_open, original_scan = os.open, os.scandir
    visits = []
    def guarded_open(path, *args, **kwargs):
        assert not str(path).startswith("extra-"), "extra artifact opened"
        return original_open(path, *args, **kwargs)
    class Scan:
        def __init__(self, fd):
            self.context = original_scan(fd)
        def __enter__(self):
            iterator = self.context.__enter__()
            def bounded():
                for item in iterator:
                    visits.append(item.name)
                    assert len(visits) <= 257
                    yield item
            return bounded()
        def __exit__(self, *args):
            return self.context.__exit__(*args)
    monkeypatch.setattr(os, "open", guarded_open)
    monkeypatch.setattr(os, "scandir", Scan)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))


@pytest.mark.parametrize("damage", ["root_public", "foreign_owner", "artifact_hardlink", "artifact_fifo", "artifact_symlink", "summary_binding", "coherent_replace"])
def test_parent_private_and_stable_captures(tmp_path, approved_parent, monkeypatch, damage):
    import json
    import market_trader.control_web as web
    entry, _ = approved_parent
    directory = entry["registry"] / entry["run_id"]
    artifact = directory / "artifacts/model.json"
    if damage == "root_public":
        entry["registry"].chmod(0o755)
    elif damage == "foreign_owner":
        actual = os.getuid()
        monkeypatch.setattr(os, "getuid", lambda: actual + 1)
    elif damage == "artifact_hardlink":
        os.link(artifact, tmp_path / "alias")
    elif damage in {"artifact_fifo", "artifact_symlink"}:
        artifact.unlink()
        if damage == "artifact_fifo":
            os.mkfifo(artifact)
        else:
            artifact.symlink_to(tmp_path / "not-read.csv")
    elif damage == "summary_binding":
        path = directory / "run.json"
        record = json.loads(path.read_text())
        record["summary"]["training_rows"] += 1
        path.write_text(json.dumps(record))
    else:
        original = web._ParentReader.read
        def replace_after_capture(self, parent, name, *args, **kwargs):
            result = original(self, parent, name, *args, **kwargs)
            if name == "summary.json":
                path = directory / "run.json"
                replacement = directory / "replacement"
                replacement.write_bytes(path.read_bytes())
                replacement.replace(path)  # Identical bytes, different generation.
            return result
        monkeypatch.setattr(web._ParentReader, "read", replace_after_capture)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))



def test_artifact_root_cannot_be_shared_writable(tmp_path, approved_parent):
    entry, _ = approved_parent
    (entry["registry"] / entry["run_id"] / "artifacts").chmod(0o777)
    with pytest.raises(ValueError):
        factory()(config(tmp_path, CONTROL_PARENT_CATALOG=[entry]))
