"""Isolated Control UI: AP9.1 read-only, explicit AP9.2 immutable drafts.

AP9.1 never imports SQLite or writes state. Only the opted-in AP9.2 draft module
owns bounded private storage. Neither stage imports executors/queues/workers.

REMOTE_ADDR is defense in depth, not the pre-HTTP socket admission boundary.
The separately owned Waitress adapter must enforce that boundary before parsing.
"""
from ipaddress import ip_address, ip_network
import json
import math
import os
from pathlib import Path
import re
import stat
from urllib.parse import urlsplit

from flask import Flask, g, jsonify, render_template, request
from flask_wtf.csrf import CSRFError, CSRFProtect
from werkzeug.exceptions import HTTPException


class _HeaderCSRFProtect(CSRFProtect):
    """Keep framework validation, but never parse form bodies looking for tokens."""

    def _get_csrf_token(self):
        return request.headers.get("X-CSRFToken")


def _strict_object(raw):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("duplicate key")
            value[key] = item
        return value

    def constant(value):
        raise ValueError("nonfinite value")

    def finite(value):
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("nonfinite value")
        return result

    result = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs,
                        parse_constant=constant, parse_float=finite)
    if type(result) is not dict:
        raise ValueError("JSON object required")
    return result


_CONFIG_KEYS = {
    "TESTING", "SECRET_KEY", "SECRET_KEY_FILE", "CONTROL_STAGE", "CONTROL_ORIGIN",
    "CONTROL_ALLOWED_NETWORKS", "CONTROL_STATE_ROOT", "CONTROL_PARENT_CATALOG",
    "CONTROL_WORK_ROOT",
    "CONTROL_TRAINING_ENABLED", "CONTROL_WORKER_ENABLED", "WTF_CSRF_ENABLED",
}
_REQUIRED_KEYS = {"CONTROL_STAGE", "CONTROL_ORIGIN", "CONTROL_ALLOWED_NETWORKS",
                  "CONTROL_PARENT_CATALOG", "CONTROL_TRAINING_ENABLED", "CONTROL_WORKER_ENABLED"}


def _secret_file(value):
    try:
        path = Path(value)
        if not path.is_absolute():
            raise ValueError("Secret file must be absolute")
        for part in (path, *path.parents):
            if part.is_symlink():
                raise ValueError("Secret file must not traverse symlinks")
        path = path.resolve(strict=True)
        # Module layout is not a repository boundary in an installed wheel.
        # Reject any checkout/worktree ancestry, the actual package webroot,
        # and the existing reports webroot convention independently of cwd.
        package = Path(__file__).resolve().parent
        if (path.is_relative_to(package)
                or path.is_relative_to(package.parent.parent)
                or any(os.path.lexists(parent / ".git") for parent in path.parents)
                or any(parent.parts[-3:] == ("var", "market-trader", "reports")
                       for parent in path.parents)):
            raise ValueError("Secret file must be outside repository and webroot")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1
                    or stat.S_IMODE(info.st_mode) != 0o600 or not 32 <= info.st_size <= 4096):
                raise ValueError("Secret file must be private, owned and 32–4096 bytes")
            secret = stream.read(4097)
        if not 32 <= len(secret) <= 4096:
            raise ValueError("Invalid secret length")
        return secret
    except (OSError, TypeError) as exc:
        raise ValueError("Cannot use configured secret file") from exc


def _validated_config(config):
    if type(config) is not dict or set(config) - _CONFIG_KEYS or not _REQUIRED_KEYS <= set(config):
        raise ValueError("Only explicit known Control configuration is accepted")
    values = dict(config)
    if type(values.get("TESTING", False)) is not bool:
        raise ValueError("TESTING must be a boolean")
    if (values["CONTROL_STAGE"] not in ("AP9.1", "AP9.2", "AP9.3", "AP9.4")
            or values["CONTROL_TRAINING_ENABLED"] is not False
            or values["CONTROL_WORKER_ENABLED"] is not False
            or values.get("WTF_CSRF_ENABLED", True) is not True
            or values["CONTROL_ALLOWED_NETWORKS"] not in (
                ["10.6.0.0/24"], ["10.6.0.0/24", "10.10.1.0/24"])):
        raise ValueError("Control stage and safety switches cannot be changed")
    origin = values["CONTROL_ORIGIN"]
    if type(origin) is not str or re.fullmatch(r"http://[a-z0-9.-]+(?::[0-9]+)?", origin) is None:
        raise ValueError("Explicit canonical HTTP origin required")
    try:
        parts = urlsplit(origin)
        host = parts.hostname
        port = parts.port
    except ValueError as exc:
        raise ValueError("Invalid canonical origin") from exc
    if (not host or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label)
                        for label in host.split("."))
            or (port is not None and (not 1 <= port <= 65535 or origin != f"http://{host}:{port}"))):
        raise ValueError("Invalid canonical origin")
    catalog = values["CONTROL_PARENT_CATALOG"]
    if type(catalog) is not list or len(catalog) > 20:
        raise ValueError("Bounded explicit parent catalog required")
    if values.get("TESTING", False):
        if "SECRET_KEY_FILE" in values:
            if "SECRET_KEY" in values:
                raise ValueError("Conflicting secret sources")
            values["SECRET_KEY"] = _secret_file(values["SECRET_KEY_FILE"])
        else:
            secret = values.get("SECRET_KEY")
            if type(secret) is not bytes or not 32 <= len(secret) <= 4096:
                raise ValueError("Tests require a random byte secret of at least 32 bytes")
    else:
        if "SECRET_KEY" in values or "SECRET_KEY_FILE" not in values:
            raise ValueError("Production requires SECRET_KEY_FILE, never an injected key")
        values["SECRET_KEY"] = _secret_file(values["SECRET_KEY_FILE"])
        if not catalog:
            raise ValueError("Production requires an approved parent catalog")
    return values


_ALLOWED_CHANGES = {
    "model.learning_rate": {"type": "decimal_string", "min": "0.00001", "max": "0.01"},
    "model.weight_decay": {"type": "decimal_string", "min": "0", "max": "0.1"},
    "model.max_epochs": {"type": "integer", "min": 1, "max": 20},
    "model.batch_size": {"type": "integer_choice", "choices": [32, 64, 128, 256]},
    "model.layers": {"type": "integer_list_choice", "choices": [[4, 8, 4, 1], [4, 16, 8, 1], [4, 32, 16, 1]]},
}
_FIXED_FIELDS = {
    "model": ("kind", "hidden_activation", "output_activation", "optimizer", "patience", "min_delta",
              "loss", "input_scaler", "target_scaler", "device", "dtype", "threads", "deterministic"),
    "training": ("lookback_bars", "horizon_bars"),
    "strategy": ("entry_threshold", "sma_fast_period", "sma_slow_period"),
    "execution": ("spread", "slippage", "commission_rate", "price_tick", "initial_capital"),
}


def _catalog_entries(catalog):
    entries, seen = [], set()
    required = {"public_id", "registry", "run_id", "config_sha256", "manifest_sha256"}
    for entry in catalog:
        if type(entry) is not dict or set(entry) != required:
            raise ValueError("Exact private parent catalog schema required")
        public_id = entry["public_id"]
        if (type(public_id) is not str or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,99}", public_id) is None
                or public_id in seen):
            raise ValueError("Unique safe public parent IDs required")
        seen.add(public_id)
        if (type(entry["run_id"]) is not str
                or re.fullmatch(r"run-[0-9a-f]{32}", entry["run_id"]) is None):
            raise ValueError("Invalid parent run ID")
        for field in ("config_sha256", "manifest_sha256"):
            if type(entry[field]) is not str or re.fullmatch(r"sha256:[0-9a-f]{64}", entry[field]) is None:
                raise ValueError("Canonical parent digest required")
        try:
            registry = Path(entry["registry"])
        except TypeError as exc:
            raise ValueError("Private registry path required") from exc
        if not registry.is_absolute():
            raise ValueError("Private registry must be absolute")
        entries.append({**entry, "registry": registry})
    return tuple(entries)


# Conservative per-parent verification budgets; catalog remains capped at 20.
# Metadata is retained only within these caps; other artifacts are streamed.
# Inventory counts directories too, so empty-tree traversal is bounded as well.
# Stat-only approved parent baseline: 25 files / 52,307,705 bytes in its run;
# largest artifact 12,930,961 bytes, config 1,057, record 8,599, manifest 2,624,
# summary 11,857. Caps deliberately leave headroom without source CSV reads.
_CONFIG_LIMIT = 64 * 1024
_RECORD_LIMIT = 256 * 1024
_MANIFEST_LIMIT = 256 * 1024
_SUMMARY_LIMIT = 8 * 1024 * 1024
_ARTIFACT_LIMIT = 32 * 1024 * 1024
_TOTAL_LIMIT = 128 * 1024 * 1024
_ENTRY_LIMIT = 256
_DEPTH_LIMIT = 4


def _capture(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class _ParentReader:
    """No writes, no pathname-following below pinned directory descriptors.

    Capture descriptor AND directory-entry identity; revalidate every capture
    before publishing. Rewrites (including coherent run/summary rewrites) fail
    closed rather than returning a mixture of generations. Same UID is trusted,
    not sandboxed. No source_csv path is ever used by this reader.
    """

    def __init__(self):
        self.fds = []
        self.captures = []
        self.total = 0
        # Descriptors opened as outer ancestors above the configured registry
        # root. Their revalidation compares the stable identity half only.
        self.ancestor_fds = set()

    def close(self):
        for fd in reversed(self.fds):
            os.close(fd)

    def directory(self, parent, name, *, private=False, ancestor=False):
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=parent)
        self.fds.append(fd)
        info = os.fstat(fd)
        if private and (info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077):
            raise ValueError("Parent root must be current-owner private directory")
        if ancestor:
            self.ancestor_fds.add(fd)
        self.captures.append((fd, parent, name, _capture(info)))
        return fd

    def read(self, parent, name, limit, *, retain=True, expected=None):
        from hashlib import sha256
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        self.fds.append(fd)
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or info.st_mode & 0o022 or info.st_size > limit
                or (expected is not None and _capture(info) != expected)):
            raise ValueError("Unsafe or oversized parent file")
        self.total += info.st_size
        if self.total > _TOTAL_LIMIT:
            raise ValueError("Parent byte budget exceeded")
        self.captures.append((fd, parent, name, _capture(info)))
        chunks, digest, count = [], sha256(), 0
        while True:
            chunk = os.read(fd, min(64 * 1024, limit - count + 1))
            if not chunk:
                break
            count += len(chunk)
            if count > limit or count > info.st_size:
                raise ValueError("Parent grew while reading")
            digest.update(chunk)
            if retain:
                chunks.append(chunk)
        if count != info.st_size or _capture(os.fstat(fd)) != _capture(info):
            raise ValueError("Parent changed while reading")
        return b"".join(chunks), "sha256:" + digest.hexdigest()

    def revalidate(self):
        for fd, parent, name, expected in self.captures:
            # Ancestors strictly above the registry root tolerate unrelated
            # sibling churn: only the stable descriptor+entry identity
            # (dev, ino, full st_mode incl. type/perms, uid) is compared.
            # Every other capture keeps the complete eight-field comparison.
            limit = 4 if fd in self.ancestor_fds else None
            if (_capture(os.fstat(fd))[:limit] != expected[:limit]
                    or _capture(os.stat(name, dir_fd=parent, follow_symlinks=False))[:limit]
                    != expected[:limit]):
                raise ValueError("Parent changed during verification")


def _bounded_parent(entry):
    # Only pure JSON/summary validators are reused, never legacy filesystem APIs.
    from market_trader.experiment_registry import _decode, _encode, _selected_summary
    reader = _ParentReader()
    try:
        root = Path(entry["registry"])
        fd = reader.directory(None, root.anchor, private=len(root.parts) == 1,
                              ancestor=len(root.parts) > 1)
        for index, part in enumerate(root.parts[1:]):
            fd = reader.directory(fd, part, private=index == len(root.parts) - 2,
                                  ancestor=index < len(root.parts) - 2)
        run = reader.directory(fd, entry["run_id"], private=True)
        config_bytes, digest = reader.read(run, "config.json", _CONFIG_LIMIT)
        if digest != entry["config_sha256"]:
            raise ValueError("Config pin mismatch")
        record_bytes, _ = reader.read(run, "run.json", _RECORD_LIMIT)
        record = _decode(record_bytes)
        if (type(record) is not dict or record.get("run_id") != entry["run_id"]
                or record.get("status") != "completed"
                or record.get("config_sha256") != entry["config_sha256"]
                or record.get("manifest_sha256") != entry["manifest_sha256"]):
            raise ValueError("Record pin mismatch")
        output = reader.directory(run, "artifacts")
        output_info = os.fstat(output)
        if output_info.st_uid != os.getuid() or output_info.st_mode & 0o022:
            raise ValueError("Unsafe artifact root")
        raw, digest = reader.read(output, "manifest.json", _MANIFEST_LIMIT)
        if digest != entry["manifest_sha256"]:
            raise ValueError("Manifest pin mismatch")
        manifest = _decode(raw)
        if type(manifest) is not dict or manifest.get("status") != "complete":
            raise ValueError("Incomplete manifest")
        files = manifest.get("artifacts")
        if type(files) is not dict or "summary.json" not in files or len(files) + 1 > _ENTRY_LIMIT:
            raise ValueError("Invalid manifest inventory")
        directories = set()
        for name, expected in files.items():
            if (not name or "\\" in name or name.startswith("/")
                    or any(part in ("", ".", "..") for part in name.split("/"))
                    or name == "manifest.json" or len(name.split("/")) > _DEPTH_LIMIT
                    or type(expected) is not str or re.fullmatch(r"sha256:[0-9a-f]{64}", expected) is None):
                raise ValueError("Invalid manifest entry")
            parts = name.split("/")
            directories.update("/".join(parts[:i]) for i in range(1, len(parts)))
        actual, visited = {}, 0
        size = reader.total

        def inventory(parent, prefix="", depth=0):
            nonlocal visited, size
            with os.scandir(parent) as children:
                for child in children:
                    visited += 1
                    if visited > _ENTRY_LIMIT or depth + 1 > _DEPTH_LIMIT:
                        raise ValueError("Parent inventory budget exceeded")
                    name = prefix + child.name
                    info = child.stat(follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode):
                        if name not in directories or info.st_uid != os.getuid() or info.st_mode & 0o022:
                            raise ValueError("Unexpected or unsafe artifact directory")
                        sub = reader.directory(parent, child.name)
                        inventory(sub, name + "/", depth + 1)
                    else:
                        if name not in files and name != "manifest.json":
                            raise ValueError("Unexpected artifact; never open it")
                        limit = _SUMMARY_LIMIT if name == "summary.json" else _ARTIFACT_LIMIT
                        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                                or info.st_nlink != 1 or info.st_mode & 0o022 or info.st_size > limit):
                            raise ValueError("Unsafe or oversized artifact")
                        if name != "manifest.json":
                            size += info.st_size
                        if size > _TOTAL_LIMIT:
                            raise ValueError("Aggregate artifact budget exceeded")
                        actual[name] = (parent, child.name, _capture(info))
        inventory(output)
        if set(actual) != set(files) | {"manifest.json"}:
            raise ValueError("Artifact inventory mismatch")
        summary = None
        for name, expected in files.items():
            parent, basename, captured = actual[name]
            raw, digest = reader.read(parent, basename,
                min(_ARTIFACT_LIMIT, _SUMMARY_LIMIT) if name == "summary.json" else _ARTIFACT_LIMIT,
                retain=name == "summary.json", expected=captured)
            if digest != expected:
                raise ValueError("Artifact digest mismatch")
            if name == "summary.json":
                summary = _selected_summary(_decode(raw))
        if _encode(summary) != _encode(record.get("summary")):
            raise ValueError("Summary binding mismatch")
        payload = _decode(config_bytes)
        reader.revalidate()
        return record, payload
    finally:
        reader.close()


def _parent_projection(entry):
    # These backend-independent readers verify artifacts without fitting or opening source CSV.
    from market_trader.experiment_config import experiment_config_from_payload
    try:
        record, payload = _bounded_parent(entry)
        experiment_config_from_payload(payload)
        if (record.get("status") != "completed" or payload.get("model", {}).get("kind") != "mlp"
                or record.get("config_sha256") != entry["config_sha256"]
                or record.get("manifest_sha256") != entry["manifest_sha256"]):
            raise ValueError("Parent pin or completion mismatch")
        settings = {field: payload["model"][field.split(".")[1]] for field in _ALLOWED_CHANGES}
        fixed = {f"{group}.{field}": payload[group][field]
                 for group, fields in _FIXED_FIELDS.items() for field in fields}
        fixed["seed"] = payload["seed"]
        return {"public_id": entry["public_id"], "label": payload["name"], "integrity": "verified",
                "settings": settings, "fixed": fixed, "allowed_changes": _ALLOWED_CHANGES}
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        raise ValueError("Approved parent integrity verification failed") from exc


def create_app(config):
    """Construct an approved private app; only AP9.2 initializes private drafts."""
    config = _validated_config(config)
    allowed_networks = tuple(ip_network(n) for n in config["CONTROL_ALLOWED_NETWORKS"])
    catalog = _catalog_entries(config["CONTROL_PARENT_CATALOG"])
    for entry in catalog:
        _parent_projection(entry)  # Fail closed at startup; never silently drop a damaged parent.
    store = None
    if config["CONTROL_STAGE"] in {"AP9.2", "AP9.3", "AP9.4"}:
        from market_trader.control_drafts import DraftError, DraftStore
        try:
            state_root = Path(config.get("CONTROL_STATE_ROOT")).resolve(strict=True)
            if any(state_root.is_relative_to(entry['registry'].resolve())
                   or entry['registry'].resolve().is_relative_to(state_root) for entry in catalog):
                raise ValueError('Control state cannot overlap an original registry')
        except (OSError, TypeError) as exc:
            raise ValueError('Explicit pre-existing Control state required') from exc
        store = DraftStore(config.get("CONTROL_STATE_ROOT"))
    job_control = None
    if config['CONTROL_STAGE'] in ('AP9.3', 'AP9.4'):
        from market_trader.control_jobs import JobControl
        job_control = JobControl(store, config.get('CONTROL_WORK_ROOT'), catalog, config)
    results_enabled = config['CONTROL_STAGE'] == 'AP9.4'
    app = Flask(__name__, template_folder="control_templates",
                static_folder="control_static", static_url_path="/control/static")
    app.config.update(config)
    app.config.update(DEBUG=False, MAX_CONTENT_LENGTH=8192,
                      SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Strict",
                      SESSION_COOKIE_PATH="/control/", SESSION_COOKIE_DOMAIN=None,
                      SESSION_COOKIE_SECURE=False, WTF_CSRF_TIME_LIMIT=1800)

    def error(status, code, message):
        return jsonify(error={"code": code, "message": message}), status

    @app.before_request
    def boundary():
        try:
            peer = ip_address(request.environ.get("REMOTE_ADDR", ""))
        except ValueError:
            return error(403, "source_forbidden", "Quelle nicht freigegeben.")
        if not any(peer in network for network in allowed_networks):
            return error(403, "source_forbidden", "Quelle nicht freigegeben.")
        if request.environ.get("HTTP_HOST") != app.config["CONTROL_ORIGIN"].split("://", 1)[1]:
            return error(400, "invalid_host", "Host nicht freigegeben.")
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            if request.headers.get("Origin") != app.config["CONTROL_ORIGIN"]:
                return error(403, "origin_forbidden", "Origin nicht freigegeben.")

    _HeaderCSRFProtect(app)

    @app.before_request
    def mutation_rate():
        # Only methods covered by the preceding global CSRF guard may write
        # rate state. Unsupported TRACE/CONNECT never gain a state mutation.
        if store is not None and request.method in app.config['WTF_CSRF_METHODS']:
            try:
                store.rate_limit(check_storage=job_control is None)
            except DraftError as exc:
                return error(exc.status, exc.code, exc.message)

    @app.errorhandler(CSRFError)
    def csrf_error(exc):
        return error(403, "csrf_failed", "Gültiger CSRF-Token erforderlich.")

    @app.before_request
    def mutation_body():
        if request.method in {"GET", "HEAD", "OPTIONS"}:
            return None
        if (request.mimetype != "application/json"
                or set(request.mimetype_params) - {"charset"}
                or request.mimetype_params.get("charset", "utf-8").lower() != "utf-8"):
            return error(415, "unsupported_media_type", "JSON UTF-8 erforderlich.")
        try:
            g.control_payload = _strict_object(request.get_data(cache=False))
        except (ValueError, UnicodeError, RecursionError):
            return error(400, "invalid_json", "Eindeutiges endliches JSON-Objekt erforderlich.")

    @app.after_request
    def headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        script_policy = "'self'" if store is not None else "'none'"
        response.headers["Content-Security-Policy"] = (
            f"default-src 'none'; style-src 'self'; script-src {script_policy}; connect-src 'self'; "
            "img-src 'self'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'")
        return response

    @app.errorhandler(Exception)
    def internal_error(exc):
        # Do not expose exception text, paths, request bodies, tokens or secrets.
        return error(500, "internal_error", "Interner Fehler; Anfrage nicht verfügbar.")

    @app.errorhandler(HTTPException)
    def http_error(exc):
        codes = {400: "invalid_request", 403: "forbidden", 404: "not_found",
                 405: "method_not_allowed", 413: "body_too_large", 500: "internal_error"}
        return error(exc.code, codes.get(exc.code, "request_rejected"),
                     "Anfrage nicht verfügbar.")

    @app.get("/control/")
    def control():
        try:
            return render_template("draft_form.html" if store is not None else "control.html",
                                   parents=[_parent_projection(entry) for entry in catalog], jobs_enabled=job_control is not None,
                                   results_enabled=results_enabled)
        except ValueError:
            return error(409, "parent_integrity_failed", "Referenzprüfung fehlgeschlagen.")

    @app.get("/control/healthz")
    def health():
        return jsonify(data={"stage": config["CONTROL_STAGE"], "read_only": store is None,
                             "training_enabled": False, "worker_enabled": False})

    @app.get("/control/api/v1/parents")
    def parents():
        try:
            return jsonify(data=[_parent_projection(entry) for entry in catalog])
        except ValueError:
            return error(409, "parent_integrity_failed", "Referenzprüfung fehlgeschlagen.")

    @app.get("/control/api/v1/drafts/<draft_id>")
    @app.get("/control/drafts/<draft_id>")
    def draft(draft_id):
        if store is not None:
            try:
                private = store.get(draft_id)
                entry = next((entry for entry in catalog if entry["public_id"] == private['public']['parent_id']), None)
                if entry is None:
                    return error(409, "draft_stale", "Referenz nicht mehr freigegeben.")
                record, original = _bounded_parent(entry)
                public = store.recheck(private, entry, original, record, app.config)
                if request.path.startswith('/control/drafts/'):
                    return render_template('draft_preview.html', draft=public, jobs_enabled=job_control is not None,
                                           results_enabled=results_enabled)
                return jsonify(data=public)
            except DraftError as exc:
                return error(exc.status, exc.code, exc.message)
            except (OSError, ValueError, TypeError, KeyError, RecursionError):
                return error(409, "parent_integrity_failed", "Referenzprüfung fehlgeschlagen.")
        return error(404, "not_found", "Entwurf nicht gefunden.")

    @app.get('/control/jobs')
    def job_page():
        if job_control is None:
            return error(409, 'phase_disabled', 'Aufträge in dieser Phase abgeschaltet.')
        return render_template('jobs.html', results_enabled=results_enabled)

    @app.get("/control/api/v1/jobs")
    @app.get("/control/api/v1/jobs/<job_id>")
    @app.get("/control/api/v1/jobs/<job_id>/result")
    def jobs(job_id=None):
        if job_control is not None:
            try:
                if request.path.endswith('/result'):
                    if not results_enabled:
                        return error(409, 'result_not_ready', 'Ergebnisvergleich erst in AP9.4 verfügbar.')
                    from market_trader.control_results import project_result
                    return jsonify(data=project_result(job_control, job_id))
                if job_id is not None:
                    return jsonify(data=job_control.status(job_id))
                if set(request.args) - {'limit', 'cursor'} or any(len(request.args.getlist(k)) != 1 for k in request.args):
                    return error(400, 'invalid_pagination', 'Ungültige Seitenauswahl.')
                return jsonify(data=job_control.listing(int(request.args.get('limit', '25')),
                                                       int(request.args.get('cursor', '0'))))
            except DraftError as exc:
                return error(exc.status, exc.code, exc.message)
            except job_control.busy_error:
                return error(503, 'state_unavailable', 'Status belegt; später erneut abfragen.')
            except (ValueError, TypeError):
                return error(400, 'invalid_request', 'Ungültige Kennung oder Seitenauswahl.')
        return error(409, "phase_disabled", f"In {config['CONTROL_STAGE']} abgeschaltet; kein Training.")

    @app.post("/control/api/v1/drafts")
    @app.post("/control/api/v1/jobs")
    @app.post("/control/api/v1/jobs/<job_id>/cancel")
    def disabled_mutation(job_id=None):
        if job_control is not None and request.path != '/control/api/v1/drafts':
            try:
                if job_id is not None:
                    return jsonify(data=job_control.cancel(job_id, g.control_payload))
                public, status = job_control.submit(g.control_payload)
                return jsonify(data=public), status
            except DraftError as exc:
                return error(exc.status, exc.code, exc.message)
            except job_control.busy_error:
                return error(503, 'state_unavailable', 'Aufnahme belegt; gespeicherten Schlüssel beibehalten.')
            except (OSError, ValueError, TypeError, KeyError, RecursionError):
                return error(409, 'submission_unresolved', 'Aufnahme nicht verfügbar; keine automatische Wiederholung.')
        if store is not None and request.path == "/control/api/v1/drafts":
            try:
                from market_trader.control_drafts import validate_request
                body = g.control_payload
                validate_request(body)
                entry = next((entry for entry in catalog if entry["public_id"] == body["parent_id"]), None)
                if entry is None:
                    return error(404, "not_found", "Referenz nicht gefunden.")
                record, original = _bounded_parent(entry)
                public = store.create(body, entry, original, record, app.config)
                return jsonify(data=public), 201, {'Location': '/control/drafts/' + public['draft_id']}
            except DraftError as exc:
                return error(exc.status, exc.code, exc.message)
            except (OSError, ValueError, TypeError, KeyError, RecursionError):
                return error(409, "parent_integrity_failed", "Referenzprüfung fehlgeschlagen.")
        return error(409, "phase_disabled", f"In {config['CONTROL_STAGE']} abgeschaltet; kein Training.")

    return app
