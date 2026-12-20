"""Private AP9.2 immutable previews. Imported only by explicit AP9.2 apps.

No execution or source-data access. Same-UID processes are trusted, not sandboxed.
"""
from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import threading
import time
import unicodedata
from uuid import uuid4
import weakref

from market_trader.experiment_config import (canonical_model_settings,
                                             experiment_config_from_payload, experiment_config_payload)

_LOCKS = weakref.WeakValueDictionary()
_LOCKS_GUARD = threading.Lock()


def encoded(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return 'sha256:' + sha256(encoded(value).encode()).hexdigest()


class DraftError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


def invalid():
    raise DraftError(422, 'invalid_draft', 'Genau eine zulässige Änderung und gültige Texte erforderlich; Referenzwert darf nicht unverändert bleiben.')


def validate_request(body):
    if type(body) is not dict or set(body) != {'parent_id', 'name', 'hypothesis', 'changes'}:
        invalid()
    if type(body['parent_id']) is not str or re.fullmatch(r'[a-z0-9][a-z0-9-]{0,99}', body['parent_id']) is None:
        invalid()
    for field, cap in (('name', 100), ('hypothesis', 500)):
        text = body[field]
        if (type(text) is not str or not 1 <= len(text) <= cap or not text.strip()
                or any(unicodedata.category(c) in {'Cc', 'Cf', 'Cs'} for c in text)):
            invalid()
    changes = body['changes']
    if type(changes) is not dict or len(changes) != 1:
        invalid()
    for field, value in changes.items():
        validate_value(field, value)
    # Validate submitted bounds/Unicode first, then trim surrounding whitespace
    # once for the frozen request, public preview and canonical AP5 metadata.
    return {**body, 'name': body['name'].strip(), 'hypothesis': body['hypothesis'].strip()}


def validate_value(field, value):
    from market_trader.control_web import _ALLOWED_CHANGES
    rule = _ALLOWED_CHANGES.get(field)
    if rule is None:
        invalid()
    if rule['type'] == 'decimal_string':
        if (type(value) is not str or len(value) > 100
                or re.fullmatch(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?', value) is None):
            invalid()
        number = Decimal(value)
        if not number.is_finite() or not Decimal(rule['min']) <= number <= Decimal(rule['max']):
            invalid()
        if number.is_zero():
            return '0'
        text = format(number, 'f')
        return text.rstrip('0').rstrip('.') if '.' in text else text
    if rule['type'] == 'integer_list_choice':
        if type(value) is not list or any(type(v) is not int for v in value) or value not in rule['choices']:
            invalid()
    elif type(value) is not int:
        invalid()
    elif rule['type'] == 'integer_choice':
        if value not in rule['choices']:
            invalid()
    elif not rule['min'] <= value <= rule['max']:
        invalid()
    return value


def validate_inherited_value(field, value):
    """Range-check trusted AP5 snapshot decimals, not HTTP decimal syntax.

    Compare Decimal values directly: no rounding or potentially huge expansion
    of canonical exponent notation into a plain string is needed here.
    """
    from market_trader.control_web import _ALLOWED_CHANGES
    rule = _ALLOWED_CHANGES[field]
    if rule['type'] == 'decimal_string' and type(value) is str:
        number = Decimal(value)
        if number.is_finite() and Decimal(rule['min']) <= number <= Decimal(rule['max']):
            return number
        invalid()
    return validate_value(field, value)


def derive(body, original):
    from market_trader.control_web import _ALLOWED_CHANGES
    body = validate_request(body)
    for field in _ALLOWED_CHANGES:
        try:
            validate_inherited_value(field, original['model'][field.split('.')[1]])
        except DraftError as exc:
            raise DraftError(422, 'invalid_draft',
                             f'Übernommener Referenzwert für {field} liegt außerhalb der erlaubten Auswahl; Referenz wird nicht verändert.') from exc
    payload = deepcopy(original)
    payload['version'] = 3
    payload['name'], payload['hypothesis'] = body['name'], body['hypothesis']
    changes = []
    for field, value in body['changes'].items():
        value = validate_value(field, value)
        key = field.split('.')[1]
        before = validate_inherited_value(field, payload['model'][key])
        if before == (Decimal(value) if isinstance(before, Decimal) else value):
            invalid()
        changes.append(dict(field=field, left=payload['model'][key], right=value,
                            category='model' if key == 'layers' else 'training'))
        # Public/wire decimals stay plain and exact; AP5 snapshots have their
        # own canonical Decimal spelling (including E notation for small values).
        payload['model'][key] = canonical_model_settings(
            {'kind': payload['model']['kind'], key: value}, snapshot=False)[key]
    canonical = experiment_config_payload(experiment_config_from_payload(payload))
    return canonical, changes


_BUDGET = dict(wall_seconds=300, cpu_seconds=180, memory_mib=4096,
               max_epochs=20, models=['mlp', 'ridge_control'])
_WARNING = 'Historische Referenz, kein frischer A/B-Vergleich. Software-/Runtimeabweichungen bleiben sichtbar; kein Gewinner-Ranking. Kein Training in AP9.2.'
_POLICY_KEYS = ('CONTROL_STAGE', 'CONTROL_ORIGIN', 'CONTROL_ALLOWED_NETWORKS',
                'CONTROL_TRAINING_ENABLED', 'CONTROL_WORKER_ENABLED', 'WTF_CSRF_ENABLED')


def source_identity():
    """Bound code/assets inventory, usable without optional web dependencies."""
    package = Path(__file__).resolve().parent
    source = {}
    paths = sorted([*package.glob('*.py'), *package.glob('control_templates/*'),
                    *package.glob('control_static/*')])
    if len(paths) > 256:
        raise ValueError('Source inventory limit')
    total = 0
    for path in paths:
        size = path.stat().st_size
        total += size
        if size > 2 * 1024 * 1024 or total > 16 * 1024 * 1024:
            raise ValueError('Source byte limit')
        with path.open('rb') as stream:
            raw = stream.read(2 * 1024 * 1024 + 1)
        if len(raw) != size:
            raise ValueError('Source changed')
        source[str(path.relative_to(package))] = 'sha256:' + sha256(raw).hexdigest()
    return source


def current_context(policy):
    """Bound source + installed metadata, without CSV access or execution."""
    from market_trader.control_web import _ALLOWED_CHANGES
    source = source_identity()
    dependencies = {}
    for name in ('market-trader', 'Flask', 'Flask-WTF', 'WTForms', 'Werkzeug', 'Jinja2',
                 'MarkupSafe', 'itsdangerous', 'blinker', 'click', 'waitress', 'numpy', 'torch'):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = 'not_installed'
    return dict(contract='market-trader.ap9-control-contract.v1', code=source,
                dependencies=dependencies,
                runtime=dict(version=sys.version, executable=sys.executable,
                             platform=sys.platform, cache_tag=sys.implementation.cache_tag,
                             maxsize=sys.maxsize),
                policy={key: policy.get(key, True if key == 'WTF_CSRF_ENABLED' else None) for key in _POLICY_KEYS},
                allowed_changes=_ALLOWED_CHANGES, ttl_seconds=900, max_live=20,
                mutations_per_minute=30, budget=_BUDGET,
                max_root_bytes=10 * 1024**3, min_free_bytes=2 * 1024**3)


def freeze(body, entry, original, record, policy):
    body = validate_request(body)
    canonical, changes = derive(body, original)
    context = current_context(policy)
    return dict(request=deepcopy(body), canonical_config=canonical, changes=changes,
                parent_pins={k: str(v) for k, v in entry.items()},
                parent_record_sha256=digest(record),
                source_declaration=dict(path=original['source_csv'], sha256=original['source_sha256']),
                comparison_signature=record['summary']['comparison_signature'], context=context)


def reference_projection(entry, original):
    from market_trader.control_web import _ALLOWED_CHANGES, _FIXED_FIELDS
    fixed = {f'{group}.{field}': original[group][field]
             for group, fields in _FIXED_FIELDS.items() for field in fields}
    fixed['seed'] = original['seed']
    return dict(public_id=entry['public_id'], label=original['name'], fixed=fixed,
                settings={field: original['model'][field.split('.')[1]] for field in _ALLOWED_CHANGES})


def stale():
    raise DraftError(409, 'draft_stale', 'Entwurf abgelaufen oder Kontext geändert; bitte neuen Entwurf erstellen.')


def public_preview(frozen, entry, original, draft_id, created_at):
    body = frozen['request']
    return dict(draft_id=draft_id, parent_id=entry['public_id'],
                name=body['name'], hypothesis=body['hypothesis'], changes=frozen['changes'],
                created_at=created_at, expires_at=created_at + 900,
                reference=reference_projection(entry, original), warning=_WARNING,
                context=dict(sha256=digest(frozen), source_identity='declaration_only_not_read'),
                budget=deepcopy(_BUDGET))


class DraftStore:
    def __init__(self, root):
        guard = None
        try:
            self.root = Path(root)
            self.root_identity = self.db_identity = None
            self._validate_root()
            with _LOCKS_GUARD:
                key = str(self.root.resolve())
                self._lock = _LOCKS.get(key)
                if self._lock is None:
                    self._lock = threading.RLock()
                    _LOCKS[key] = self._lock
            self.path = self.root / 'state.sqlite3'
            self._validate_files(allow_missing=True)
            if not os.path.lexists(self.path):
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                rootfd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    os.fsync(rootfd)
                finally:
                    os.close(rootfd)
            self.db_identity = self._identity(self.path.stat(follow_symlinks=False))
            # Retain this inode for the app lifetime: unlink/recreate must not
            # evade identity checks through immediate filesystem inode reuse.
            # Linux O_PATH pins an inode without opening file contents. Unlike
            # an ordinary descriptor, closing it does not drop another SQLite
            # connection's process-associated POSIX record locks.
            fd = os.open(self.path, os.O_PATH | os.O_NOFOLLOW)
            guard = weakref.finalize(self, os.close, fd)
            if self._identity(os.fstat(fd)) != self.db_identity:
                raise ValueError('Database replaced during initialization')
            with self.connect() as db:
                db.execute('CREATE TABLE IF NOT EXISTS drafts (id TEXT PRIMARY KEY, expires REAL NOT NULL, body TEXT NOT NULL CHECK(length(body)<=131072))')
                db.execute('CREATE INDEX IF NOT EXISTS draft_expiry ON drafts(expires)')
                db.execute('CREATE TABLE IF NOT EXISTS mutations (at REAL NOT NULL)')
        except (OSError, TypeError, ValueError, DraftError) as exc:
            if guard is not None:
                guard()
            raise ValueError('Cannot use private Control state') from exc

    @staticmethod
    def _identity(info):
        return info.st_dev, info.st_ino

    def _validate_root(self):
        if not self.root.is_absolute():
            raise ValueError('Absolute state root required')
        for path in (self.root, *self.root.parents):
            if path.is_symlink():
                raise ValueError('Symlink in state path')
        resolved = self.root.resolve(strict=True)
        package = Path(__file__).resolve().parent
        if (resolved.is_relative_to(package.parent.parent)
                or any(os.path.lexists(p / '.git') for p in (resolved, *resolved.parents))
                or any(p.parts[-3:] == ('var', 'market-trader', 'reports') for p in (resolved, *resolved.parents))):
            raise ValueError('State must be outside checkout/package/webroot')
        info = self.root.stat(follow_symlinks=False)
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o700):
            raise ValueError('Private owned state directory required')
        identity = self._identity(info)
        if self.root_identity is not None and identity != self.root_identity:
            raise ValueError('State directory replaced')
        self.root_identity = identity

    def _validate_files(self, *, allow_missing=False):
        self._validate_root()
        count, total = 0, 0
        with os.scandir(self.root) as children:
            for child in children:
                count += 1
                if count > 2 or child.name not in {'state.sqlite3', 'state.sqlite3-journal'}:
                    raise ValueError('Unexpected Control state entry')
                try:
                    info = child.stat(follow_symlinks=False)
                except FileNotFoundError:
                    if child.name == 'state.sqlite3-journal':
                        continue  # Concurrent DELETE-journal transaction completed.
                    raise
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o600
                        or info.st_size > 16 * 1024**2):
                    raise ValueError('Unsafe or oversized database/rollback journal')
                total += info.st_size
                if child.name == 'state.sqlite3' and self.db_identity is not None and self._identity(info) != self.db_identity:
                    raise ValueError('Database replaced')
        if not allow_missing and not os.path.lexists(self.root / 'state.sqlite3'):
            raise ValueError('Missing database')
        if total > 32 * 1024**2:
            raise ValueError('State byte limit')

    def _capacity(self):
        info = os.statvfs(self.root)
        if info.f_bavail * info.f_frsize < 2 * 1024**3:
            raise DraftError(429, 'storage_quota', 'Nicht genügend freier Speicher für neue Aufnahme.')

    def _open(self):
        # SQLite's journal-mode inspection can return BUSY without invoking its
        # busy handler during a concurrent commit. Retry only connection setup,
        # never a yielded transaction, within one finite initialization budget.
        deadline = time.monotonic() + 0.25
        while True:
            db = sqlite3.connect(self.path.as_uri() + '?mode=rw', uri=True, timeout=0.05)
            try:
                db.execute('PRAGMA trusted_schema=OFF')
                db.execute('PRAGMA busy_timeout=50')
                db.execute('PRAGMA synchronous=FULL')
                # Acquire admission before any schema/page inspection so two
                # concurrent connections cannot deadlock upgrading read locks.
                # Even GET's short row capture uses this bounded transaction;
                # parent/context verification happens after its release.
                db.execute('BEGIN IMMEDIATE')
                if db.execute('PRAGMA journal_mode').fetchone()[0] != 'delete':
                    raise ValueError('Only DELETE journals supported')
                if db.execute('PRAGMA page_size').fetchone()[0] != 4096:
                    raise ValueError('Unexpected database page size')
                db.execute('PRAGMA max_page_count=4096')
                db.execute('PRAGMA busy_timeout=250')
                return db
            except sqlite3.OperationalError as exc:
                db.close()
                if getattr(exc, 'sqlite_errorcode', None) not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.005)
            except BaseException:
                db.close()
                raise

    @contextmanager
    def connect(self):
        db = None
        acquired = self._lock.acquire(timeout=0.25)
        if not acquired:
            raise DraftError(503, 'state_unavailable', 'Privater Zustand belegt; keine Aufnahme.')
        try:
            self._validate_files()
            db = self._open()
            with db:
                yield db
                self._validate_files()
        except (sqlite3.Error, OSError, ValueError) as exc:
            if getattr(exc, 'sqlite_errorcode', None) == sqlite3.SQLITE_FULL:
                raise DraftError(429, 'storage_quota', 'Begrenzte Zustandskapazität erreicht; keine Aufnahme.') from exc
            raise DraftError(503, 'state_unavailable', 'Privater Zustand nicht verfügbar; keine Aufnahme.') from exc
        finally:
            if db is not None:
                db.close()
            self._lock.release()

    def rate_limit(self, *, check_storage=True):
        with self.connect() as db:
            if check_storage:
                self._capacity()
            now = time.time()
            db.execute('DELETE FROM mutations WHERE at<=?', (now - 60,))
            if db.execute('SELECT count(*) FROM mutations').fetchone()[0] >= 30:
                raise DraftError(429, 'mutation_quota', 'Höchstens 30 Mutationsanfragen pro Minute.')
            db.execute('INSERT INTO mutations VALUES (?)', (now,))

    def create(self, body, entry, original, record, policy):
        frozen = freeze(body, entry, original, record, policy)
        now = time.time()
        public = public_preview(frozen, entry, original, 'draft-' + uuid4().hex, now)
        private = dict(public=public, **frozen)
        public['review_sha256'] = digest(private)
        with self.connect() as db:
            self._capacity()
            if (db.execute('SELECT count(*) FROM drafts WHERE expires>?', (now,)).fetchone()[0] >= 20
                    or db.execute('SELECT count(*) FROM drafts').fetchone()[0] >= 1000):
                raise DraftError(429, 'draft_quota', 'Entwurfsquote erreicht; maximal 20 aktive und 1000 gespeicherte Revisionen.')
            db.execute('INSERT INTO drafts VALUES (?, ?, ?)',
                       (public['draft_id'], public['expires_at'], encoded(private)))
        return public

    def get(self, draft_id):
        with self.connect() as db:
            row = db.execute('SELECT CASE WHEN length(CAST(body AS BLOB))<=131072 THEN body ELSE NULL END, expires FROM drafts WHERE id=?', (draft_id,)).fetchone()
        if row is None:
            raise DraftError(404, 'not_found', 'Entwurf nicht gefunden.')
        try:
            from market_trader.control_web import _strict_object
            if row[0] is None:
                stale()
            private = _strict_object(row[0].encode('utf-8'))
            review = private['public'].pop('review_sha256')
            public = private['public']
            if (digest(private) != review or time.time() >= public['expires_at']
                    or public['expires_at'] != row[1] or public['draft_id'] != draft_id
                    or type(public['created_at']) is not float or public['created_at'] > time.time()):
                stale()
            private['public']['review_sha256'] = review
            return private
        except (ValueError, KeyError, TypeError, RecursionError):
            stale()

    def recheck(self, private, entry, original, record, policy):
        try:
            expected = freeze(private['request'], entry, original, record, policy)
            public = private['public']
            expected_public = public_preview(expected, entry, original, public['draft_id'], public['created_at'])
            expected_private = dict(public=expected_public, **expected)
            expected_public['review_sha256'] = digest(expected_private)
            if encoded(private) != encoded(expected_private):
                stale()
            return expected_public  # Constructed allowlist, never arbitrary stored JSON.
        except (ValueError, KeyError, TypeError, RecursionError):
            stale()
