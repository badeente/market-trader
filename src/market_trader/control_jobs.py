"""AP9.3 queue-only adapter. Lock order: admission -> queue -> short SQLite.

No subprocess or worker import/call. All uncertainty is retained, never retried.
Same UID is trusted; these integrity checks are not a sandbox.
"""
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import time
from uuid import UUID

from . import experiment_jobs as jobs
from .control_drafts import DraftError, digest, encoded, source_identity

BUDGET = dict(wall_seconds=300, cpu_seconds=180, memory_mib=4096)
IMPORT_BUDGET = 128 * 1024**2
ROOT_LIMIT = 10 * 1024**3
FREE_FLOOR = 2 * 1024**3


def reject(code='submission_unresolved', status=409):
    raise DraftError(status, code, 'Aufnahme nicht verfügbar; Zustand bleibt erhalten, keine automatische Wiederholung.')


def validate_submit(body):
    if type(body) is not dict or set(body) != {'draft_id', 'review_sha256', 'acknowledged', 'idempotency_key'}:
        reject('invalid_submission', 422)
    key = body['idempotency_key']
    try:
        parsed = UUID(key) if type(key) is str else None
        if parsed is None or parsed.version != 4 or str(parsed) != key:
            raise ValueError()
    except (ValueError, AttributeError):
        reject('invalid_submission', 422)
    # Types are part of the exact payload identity; do not normalize it.
    if (type(body['draft_id']) is not str or re.fullmatch(r'draft-[0-9a-f]{32}', body['draft_id']) is None
            or type(body['review_sha256']) is not str
            or re.fullmatch(r'sha256:[0-9a-f]{64}', body['review_sha256']) is None):
        reject('invalid_submission', 422)
    return key


def rejected():
    return DraftError(409, 'submission_rejected', 'Einreichung abgewiesen; nichts wurde gestartet. Für einen neuen Versuch erneut bestätigen.')


def duplicate_draft():
    return DraftError(409, 'draft_already_submitted', 'Für diesen Entwurf wurde bereits eine Einreichung bestätigt; bestehende Aufträge prüfen.')


def _label_scalar(value):
    """Plain-JSON scalar for a label value; anything else raises ValueError."""
    if isinstance(value, Decimal):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('non-finite decimal label')
        return number
    if type(value) in (str, int, bool):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError('non-finite float label')
        return value
    if type(value) is list and all(type(item) is int for item in value):
        return value
    raise ValueError('unsupported label value')


def _label_changes(changes):
    """Project the frozen single change onto plain JSON scalars (field/left/right)."""
    if type(changes) is not list or len(changes) != 1:
        raise ValueError('expected exactly one change')
    entry = changes[0]
    if type(entry) is not dict or not {'field', 'left', 'right'} <= set(entry):
        raise ValueError('unexpected change entry')
    return [{'field': entry['field'], 'left': _label_scalar(entry['left']),
             'right': _label_scalar(entry['right'])}]


def _label_value_ok(value):
    """Read-side validator: str/int/bool, finite float, or list of ints."""
    if type(value) in (str, int, bool):
        return True
    if type(value) is float:
        return math.isfinite(value)
    return type(value) is list and all(type(item) is int for item in value)


def private_directory(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError('absolute private work root required')
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink() or os.path.lexists(ancestor / '.git'):
            raise ValueError('unsafe work root')
    info = path.stat(follow_symlinks=False)
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != 0o700
            or any(p.parts[-3:] == ('var', 'market-trader', 'reports') for p in (path, *path.parents))):
        raise ValueError('private work root required')
    return path


class JobControl:
    busy_error = jobs.QueueBusy

    def __init__(self, store, root, catalog, policy):
        self.store, self.root, self.catalog, self.policy = store, private_directory(root), catalog, policy
        self._code = None
        state = store.root.resolve()
        if self.root.resolve() == state or self.root.resolve().is_relative_to(state):
            raise ValueError('state and queue/runs must be separate')
        for entry in catalog:
            original = entry['registry'].resolve()
            if self.root.resolve().is_relative_to(original) or original.is_relative_to(self.root.resolve()):
                raise ValueError('work root overlaps original registry')
        self.queue = self.root / 'queue'
        self.runs = self.root / 'runs'
        for directory in (self.queue, self.runs):
            directory.mkdir(mode=0o700, exist_ok=True)
            private_directory(directory)
        with jobs._lock(self.root, '.admission.lock'):
            marker = self.queue / '.control-managed'
            if not marker.exists():
                jobs._write(marker, {'format': 'ap9-control-queue-v1'}, exclusive=True)
            elif jobs._read(marker) != {'format': 'ap9-control-queue-v1'}:
                raise ValueError('invalid managed queue')
            with store.connect() as db:
                db.execute('CREATE TABLE IF NOT EXISTS intents (key TEXT PRIMARY KEY, payload TEXT NOT NULL, created REAL NOT NULL, day TEXT NOT NULL, state TEXT NOT NULL, job_id TEXT UNIQUE, config_sha256 TEXT, parent_id TEXT, draft_id TEXT)')
                if 'draft_id' not in {column[1] for column in db.execute('PRAGMA table_info(intents)')}:
                    db.execute('ALTER TABLE intents ADD COLUMN draft_id TEXT')
                # Pre-guard rows: backfill from the exact stored payload, oldest wins;
                # any historic duplicate stays visible but cannot block index creation.
                claimed = set()
                for key, payload in db.execute("SELECT key,payload FROM intents WHERE state!='rejected' ORDER BY created,key").fetchall():
                    try:
                        draft = json.loads(payload).get('draft_id')
                    except (ValueError, AttributeError):
                        continue
                    if type(draft) is str and re.fullmatch(r'draft-[0-9a-f]{32}', draft) and draft not in claimed:
                        claimed.add(draft)
                        db.execute('UPDATE intents SET draft_id=? WHERE key=? AND draft_id IS NULL', (draft, key))
                db.execute("CREATE UNIQUE INDEX IF NOT EXISTS intents_open_draft ON intents(draft_id) WHERE draft_id IS NOT NULL AND state!='rejected'")

    def _row(self, key):
        with self.store.connect() as db:
            row = db.execute('SELECT key,payload,created,day,state,job_id,config_sha256,parent_id FROM intents WHERE key=?', (key,)).fetchone()
        return row

    def _rows(self):
        with self.store.connect() as db:
            rows = db.execute('SELECT key,payload,created,day,state,job_id,config_sha256,parent_id FROM intents ORDER BY created,key LIMIT 1001').fetchall()
        if len(rows) > 1000:
            reject('mapping_quota', 429)
        return rows

    def _import_bytes(self, entry):
        """Bytes a missing parent import can add (bounded by the import budget)."""
        if (self.runs / entry['run_id']).exists():
            return 0
        total, count = 0, 0
        pending = [entry['registry'] / entry['run_id']]
        while pending:
            with os.scandir(pending.pop()) as children:
                for child in children:
                    count += 1
                    info = child.stat(follow_symlinks=False)
                    if count > 512 or total > IMPORT_BUDGET:
                        return IMPORT_BUDGET
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(Path(child.path))
                    else:
                        total += info.st_size
        return min(total, IMPORT_BUDGET)

    def _capacity(self, reserve=0):
        """Return logical root bytes; reserve = bytes about to be imported."""
        self.store._capacity()
        filesystem = os.statvfs(self.root)
        if filesystem.f_bavail * filesystem.f_frsize < FREE_FLOOR + reserve:
            reject('storage_quota', 429)
        count, total = 0, 0
        def visit(directory, depth=0):
            nonlocal count, total
            if depth > 16:
                reject('storage_quota', 429)
            with os.scandir(directory) as children:
                for child in children:
                    count += 1
                    if count > 100000:
                        reject('storage_quota', 429)
                    info = child.stat(follow_symlinks=False)
                    if (info.st_uid != os.getuid() or info.st_mode & 0o077
                            or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode))
                            or (stat.S_ISREG(info.st_mode) and info.st_nlink != 1)):
                        reject('storage_unavailable')
                    total += info.st_size
                    if total + reserve >= ROOT_LIMIT:
                        reject('storage_quota', 429)
                    if stat.S_ISDIR(info.st_mode):
                        visit(child.path, depth + 1)
        visit(self.root)
        return total

    def _matches(self, row, record):
        return (row[4] in {'allocating', 'queued'}
                and record['job_id'] == row[5]
                and type(record.get('metadata')) is dict
                and record['metadata'].get('submission_key') == row[0]
                and record['config_sha256'] == row[6] and record['parent_id'] == row[7]
                and record['registry'] == str(self.runs) and record['budget'] == BUDGET)

    def reconcile_locked(self):
        """Caller holds queue lock. Inspect EVERY allocation, including partial dirs."""
        rows = self._rows()
        linked = {r[5]: r for r in rows if r[5] is not None}
        records, bad, seen = {}, False, set()
        for directory in self.queue.iterdir():
            if directory.name.startswith('job-'):
                if len(seen) >= 1000:
                    reject('mapping_quota', 429)
                seen.add(directory.name)
                try:
                    record = jobs._read_job(self.queue, directory.name, verify_run=False)
                    row = linked.get(directory.name)
                    if row is None or not self._matches(row, record):
                        bad = True
                    else:
                        records[directory.name] = record
                        if row[4] != 'queued':
                            with self.store.connect() as db:
                                db.execute("UPDATE intents SET state='queued' WHERE key=?", (row[0],))
                except (OSError, ValueError, KeyError, TypeError):
                    bad = True
        for row in rows:
            # A terminal 'rejected' intent provably never allocated anything.
            if row[4] != 'rejected' and row[5] not in records:
                bad = True
        return records, bad

    def reconcile(self):
        with jobs._lock(self.root, '.admission.lock'):
            with jobs._lock(self.queue):
                records, bad = self.reconcile_locked()
        if bad:
            reject()
        return records

    def verify_confirmations_locked(self, records):
        """Verify durable approval before execution, not live draft TTL/runtime.

        Control and training dependencies intentionally differ. Frozen Control
        provenance stays unchanged; current code/assets must match exactly.
        """
        # Hash code once per controller run (instance) and read each distinct
        # parent once per call: cost is independent of retained history size.
        if self._code is None:
            self._code = source_identity()
        current_code, parents = self._code, {}
        for row in self._rows():
            record = records.get(row[5])
            if record is None or record['status'] != 'queued':
                continue
            try:
                body = json.loads(row[1])
                if validate_submit(body) != row[0] or body['acknowledged'] is not True:
                    reject()
                with self.store.connect() as db:
                    captured = db.execute('SELECT CASE WHEN length(CAST(body AS BLOB))<=131072 THEN body ELSE NULL END FROM drafts WHERE id=?', (body['draft_id'],)).fetchone()
                if captured is None or captured[0] is None:
                    reject()
                private = json.loads(captured[0])
                if encoded(private) != captured[0]:
                    reject()
                review = private['public'].pop('review_sha256')
                if (review != body['review_sha256'] or digest(private) != review
                        or private['context']['code'] != current_code
                        or jobs.registry_api._digest(jobs._bounded(private['canonical_config'])) != row[6]):
                    reject()
                entry = next((e for e in self.catalog if e['public_id'] == private['request']['parent_id']), None)
                if entry is None or private['parent_pins'] != {k: str(v) for k,v in entry.items()}:
                    reject()
                parent = parents.get(row[7])
                if parent is None:
                    parent = parents[row[7]] = jobs.registry_api.read_run(self.runs, row[7])
                if (parent['status'] != 'completed' or parent['config_sha256'] != entry['config_sha256']
                        or parent['manifest_sha256'] != entry['manifest_sha256']):
                    reject()
            except (ValueError, KeyError, TypeError):
                reject()

    def _public(self, row, record=None):
        if record is None:
            return dict(submission_id=row[0], job_id=row[5],
                        status='rejected' if row[4] == 'rejected' else 'unresolved', cancel_requested=False,
                        result=None, budget=dict(BUDGET), name=None, hypothesis=None, changes=None)
        termination = record.get('termination') or {}
        stamps = {}
        try:
            if type(record['cancel_requested']) is not bool or type(termination) is not dict:
                raise ValueError('invalid metadata')
            for name in ('created_at', 'started_at', 'finished_at'):
                value = record[name]
                if value is not None:
                    if (type(value) is not str or len(value) > 40
                            or re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?\+00:00', value) is None):
                        raise ValueError('invalid timestamp')
                    stamps[name] = datetime.fromisoformat(value)
            cpu = None
            user, system = termination.get('user_cpu_seconds'), termination.get('system_cpu_seconds')
            if user is not None or system is not None:
                if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 3600 for v in (user, system)):
                    raise ValueError('invalid CPU evidence')
                cpu = user + system
            elapsed = None
            if 'started_at' in stamps:
                end = stamps.get('finished_at', datetime.now(timezone.utc))
                elapsed = max(0.0, (end - stamps['started_at']).total_seconds())
        except (ValueError, KeyError, TypeError, OverflowError):
            return self._public(row)
        # AP9.7: human-readable labels degrade to None; no other field changes.
        metadata = record.get('metadata')
        name = hypothesis = changes = None
        if type(metadata) is dict:
            candidate = metadata.get('name')
            if type(candidate) is str and 0 < len(candidate.strip()) <= 100:
                name = candidate
            hypo = metadata.get('hypothesis')
            if type(hypo) is str and 0 < len(hypo.strip()) <= 500:
                hypothesis = hypo
            listed = metadata.get('changes')
            if (type(listed) is list and len(listed) == 1 and type(listed[0]) is dict
                    and set(listed[0]) == {'field', 'left', 'right'}
                    and type(listed[0]['field']) is str and listed[0]['field']
                    and _label_value_ok(listed[0]['left']) and _label_value_ok(listed[0]['right'])):
                changes = listed
        if (name is None or hypothesis is None) and type(record.get('job_id')) is str:
            # AP9.7b/c: legacy jobs predate name/hypothesis metadata; recover them
            # from the job's own bounded canonical config record (read-only,
            # fail-closed: any read/validation problem degrades to None).
            # RecursionError (RuntimeError) is caught explicitly: a deeply
            # nested but under-size-limit config can raise it during decoding
            # before the reader's depth bound, and must not escape _public.
            try:
                config = jobs._read(self.queue / record['job_id'] / 'config.json')
                if type(config) is dict:
                    if name is None:
                        recovered = config.get('name')
                        if type(recovered) is str and 0 < len(recovered.strip()) <= 100:
                            name = recovered
                    if hypothesis is None:
                        recovered_h = config.get('hypothesis')
                        if type(recovered_h) is str and 0 < len(recovered_h.strip()) <= 500:
                            hypothesis = recovered_h
            except (ValueError, KeyError, TypeError, OSError, RecursionError):
                pass
        result = None
        if (self.policy.get('CONTROL_STAGE') == 'AP9.4'
                and record.get('status') == 'completed' and record.get('run_id')):
            # Public reference only; availability and integrity are decided by the result route.
            result = {'comparison_url': '/control/api/v1/jobs/' + record['job_id'] + '/result'}
        return dict(submission_id=row[0], job_id=record['job_id'], status=record['status'],
                    created_at=record['created_at'], started_at=record['started_at'],
                    finished_at=record['finished_at'], cancel_requested=record['cancel_requested'],
                    budget=dict(BUDGET), cpu_seconds=cpu, elapsed_seconds=elapsed,
                    result=result, name=name, hypothesis=hypothesis, changes=changes)

    def _copy_parent(self, entry):
        from .control_web import _bounded_parent
        _bounded_parent(entry)
        target = self.runs / entry['run_id']
        copied_entry = dict(entry, registry=self.runs)
        if target.exists():
            _bounded_parent(copied_entry)
            return
        staging = self.runs / ('.import-' + entry['run_id'])
        staging.mkdir(mode=0o700)  # Existing interrupted import is not silently retried.
        source = entry['registry'] / entry['run_id']
        count, total = 0, 0
        def copy_tree(src, dst, depth=0):
            nonlocal count, total
            if depth > 10:
                raise ValueError('import depth')
            with os.scandir(src) as children:
                for child in children:
                    count += 1
                    if count > 512:
                        raise ValueError('import entries')
                    info = child.stat(follow_symlinks=False)
                    if info.st_uid != os.getuid() or info.st_mode & 0o022:
                        raise ValueError('unsafe import')
                    destination = dst / child.name
                    if stat.S_ISDIR(info.st_mode):
                        destination.mkdir(mode=0o700)
                        copy_tree(Path(child.path), destination, depth + 1)
                    elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                        total += info.st_size
                        if info.st_size > 64 * 1024**2 or total > 128 * 1024**2:
                            raise ValueError('import byte budget')
                        fd = os.open(child.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                        try:
                            out = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
                        except BaseException:
                            os.close(fd)
                            raise
                        with os.fdopen(fd, 'rb') as inp, os.fdopen(out, 'wb') as output:
                            if os.fstat(inp.fileno()) != info:
                                raise ValueError('import changed')
                            remaining = info.st_size
                            while remaining:
                                chunk = inp.read(min(1024**2, remaining))
                                if not chunk:
                                    raise ValueError('short import')
                                output.write(chunk)
                                remaining -= len(chunk)
                            if inp.read(1):
                                raise ValueError('growing import')
                            output.flush()
                            os.fsync(output.fileno())
                    else:
                        raise ValueError('nonregular import')
            fd = os.open(dst, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        copy_tree(source, staging)
        # Verify under a temporary registry layout before atomic publication.
        staging_registry = self.runs / ('.verify-' + entry['run_id'])
        staging_registry.mkdir(mode=0o700)
        os.rename(staging, staging_registry / entry['run_id'])
        _bounded_parent(dict(entry, registry=staging_registry))
        _bounded_parent(entry)
        os.rename(staging_registry / entry['run_id'], target)
        staging_registry.rmdir()
        fd = os.open(self.runs, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        _bounded_parent(copied_entry)

    def submit(self, body):
        key = validate_submit(body)
        identity = encoded(body)
        with jobs._lock(self.root, '.admission.lock'):
            row = self._row(key)
            if row is not None:
                if row[1] != identity:
                    reject('idempotency_conflict')
                if row[4] == 'rejected':
                    raise rejected()
                with jobs._lock(self.queue):
                    records, _ = self.reconcile_locked()
                return self._public(row, records.get(row[5])), 200
            if body['acknowledged'] is not True:
                reject('acknowledgment_required', 422)
            with self.store.connect() as db:
                if db.execute("SELECT 1 FROM intents WHERE draft_id=? AND state!='rejected'", (body['draft_id'],)).fetchone():
                    raise duplicate_draft()
            private = self.store.get(body['draft_id'])
            if private['public']['review_sha256'] != body['review_sha256']:
                reject('draft_stale')
            entry = next((e for e in self.catalog if e['public_id'] == private['request']['parent_id']), None)
            if entry is None:
                reject('draft_stale')
            from .control_web import _bounded_parent
            record, original = _bounded_parent(entry)
            self.store.recheck(private, entry, original, record, self.policy)
            self._capacity(self._import_bytes(entry))
            now = time.time()
            day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
            with self.store.connect() as db:
                if db.execute('SELECT count(*) FROM intents').fetchone()[0] >= 1000:
                    reject('mapping_quota', 429)
                if db.execute('SELECT count(*) FROM intents WHERE day=?', (day,)).fetchone()[0] >= 20:
                    reject('daily_quota', 429)
            with jobs._lock(self.queue):
                records, bad = self.reconcile_locked()
                if bad:
                    reject()
                queued = sum(r['status'] == 'queued' for r in records.values())
                active = sum(r['status'] == 'running' for r in records.values())
                if queued >= 2 or active > 1:
                    reject('queue_quota', 429)
            self._copy_parent(entry)
            config_hash = jobs.registry_api._digest(jobs._bounded(private['canonical_config']))
            with self.store.connect() as db:
                if db.execute('SELECT count(*) FROM intents').fetchone()[0] >= 1000:
                    reject('mapping_quota', 429)
                if db.execute('SELECT count(*) FROM intents WHERE day=?', (day,)).fetchone()[0] >= 20:
                    reject('daily_quota', 429)
                try:
                    db.execute('INSERT INTO intents(key,payload,created,day,state,job_id,config_sha256,parent_id,draft_id) VALUES (?,?,?,?,?,?,?,?,?)',
                               (key, identity, now, day, 'reserved', None, config_hash, entry['run_id'], body['draft_id']))
                except sqlite3.IntegrityError:
                    raise duplicate_draft() from None
            admitted = []
            def admission(records):
                verified, bad = self.reconcile_locked()
                # This one durable unallocated reservation is expected, all others block.
                rows = self._rows()
                unresolved = [r for r in rows if r[4] != 'rejected' and r[5] not in verified]
                if (len(unresolved) != 1 or unresolved[0][0] != key
                        or any(p.name.startswith('job-') and p.name not in verified for p in self.queue.iterdir())):
                    reject()
                if sum(r['status'] == 'queued' for r in verified.values()) + len(unresolved) > 2:
                    reject('queue_quota', 429)
                admitted.append(True)  # allocation (mkdir) may begin after this point
            def allocated(directory):
                with self.store.connect() as db:
                    changed = db.execute("UPDATE intents SET state='allocating',job_id=? WHERE key=? AND job_id IS NULL AND state='reserved'",
                                         (directory.name, key)).rowcount
                    if changed != 1:
                        reject()
            # AP9.7: draft name, hypothesis and a normalized single-change summary.
            # A broken label never sinks a submission; metadata degrades toward the
            # key alone.
            metadata = {'submission_key': key}
            try:
                metadata['name'] = private['public']['name']
            except (KeyError, TypeError):
                pass
            try:
                metadata['hypothesis'] = private['public']['hypothesis']
            except (KeyError, TypeError):
                pass
            try:
                metadata['changes'] = _label_changes(private['changes'])
            except (ValueError, KeyError, TypeError):
                pass
            try:
                jobs.submit_job(self.queue, self.runs, private['canonical_config'], parent_id=entry['run_id'],
                                budget=BUDGET, metadata=metadata, admission=admission,
                                on_allocated=allocated)
            except Exception as error:
                # Before admission returned nothing can have been allocated (QueueBusy,
                # _prepare failure, admission rejection): retire the intent as terminal.
                # Any later failure is ambiguous and keeps blocking, exactly as before.
                if admitted or not self._retire_unallocated(key):
                    raise
                if isinstance(error, DraftError):
                    raise
                raise rejected() from None
            with jobs._lock(self.queue):
                records, bad = self.reconcile_locked()
                if bad:
                    reject()
            row = self._row(key)
            return self._public(row, records[row[5]]), 202

    def _retire_unallocated(self, key):
        try:
            with self.store.connect() as db:
                return db.execute("UPDATE intents SET state='rejected' WHERE key=? AND state='reserved' AND job_id IS NULL",
                                  (key,)).rowcount == 1
        except Exception:
            return False  # keep the blocking reservation rather than guess

    def status(self, job_id):
        jobs._identifier(job_id)
        rows = self._rows()
        row = next((r for r in rows if r[5] == job_id), None)
        if row is None:
            reject('not_found', 404)
        try:
            record = jobs.read_job_metadata(self.queue, job_id)
            if not self._matches(row, record):
                return self._public(row)
            return self._public(row, record)
        except jobs.QueueBusy:
            raise
        except (OSError, ValueError, KeyError, TypeError):
            return self._public(row)

    def listing(self, limit, cursor):
        if type(limit) is not int or not 1 <= limit <= 100 or type(cursor) is not int or not 0 <= cursor <= 1000:
            reject('invalid_pagination', 400)
        rows = self._rows()
        selected = rows[cursor:cursor + limit]
        items = [self.status(r[5]) if r[5] else self._public(r) for r in selected]
        return dict(items=items, next_cursor=cursor + limit if cursor + limit < len(rows) else None)

    def cancel(self, job_id, body):
        if type(body) is not dict or body:
            reject('invalid_cancel', 422)
        public = self.status(job_id)
        if public['status'] == 'unresolved':
            reject()
        jobs.cancel_job(self.queue, job_id, metadata_only=True)
        return self.status(job_id)
