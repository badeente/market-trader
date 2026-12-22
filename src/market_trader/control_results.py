"""AP9.4 result projection: verified work-registry artifacts only, never HTTP-chosen paths.

The public result of a completed Control job is derived exclusively from checksum-verified
run snapshots inside the configured private work registry (``JobControl.runs``). Every
artifact is captured through a bounded, descriptor-relative snapshot reader in this module
(no Flask import, no legacy ``registry.read_run``/``compare_runs``/``_verified_record``/
``_read_bytes`` and no ``WorkbenchData.detail`` on this path). Comparison reuses the pure
``experiment_registry._compare_verified_records``; display projections reuse the viewer-grade
``workbench_data`` machinery through an explicit reader over the captured JSON, so no
filesystem read happens after capture. Both snapshots are revalidated after all computation
and before the response is assembled. Failed or cancelled runs stay visible in the job
listing but are never comparison candidates. Nothing here writes, trains, loads market data
or touches the network.

Lock order: this module adds no new locking. ``read_job_metadata`` holds the short queue
lock; SQLite reads are brief and lock-free afterwards; the captured snapshots are re-verified
by descriptor identity. The projection is pure and replayable: an interrupted request leaves
no trace and every retry derives identical bytes from the same artifacts. Every descriptor is
closed on all exceptions. Same-UID processes are trusted, not sandboxed.
"""
from datetime import datetime, timezone
from hashlib import sha256
import os
import re
import stat
from pathlib import Path

from . import experiment_jobs as jobs
from . import experiment_registry as registry
from .control_drafts import DraftError
from .workbench_data import WorkbenchData, _number, _safe

_RUN_ID = re.compile(r'run-[0-9a-f]{32}')
_ALIAS = 'work'
EXAMPLE_LIMIT = 12
EXAMPLE_BYTES_LIMIT = 8 * 1024 * 1024

# Conservative per-run capture budgets; identical to the established AP9.3 parent reader.
_CONFIG_LIMIT = 64 * 1024
_RECORD_LIMIT = 256 * 1024
_MANIFEST_LIMIT = 256 * 1024
_SUMMARY_LIMIT = 8 * 1024 * 1024
_ARTIFACT_LIMIT = 32 * 1024 * 1024
_TOTAL_LIMIT = 128 * 1024 * 1024
_ENTRY_LIMIT = 256
_DEPTH_LIMIT = 4
_MONTHLY_LIMIT = 120

MESSAGE_NOT_READY = 'Ergebnis noch nicht verfügbar; Auftrag läuft oder Zuordnung bleibt offen.'
MESSAGE_NOT_CANDIDATE = 'Fehlgeschlagener oder abgebrochener Lauf ist kein Vergleichskandidat.'
MESSAGE_UNVERIFIABLE = 'Gespeicherte Ergebnis-Artefakte sind beschädigt oder nicht verifizierbar.'
_MESSAGE_NOT_FOUND = 'Auftrag nicht gefunden.'

_BASIS_COMPATIBLE = 'Gleiche Vergleichssignatur; Bedingungen sind direkt vergleichbar.'
_BASIS_INCOMPATIBLE = 'Unterschiedliche Vergleichssignatur; Bedingungen sind nicht direkt vergleichbar.'
_WARNING_INCOMPATIBLE = ('Vergleichssignaturen unterscheiden sich; die Bedingungen sind nicht direkt '
                         'vergleichbar. Es wird keine Auswahl und keine Rangfolge gebildet.')

_MONTHLY_FIELDS = ('month', 'trade_count', 'net_points', 'reference_points', 'modeled_cost_points')
_MONTHLY_NUMBERS = ('net_points', 'reference_points', 'modeled_cost_points')


def _unverifiable():
    return DraftError(409, 'result_not_ready', MESSAGE_UNVERIFIABLE)


def _not_ready(message=MESSAGE_NOT_READY):
    return DraftError(409, 'result_not_ready', message)


def _capture(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class _SnapshotReader:
    """Bounded descriptor-relative reader for one work-registry run.

    No writes, no pathname-following below pinned directory descriptors. Capture records
    descriptor AND directory-entry identity; ``revalidate`` re-checks every capture before
    publication, so coherent rewrites (including run/summary rewrites) fail closed rather
    than returning a mixture of generations. Same UID is trusted, not sandboxed. No
    source_csv path is ever used by this reader.
    """

    def __init__(self):
        self.fds = []
        self.captures = []
        self.total = 0
        # Descriptors opened as outer ancestors above the configured work-registry
        # root. Their revalidation compares the stable identity half only.
        self.ancestor_fds = set()

    def close(self):
        for fd in reversed(self.fds):
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds = []

    def directory(self, parent, name, *, private=False, ancestor=False):
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=parent)
        self.fds.append(fd)
        info = os.fstat(fd)
        if private and (info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077):
            raise ValueError("Directory must be current-owner private")
        if ancestor:
            self.ancestor_fds.add(fd)
        self.captures.append((fd, parent, name, _capture(info)))
        return fd

    def read(self, parent, name, limit, *, retain=True, expected=None):
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        self.fds.append(fd)
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_nlink != 1 or info.st_mode & 0o022 or info.st_size > limit
                or (expected is not None and _capture(info) != expected)):
            # The descriptor stays registered so close() releases it on every path.
            raise ValueError("Unsafe or oversized file")
        self.total += info.st_size
        if self.total > _TOTAL_LIMIT:
            raise ValueError("Aggregate byte budget exceeded")
        self.captures.append((fd, parent, name, _capture(info)))
        chunks, digest, count = [], sha256(), 0
        while True:
            chunk = os.read(fd, min(64 * 1024, limit - count + 1))
            if not chunk:
                break
            count += len(chunk)
            if count > limit or count > info.st_size:
                raise ValueError("File grew while reading")
            digest.update(chunk)
            if retain:
                chunks.append(chunk)
        if count != info.st_size or _capture(os.fstat(fd)) != _capture(info):
            raise ValueError("File changed while reading")
        return b"".join(chunks), "sha256:" + digest.hexdigest()

    def revalidate(self):
        for fd, parent, name, expected in self.captures:
            # Ancestors strictly above the configured registry root tolerate
            # unrelated sibling churn: only the stable descriptor+entry identity
            # (dev, ino, full st_mode incl. type/perms, uid) is compared.
            # Every other capture keeps the complete eight-field comparison.
            limit = 4 if fd in self.ancestor_fds else None
            if (_capture(os.fstat(fd))[:limit] != expected[:limit]
                    or _capture(os.stat(name, dir_fd=parent, follow_symlinks=False))[:limit]
                    != expected[:limit]):
                raise ValueError("Captured artifacts changed during verification")


def _capture_run(root, run_id, *, config_pin=None, manifest_pin=None):
    """Capture one completed work-registry run through the bounded reader.

    Returns a snapshot with the record, config, retained display JSON, oversize-example
    names and the reader (for final revalidation and descriptor cleanup). Raises
    ``ValueError`` on any identity, inventory, digest or bound violation. Stat-only
    inventory bounds are enforced BEFORE any artifact body is hashed.
    """
    reader = _SnapshotReader()
    snapshot = {'reader': reader, 'display': {}, 'oversize_examples': set()}
    try:
        root_path = Path(root)
        fd = reader.directory(None, root_path.anchor, private=len(root_path.parts) == 1,
                              ancestor=len(root_path.parts) > 1)
        for index, part in enumerate(root_path.parts[1:]):
            fd = reader.directory(fd, part, private=index == len(root_path.parts) - 2,
                                  ancestor=index < len(root_path.parts) - 2)
        run = reader.directory(fd, run_id, private=True)
        config_bytes, config_digest = reader.read(run, 'config.json', _CONFIG_LIMIT)
        if config_pin is not None and config_digest != config_pin:
            raise ValueError("Config pin mismatch")
        config = registry._decode(config_bytes)
        if type(config) is not dict:
            raise ValueError("Config must be a JSON object")
        record_bytes, _ = reader.read(run, 'run.json', _RECORD_LIMIT)
        record = registry._decode(record_bytes)
        if (type(record) is not dict or record.get('run_id') != run_id
                or record.get('status') != 'completed'
                or record.get('config_sha256') != config_digest):
            raise ValueError("Record identity or completion mismatch")
        output = reader.directory(run, 'artifacts')
        output_info = os.fstat(output)
        if output_info.st_uid != os.getuid() or output_info.st_mode & 0o022:
            raise ValueError("Unsafe artifact root")
        manifest_bytes, manifest_digest = reader.read(output, 'manifest.json', _MANIFEST_LIMIT)
        if manifest_pin is not None and manifest_digest != manifest_pin:
            raise ValueError("Manifest pin mismatch")
        if record.get('manifest_sha256') != manifest_digest:
            raise ValueError("Record manifest digest mismatch")
        manifest = registry._decode(manifest_bytes)
        if type(manifest) is not dict or manifest.get('status') != 'complete':
            raise ValueError("Incomplete manifest")
        files = manifest.get('artifacts')
        if type(files) is not dict or 'summary.json' not in files or len(files) + 1 > _ENTRY_LIMIT:
            raise ValueError("Invalid manifest inventory")
        directories = set()
        for name, expected in files.items():
            if (not isinstance(name, str) or not name or '\\' in name or name.startswith('/')
                    or any(part in ('', '.', '..') for part in name.split('/'))
                    or name == 'manifest.json' or len(name.split('/')) > _DEPTH_LIMIT
                    or type(expected) is not str
                    or re.fullmatch(r'sha256:[0-9a-f]{64}', expected) is None):
                raise ValueError("Invalid manifest entry")
            parts = name.split('/')
            directories.update('/'.join(parts[:i]) for i in range(1, len(parts)))
        # Preflight: stat-only inventory with every bound BEFORE any body hashing.
        actual, visited = {}, 0
        size = reader.total

        def inventory(parent, prefix='', depth=0):
            nonlocal visited, size
            with os.scandir(parent) as children:
                for child in children:
                    visited += 1
                    if visited > _ENTRY_LIMIT or depth + 1 > _DEPTH_LIMIT:
                        raise ValueError("Inventory budget exceeded")
                    name = prefix + child.name
                    info = child.stat(follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode):
                        if name not in directories or info.st_uid != os.getuid() or info.st_mode & 0o022:
                            raise ValueError("Unexpected or unsafe artifact directory")
                        sub = reader.directory(parent, child.name)
                        inventory(sub, name + '/', depth + 1)
                    else:
                        if name not in files and name != 'manifest.json':
                            raise ValueError("Unexpected artifact; never open it")
                        limit = _SUMMARY_LIMIT if name == 'summary.json' else _ARTIFACT_LIMIT
                        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                                or info.st_nlink != 1 or info.st_mode & 0o022 or info.st_size > limit):
                            raise ValueError("Unsafe or oversized artifact")
                        if name != 'manifest.json':
                            size += info.st_size
                        if size > _TOTAL_LIMIT:
                            raise ValueError("Aggregate artifact budget exceeded")
                        actual[name] = (parent, child.name, _capture(info))
        inventory(output)
        if set(actual) != set(files) | {'manifest.json'}:
            raise ValueError("Artifact inventory mismatch")
        # Stream-verify every manifest body; retain only bounded display JSON.
        kind = config.get('model', {}).get('kind', 'ridge')
        predictions_names = (kind + '-validation-predictions.json', 'validation-predictions.json')
        display_names = ('summary.json', 'training-history.json', kind + '-backtest.json') + predictions_names
        summary = None
        for name, expected in files.items():
            parent, basename, captured = actual[name]
            limit = min(_ARTIFACT_LIMIT, _SUMMARY_LIMIT) if name == 'summary.json' else _ARTIFACT_LIMIT
            retain = name in display_names
            # Optional example sources above the 8 MiB bound are verified but never retained.
            if name in predictions_names and captured[5] > EXAMPLE_BYTES_LIMIT:
                retain = False
                snapshot['oversize_examples'].add(name)
            raw, digest = reader.read(parent, basename, limit, retain=retain, expected=captured)
            if digest != expected:
                raise ValueError("Artifact digest mismatch")
            if name == 'summary.json':
                full = registry._decode(raw)
                snapshot['display']['summary.json'] = full
                summary = registry._selected_summary(full)
            elif retain:
                snapshot['display'][name] = registry._decode(raw)
        if registry._encode(summary) != registry._encode(record.get('summary')):
            raise ValueError("Summary binding mismatch")
        snapshot['record'] = record
        snapshot['config'] = config
        return snapshot
    except BaseException:
        reader.close()
        raise


def _captured_reader(snapshot, root, run_id):
    """A ``read_json`` callback serving only the captured display JSON of one run."""
    display = snapshot['display']
    output = Path(root) / run_id / 'artifacts'

    def read_json(path):
        try:
            name = Path(path).relative_to(output).as_posix()
        except ValueError:
            raise ValueError('Display artifact outside the captured run') from None
        if name not in display:
            raise ValueError('Display artifact was not captured')
        return display[name]
    return read_json


def _example_points(snapshot, kind):
    """Bounded chronological prediction examples from captured data, else notices."""
    display = snapshot['display']
    oversize = snapshot['oversize_examples']
    for name in (kind + '-validation-predictions.json', 'validation-predictions.json'):
        if name in display:
            return _example_data(display[name])
        if name in oversize:
            return {'points': [], 'source_count': 0, 'sampled': False}, \
                ['Beispiel-Datei ist ungültig oder zu groß; keine Beispiele angezeigt.']
    return {'points': [], 'source_count': 0, 'sampled': False}, \
        ['Beispiel-Artefakt fehlt in den geprüften Ergebnissen; keine Beispiele angezeigt.']


def _example_data(raw):
    if not isinstance(raw, list):
        raise _unverifiable()
    parsed = []
    for point in raw:
        if not isinstance(point, dict):
            raise _unverifiable()
        at = point.get('at')
        if not isinstance(at, str):
            raise _unverifiable()
        try:
            moment = datetime.fromisoformat(at)
        except ValueError:
            raise _unverifiable() from None
        if moment.tzinfo is None:
            # A naive offset is never silently assumed to be UTC.
            raise _unverifiable()
        try:
            predicted = _number(point.get('predicted'))
            actual = _number(point.get('actual'))
        except (ValueError, TypeError, ArithmeticError):
            raise _unverifiable() from None
        if not predicted.is_finite() or not actual.is_finite():
            raise _unverifiable()
        parsed.append((moment, {'at': at, 'predicted': str(predicted), 'actual': str(actual)}))
    parsed.sort(key=lambda item: item[0])  # actual instants, not lexical timezone offsets
    ordered = [item[1] for item in parsed]
    count = len(ordered)
    if count <= EXAMPLE_LIMIT:
        sampled = ordered
    else:
        indexes = sorted({round(index * (count - 1) / (EXAMPLE_LIMIT - 1))
                          for index in range(EXAMPLE_LIMIT)})
        sampled = [ordered[index] for index in indexes]
    warnings = []
    if count > EXAMPLE_LIMIT:
        warnings.append(f'Beispielauswahl auf {len(sampled)} von {count} Punkten begrenzt '
                        '(zeitlich gleichmäßig gestichtet).')
    return {'points': sampled, 'source_count': count, 'sampled': count > EXAMPLE_LIMIT}, warnings


def _validate_account_chronology(snapshot, kind):
    """AP94-L1: reject malformed captured backtest account chronology.

    Validated here (control_results only) so the shared viewer ``_curves`` math
    stays unchanged. Requires explicit timezone-aware ISO instants in
    nondecreasing actual-instant order; ``at=None`` is accepted only on the
    initial row. Raises the sanitized 409 ``MESSAGE_UNVERIFIABLE`` on violation.
    """
    report = snapshot['display'].get(kind + '-backtest.json')
    if not isinstance(report, dict):
        # Absent/non-object backtest is left to the existing projection reader.
        return
    accounts = report.get('accounts')
    if not isinstance(accounts, list):
        return
    previous = None
    for index, account in enumerate(accounts):
        if not isinstance(account, dict):
            raise _unverifiable()
        at = account.get('at')
        if at is None:
            # Undated initial snapshot is only permitted as the very first row.
            if index != 0:
                raise _unverifiable()
            continue
        if not isinstance(at, str):
            raise _unverifiable()
        try:
            moment = datetime.fromisoformat(at)
        except ValueError:
            raise _unverifiable() from None
        if moment.tzinfo is None:
            # Naive/date-only timestamps are never silently assumed UTC.
            raise _unverifiable()
        instant = moment.astimezone(timezone.utc)
        if previous is not None and instant < previous:
            raise _unverifiable()
        previous = instant


_MONTH_KEY = re.compile(r'([0-9]{4})-(0[1-9]|1[0-2])')


def _monthly(detail, kind):
    """Validate the retained monthly rows and bound them; never silently truncate."""
    trading = detail['trading_by_model'].get(kind)
    months = trading.get('months') if isinstance(trading, dict) else None
    if months is None:
        return None
    if not isinstance(months, list) or len(months) > _MONTHLY_LIMIT:
        raise _unverifiable()
    previous_key = None
    for row in months:
        if not isinstance(row, dict) or any(field not in row for field in _MONTHLY_FIELDS):
            raise _unverifiable()
        if type(row['trade_count']) is not int or row['trade_count'] < 0:
            raise _unverifiable()
        if not isinstance(row['month'], str) or not row['month']:
            raise _unverifiable()
        # AP94-L3: real YYYY-MM calendar keys (year 1..9999), strictly increasing
        # and unique; gaps are preserved without invention.
        match = _MONTH_KEY.fullmatch(row['month'])
        if match is None or int(match.group(1)) < 1:
            raise _unverifiable()
        key = (int(match.group(1)), int(match.group(2)))
        if previous_key is not None and key <= previous_key:
            raise _unverifiable()
        previous_key = key
        for field in _MONTHLY_NUMBERS:
            try:
                # Modeled costs must be nonnegative; net/reference points stay signed.
                value = _number(row[field], nonnegative=field == 'modeled_cost_points')
            except (ValueError, TypeError, ArithmeticError):
                raise _unverifiable() from None
            if not value.is_finite():
                raise _unverifiable()
    return months


def _card(detail, examples, example_warnings, monthly):
    row = detail['run']
    kind = row['model_kind']
    return {
        'run_id': row['run_id'], 'name': row['name'], 'hypothesis': row['hypothesis'],
        'model_kind': kind, 'status': row['status'], 'created_at': row['created_at'],
        'period': row['period'], 'metrics': row['metrics'],
        'metrics_by_model': detail['metrics_by_model'], 'monthly': monthly,
        'curves': detail['curves'], 'training': detail['training'],
        'examples': examples,
        'warnings': list(detail['warnings']) + example_warnings,
    }


def _catalog_parent(control, parent_id):
    """In-memory approved catalog entry for the job's parent run; never reads its registry."""
    for entry in control.catalog:
        if entry.get('run_id') == parent_id:
            return entry
    raise _unverifiable()


def project_result(control, job_id):
    """Project the public result comparison of one completed Control job.

    Raises ``DraftError`` with fixed sanitized messages: 404 for unknown jobs,
    409 ``result_not_ready`` while unresolved/running, for failed/cancelled runs
    (not candidates) and whenever verified derivation is impossible.
    """
    jobs._identifier(job_id)
    rows = control._rows()
    row = next((r for r in rows if r[5] == job_id), None)
    if row is None:
        raise DraftError(404, 'not_found', _MESSAGE_NOT_FOUND)
    try:
        record = jobs.read_job_metadata(control.queue, job_id, resolve_source=False)
    except jobs.QueueBusy:
        raise
    except (OSError, ValueError, KeyError, TypeError):
        raise _not_ready() from None
    if not control._matches(row, record):
        raise _not_ready()
    status = record.get('status')
    if status in ('failed', 'cancelled', 'timed_out', 'interrupted'):
        raise _not_ready(MESSAGE_NOT_CANDIDATE)
    if status != 'completed':
        raise _not_ready()
    run_id = record.get('run_id')
    parent_id = record.get('parent_id')
    if (not isinstance(run_id, str) or _RUN_ID.fullmatch(run_id) is None
            or not isinstance(parent_id, str) or _RUN_ID.fullmatch(parent_id) is None):
        raise _unverifiable()
    parent_entry = _catalog_parent(control, parent_id)
    snapshots = []
    try:
        variant_snapshot = _capture_run(control.runs, run_id,
                                        config_pin=record.get('config_sha256'))
        snapshots.append(variant_snapshot)
        # The copied parent must still match the in-memory approved catalog pins.
        parent_snapshot = _capture_run(control.runs, parent_id,
                                       config_pin=parent_entry['config_sha256'],
                                       manifest_pin=parent_entry['manifest_sha256'])
        snapshots.append(parent_snapshot)
        variant_record = variant_snapshot['record']
        # The committed variant must still belong to exactly this job submission.
        if (variant_record.get('config_sha256') != record.get('config_sha256')
                or variant_record.get('parent_id') != parent_id):
            raise _unverifiable()
        work = WorkbenchData({_ALIAS: control.runs})
        # AP94-L1: validate each side's captured backtest chronology (its own
        # model kind) before any projection math; viewer _curves stays unchanged.
        _validate_account_chronology(
            variant_snapshot, variant_snapshot['config'].get('model', {}).get('kind', 'ridge'))
        _validate_account_chronology(
            parent_snapshot, parent_snapshot['config'].get('model', {}).get('kind', 'ridge'))
        variant_projection = work._verified_projection(
            _ALIAS, control.runs, run_id, variant_record, variant_snapshot['config'],
            read_json=_captured_reader(variant_snapshot, control.runs, run_id),
            resolve_source=False)
        reference_projection = work._verified_projection(
            _ALIAS, control.runs, parent_id, parent_snapshot['record'], parent_snapshot['config'],
            read_json=_captured_reader(parent_snapshot, control.runs, parent_id),
            resolve_source=False)
        for projection in (variant_projection, reference_projection):
            if projection.get('error') is not None or not projection['run']['selectable']:
                raise _unverifiable()
        kind = variant_projection['run']['model_kind']
        comparison = registry._compare_verified_records(
            parent_snapshot['record'], parent_snapshot['config'], variant_record, variant_snapshot['config'])
        variant_examples, variant_warnings = _example_points(variant_snapshot, kind)
        reference_examples, reference_warnings = _example_points(parent_snapshot, kind)
        variant_monthly = _monthly(variant_projection, kind)
        reference_monthly = _monthly(reference_projection, kind)
        # Revalidate BOTH captured snapshots after ALL computation, before publication.
        variant_snapshot['reader'].revalidate()
        parent_snapshot['reader'].revalidate()
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, RecursionError):
        raise _unverifiable() from None
    finally:
        for snapshot in snapshots:
            snapshot['reader'].close()
    compatible = bool(comparison['compatible'])
    warnings = []
    if not compatible:
        warnings.append(_WARNING_INCOMPATIBLE)
    for notice in variant_warnings + reference_warnings:
        if notice not in warnings:
            warnings.append(notice)
    return {
        'job_id': job_id,
        'status': 'completed',
        'comparison': {
            'compatible': compatible,
            'basis': _BASIS_COMPATIBLE if compatible else _BASIS_INCOMPATIBLE,
            'parameter_differences': _safe(comparison['parameter_differences']),
            'metadata_differences': _safe(comparison['metadata_differences']),
            'condition_differences': _safe(comparison['comparison_differences']),
            'warnings': _safe([] if compatible else [_WARNING_INCOMPATIBLE]),
        },
        'runs': {
            'reference': _card(reference_projection, reference_examples, reference_warnings, reference_monthly),
            'variant': _card(variant_projection, variant_examples, variant_warnings, variant_monthly),
        },
        'warnings': _safe(warnings),
        'integrity': {'variant_run_id': run_id, 'reference_run_id': parent_id},
    }