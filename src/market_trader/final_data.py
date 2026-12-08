"""Additive AP8C final-year cohort; no source is opened on import."""
import hashlib
import os
import re
import stat
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from datetime import UTC, datetime, time, timedelta
from decimal import Context, Decimal, MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, localcontext
from zoneinfo import ZoneInfo

from market_trader._dataset_codec import encode, json_bytes
from market_trader.calendars import SessionCalendar, validate_calendar
from market_trader.data import validate_candles
from market_trader.normalization import NormalizedDataset
from market_trader.storage import _validate_dataset as validate_normalized_dataset
from market_trader.training_data import FEATURE_NAMES, TrainingExample, candle_features

PROTOCOL = 'ap8c-frozen-final-2025-v1'
START = datetime(2025, 1, 1, tzinfo=UTC)
END = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class FinalCohort:
    data: NormalizedDataset
    rows: tuple[TrainingExample, ...]
    source_sha256: str
    audit: dict
    _windows: MappingProxyType = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sha_token(self.source_sha256)
        _validate_dataset(self.data)
        if type(self.rows) is not tuple or not 1 <= len(self.rows) <= 50000:
            raise ValueError('final rows must be a nonempty bounded tuple')
        for row in self.rows:
            if not isinstance(row, TrainingExample):
                raise ValueError('final rows require TrainingExample values')
            if (type(row.features) is not tuple or len(row.features) != 4
                    or any(type(value) is not Decimal or not value.is_finite()
                           for value in (*row.features, row.target_return))):
                raise ValueError('final rows require four finite Decimal features and a finite Decimal target')
            if any(not isinstance(at, datetime) or at.utcoffset() != timedelta(0)
                   for at in (row.decision_at, row.entry_at, row.exit_at, row.target_available_at)):
                raise ValueError('final row timestamps must be explicit UTC')
        if self.rows != _build_rows(self.data):
            raise ValueError('final rows do not match exact source-backed cohort')
        if not isinstance(self.audit, dict):
            raise ValueError('final audit must be a dictionary')
        object.__setattr__(self, 'audit', deepcopy(self.audit))
        indices = {c.close_time: i for i, c in enumerate(self.data.candles)}
        object.__setattr__(self, '_windows', MappingProxyType({
            id(row): self.data.candles[indices[row.decision_at] - 7:indices[row.decision_at] + 1]
            for row in self.rows
        }))

    def snapshot(self) -> dict:
        """Bind every row field; exclusions count all candle decisions not admitted."""
        return {
            'protocol': PROTOCOL, 'source_sha256': self.source_sha256,
            'dataset_id': self.data.dataset_id, 'feature_names': list(FEATURE_NAMES),
            'row_count': len(self.rows),
            'row_digest': 'sha256:' + hashlib.sha256(json_bytes(
                [asdict(row) for row in self.rows], default=encode)).hexdigest(),
            'first_decision_at': self.rows[0].decision_at.isoformat(),
            'last_decision_at': self.rows[-1].decision_at.isoformat(),
            'last_target_available_at': max(r.target_available_at for r in self.rows).isoformat(),
            'excluded_boundary_rows': len(self.data.candles) - len(self.rows),
        }

    def window(self, row):
        """Return only a row owned by this exact immutable cohort instance."""
        try:
            return self._windows[id(row)]
        except KeyError:
            raise ValueError('row must be a member of this final cohort') from None


def _validate_dataset(data: NormalizedDataset) -> None:
    if not isinstance(data, NormalizedDataset):
        raise ValueError('final data must be a NormalizedDataset')
    if type(data.candles) is not tuple or not 1 <= len(data.candles) <= 50000:
        raise ValueError('final candles must be a nonempty bounded tuple')
    if data.instrument != 'deuidxeur' or data.interval != timedelta(minutes=15):
        raise ValueError('final instrument/interval mismatch')
    calendar = data.config.calendar
    if not isinstance(calendar, SessionCalendar):
        raise ValueError('final data requires a SessionCalendar')
    if type(calendar.sessions) is not tuple or not 1 <= len(calendar.sessions) <= 366:
        raise ValueError('final sessions must be a nonempty bounded tuple')
    validate_calendar(calendar)
    if calendar.coverage_start != START or calendar.coverage_end != END:
        raise ValueError('final coverage must be exactly 2025 UTC')
    if data.request is not None and (
        data.request.start_time != START or data.request.end_time != END
        or data.request.instrument != data.instrument or data.request.interval != data.interval
    ):
        raise ValueError('final request must match 2025 coverage')
    berlin = ZoneInfo('Europe/Berlin')
    for session in calendar.sessions:
        local = session.open_time.astimezone(berlin)
        expected_open = datetime.combine(local.date(), time(9), berlin).astimezone(UTC)
        expected_close = datetime.combine(local.date(), time(17, 30), berlin).astimezone(UTC)
        if local.weekday() >= 5 or session.open_time != expected_open or session.close_time != expected_close:
            raise ValueError('final sessions must be complete weekday research days')
    validate_candles(data.candles)
    if data.quality.gaps:
        raise ValueError('final data cannot have active gaps')
    expected_starts = tuple(s.open_time + i * data.interval for s in calendar.sessions for i in range(34))
    if tuple(c.open_time for c in data.candles) != expected_starts:
        raise ValueError('final candles must exactly cover ordered complete sessions')
    for candle in data.candles:
        if candle.instrument != data.instrument or candle.interval != data.interval:
            raise ValueError('final candle series mismatch')
        if any(not isinstance(value, Decimal) or not value.is_finite() or value <= 0
               for value in (candle.open, candle.high, candle.low, candle.close)):
            raise ValueError('final prices must be positive finite Decimals')
        if any(at.utcoffset() != timedelta(0) for at in (candle.open_time, candle.close_time, candle.available_at)):
            raise ValueError('final timestamps must be explicit UTC')
        if not START <= candle.open_time < candle.close_time <= candle.available_at < END:
            raise ValueError('final candle availability must be strictly inside 2025')
    validate_normalized_dataset(data)


def _sha_token(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r'sha256:[0-9a-f]{64}', value) is None:
        raise ValueError('expected canonical sha256:<64 lowercase hex>')


def cohort_from_dataset(data, *, source_sha256, audit=None) -> FinalCohort:
    """Build all eligible rows without requiring artificial train/validation splits."""
    _sha_token(source_sha256)
    _validate_dataset(data)
    return FinalCohort(data, _build_rows(data), source_sha256, {} if audit is None else audit)


def _build_rows(data: NormalizedDataset) -> tuple[TrainingExample, ...]:
    rows = []
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN, Emin=MIN_EMIN, Emax=MAX_EMAX)):
        for index in range(len(data.candles) - 10):
            window = data.candles[index:index + 11]
            history, future = window[:8], window[8:]
            session = data.config.calendar.session_at(history[0].open_time)
            if session is None or future[-1].close_time > session.close_time:
                continue
            decision_at = history[-1].close_time
            target_available_at = max(c.available_at for c in future)
            if any(c.available_at > decision_at for c in history):
                continue
            if not START <= decision_at < target_available_at < END or target_available_at > session.close_time:
                continue
            # The engine dispatches EXIT at future[1].close, then fills at
            # future[2].open. Its eight-bar gate covers window[2:10], not the
            # target candle itself. An unavailable bar would defer that EXIT.
            exit_at = future[2].open_time
            if any(c.available_at > exit_at for c in window[2:10]):
                raise ValueError('scheduled exit dispatch window must be fully available')
            rows.append(TrainingExample(
                decision_at=decision_at, entry_at=future[0].open_time,
                exit_at=future[2].open_time,
                target_available_at=target_available_at,
                features=candle_features(history),
                target_return=(future[2].open - future[0].open) / future[0].open,
            ))
    return tuple(rows)


def _file_signature(info) -> tuple:
    """Exclude read-updated atime but bind identity, permissions and write clocks."""
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid,
            info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def import_final_source(path, *, expected_sha256, expected_size) -> FinalCohort:
    """Import only when explicitly called; the external frozen gate is caller-owned."""
    from market_trader.dukascopy_import import import_dukascopy_reference

    _sha_token(expected_sha256)
    if type(expected_size) is not int or not 1 <= expected_size <= 32 * 1024 * 1024:
        raise ValueError('expected_size must be a positive bounded integer (32 MiB maximum)')
    path = Path(path).absolute()
    try:
        if path.resolve(strict=True) != path:
            raise ValueError('source path must be canonical without symlinks')
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_uid != os.getuid():
                raise ValueError('source must be an owner-regular nofollow file')
            if before.st_size != expected_size:
                raise ValueError('source size mismatch')
            digest = hashlib.sha256()
            total = 0
            while chunk := os.read(fd, 1024 * 1024):
                total += len(chunk)
                if total > expected_size:
                    raise ValueError('source size changed during fingerprint')
                digest.update(chunk)
            if total != expected_size or 'sha256:' + digest.hexdigest() != expected_sha256:
                raise ValueError('source sha256/size mismatch')
            imported = import_dukascopy_reference(Path(f'/proc/self/fd/{fd}'), instrument='deuidxeur',
                                                  start=START, end=END, expected_sha256=expected_sha256)
            if imported.source.sha256 != expected_sha256 or imported.source.size_bytes != expected_size:
                raise ValueError('import fingerprint mismatch')
            os.lseek(fd, 0, os.SEEK_SET)
            after_digest = hashlib.sha256()
            after_size = 0
            while chunk := os.read(fd, 1024 * 1024):
                after_size += len(chunk)
                if after_size > expected_size:
                    raise ValueError('source changed after import')
                after_digest.update(chunk)
            if (after_size != expected_size or 'sha256:' + after_digest.hexdigest() != expected_sha256
                    or _file_signature(os.fstat(fd)) != _file_signature(before)
                    or _file_signature(path.stat(follow_symlinks=False)) != _file_signature(before)
                    or path.resolve(strict=True) != path):
                raise ValueError('source changed during import')
        finally:
            os.close(fd)
    except OSError as error:
        raise ValueError('cannot securely open final source') from error
    return cohort_from_dataset(imported.dataset, source_sha256=imported.source.sha256,
                               audit=imported.audit)
