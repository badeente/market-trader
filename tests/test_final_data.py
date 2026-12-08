"""AP8C boundaries exercised only with generated synthetic candles/CSVs."""
from dataclasses import asdict, replace
from datetime import UTC, datetime, time, timedelta
from decimal import Context, Decimal, localcontext
import hashlib
from zoneinfo import ZoneInfo

import pytest

from market_trader._dataset_codec import encode, json_bytes
from market_trader.calendars import SessionCalendar, TradingSession
from market_trader.coverage import DatasetRequest
from market_trader.domain import Candle
from market_trader.normalization import NormalizationConfig, normalize_candles
from market_trader.training_data import FEATURE_NAMES, candle_features

START = datetime(2025, 1, 1, tzinfo=UTC)
END = datetime(2026, 1, 1, tzinfo=UTC)
INTERVAL = timedelta(minutes=15)
SHA = 'sha256:' + 'a' * 64


def synthetic_dataset(days=('2025-01-02',)):
    sessions, candles = [], []
    for day in days:
        date = datetime.fromisoformat(day).date()
        opened = datetime.combine(date, time(9), ZoneInfo('Europe/Berlin')).astimezone(UTC)
        sessions.append(TradingSession(opened, opened + 34 * INTERVAL))
        for i in range(34):
            at = opened + i * INTERVAL
            price = Decimal('101.123') + Decimal(i) / Decimal(7)
            candles.append(Candle('deuidxeur', INTERVAL, at, at + INTERVAL, at + INTERVAL,
                                  price, price + 2, price - 2, price + 1, Decimal(1)))
    calendar = SessionCalendar('synthetic complete research days', START, END, tuple(sessions))
    return normalize_candles(tuple(candles), config=NormalizationConfig(calendar, 'reject'),
                             requests=(DatasetRequest('deuidxeur', INTERVAL, START, END),)).datasets[0]


def test_cohort_uses_exact_eight_history_three_future_open_target():
    from market_trader.final_data import cohort_from_dataset
    data = synthetic_dataset()
    cohort = cohort_from_dataset(data, source_sha256=SHA)
    assert len(cohort.rows) == 24
    first, last = cohort.rows[0], cohort.rows[-1]
    assert cohort.window(first) == data.candles[:8]
    assert first.decision_at == first.entry_at == data.candles[8].open_time
    assert first.exit_at == data.candles[10].open_time
    assert first.target_available_at == data.candles[10].available_at
    assert first.features == candle_features(data.candles[:8])
    with localcontext(Context(prec=28)):
        assert first.target_return == (data.candles[10].open - data.candles[8].open) / data.candles[8].open
    assert last.target_available_at == data.candles[-1].available_at
    assert cohort.source_sha256 == SHA


def test_dst_days_never_share_history_or_future():
    from market_trader.final_data import cohort_from_dataset
    data = synthetic_dataset(('2025-03-28', '2025-03-31', '2025-10-24', '2025-10-27'))
    cohort = cohort_from_dataset(data, source_sha256=SHA)
    assert len(cohort.rows) == 96
    assert [s.open_time.hour for s in data.config.calendar.sessions] == [8, 7, 7, 8]
    for row in cohort.rows:
        history = cohort.window(row)
        session = data.config.calendar.session_at(history[0].open_time)
        assert len(history) == 8
        assert session.open_time <= row.decision_at < row.exit_at < row.target_available_at <= session.close_time
        assert history[-1].close_time - history[0].open_time == 8 * INTERVAL
        assert all(c.available_at <= row.decision_at for c in history)


@pytest.mark.parametrize('defect', [
    'empty', 'list', 'oversize', 'instrument', 'interval', 'coverage', 'continuous',
    'partial', 'missing', 'descending', 'wrong_session', 'weekend', 'price', 'nan',
    'non_decimal', 'naive', 'non_utc', 'late_year', 'id', 'gaps', 'short_request',
])
def test_cohort_rejects_untrusted_dataset_contract(defect):
    from market_trader.final_data import cohort_from_dataset
    data = synthetic_dataset()
    candles = data.candles
    if defect == 'empty':
        data = replace(data, candles=())
    elif defect == 'list':
        data = replace(data, candles=list(candles))
    elif defect == 'oversize':
        data = replace(data, candles=candles * 1471)
    elif defect in ('instrument', 'interval', 'id'):
        data = replace(data, **{dict(id='dataset_id').get(defect, defect):
                               dict(instrument='other', interval=timedelta(minutes=30), id=SHA)[defect]})
    elif defect == 'coverage':
        data = replace(data, config=replace(data.config, calendar=replace(data.config.calendar, coverage_start=START + INTERVAL)))
    elif defect == 'continuous':
        data = replace(data, config=NormalizationConfig('continuous', 'reject'))
    elif defect in ('partial', 'wrong_session'):
        calendar = data.config.calendar
        session = calendar.sessions[0]
        if defect == 'partial':
            session = replace(session, close_time=session.close_time - INTERVAL)
            candles = candles[:-1]
        else:
            session = replace(session, open_time=session.open_time + INTERVAL,
                              close_time=session.close_time + INTERVAL)
            candles = tuple(replace(c, open_time=c.open_time + INTERVAL,
                                    close_time=c.close_time + INTERVAL, available_at=c.available_at + INTERVAL) for c in candles)
        calendar = replace(calendar, sessions=(session,))
        data = normalize_candles(candles, config=NormalizationConfig(calendar, 'reject'), requests=(data.request,)).datasets[0]
    elif defect == 'weekend':
        data = synthetic_dataset(('2025-01-04',))
    elif defect == 'missing':
        data = replace(data, candles=candles[:12] + candles[13:])
    elif defect == 'descending':
        data = replace(data, candles=tuple(reversed(candles)))
    elif defect in ('price', 'nan', 'non_decimal'):
        value = {'price': Decimal(0), 'nan': Decimal('NaN'), 'non_decimal': 1}[defect]
        data = replace(data, candles=(replace(candles[0], low=value),) + candles[1:])
    elif defect in ('naive', 'non_utc'):
        at = candles[0].available_at.replace(tzinfo=None) if defect == 'naive' else candles[0].available_at.astimezone(ZoneInfo('Europe/Berlin'))
        data = replace(data, candles=(replace(candles[0], available_at=at),) + candles[1:])
    elif defect == 'late_year':
        data = replace(data, candles=candles[:-1] + (replace(candles[-1], available_at=END),))
    elif defect == 'gaps':
        data = replace(data, quality=replace(data.quality, gaps=('forged gap',)))
    elif defect == 'short_request':
        data = replace(data, request=replace(data.request, end_time=END - INTERVAL))
    with pytest.raises(ValueError):
        cohort_from_dataset(data, source_sha256=SHA)


@pytest.mark.parametrize('sha', [None, '', 'a' * 64, 'sha256:' + 'A' * 64, True])
def test_cohort_requires_canonical_source_token(sha):
    from market_trader.final_data import cohort_from_dataset
    with pytest.raises(ValueError, match='sha256'):
        cohort_from_dataset(synthetic_dataset(), source_sha256=sha)


def test_delayed_availability_excludes_noncausal_history_and_late_targets():
    from market_trader.final_data import cohort_from_dataset
    data = synthetic_dataset(('2025-12-31',))
    candles = list(data.candles)
    candles[0] = replace(candles[0], available_at=candles[8].close_time)
    candles[-1] = replace(candles[-1], available_at=END - timedelta(microseconds=1))
    data = normalize_candles(tuple(candles), config=data.config, requests=(data.request,)).datasets[0]
    cohort = cohort_from_dataset(data, source_sha256=SHA)
    assert len(cohort.rows) == 22
    assert cohort.rows[0].decision_at == candles[8].close_time
    assert cohort.rows[-1].target_available_at == candles[-2].available_at
    assert all(row.target_available_at <= data.config.calendar.sessions[0].close_time for row in cohort.rows)


def test_delayed_exit_dispatch_window_rejects_entire_cohort():
    from market_trader.backtesting import ExecutionProfile, run_backtest
    from market_trader.final_data import cohort_from_dataset
    from market_trader.robustness_analysis import _frozen_strategy
    data = synthetic_dataset()
    candles = list(data.candles)
    candles[9] = replace(candles[9], available_at=candles[10].close_time)
    data = normalize_candles(tuple(candles), config=data.config, requests=(data.request,)).datasets[0]
    entry_at, exit_at = candles[8].open_time, candles[10].open_time
    assert entry_at == datetime(2025, 1, 2, 10, tzinfo=UTC)
    assert exit_at == datetime(2025, 1, 2, 10, 30, tzinfo=UTC)
    # The unchanged engine dispatches at candle9.close with candles[2:10],
    # not candle10.close or a window including the target candle10.
    dispatch = data.candles[2:10]
    assert len(dispatch) == 8 and dispatch[-1].close_time == exit_at
    assert any(c.available_at > exit_at for c in dispatch)
    result = run_backtest(data, _frozen_strategy(data, {entry_at: .01}), lookback=8,
                          profile=ExecutionProfile(initial_capital=Decimal(100000)))
    assert len(result.trades) == 1
    assert result.trades[0].entry.candle_open_time == entry_at
    assert result.trades[0].exit.candle_open_time == candles[11].open_time
    assert result.trades[0].exit.candle_open_time - entry_at == timedelta(minutes=45)
    # Do not silently drop the eligible entry or change its fixed holding period.
    with pytest.raises(ValueError, match='scheduled exit.*available'):
        cohort_from_dataset(data, source_sha256=SHA)


@pytest.mark.parametrize('delayed_indices', [(8,), (8, 10)])
def test_delayed_but_available_exit_windows_retain_causal_rows(delayed_indices):
    from market_trader.final_data import cohort_from_dataset
    data = synthetic_dataset()
    candles = list(data.candles)
    for index in delayed_indices:
        candles[index] = replace(candles[index], available_at=candles[index + 1].close_time)
    data = normalize_candles(tuple(candles), config=data.config, requests=(data.request,)).datasets[0]
    cohort = cohort_from_dataset(data, source_sha256=SHA)
    assert len(cohort.rows) == 24 - len(delayed_indices)
    first = cohort.rows[0]
    assert first.entry_at == candles[8].open_time
    assert first.exit_at == candles[10].open_time
    assert first.target_available_at == max(c.available_at for c in candles[8:11])
    if 10 in delayed_indices:
        assert first.target_available_at > candles[10].close_time  # delayed label remains valid
    for row in cohort.rows:
        exit_index = next(i for i, c in enumerate(candles) if c.open_time == row.exit_at)
        dispatch = candles[exit_index - 8:exit_index]
        assert len(dispatch) == 8
        assert all(c.available_at <= row.exit_at for c in dispatch)
    assert candles[8].available_at == first.exit_at  # equality is causal


def test_snapshot_binds_every_row_and_boundary_exclusions():
    from market_trader.final_data import PROTOCOL, cohort_from_dataset
    data = synthetic_dataset(('2025-01-02', '2025-12-31'))
    audit = {'excluded_boundary_rows': -999, 'dates': ['synthetic']}
    cohort = cohort_from_dataset(data, source_sha256=SHA, audit=audit)
    snapshot = cohort.snapshot()
    assert snapshot == {
        'protocol': PROTOCOL, 'source_sha256': SHA, 'dataset_id': data.dataset_id,
        'feature_names': list(FEATURE_NAMES), 'row_count': 48,
        'row_digest': 'sha256:' + hashlib.sha256(json_bytes([asdict(r) for r in cohort.rows], default=encode)).hexdigest(),
        'first_decision_at': cohort.rows[0].decision_at.isoformat(),
        'last_decision_at': cohort.rows[-1].decision_at.isoformat(),
        'last_target_available_at': max(r.target_available_at for r in cohort.rows).isoformat(),
        'excluded_boundary_rows': 20,
    }
    import json
    assert json.loads(json.dumps(snapshot)) == snapshot
    audit['dates'].append('external mutation')
    assert cohort.audit['dates'] == ['synthetic']
    snapshot['feature_names'].clear()
    assert cohort.snapshot()['feature_names'] == list(FEATURE_NAMES)


@pytest.mark.parametrize('change', ['features', 'target_return', 'entry_at', 'exit_at', 'target_available_at', 'clone', 'foreign'])
def test_window_rejects_nonmember_or_stale_row(change):
    from market_trader.final_data import cohort_from_dataset
    cohort = cohort_from_dataset(synthetic_dataset(), source_sha256=SHA)
    row = cohort.rows[0]
    if change == 'features':
        stale = replace(row, features=(Decimal(9),) * 4)
    elif change == 'target_return':
        stale = replace(row, target_return=Decimal(9))
    elif change == 'clone':
        stale = replace(row)
    elif change == 'foreign':
        stale = cohort_from_dataset(synthetic_dataset(), source_sha256=SHA).rows[0]
    else:
        stale = replace(row, **{change: getattr(row, change) + INTERVAL})
    with pytest.raises(ValueError, match='member'):
        cohort.window(stale)


@pytest.mark.parametrize('defect', ['empty', 'list', 'oversize', 'target', 'omitted', 'reordered', 'duplicate', 'source', 'data', 'audit'])
def test_direct_cohort_construction_cannot_bypass_binding(defect):
    from market_trader.final_data import cohort_from_dataset
    cohort = cohort_from_dataset(synthetic_dataset(), source_sha256=SHA)
    changes = {
        'empty': {'rows': ()}, 'list': {'rows': list(cohort.rows)},
        'oversize': {'rows': cohort.rows * 2084},
        'target': {'rows': (replace(cohort.rows[0], target_return=Decimal(0)),) + cohort.rows[1:]},
        'omitted': {'rows': cohort.rows[1:]}, 'reordered': {'rows': tuple(reversed(cohort.rows))},
        'duplicate': {'rows': cohort.rows + (cohort.rows[0],)},
        'source': {'source_sha256': 'wrong'},
        'data': {'data': replace(cohort.data, dataset_id=SHA)}, 'audit': {'audit': []},
    }
    with pytest.raises(ValueError):
        replace(cohort, **changes[defect])


def generated_csv(tmp_path):
    final = synthetic_dataset().candles
    partial = tuple(replace(c, open_time=c.open_time + timedelta(days=1)) for c in final[:-1])
    old = tuple(replace(c, open_time=c.open_time.replace(year=2024)) for c in final)
    future = tuple(replace(c, open_time=c.open_time.replace(year=2026)) for c in final)
    rows = old + final + partial + future
    text = 'timestamp,open,high,low,close,volume\n' + ''.join(
        f'{c.open_time.isoformat()},{c.open},{c.high},{c.low},{c.close},{c.volume}\n' for c in rows)
    path = tmp_path / 'generated.csv'
    payload = text.encode()
    path.write_bytes(payload)
    return path, 'sha256:' + hashlib.sha256(payload).hexdigest(), len(payload)


def test_import_wrapper_preserves_complete_day_filter_and_crops_before_cohort(tmp_path):
    from market_trader.final_data import import_final_source
    path, sha, size = generated_csv(tmp_path)
    cohort = import_final_source(path, expected_sha256=sha, expected_size=size)
    assert len(cohort.rows) == 24
    assert cohort.source_sha256 == sha
    assert cohort.data.config.calendar.coverage_start == START
    assert cohort.data.config.calendar.coverage_end == END
    assert all(START <= c.open_time < c.available_at < END for c in cohort.data.candles)
    assert cohort.audit['raw_rows'] == 135
    assert cohort.audit['outside_requested_range_rows'] == 68
    assert cohort.audit['excluded_partial_session_rows'] == 33
    assert cohort.audit['admitted_rows'] == 34
    assert any(d['date'] == '2025-01-03' and d['status'] == 'partial_session' for d in cohort.audit['dates'])
    assert any(d['status'] == 'no_rows_in_window' for d in cohort.audit['dates'])


@pytest.mark.parametrize('defect', ['size', 'bool_size', 'negative_size', 'unbounded_size', 'none_hash', 'bare_hash',
                                   'symlink', 'parent_symlink', 'noncanonical', 'directory', 'fifo', 'owner'])
def test_source_rejected_before_parser_for_untrusted_metadata_or_path(tmp_path, monkeypatch, defect):
    import os
    import market_trader.dukascopy_import as importer
    from market_trader.final_data import import_final_source
    path, sha, size = generated_csv(tmp_path)
    if defect == 'size':
        size += 1
    elif defect == 'bool_size':
        size = True
    elif defect == 'negative_size':
        size = -1
    elif defect == 'unbounded_size':
        size = 2 ** 40
    elif defect == 'none_hash':
        sha = None
    elif defect == 'bare_hash':
        sha = sha.removeprefix('sha256:')
    elif defect == 'symlink':
        link = tmp_path / 'link.csv'
        link.symlink_to(path)
        path = link
    elif defect == 'parent_symlink':
        link = tmp_path / 'linked'
        link.symlink_to(tmp_path, target_is_directory=True)
        path = link / path.name
    elif defect == 'noncanonical':
        folder = tmp_path / 'child'
        folder.mkdir()
        path = folder / '..' / path.name
    elif defect == 'directory':
        path = tmp_path
    elif defect == 'fifo':
        path = tmp_path / 'pipe'
        os.mkfifo(path)
    elif defect == 'owner':
        uid = os.getuid()
        monkeypatch.setattr(os, 'getuid', lambda: uid + 1)
    def forbidden(*args, **kwargs):
        raise AssertionError('unsafe source reached parser')
    monkeypatch.setattr(importer, 'import_dukascopy_reference', forbidden)
    with pytest.raises(ValueError):
        import_final_source(path, expected_sha256=sha, expected_size=size)


def test_source_hash_mismatch_fails_before_csv_parse(tmp_path, monkeypatch):
    import market_trader.dukascopy_import as importer
    from market_trader.final_data import import_final_source
    path, _, size = generated_csv(tmp_path)
    def forbidden(*args, **kwargs):
        raise AssertionError('hash mismatch reached CSV parsing')
    monkeypatch.setattr(importer, 'import_dukascopy_reference', forbidden)
    with pytest.raises(ValueError, match='sha256'):
        import_final_source(path, expected_sha256=SHA, expected_size=size)


@pytest.mark.parametrize('mutation', ['bytes', 'replacement', 'symlink', 'metadata', 'import_fingerprint'])
def test_source_snapshot_is_rechecked_after_import(tmp_path, monkeypatch, mutation):
    import os
    import market_trader.dukascopy_import as importer
    from market_trader.final_data import import_final_source
    path, sha, size = generated_csv(tmp_path)
    original = importer.import_dukascopy_reference
    payload = path.read_bytes()
    def changing(*args, **kwargs):
        imported = original(*args, **kwargs)
        if mutation == 'bytes':
            path.write_bytes(payload.replace(b'101.123', b'201.123', 1))
        elif mutation == 'replacement':
            path.unlink()
            path.write_bytes(payload)
        elif mutation == 'symlink':
            other = tmp_path / 'other.csv'
            other.write_bytes(payload)
            path.unlink()
            path.symlink_to(other)
        elif mutation == 'metadata':
            before = path.stat()
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
        else:
            imported = replace(imported, source=replace(imported.source, sha256=SHA))
        return imported
    monkeypatch.setattr(importer, 'import_dukascopy_reference', changing)
    with pytest.raises(ValueError, match='changed|fingerprint'):
        import_final_source(path, expected_sha256=sha, expected_size=size)


@pytest.mark.parametrize('defect', ['target_bool', 'feature_int', 'nonutc', 'nan', 'not_row'])
def test_cohort_rows_require_exact_finite_decimal_and_utc_schema(defect):
    from market_trader.final_data import cohort_from_dataset
    data = synthetic_dataset()
    candles = tuple(replace(c, open=Decimal(100), high=Decimal(101), low=Decimal(99), close=Decimal(100)) for c in data.candles)
    data = normalize_candles(candles, config=data.config, requests=(data.request,)).datasets[0]
    cohort = cohort_from_dataset(data, source_sha256=SHA)
    row = cohort.rows[0]
    bad = {
        'target_bool': replace(row, target_return=False),
        'feature_int': replace(row, features=(0,) + row.features[1:]),
        'nonutc': replace(row, decision_at=row.decision_at.astimezone(ZoneInfo('Europe/Berlin'))),
        'nan': replace(row, target_return=Decimal('NaN')),
        'not_row': None,
    }[defect]
    with pytest.raises(ValueError):
        replace(cohort, rows=(bad,) + cohort.rows[1:])


@pytest.mark.parametrize('quality_change', [
    {'output_count': 99}, {'input_count': 99}, {'expected_count': 99},
    {'source_rows': (1,) * 34}, {'was_reordered': True},
])
def test_cohort_rejects_stale_normalization_quality(quality_change):
    from market_trader.final_data import cohort_from_dataset
    data = synthetic_dataset()
    data = replace(data, quality=replace(data.quality, **quality_change))
    with pytest.raises(ValueError):
        cohort_from_dataset(data, source_sha256=SHA)
