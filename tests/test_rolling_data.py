"""AP8B synthetic-only rolling cohort tests: no real sources or fits."""
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256

import pytest

from market_trader._dataset_codec import encode, json_bytes
from market_trader.calendars import SessionCalendar, TradingSession
from market_trader.domain import Candle
from market_trader.image_training_data import ImageCohort
from market_trader.normalization import NormalizationConfig, normalize_candles
from market_trader.training_data import TrainingConfig, build_open_training_data


def api():
    from market_trader import rolling_data
    return rolling_data


def stamp(s):
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


def source():
    starts = tuple(stamp(s) for s in ('2022-06-01T07:00', '2022-12-30T08:00',
        '2023-06-01T07:00', '2024-06-03T07:00', '2024-06-28T07:00', '2024-07-02T07:00'))
    step = timedelta(minutes=15)
    sessions = tuple(TradingSession(s, s+20*step) for s in starts)
    calendar = SessionCalendar('rolling synthetic', starts[0], sessions[-1].close_time, sessions)
    bars = tuple(Candle('deuidxeur', step, s+i*step, s+(i+1)*step, s+(i+1)*step,
        Decimal(100+i), Decimal(104+i), Decimal(98+i), Decimal(101+i), Decimal(1))
        for s in starts for i in range(20))
    # Delayed target candles straddle cuts without out-of-session market data.
    delays = {starts[1]: stamp('2023-01-01'), starts[4]: stamp('2024-07-01')}
    bars = tuple(replace(c, available_at=delays[s]) if s in delays and i >= 18 else c
                 for (s, i), c in zip(((s, i) for s in starts for i in range(20)), bars))
    data = normalize_candles(bars, config=NormalizationConfig(calendar)).datasets[0]
    config = TrainingConfig(8, 2, stamp('2024-01-01'), stamp('2025-01-01'))
    training = build_open_training_data(data, config, include_test=False)
    return ImageCohort(data, training, 'sha256:'+'a'*64, 'sha256:'+'b'*64)


def test_exact_window_specs_are_fresh_and_strict():
    for name, dates in [('A', ('2021-01-01','2023-01-01','2024-01-01','2024-07-01')),
                        ('B', ('2021-01-01','2024-01-01','2024-07-01','2025-01-01'))]:
        expected = dict(zip(('train_start','selection_start','score_start','score_end'),
                            (d+'T00:00:00+00:00' for d in dates)))
        assert api().window_spec(name) == {'name':name, **expected}
        api().window_spec(name)['name'] = 'changed'
        assert api().window_spec(name)['name'] == name
    assert api().PROTOCOL == 'ap8b-rolling-development-v1'
    for bad in (True, False, None, 'a', ' A', 'C', 1, {}, []):
        with pytest.raises(ValueError): api().window_spec(bad)


@pytest.mark.parametrize('name', ['A', 'B'])
def test_partition_uses_decision_and_strict_target_availability_without_relabeling(name):
    original = source()
    before = original.training
    cohort = api().partition_cohort(original, name)
    cuts = [datetime.fromisoformat(cohort.spec[k]) for k in
            ('train_start','selection_start','score_start','score_end')]
    rows = (*before.train, *before.validation, *before.test)
    excluded = 0
    for split, low, high in zip(('train','selection','score'), cuts, cuts[1:]):
        expected = tuple(r for r in rows if low <= r.decision_at < high and r.target_available_at < high)
        assert getattr(cohort, split) == expected
        assert expected
        excluded += sum(low <= r.decision_at < high and r.target_available_at >= high for r in rows)
    assert cohort.excluded_boundary_rows == excluded
    assert excluded > 0
    assert cohort.source is original and original.training is before
    assert cohort.spec == api().window_spec(name)
    assert api().partition_cohort(original, name) == cohort


@pytest.mark.parametrize('fault', ['duplicate', 'unsorted', 'feature_bool', 'feature_float',
    'feature_nan', 'feature_length', 'target_nan', 'target_bool', 'naive', 'entry', 'exit',
    'availability', 'finite_feature_forgery', 'finite_target_forgery', 'deleted', 'test',
    'config', 'feature_names', 'no_score', 'dataset_id', 'candle_2025', 'too_many'])
def test_rejects_unverified_or_incoherent_source_before_partition(fault):
    original = source()
    training = original.training
    row = training.train[0]
    if fault == 'duplicate': training = replace(training, train=(row, *training.train))
    elif fault == 'unsorted': training = replace(training, train=training.train[::-1])
    elif fault.startswith('feature_') and fault != 'feature_names':
        values = {'feature_bool':True, 'feature_float':0.0, 'feature_nan':Decimal('NaN')}
        row = replace(row, features=() if fault == 'feature_length' else (values[fault], *row.features[1:]))
    elif fault == 'target_nan': row = replace(row, target_return=Decimal('NaN'))
    elif fault == 'target_bool': row = replace(row, target_return=True)
    elif fault == 'naive': row = replace(row, decision_at=row.decision_at.replace(tzinfo=None))
    elif fault == 'entry': row = replace(row, entry_at=row.decision_at-timedelta(minutes=15))
    elif fault == 'exit': row = replace(row, exit_at=row.entry_at)
    elif fault == 'availability': row = replace(row, target_available_at=row.exit_at)
    elif fault == 'finite_feature_forgery': row = replace(row, features=(Decimal('0.987'), *row.features[1:]))
    elif fault == 'finite_target_forgery': row = replace(row, target_return=Decimal('0.987'))
    elif fault == 'deleted': training = replace(training, train=training.train[1:])
    elif fault == 'test': training = replace(training, test=(training.validation[-1],))
    elif fault == 'config': training = replace(training, config=replace(training.config, lookback_bars=7))
    elif fault == 'feature_names': training = replace(training, feature_names=('bad',)*4)
    elif fault == 'no_score':
        training = replace(training, validation=tuple(r for r in training.validation if r.decision_at.year == 2023))
    elif fault == 'dataset_id': original = replace(original, data=replace(original.data, dataset_id='sha256:'+'c'*64))
    elif fault == 'candle_2025':
        last = original.data.candles[-1]
        last = replace(last, available_at=stamp('2025-01-01'))
        original = replace(original, data=replace(original.data, candles=(*original.data.candles[:-1], last)))
    elif fault == 'too_many': training = replace(training, train=(row,)*50001)
    if row is not original.training.train[0]: training = replace(training, train=(row, *training.train[1:]))
    original = replace(original, training=training)
    with pytest.raises(ValueError): api().partition_cohort(original, 'B')


@pytest.mark.parametrize('name,year,month', [('A', 2022, None), ('A', 2023, None),
    ('A', 2024, 6), ('B', 2024, 6), ('B', 2024, 7)])
def test_each_partition_must_be_nonempty_even_for_otherwise_coherent_source(name, year, month):
    original = source()
    bars = tuple(c for c in original.data.candles if not
                 (c.open_time.year == year and (month is None or c.open_time.month == month)))
    calendar = original.data.config.calendar
    calendar = replace(calendar, sessions=tuple(s for s in calendar.sessions
        if not (s.open_time.year == year and (month is None or s.open_time.month == month))))
    data = normalize_candles(bars, config=replace(original.data.config, calendar=calendar)).datasets[0]
    training = build_open_training_data(data, original.training.config, include_test=False)
    original = replace(original, data=data, training=training)
    with pytest.raises(ValueError, match='empty'):
        api().partition_cohort(original, name)


def test_snapshot_binds_exact_rows_source_metadata_and_deterministic_identity():
    original = source()
    cohort = api().partition_cohort(original, 'A')
    document = cohort.snapshot()
    assert set(document) == {'protocol', 'window', 'spec', 'dataset_id', 'dataset_artifact_id',
        'training_data_id', 'source_config', 'partitions', 'excluded_boundary_rows', 'identity'}
    assert document['protocol'] == api().PROTOCOL
    assert document['window'] == 'A' and document['spec'] == api().window_spec('A')
    assert document['dataset_id'] == original.data.dataset_id
    assert document['dataset_artifact_id'] == original.dataset_artifact_id
    assert document['training_data_id'] == original.training_data_id
    assert document['source_config'] == encode(original.training.config)
    assert document['excluded_boundary_rows'] == cohort.excluded_boundary_rows
    for split in ('train','selection','score'):
        rows = getattr(cohort, split)
        digest = 'sha256:'+sha256(json_bytes([asdict(r) for r in rows], default=encode)).hexdigest()
        assert document['partitions'][split] == {
            'row_count':len(rows), 'row_digest':digest,
            'first_decision_at':rows[0].decision_at.isoformat(),
            'last_decision_at':rows[-1].decision_at.isoformat(),
            'last_target_available_at':max(r.target_available_at for r in rows).isoformat()}
    body = {k:v for k,v in document.items() if k != 'identity'}
    assert cohort.identity == document['identity'] == 'sha256:'+sha256(json_bytes(body)).hexdigest()
    assert api().partition_cohort(original, 'B').identity != cohort.identity
    document['spec']['name'] = 'bad'
    document['partitions']['train']['row_count'] = 999
    assert cohort.snapshot()['spec']['name'] == 'A'
    assert cohort.snapshot()['partitions']['train']['row_count'] == len(cohort.train)
    assert api().partition_cohort(replace(original, training_data_id='sha256:'+'c'*64), 'A').identity != cohort.identity


@pytest.mark.parametrize('name', ['A', 'B'])
def test_image_views_separate_fit_selection_and_score_without_changing_source_config(name):
    original = source()
    cohort = api().partition_cohort(original, name)
    fit = cohort.image_cohort('fit')
    score = cohort.image_cohort('score')
    assert isinstance(fit, ImageCohort) and isinstance(score, ImageCohort)
    assert fit.training.train == cohort.train and fit.training.validation == cohort.selection
    assert fit.training.test == ()
    assert score.training.train == () and score.training.validation == cohort.score and score.training.test == ()
    for view in (fit, score):
        assert view.data is original.data
        assert view.training.config is original.training.config
        assert view.training_data_id == original.training_data_id
        assert view.dataset_artifact_id == original.dataset_artifact_id
        assert view.window(view.training.validation[0]) == original.window(view.training.validation[0])
    for bad in ('train', 'selection', True, None, 'FIT', [], {}):
        with pytest.raises(ValueError): cohort.image_cohort(bad)


def test_prepare_verifies_sealed_full_source_then_partitions_all_source_rows(tmp_path):
    from market_trader.artifacts import DatasetProvenance
    from market_trader.storage import save_dataset
    from market_trader.image_training_data import prepare_image_cohort
    from market_trader.training_data import OPEN_TRAINING_DATA_FORMAT, OPEN_TARGET_NAME, FEATURE_NAMES
    from tests.test_image_dataset import sealed

    original = source()
    dataset_path, training_path = tmp_path/'development.json', tmp_path/'training.json'
    manifest = save_dataset(dataset_path, original.data, provenance=DatasetProvenance('synthetic', ()))
    body = {'format':OPEN_TRAINING_DATA_FORMAT, 'dataset_id':original.data.dataset_id,
            'dataset_artifact_id':manifest.artifact_id, 'instrument':original.data.instrument,
            'interval_microseconds':900000000, 'config':encode(original.training.config),
            'feature_names':list(FEATURE_NAMES), 'target_name':OPEN_TARGET_NAME,
            'splits':{s:encode(getattr(original.training,s)) for s in ('train','validation','test')}}
    sealed(training_path, body, 'training_data_id')
    verified = prepare_image_cohort(dataset_path, training_path)
    for name in ('A','B'):
        result = api().prepare_rolling_cohort(dataset_path, training_path, name)
        assert result == api().partition_cohort(verified, name)
        assert result.source == verified
    # Even a validly re-sealed source cannot change one row undetected.
    body['splits']['validation'][-1]['target_return'] = '0.123'
    sealed(training_path, body, 'training_data_id')
    with pytest.raises(ValueError, match='reconcile'):
        api().prepare_rolling_cohort(dataset_path, training_path, 'B')


def test_guarded_sources_reject_reserved_candles_and_resource_overflow_before_rebuild(monkeypatch):
    original = source()
    def forbidden(*args, **kwargs):
        pytest.fail('invalid source reached feature rebuilding')
    monkeypatch.setattr(api(), 'build_open_training_data', forbidden)
    oversized = replace(original, training=replace(original.training, train=(original.training.train[0],)*50001))
    with pytest.raises(ValueError, match='50000'):
        api().partition_cohort(oversized, 'A')
    last = replace(original.data.candles[-1], available_at=stamp('2025-01-01'))
    reserved = replace(original, data=replace(original.data, candles=(*original.data.candles[:-1], last)))
    with pytest.raises(ValueError, match='no 2025'):
        api().partition_cohort(reserved, 'A')


def test_invalid_window_is_rejected_before_source_io(tmp_path):
    for bad in (True, None, 'a', 'A ', [], {}):
        with pytest.raises(ValueError, match='window'):
            api().prepare_rolling_cohort(tmp_path/'absent', tmp_path/'absent', bad)


def test_target_exactly_at_cut_is_excluded_but_one_microsecond_before_is_eligible():
    original = source()
    cutoffs = (stamp('2023-01-01'), stamp('2024-07-01'))
    before = api().partition_cohort(original, 'A')
    for row in (*before.train, *before.selection, *before.score):
        assert row.target_available_at not in cutoffs
    bars = tuple(replace(c, available_at=c.available_at-timedelta(microseconds=1))
        if c.available_at in cutoffs else c for c in original.data.candles)
    data = normalize_candles(bars, config=original.data.config).datasets[0]
    changed = replace(original, data=data,
        training=build_open_training_data(data, original.training.config, include_test=False))
    after = api().partition_cohort(changed, 'A')
    assert after.excluded_boundary_rows == 0
    assert len(after.train)-len(before.train) == 2
    assert len(after.score)-len(before.score) == 2
    assert len(after.selection) == len(before.selection)
