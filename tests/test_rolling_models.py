"""AP8B synthetic JSON and bounded optimizer tests; never real source data."""
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, UTC, timedelta
from decimal import Decimal
from hashlib import sha256
import importlib.util
from types import SimpleNamespace

import pytest

from market_trader._dataset_codec import json_bytes, encode
from market_trader.training_data import TrainingExample, TrainingConfig
from market_trader.experiment_config import canonical_model_settings


def seal(body, field='report_id'):
    body = {k: v for k, v in body.items() if k != field}
    return {**body, field: 'sha256:' + sha256(json_bytes(body)).hexdigest()}


def snapshot():
    spec = dict(name='A', train_start='2021-01-01T00:00:00+00:00',
                selection_start='2023-01-01T00:00:00+00:00',
                score_start='2024-01-01T00:00:00+00:00', score_end='2024-07-01T00:00:00+00:00')
    partitions = {}
    for key, stamp in [('train', '2022-01-03'), ('selection', '2023-01-03'), ('score', '2024-01-03')]:
        partitions[key] = dict(row_count=2, row_digest='sha256:'+'a'*64,
            first_decision_at=stamp+'T10:00:00+00:00', last_decision_at=stamp+'T10:15:00+00:00',
            last_target_available_at=stamp+'T11:00:00+00:00')
    return seal(dict(protocol='ap8b-rolling-development-v1', window='A', spec=spec,
        dataset_id='sha256:'+'b'*64, dataset_artifact_id='sha256:'+'c'*64,
        training_data_id='sha256:'+'d'*64, partitions=partitions,
        source_config=encode(TrainingConfig(8,2,datetime(2024,1,1,tzinfo=UTC),datetime(2025,1,1,tzinfo=UTC))),
        excluded_boundary_rows=0), 'identity')


def document():
    policy = canonical_model_settings({'kind':'mlp','max_epochs':20})
    dims = policy['layers']
    snap = snapshot()
    train = snap['partitions']['train']
    return seal(dict(format='market-trader.rolling-model.v1', protocol=snap['protocol'],
        model_kind='mlp', seed=0, cohort=snap, settings=policy,
        input_recipe=dict(kind='numeric',feature_names=['return_1','window_return','range_fraction','close_vs_mean'],
                          target_name='forward_return_next_open_to_horizon_open',lookback_bars=8,horizon_bars=2),
        model=dict(kind='mlp', architecture=dims,
            parameter_count=sum((a+1)*b for a,b in zip(dims[:-1], dims[1:])),
            means=[0.]*4, scales=[1.]*4, target_mean=0., target_scale=1.,
            layers=[dict(weights=[[0.]*a for _ in range(b)], biases=[0.]*b)
                    for a,b in zip(dims[:-1], dims[1:])]),
        training=dict(row_count=train['row_count'], first_decision_at=train['first_decision_at'],
            last_target_available_at=train['last_target_available_at'], fit_settings={**policy,'seed':0},
            runtime_versions=dict(python='synthetic', torch='synthetic', numpy='synthetic'),
            epoch_history=[dict(epoch=i,training_mse=1./i,validation_mse=1./i) for i in range(1,21)],
            best_epoch=20, stopping_reason='max_epochs'),
        selection=dict(row_count=2,mlp=dict(mae=0.,rmse=0.),zero_return=dict(mae=0.,rmse=0.))))


def test_versioned_loader_accepts_stdlib_mlp(tmp_path):
    assert importlib.util.find_spec('market_trader.rolling_models') is not None, 'rolling model API missing'
    from market_trader.rolling_models import load_rolling_model, validate_rolling_report
    body = document()
    path = tmp_path/'model.json'
    path.write_bytes(json_bytes(body))
    loaded = load_rolling_model(path)
    assert loaded.report_id == body['report_id']
    assert loaded.model_kind == 'mlp'
    assert loaded.cohort == body['cohort']
    assert loaded.model.predict((Decimal(0),)*4) == 0.
    assert validate_rolling_report(body).report_id == loaded.report_id

@pytest.mark.parametrize(('keys','value'), [
    (('format',), 'market-trader.cnn-validation.v1'),
    (('protocol',), 'old'), (('model_kind',), 'cnn'), (('seed',), True),
    (('unknown',), 1), (('settings','max_epochs'), 21),
    (('training','fit_settings','seed'), 1),
    (('training','row_count'), True), (('training','row_count'), 3),
    (('training','first_decision_at'), '2023-01-01T00:00:00+00:00'),
    (('training','best_epoch'), True), (('training','best_epoch'), 1),
    (('training','epoch_history',0,'epoch'), True),
    (('training','epoch_history',0,'validation_mse'), -1.),
    (('training','stopping_reason'), 'early_stopping'),
    (('training','runtime_versions','torch'), ''),
    (('selection','row_count'), True), (('selection','row_count'), 3),
    (('selection','mlp','mae'), -1.),
    (('model','target_scale'), 0.), (('model','target_mean'), True),
    (('model','architecture',0), True),
    (('model','layers',0,'weights',0), [0.]),
])
def test_loader_rejects_resigned_incoherent_envelope(keys, value):
    from market_trader.rolling_models import validate_rolling_report
    body = document()
    target = body
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    with pytest.raises(ValueError):
        validate_rolling_report(seal(body))


def test_loader_rejects_checksum_and_nonfinite(tmp_path):
    from market_trader.rolling_models import load_rolling_model, validate_rolling_report
    body = document()
    body['model']['target_mean'] = 2.
    with pytest.raises(ValueError, match='checksum'):
        validate_rolling_report(body)
    path = tmp_path/'nan.json'
    path.write_text('{"value":NaN}')
    with pytest.raises(ValueError):
        load_rolling_model(path)


def test_loader_nofollow_regular_bounded_files(tmp_path):
    import os
    from market_trader.rolling_models import load_rolling_model
    target = tmp_path/'model.json'
    target.write_bytes(json_bytes(document()))
    link = tmp_path/'link.json'
    link.symlink_to(target)
    with pytest.raises((ValueError, OSError)):
        load_rolling_model(link)
    fifo = tmp_path/'fifo'
    os.mkfifo(fifo)
    with pytest.raises((ValueError, OSError)):
        load_rolling_model(fifo)
    large = tmp_path/'large'
    with large.open('wb') as stream:
        stream.truncate(2*1024*1024+1)
    with pytest.raises(ValueError, match='bounded'):
        load_rolling_model(large)


class SyntheticRolling:
    def __init__(self, window='A', score_target='1000'):
        from market_trader.rolling_data import window_spec
        self.spec = window_spec(window)
        self._snapshot = snapshot()
        self._snapshot['window'] = window
        self._snapshot['spec'] = self.spec
        for split, start in [('train', 'train_start'), ('selection','selection_start'), ('score','score_start')]:
            stamp = datetime.fromisoformat(self.spec[start]) + timedelta(days=3, hours=10)
            rows = tuple(TrainingExample(decision_at=stamp+timedelta(minutes=15*i),
                entry_at=stamp+timedelta(minutes=15*i), exit_at=stamp+timedelta(minutes=15*i+30),
                target_available_at=stamp+timedelta(minutes=15*i+45),
                features=tuple(Decimal(i+j) for j in range(4)),
                target_return=Decimal(score_target) if split == 'score' else Decimal(i)/100)
                for i in range(2))
            setattr(self, split, rows)
            self._snapshot['partitions'][split] = dict(row_count=2,
                row_digest='sha256:'+sha256(json_bytes([asdict(r) for r in rows],default=encode)).hexdigest(),
                first_decision_at=rows[0].decision_at.isoformat(),
                last_decision_at=rows[-1].decision_at.isoformat(),
                last_target_available_at=rows[-1].target_available_at.isoformat())
        self._snapshot = seal(self._snapshot, 'identity')
        self.identity = self._snapshot['identity']
        self.calls = []

    def snapshot(self):
        return deepcopy(self._snapshot)

    def image_cohort(self, split):
        self.calls.append(split)
        rows = self.selection if split == 'fit' else self.score
        return SimpleNamespace(training=SimpleNamespace(train=self.train if split == 'fit' else (),
                                                        validation=rows, test=()))


@pytest.mark.parametrize('window', ['A','B'])
def test_synthetic_mlp_fit_reconstructs_and_excludes_score_labels(tmp_path, window):
    pytest.importorskip('torch')
    from market_trader import rolling_models as rm
    assert hasattr(rm, 'fit_rolling_model'), 'rolling fit API missing'
    cohort = SyntheticRolling(window)
    changed = SyntheticRolling(window, score_target='-9999')
    first = rm.fit_rolling_model(cohort, 'mlp', cache_dir=tmp_path/'first')
    second = rm.fit_rolling_model(changed, 'mlp', cache_dir=tmp_path/'second')
    assert first['model'] == second['model']
    assert first['training'] == second['training']
    assert first['selection'] == second['selection']
    assert first['cohort'] != second['cohort']
    assert first['training']['fit_settings']['seed'] == 0
    saved = rm.validate_rolling_report(first)
    assert saved.model.means == (0.5,1.5,2.5,3.5)
    assert saved.model.target_mean == 0.005
    assert rm.verify_rolling_scalers(saved,cohort) is None
    path = tmp_path/'model.json'
    path.write_bytes(json_bytes(first))
    points = rm.rolling_predictions(path,cohort)
    assert len(points) == len(cohort.score)
    for row, point in zip(cohort.score, points, strict=True):
        assert point == dict(at=row.decision_at.isoformat(), actual=float(row.target_return),
                             predicted=saved.model.predict(row.features))
    selected = rm.rolling_predictions(path,cohort,split='selection')
    assert len(selected) == len(cohort.selection)
    with pytest.raises(ValueError,match='cohort'):
        rm.rolling_predictions(path,changed)



def synthetic_cache_builder(root):
    """Real bounded u16 file; only rendering is substituted for a tiny fixture."""
    import struct
    calls = []
    def build(cohort, directory, *, accelerated=False):
        directory.mkdir(parents=True,exist_ok=True)
        rows = (*cohort.training.train,*cohort.training.validation)
        calls.append((tuple(rows), accelerated))
        sums = tuple(tuple([100+i]*2304) for i in range(len(rows)))
        path = directory/'synthetic.u16'
        path.write_bytes(b''.join(struct.pack('<2304H',*s) for s in sums))
        return SimpleNamespace(path=path,row_count=len(rows),train_count=len(cohort.training.train),
                               row=lambda i: sums[i])
    return build, calls


@pytest.mark.parametrize('window', ['A','B'])
def test_synthetic_cnn_fit_cache_has_no_score_rows(tmp_path,monkeypatch, window):
    pytest.importorskip('torch')
    from market_trader import image_training_data
    from market_trader import rolling_models as rm
    cohort = SyntheticRolling(window)
    build, calls = synthetic_cache_builder(tmp_path)
    monkeypatch.setattr(image_training_data,'build_input_cache',build)
    body = rm.fit_rolling_model(cohort,'cnn',cache_dir=tmp_path/'fit')
    assert calls[0][0] == (*cohort.train,*cohort.selection)
    assert cohort.calls == ['fit']
    assert body['model']['kind'] == 'cnn'
    assert body['model']['target_mean'] == 0.005
    assert body['training']['inference_parity']['row_count'] == len(cohort.selection)
    saved = rm.validate_rolling_report(body)
    rm.verify_rolling_scalers(saved,cohort)
    path = tmp_path/'model.json'
    path.write_bytes(json_bytes(body))
    selected = rm.rolling_predictions(path,cohort,cache_dir=tmp_path/'selection',split='selection')
    assert selected[0]['predicted'] == saved.model.predict_sums([102]*2304)
    points = rm.rolling_predictions(path,cohort,cache_dir=tmp_path/'score')
    assert len(points) == len(cohort.score)
    assert points[0]['predicted'] == saved.model.predict_sums([100]*2304)
    assert cohort.calls == ['fit','fit','score']
    assert calls[-1][1] is False


@pytest.mark.parametrize(('keys','value'), [
    (('protocol',), 'old'), (('window',), True), (('window',), 'B'),
    (('spec','selection_start'), '2024-01-01T00:00:00+00:00'),
    (('dataset_id',), 'wrong'), (('training_data_id',), None),
    (('source_config','lookback_bars'), True),
    (('source_config','validation_start'), '2023-01-01T00:00:00+00:00'),
    (('partitions','train','row_count'), True),
    (('partitions','score','row_count'), 50000),
    (('partitions','selection','row_digest'), 'wrong'),
    (('partitions','train','last_target_available_at'), '2023-01-01T00:00:00+00:00'),
    (('partitions','selection','first_decision_at'), '2022-12-31T00:00:00+00:00'),
    (('partitions','score','last_decision_at'), '2025-01-01T00:00:00+00:00'),
    (('excluded_boundary_rows',), True), (('excluded_boundary_rows',), -1),
    (('unknown',), 1),
])
def test_snapshot_strict_even_after_resigning(keys,value):
    from market_trader.rolling_models import validate_rolling_report
    body = document()
    target = body['cohort']
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    body['cohort'] = seal(body['cohort'],'identity')
    with pytest.raises(ValueError):
        validate_rolling_report(seal(body))


def test_snapshot_checksum_is_independent_of_outer_checksum():
    from market_trader.rolling_models import validate_rolling_report
    body = document()
    body['cohort']['dataset_id'] = 'sha256:'+'9'*64
    with pytest.raises(ValueError,match='cohort'):
        validate_rolling_report(seal(body))



def fitted_scaler_document(cohort):
    body = document()
    body['cohort'] = cohort.snapshot()
    body['model'].update(means=[0.5,1.5,2.5,3.5],scales=[0.5]*4,
                         target_mean=0.005,target_scale=0.005)
    body['training'].update({k:cohort.snapshot()['partitions']['train'][k] for k in
        ('row_count','first_decision_at','last_target_available_at')})
    return seal(body)


def test_scaler_verification_binds_actual_rows_not_just_snapshot():
    from market_trader.rolling_models import validate_rolling_report, verify_rolling_scalers
    cohort = SyntheticRolling()
    saved = validate_rolling_report(fitted_scaler_document(cohort))
    verify_rolling_scalers(saved,cohort)
    first,second = cohort.train
    # Same train moments, different causal rows: scaler comparison alone misses this.
    cohort.train = (replace(first,features=second.features),replace(second,features=first.features))
    with pytest.raises(ValueError,match='row'):
        verify_rolling_scalers(saved,cohort)


def test_fit_rejects_stale_rows_before_optimizer(tmp_path,monkeypatch):
    from market_trader import rolling_models as rm, neural
    cohort = SyntheticRolling()
    cohort.train = (replace(cohort.train[0],target_available_at=datetime(2025,1,1,tzinfo=UTC)),*cohort.train[1:])
    def forbidden(*args,**kwargs):
        raise AssertionError('optimizer reached before causal row verification')
    monkeypatch.setattr(neural,'_fit',forbidden)
    with pytest.raises(ValueError,match='row'):
        rm.fit_rolling_model(cohort,'mlp',cache_dir=tmp_path/'cache')


def cnn_document():
    from math import prod
    from market_trader.cnn_settings import canonical_cnn_settings
    from market_trader.image_neural import _SHAPES
    body = document()
    from market_trader.image_pixels_v1 import image_input_recipe
    body['input_recipe'] = image_input_recipe()
    body['model_kind'] = 'cnn'
    body['settings'] = canonical_cnn_settings()
    body['training']['fit_settings'] = {**body['settings'],'seed':0}
    body['training']['inference_parity'] = dict(row_count=2,max_abs_error=0.,max_tolerance_ratio=0.,
        absolute_tolerance='0.00000000000001',relative_tolerance='0.0000000000001')
    body['selection']['cnn'] = body['selection'].pop('mlp')
    body['model'] = dict(kind='cnn',architecture='tiny_cnn_v1',parameter_count=5409,
        target_mean=0.,target_scale=1.,
        tensors={name:dict(shape=shape,values=[0.]*prod(shape)) for name,shape in _SHAPES.items()})
    return seal(body)


def test_framework_free_both_loaders_predictions_and_old_format_rejection(tmp_path,monkeypatch):
    import builtins
    from market_trader import rolling_models as rm
    from market_trader.neural import load_mlp_model
    from market_trader.image_neural import load_cnn_model
    original = builtins.__import__
    def guarded(name,*args,**kwargs):
        if name.split('.')[0] in ('numpy','torch'):
            raise AssertionError('inference imported numerical backend')
        return original(name,*args,**kwargs)
    for kind,body in [('mlp',document()),('cnn',cnn_document())]:
        path = tmp_path/(kind+'.json')
        path.write_bytes(json_bytes(body))
        with monkeypatch.context() as scoped:
            scoped.setattr(builtins,'__import__',guarded)
            loaded = rm.load_rolling_model(path)
            prediction = (loaded.model.predict((Decimal(0),)*4) if kind == 'mlp' else
                          loaded.model.predict_sums([0]*2304))
            assert prediction == 0.
        for old_loader in (load_mlp_model,load_cnn_model):
            with pytest.raises(ValueError):
                old_loader(path)


@pytest.mark.parametrize(('keys','value'), [
    (('training','inference_parity','row_count'), True),
    (('training','inference_parity','row_count'), 3),
    (('training','inference_parity','max_tolerance_ratio'), 1.01),
    (('training','inference_parity','max_abs_error'), -1.),
    (('training','inference_parity','absolute_tolerance'), '1'),
    (('training','inference_parity','relative_tolerance'), '1'),
    (('model','tensors','conv.weight','shape'), [True,3,3,3]),
    (('model','tensors','conv.bias','values'), [0.]),
])
def test_cnn_strict_parity_and_tensors(keys,value):
    from market_trader.rolling_models import validate_rolling_report
    body = cnn_document()
    target = body
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = value
    with pytest.raises(ValueError):
        validate_rolling_report(seal(body))


@pytest.mark.parametrize('kind',['mlp','cnn'])
def test_recipe_is_frozen_and_typed(kind):
    from market_trader.rolling_models import validate_rolling_report
    body = document() if kind == 'mlp' else cnn_document()
    body['input_recipe']['unknown'] = True
    with pytest.raises(ValueError,match='recipe'):
        validate_rolling_report(seal(body))


def actual_rolling(window):
    from market_trader.calendars import SessionCalendar, TradingSession
    from market_trader.domain import Candle
    from market_trader.image_training_data import ImageCohort
    from market_trader.normalization import NormalizationConfig, normalize_candles
    from market_trader.training_data import build_open_training_data
    from market_trader.rolling_data import partition_cohort
    starts = tuple(datetime(y,m,3,10,tzinfo=UTC) for y,m in [(2022,1),(2023,1),(2024,6),(2024,7)])
    step = timedelta(minutes=15)
    sessions = tuple(TradingSession(s,s+12*step) for s in starts)
    calendar = SessionCalendar('rolling model synthetic', starts[0],sessions[-1].close_time,sessions)
    bars = tuple(Candle('deuidxeur',step,s+i*step,s+(i+1)*step,s+(i+1)*step,
        Decimal(100+i),Decimal(104+i),Decimal(98+i),Decimal(101+i),Decimal(1))
        for s in starts for i in range(12))
    # Valid non-boundary delayed target availability must not be mistaken for a leak.
    bars = ( *bars[:11],replace(bars[11],available_at=bars[11].available_at+timedelta(hours=1)),*bars[12:] )
    data = normalize_candles(bars,config=NormalizationConfig(calendar)).datasets[0]
    cfg = TrainingConfig(8,2,datetime(2024,1,1,tzinfo=UTC),datetime(2025,1,1,tzinfo=UTC))
    training = build_open_training_data(data,cfg,include_test=False)
    return partition_cohort(ImageCohort(data,training,'sha256:'+'a'*64,'sha256:'+'b'*64),window)


@pytest.mark.parametrize('window',['A','B'])
def test_actual_rolling_data_contract_and_delayed_availability(window):
    from market_trader import rolling_models as rm
    cohort = actual_rolling(window)
    from statistics import fmean,pstdev
    body = document()
    body['cohort'] = cohort.snapshot()
    columns = tuple(zip(*(tuple(map(float,row.features)) for row in cohort.train),strict=True))
    targets = tuple(float(row.target_return) for row in cohort.train)
    body['model'].update(means=[fmean(c) for c in columns],scales=[pstdev(c) or 1. for c in columns],
                         target_mean=fmean(targets),target_scale=pstdev(targets) or 1.)
    body['training'].update({k:cohort.snapshot()['partitions']['train'][k] for k in
        ('row_count','first_decision_at','last_target_available_at')})
    body['selection']['row_count'] = len(cohort.selection)
    saved = rm.validate_rolling_report(seal(body))
    rm.verify_rolling_scalers(saved,cohort)



def test_actual_cnn_cache_forecasts_without_frameworks(tmp_path,monkeypatch):
    import builtins
    from statistics import fmean,pstdev
    from market_trader import rolling_models as rm
    cohort = actual_rolling('A')
    body = cnn_document()
    body['cohort'] = cohort.snapshot()
    targets = tuple(float(row.target_return) for row in cohort.train)
    body['model'].update(target_mean=fmean(targets),target_scale=pstdev(targets) or 1.)
    body['training'].update({k:cohort.snapshot()['partitions']['train'][k] for k in
        ('row_count','first_decision_at','last_target_available_at')})
    body['training']['inference_parity']['row_count'] = len(cohort.selection)
    body['selection']['row_count'] = len(cohort.selection)
    path = tmp_path/'model.json'
    path.write_bytes(json_bytes(seal(body)))
    original = builtins.__import__
    def guarded(name,*args,**kwargs):
        if name.split('.')[0] in ('torch','numpy'):
            raise AssertionError('framework-free reconstruction imported backend')
        return original(name,*args,**kwargs)
    with monkeypatch.context() as scoped:
        scoped.setattr(builtins,'__import__',guarded)
        points = rm.rolling_predictions(path,cohort,cache_dir=tmp_path/'score-cache')
        selection = rm.rolling_predictions(path,cohort,split='selection')
    assert [p['at'] for p in points] == [r.decision_at.isoformat() for r in cohort.score]
    assert [p['actual'] for p in points] == [float(r.target_return) for r in cohort.score]
    assert all(p['predicted'] == fmean(targets) for p in (*points,*selection))


@pytest.mark.parametrize('window', ['A', 'B'])
@pytest.mark.parametrize('split', ['selection', 'score'])
def test_default_cnn_streams_only_requested_rows_with_canonical_pixels(tmp_path, monkeypatch, window, split):
    import builtins
    from statistics import fmean, pstdev
    from market_trader import chart_images, image_pixels_v1, image_training_data
    from market_trader import rolling_models as rm

    cohort = actual_rolling(window)
    body = cnn_document()
    body['cohort'] = cohort.snapshot()
    targets = tuple(float(row.target_return) for row in cohort.train)
    body['model'].update(target_mean=fmean(targets), target_scale=pstdev(targets) or 1.)
    # A nonconstant, pixel-sensitive stdlib predictor, not a fitted model.
    for name in ('conv.weight', 'hidden.weight', 'output.weight'):
        values = body['model']['tensors'][name]['values']
        values[:] = [0.01] * len(values)
    body['training'].update({k: body['cohort']['partitions']['train'][k] for k in
        ('row_count', 'first_decision_at', 'last_target_available_at')})
    body['training']['inference_parity']['row_count'] = len(cohort.selection)
    body['selection']['row_count'] = len(cohort.selection)
    path = tmp_path/'model.json'
    path.write_bytes(json_bytes(seal(body)))
    saved = rm.load_rolling_model(path)
    rows = getattr(cohort, split)
    render = chart_images.render_candles
    sums = image_pixels_v1.block_sums
    predict = type(saved.model).predict_sums
    expected = [dict(at=row.decision_at.isoformat(), actual=float(row.target_return),
        predicted=saved.model.predict_sums(sums(render(cohort.source.window(row),
            decision_at=row.decision_at), accelerated=False))) for row in rows]
    assert all(p['predicted'] != saved.model.predict_sums([0]*2304) for p in expected)
    events = []

    def forbidden_cache(*args, **kwargs):
        raise AssertionError('default inference must not build a full input cache')

    def rendering(candles, *, decision_at):
        events.append(('render', decision_at))
        return render(candles, decision_at=decision_at)

    def summing(png, *, accelerated=False):
        assert accelerated is False
        events.append(('sums', None))
        return sums(png, accelerated=accelerated)

    def predicting(model, values):
        events.append(('predict', None))
        return predict(model, values)

    original_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in ('torch', 'numpy'):
            raise AssertionError('default inference imported a numerical backend')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(image_training_data, 'build_input_cache', forbidden_cache)
    monkeypatch.setattr(chart_images, 'render_candles', rendering)
    monkeypatch.setattr(image_pixels_v1, 'block_sums', summing)
    monkeypatch.setattr(type(saved.model), 'predict_sums', predicting)
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert rm.rolling_predictions(path, cohort, split=split) == expected
    assert events == [event for row in rows for event in
        [('render', row.decision_at), ('sums', None), ('predict', None)]]

    # Cohort binding and train-only scaler checks must precede any rendering.
    events.clear()
    stale = replace(cohort, train=(replace(cohort.train[0],
        features=tuple(v + Decimal(1) for v in cohort.train[0].features)), *cohort.train[1:]))
    with pytest.raises(ValueError, match='cohort'):
        rm.rolling_predictions(path, stale, split=split)
    body['model']['target_mean'] += 1.
    path.write_bytes(json_bytes(seal(body)))
    with pytest.raises(ValueError, match='train-only'):
        rm.rolling_predictions(path, cohort, split=split)
    assert events == []


@pytest.mark.parametrize('kind',[True,False,None,'MLP',' cnn',1,[],{}])
def test_fit_kind_is_exact_before_optimizer(kind,tmp_path):
    from market_trader.rolling_models import fit_rolling_model
    with pytest.raises(ValueError):
        fit_rolling_model(SyntheticRolling(),kind,cache_dir=tmp_path/'cache')


@pytest.mark.parametrize('split',[True,False,None,'fit','Score',' score',1,[],{}])
def test_forecast_split_is_exact_without_opening_path(split,tmp_path):
    from market_trader.rolling_models import rolling_predictions
    with pytest.raises(ValueError):
        rolling_predictions(tmp_path/'missing',SyntheticRolling(),split=split)


def test_fresh_process_loads_both_without_site_or_backends(tmp_path):
    import json
    from pathlib import Path
    import subprocess
    import sys
    paths = []
    for kind, body in [('mlp',document()),('cnn',cnn_document())]:
        path = tmp_path/(kind+'.json')
        path.write_bytes(json_bytes(body))
        paths.append(str(path))
    source = str(Path(__file__).resolve().parents[1]/'src')
    code = '''
import builtins, importlib.util, json, sys
sys.path.insert(0,sys.argv[1])
assert importlib.util.find_spec('torch') is None
assert importlib.util.find_spec('numpy') is None
original = builtins.__import__
def guarded(name,*args,**kwargs):
    if name.split('.')[0] in ('torch','numpy'):
        raise AssertionError('forbidden backend import')
    return original(name,*args,**kwargs)
builtins.__import__ = guarded
from market_trader.rolling_models import load_rolling_model
from decimal import Decimal
values = []
for path in sys.argv[2:]:
    saved = load_rolling_model(path)
    values.append(saved.model.predict((Decimal(0),)*4) if saved.model_kind == 'mlp'
                  else saved.model.predict_sums([0]*2304))
assert 'numpy' not in sys.modules and 'torch' not in sys.modules
print(json.dumps(values))
'''
    result = subprocess.run([sys.executable,'-I','-S','-c',code,source,*paths],
                            text=True,capture_output=True,timeout=30,check=True)
    assert json.loads(result.stdout) == [0.,0.]
    assert result.stderr == ''


def test_resigned_scaler_tampering_rejected_against_train(tmp_path):
    from market_trader.rolling_models import rolling_predictions
    cohort = SyntheticRolling()
    body = fitted_scaler_document(cohort)
    body['model']['target_mean'] = 1000.
    path = tmp_path/'model.json'
    path.write_bytes(json_bytes(seal(body)))
    with pytest.raises(ValueError,match='train-only'):
        rolling_predictions(path,cohort)
