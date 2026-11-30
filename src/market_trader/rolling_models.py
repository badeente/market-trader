"""AP8B versioned rolling models; optional numerical backends fit only."""
from dataclasses import dataclass
from hashlib import sha256
import os
import stat

from market_trader._dataset_codec import json_bytes, parse_json, record_object
from market_trader import neural, image_neural
from market_trader.cnn_settings import canonical_cnn_settings, _exact
from market_trader.experiment_config import canonical_model_settings

PROTOCOL = 'ap8b-rolling-development-v1'
FORMAT = 'market-trader.rolling-model.v1'
_MAX_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class SavedRollingModel:
    report_id: str
    model_kind: str
    cohort: dict
    model: neural.MLPModel | image_neural.CNNModel


def _seal(body):
    return {**body, 'report_id': 'sha256:' + sha256(json_bytes(body)).hexdigest()}


def _settings(kind):
    if type(kind) is not str or kind not in ('mlp', 'cnn'):
        raise ValueError('rolling model kind must be exactly cnn or mlp')
    return (canonical_cnn_settings() if kind == 'cnn' else
            canonical_model_settings({'kind': 'mlp', 'max_epochs': 20}))


def _recipe(kind):
    if kind == 'cnn':
        from market_trader.image_pixels_v1 import image_input_recipe
        return image_input_recipe()
    from market_trader.training_data import FEATURE_NAMES, OPEN_TARGET_NAME
    return dict(kind='numeric', feature_names=list(FEATURE_NAMES), target_name=OPEN_TARGET_NAME,
                lookback_bars=8, horizon_bars=2)


def _training(value, kind, policy, cohort):
    fields = ('row_count', 'first_decision_at', 'last_target_available_at', 'fit_settings',
              'runtime_versions', 'epoch_history', 'best_epoch', 'stopping_reason')
    data = record_object(value, fields + (('inference_parity',) if kind == 'cnn' else ()))
    part = cohort['partitions']['train']
    image_neural._count(data['row_count'])
    if any(not _exact(data[k], part[k]) for k in
           ('row_count', 'first_decision_at', 'last_target_available_at')):
        raise ValueError('rolling training row binding mismatch')
    if not _exact(data['fit_settings'], {**policy, 'seed': 0}):
        raise ValueError('invalid rolling fit settings or seed')
    versions = record_object(data['runtime_versions'], ('python', 'torch', 'numpy'))
    if any(type(v) is not str or not v or v != v.strip() or len(v) > 128 for v in versions.values()):
        raise ValueError('invalid runtime versions')
    best, reason = image_neural._history(data['epoch_history'], policy)
    if type(data['best_epoch']) is not int or data['best_epoch'] != best:
        raise ValueError('best_epoch must identify actual minimum selection checkpoint')
    if data['stopping_reason'] != reason:
        raise ValueError('stopping reason inconsistent with history')
    if kind == 'cnn':
        parity = record_object(data['inference_parity'], ('row_count', 'max_abs_error',
            'max_tolerance_ratio', 'absolute_tolerance', 'relative_tolerance'))
        if (image_neural._count(parity['row_count']) != cohort['partitions']['selection']['row_count']
                or image_neural._number(parity['max_abs_error']) < 0
                or not 0 <= image_neural._number(parity['max_tolerance_ratio']) <= 1
                or parity['absolute_tolerance'] != '0.00000000000001'
                or parity['relative_tolerance'] != '0.0000000000001'):
            raise ValueError('invalid all-selection inference parity metadata')


def _metrics(value, kind, cohort):
    data = record_object(value, ('row_count', kind, 'zero_return'))
    if image_neural._count(data['row_count']) != cohort['partitions']['selection']['row_count']:
        raise ValueError('selection row binding mismatch')
    for name in (kind, 'zero_return'):
        metric = record_object(data[name], ('mae', 'rmse'))
        if any(image_neural._number(x) < 0 for x in metric.values()):
            raise ValueError('selection metrics must be nonnegative')


def _snapshot(value):
    from datetime import datetime, UTC
    from market_trader._dataset_codec import decode_record
    from market_trader.rolling_data import window_spec
    from market_trader.training_data import TrainingConfig
    data = record_object(value, ('protocol', 'window', 'spec', 'dataset_id', 'dataset_artifact_id',
        'training_data_id', 'source_config', 'partitions', 'excluded_boundary_rows', 'identity'))
    if data['protocol'] != PROTOCOL or not _exact(data['spec'], window_spec(data['window'])):
        raise ValueError('rolling cohort window/protocol mismatch')
    for key in ('identity', 'dataset_id', 'dataset_artifact_id', 'training_data_id'):
        image_neural._identifier(data[key])
    body = {k:v for k,v in data.items() if k != 'identity'}
    if data['identity'] != 'sha256:' + sha256(json_bytes(body)).hexdigest():
        raise ValueError('rolling cohort checksum mismatch')
    cfg = decode_record(data['source_config'], TrainingConfig)
    if (cfg.lookback_bars != 8 or cfg.horizon_bars != 2
            or cfg.validation_start != datetime(2024,1,1,tzinfo=UTC)
            or cfg.test_start != datetime(2025,1,1,tzinfo=UTC)):
        raise ValueError('rolling cohort source config must remain the original development config')
    parts = record_object(data['partitions'], ('train', 'selection', 'score'))
    cuts = [datetime.fromisoformat(data['spec'][k]) for k in
            ('train_start', 'selection_start', 'score_start', 'score_end')]
    total = 0
    for index, name in enumerate(('train', 'selection', 'score')):
        part = record_object(parts[name], ('row_count', 'row_digest', 'first_decision_at',
                              'last_decision_at', 'last_target_available_at'))
        count = image_neural._count(part['row_count'])
        total += count
        image_neural._identifier(part['row_digest'])
        first, last, target = (image_neural._timestamp(part[k]) for k in
            ('first_decision_at', 'last_decision_at', 'last_target_available_at'))
        if (not cuts[index] <= first <= last < target < cuts[index+1]
                or (count == 1) != (first == last)):
            raise ValueError('rolling cohort partition timestamp/count mismatch')
    excluded = data['excluded_boundary_rows']
    if type(excluded) is not int or excluded < 0 or total + excluded > 50000:
        raise ValueError('rolling cohort exceeds bounded row count')
    return data


def validate_rolling_report(document):
    """Validate a rolling JSON document and decode its stdlib predictor."""
    data = record_object(document, ('format', 'protocol', 'report_id', 'model_kind', 'seed',
                                   'cohort', 'input_recipe', 'settings', 'model', 'training', 'selection'))
    if data['format'] != FORMAT or data['protocol'] != PROTOCOL:
        raise ValueError('unsupported rolling report format or protocol')
    image_neural._identifier(data['report_id'])
    body = {k: v for k, v in data.items() if k != 'report_id'}
    if data['report_id'] != _seal(body)['report_id']:
        raise ValueError('rolling report checksum mismatch')
    if type(data['seed']) is not int or data['seed'] != 0:
        raise ValueError('rolling requires frozen seed 0')
    policy = _settings(data['model_kind'])
    if not _exact(data['settings'], policy):
        raise ValueError('invalid rolling settings')
    if not _exact(data['input_recipe'], _recipe(data['model_kind'])):
        raise ValueError('rolling input recipe mismatch')
    _snapshot(data['cohort'])
    _training(data['training'], data['model_kind'], policy, data['cohort'])
    _metrics(data['selection'], data['model_kind'], data['cohort'])
    model = (image_neural._decode_model(data['model']) if data['model_kind'] == 'cnn' else
             neural._decode_model(data['model'], policy['layers']))
    return SavedRollingModel(data['report_id'], data['model_kind'], data['cohort'], model)


def load_rolling_model(path):
    """Read bounded nofollow regular JSON, never a framework serialization."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES:
            raise ValueError('expected bounded regular rolling JSON file')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError('expected bounded rolling JSON file')
    finally:
        os.close(fd)
    return validate_rolling_report(parse_json(raw.decode('utf-8'), allow_floats=True))



def _cohort_rows(cohort):
    from dataclasses import asdict
    from datetime import datetime, timedelta
    from decimal import Decimal
    from market_trader._dataset_codec import encode
    from market_trader.training_data import TrainingExample
    snapshot = _snapshot(cohort.snapshot())
    if not _exact(cohort.spec, snapshot['spec']) or cohort.identity != snapshot['identity']:
        raise ValueError('rolling cohort identity/spec mismatch')
    cuts = [datetime.fromisoformat(snapshot['spec'][k]) for k in
            ('train_start', 'selection_start', 'score_start', 'score_end')]
    for index, name in enumerate(('train', 'selection', 'score')):
        rows = getattr(cohort,name)
        part = snapshot['partitions'][name]
        if type(rows) is not tuple or len(rows) != part['row_count']:
            raise ValueError('rolling row count mismatch')
        previous = None
        for row in rows:
            if type(row) is not TrainingExample:
                raise ValueError('rolling rows require TrainingExample')
            stamps = (row.decision_at, row.entry_at, row.exit_at, row.target_available_at)
            if any(not isinstance(t,datetime) or t.utcoffset() != timedelta(0) for t in stamps):
                raise ValueError('rolling row timestamps must be UTC')
            if (not cuts[index] <= row.decision_at == row.entry_at < row.exit_at < row.target_available_at < cuts[index+1]
                    or row.exit_at-row.entry_at != timedelta(minutes=30)
                    or row.target_available_at-row.exit_at < timedelta(minutes=15)
                    or previous is not None and row.decision_at <= previous):
                raise ValueError('rolling row chronology/availability mismatch')
            previous = row.decision_at
            if (type(row.features) is not tuple or len(row.features) != 4
                    or any(type(v) is not Decimal or not v.is_finite() for v in (*row.features,row.target_return))):
                raise ValueError('rolling rows require finite Decimal features and targets')
            for value in (*row.features,row.target_return):
                image_neural._number(float(value))
        actual = dict(row_count=len(rows),
            row_digest='sha256:'+sha256(json_bytes([asdict(row) for row in rows],default=encode)).hexdigest(),
            first_decision_at=rows[0].decision_at.isoformat(), last_decision_at=rows[-1].decision_at.isoformat(),
            last_target_available_at=max(row.target_available_at for row in rows).isoformat())
        if not _exact(part,actual):
            raise ValueError('rolling row digest/stamp binding mismatch')
    return snapshot


def _bind_cohort(saved, cohort):
    if not _exact(saved.cohort, _cohort_rows(cohort)):
        raise ValueError('rolling cohort snapshot mismatch')


def verify_rolling_scalers(saved, cohort):
    """Recompute train-only scalers against the exact bound rolling rows."""
    from statistics import fmean, pstdev
    _bind_cohort(saved, cohort)
    targets = tuple(float(row.target_return) for row in cohort.train)
    expected = {'target_mean': fmean(targets), 'target_scale': pstdev(targets) or 1.}
    if saved.model_kind == 'mlp':
        columns = tuple(zip(*(tuple(map(float,row.features)) for row in cohort.train), strict=True))
        expected.update(means=tuple(fmean(c) for c in columns),
                        scales=tuple(pstdev(c) or 1. for c in columns))
    if any(getattr(saved.model, k) != v for k,v in expected.items()):
        raise ValueError('rolling scalers do not match train-only rows')


def _mlp_points(model, rows):
    return [dict(at=row.decision_at.isoformat(), predicted=model.predict(row.features),
                 actual=neural._model_number(float(row.target_return), 'actual')) for row in rows]


def _selection_metrics(points, kind):
    from market_trader.baseline import _error_metrics
    return dict(row_count=len(points),
                **{kind: _error_metrics(tuple(p['predicted']-p['actual'] for p in points))},
                zero_return=_error_metrics(tuple(p['actual'] for p in points)))


def fit_rolling_model(cohort, kind, *, cache_dir):
    """Fit frozen seed0 on fit rows and select only on the selection period."""
    policy = _settings(kind)
    snapshot = _cohort_rows(cohort)
    if kind == 'cnn':
        from market_trader.image_training_data import build_input_cache
        cache = build_input_cache(cohort.image_cohort('fit'), cache_dir, accelerated=True)
        predictions = []
        model, fit = image_neural._fit_for_seed(cache, cohort.train, cohort.selection, 0,
            policy, expected_seed=0, validation_predictions=predictions)
        points = [dict(at=row.decision_at.isoformat(), predicted=p,
                       actual=image_neural._number(float(row.target_return)))
                  for row,p in zip(cohort.selection,predictions,strict=True)]
    else:
        model, fit = neural._fit(cohort.train, cohort.selection, 0, policy)
        predictor = neural._decode_model(model, policy['layers'])
        points = _mlp_points(predictor, cohort.selection)
    report = _seal(dict(format=FORMAT, protocol=PROTOCOL, model_kind=kind, seed=0,
        cohort=snapshot, input_recipe=_recipe(kind), settings=policy, model=model,
        training=dict(row_count=len(cohort.train),
            first_decision_at=cohort.train[0].decision_at.isoformat(),
            last_target_available_at=max(row.target_available_at for row in cohort.train).isoformat(), **fit),
        selection=_selection_metrics(points, kind)))
    saved = validate_rolling_report(report)
    verify_rolling_scalers(saved,cohort)
    return report


def rolling_predictions(model_path, cohort, *, cache_dir=None, split='score'):
    """Reconstruct every bound score/selection forecast without fitting."""
    if type(split) is not str or split not in ('score', 'selection'):
        raise ValueError('rolling split must be score or selection')
    saved = load_rolling_model(model_path)
    verify_rolling_scalers(saved,cohort)
    if saved.model_kind == 'mlp':
        return _mlp_points(saved.model, getattr(cohort,split))
    if cache_dir is None:
        from market_trader.chart_images import render_candles
        from market_trader.image_pixels_v1 import block_sums
        images = cohort.image_cohort('fit' if split == 'selection' else 'score')
        return [dict(at=row.decision_at.isoformat(),
                     predicted=saved.model.predict_sums(block_sums(render_candles(
                         images.window(row), decision_at=row.decision_at), accelerated=False)),
                     actual=image_neural._number(float(row.target_return)))
                for row in getattr(cohort, split)]
    from pathlib import Path
    from market_trader.image_training_data import build_input_cache

    def run(directory):
        cache = build_input_cache(cohort.image_cohort('fit' if split == 'selection' else 'score'),
                                  Path(directory), accelerated=False)
        offset = cache.train_count
        return [dict(at=row.decision_at.isoformat(),
                     predicted=saved.model.predict_sums(cache.row(offset+i)),
                     actual=image_neural._number(float(row.target_return)))
                for i,row in enumerate(getattr(cohort,split))]

    return run(cache_dir)
