"""AP8C synthetic-only inference and shared-engine tests; no fitting."""
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D, localcontext, Context, ROUND_HALF_EVEN
from hashlib import sha256
import json
from types import SimpleNamespace

from market_trader._dataset_codec import encode, json_bytes
import math
import sys

import pytest


def analysis():
    from market_trader import final_analysis
    return final_analysis


def point(at="2025-01-02T10:00:00+00:00", predicted=2., actual=1.):
    return dict(at=at, predicted=predicted, actual=actual)


def test_final_metrics_exact_and_overflow_safe():
    module = analysis()
    result = module.forecast_metrics([point(), point("2025-01-02T10:15:00Z", 0., 3.)])
    assert result == dict(row_count=2, mae=2., rmse=math.sqrt(5), zero_mae=2., zero_rmse=math.sqrt(5))
    for count in (3, 12):
        rows = [point((datetime(2025, 1, 2, 10, tzinfo=UTC)+timedelta(seconds=i)).isoformat(),
                      0., sys.float_info.max) for i in range(count)]
        metrics = module.forecast_metrics(rows)
        assert all(metrics[k] == sys.float_info.max for k in ('mae','rmse','zero_mae','zero_rmse'))


@pytest.mark.parametrize('points', [[], (), [point()]*2, [point(predicted=True)],
    [point(actual=float('nan'))], [point(predicted=float('inf'))],
    [point(predicted=1e308, actual=-1e308)], [point('2024-01-02T10:00:00Z')],
    [point('2026-01-02T10:00:00Z')], [point('2025-01-02T10:00:00')],
    [point('2025-01-02T11:00:00+01:00')], [dict(point(), future=1)],
    [point(predicted=10**1000)]])
def test_final_metrics_reject_invalid(points):
    with pytest.raises(ValueError):
        analysis().forecast_metrics(points)


@pytest.fixture
def cohort():
    from market_trader.calendars import SessionCalendar, TradingSession
    from market_trader.domain import Candle
    from market_trader.normalization import NormalizationConfig, normalize_candles
    from market_trader.training_data import TrainingExample, candle_features, FEATURE_NAMES
    step = timedelta(minutes=15)
    start = datetime(2025, 1, 2, 8, tzinfo=UTC)
    calendar = SessionCalendar('synthetic AP8C', datetime(2025, 1, 1, tzinfo=UTC),
        datetime(2026, 1, 1, tzinfo=UTC), (TradingSession(start, start+34*step),))
    bars = tuple(Candle('deuidxeur', step, start+i*step, start+(i+1)*step,
        start+(i+1)*step, D(100+i), D(102+i), D(99+i), D(101+i), D(1)) for i in range(34))
    data, = normalize_candles(bars, config=NormalizationConfig(calendar)).datasets
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        rows = tuple(TrainingExample(bars[i-1].close_time, bars[i].open_time,
            bars[i+2].open_time, bars[i+2].available_at, candle_features(bars[i-8:i]),
            (bars[i+2].open-bars[i].open)/bars[i].open) for i in range(8, 32))
    by_at = {row.decision_at: bars[i-8:i] for i, row in zip(range(8, 32), rows)}
    snapshot = dict(protocol='ap8c-frozen-final-2025-v1', source_sha256='sha256:'+'f'*64,
        dataset_id=data.dataset_id, feature_names=list(FEATURE_NAMES), row_count=len(rows),
        row_digest='sha256:'+sha256(json_bytes([asdict(r) for r in rows], default=encode)).hexdigest(),
        first_decision_at=rows[0].decision_at.isoformat(), last_decision_at=rows[-1].decision_at.isoformat(),
        last_target_available_at=rows[-1].target_available_at.isoformat(), excluded_boundary_rows=0)
    return SimpleNamespace(data=data, rows=rows, source_sha256=snapshot['source_sha256'], audit={},
        window=lambda row: by_at[row.decision_at], snapshot=lambda: dict(snapshot))


@pytest.fixture
def models(tmp_path):
    from tests.test_image_neural import saved_body as cnn_body, seal
    from tests.test_neural import saved_body as mlp_body
    from market_trader.experiment_config import canonical_model_settings
    cnn, mlp = cnn_body(), mlp_body()
    mlp['instrument'] = 'deuidxeur'
    mlp['format'] = 'market-trader.mlp-validation.v2'
    mlp['training']['fit_settings'] = {**canonical_model_settings({'kind':'mlp'}), 'seed':0}
    # Match the saved epoch history, without any fitting or optimizer calls.
    paths = {}
    for kind, body in [('cnn', cnn), ('mlp', mlp)]:
        paths[kind] = tmp_path/(kind+'.json')
        paths[kind].write_bytes(json_bytes(seal(body)))
    return paths


def test_frozen_predictions_use_saved_stdlib_kernels(cohort, models, monkeypatch):
    import builtins
    from market_trader.chart_images import render_candles
    from market_trader.image_pixels_v1 import block_sums
    from market_trader.image_neural import load_cnn_model
    from market_trader.neural import load_mlp_model
    original_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in ('numpy', 'torch'):
            pytest.fail('framework import during inference')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    before = {kind: path.read_bytes() for kind, path in models.items()}
    predictions = analysis().predict_final_models(cohort, models)
    assert set(predictions) == {'cnn', 'mlp'}
    cnn, mlp = load_cnn_model(models['cnn']), load_mlp_model(models['mlp'])
    for kind in predictions:
        assert len(predictions[kind]) == len(cohort.rows)
        for row, point in zip(cohort.rows, predictions[kind], strict=True):
            expected = (cnn.model.predict_sums(block_sums(render_candles(cohort.window(row),
                decision_at=row.decision_at))) if kind == 'cnn' else mlp.model.predict(row.features))
            assert point == dict(at=row.decision_at.isoformat(), predicted=expected, actual=float(row.target_return))
    assert before == {kind: path.read_bytes() for kind, path in models.items()}
    # Old saved-CNN wrapper still rejects 2025: it is not weakened/monkeypatched.
    with pytest.raises(ValueError, match='2021–2024'):
        cnn.predict_window(cohort.window(cohort.rows[0]), decision_at=cohort.rows[0].decision_at)


def forecasts(cohort):
    return {kind: [point(row.decision_at.isoformat(), prediction, float(row.target_return))
                  for row in cohort.rows] for kind, prediction in [('cnn', .01), ('mlp', 0.)]}


def profile():
    from market_trader.backtesting import ExecutionProfile
    return ExecutionProfile(initial_capital=D(100000), spread=D('2.0'), slippage=D('.1'),
        commission_rate=D(0), price_tick=D('.001'), quantity_step=D(1), minimum_quantity=D(0),
        allow_short=False, liquidate_at_end=False)


def replay(cohort, predictions=None, **options):
    return analysis().final_cost_backtests(cohort, forecasts(cohort) if predictions is None else predictions,
        model_report_ids={'cnn':'sha256:'+'a'*64, 'mlp':'sha256:'+'b'*64},
        base_profile=options.pop('base_profile', profile()), **options)


def test_exactly_nine_shared_engine_ledgers_and_fixed_sma_control(cohort, monkeypatch):
    from market_trader.backtesting import run_backtest
    from market_trader.reference import trading_summary
    from market_trader.reporting import BACKTEST_REPORT_FORMAT
    module = analysis()
    seen = []
    def observing_engine(data, strategy, **kwargs):
        # Closures receive only decision->signal values, not scoring rows/labels.
        captured = {name: cell.cell_contents for name, cell in
                    zip(strategy.__code__.co_freevars, strategy.__closure__, strict=True)}
        assert set(captured['forecasts']) == {row.decision_at for row in cohort.rows}
        assert all(type(v) in (float, int) for v in captured['forecasts'].values())
        seen.append(kwargs['profile'])
        return run_backtest(data, strategy, **kwargs)
    monkeypatch.setattr(module, 'run_backtest', observing_engine)
    results = list(replay(cohort))
    assert [(p,s) for p,s,_,_ in results] == [(p,s) for p in ('cnn','mlp','sma') for s in ('half','baseline','double')]
    assert len(seen) == 9
    for (policy, scenario, report, summary), used in zip(results, seen, strict=True):
        assert report['format'] == BACKTEST_REPORT_FORMAT
        assert 'profile' not in report
        assert report['strategy']['policy'] == policy
        assert report['strategy']['scenario'] == scenario
        assert report['source_sha256'] == cohort.source_sha256
        assert report['cohort']['row_digest'] == cohort.snapshot()['row_digest']
        factor = {'half':D('.5'), 'baseline':D(1), 'double':D(2)}[scenario]
        assert used == replace(profile(), spread=profile().spread*factor, slippage=profile().slippage*factor)
        assert summary == trading_summary(report, year=2025)
        assert len(summary['months']) == 12
        assert summary['months'][0]['month'] == '2025-01'
        assert report['position'] is None and report['unfilled_order'] is None
        assert not report['rejections']
        if policy == 'mlp':
            assert not report['trades']
        else:
            assert summary['trade_count'] == 8
        for trade in report['trades']:
            assert trade['entry']['quantity'] == '1'
            assert datetime.fromisoformat(trade['exit']['candle_open_time'])-datetime.fromisoformat(trade['entry']['candle_open_time']) == timedelta(minutes=30)
        if policy == 'sma':
            assert report['strategy']['sma_fast_period'] == 4
            assert report['strategy']['sma_slow_period'] == 8
            assert 'model_report_id' not in report['strategy']
            assert 'forecast_digest' not in report['strategy']
        else:
            assert report['strategy']['forecast_digest'].startswith('sha256:')
        json.dumps((report, summary), allow_nan=False)
    # Rising closed historical prices: fixed SMA4/8 and positive CNN have identical fills.
    assert results[1][2]['fills'] == results[7][2]['fills']


@pytest.mark.parametrize('case', ['missing_cnn', 'extra_policy', 'missing_mlp_row', 'mlp_actual',
    'cnn_actual', 'cnn_duplicate', 'cnn_shift', 'mlp_reverse', 'cnn_nan', 'cnn_bool',
    'id_missing', 'id_extra', 'id_invalid', 'short', 'liquidation', 'quantity_step', 'min_quantity'])
def test_invalid_inputs_rejected_before_first_engine(cohort, monkeypatch, case):
    module = analysis()
    predictions, ids, execution = forecasts(cohort), {'cnn':'sha256:'+'a'*64, 'mlp':'sha256:'+'b'*64}, profile()
    if case == 'missing_cnn': del predictions['cnn']
    if case == 'extra_policy': predictions['sma'] = predictions['cnn']
    if case == 'missing_mlp_row': predictions['mlp'] = predictions['mlp'][:-1]
    if case == 'mlp_actual': predictions['mlp'][0]['actual'] += .1
    if case == 'cnn_actual': predictions['cnn'][0]['actual'] += .1
    if case == 'cnn_duplicate': predictions['cnn'].append(predictions['cnn'][-1])
    if case == 'cnn_shift': predictions['cnn'][0]['at'] = '2025-01-02T09:59:59Z'
    if case == 'mlp_reverse': predictions['mlp'].reverse()
    if case == 'cnn_nan': predictions['cnn'][0]['predicted'] = float('nan')
    if case == 'cnn_bool': predictions['cnn'][0]['predicted'] = True
    if case == 'id_missing': del ids['mlp']
    if case == 'id_extra': ids['sma'] = ids['cnn']
    if case == 'id_invalid': ids['cnn'] = 'sha256:BAD'
    if case == 'short': execution = replace(execution, allow_short=True)
    if case == 'liquidation': execution = replace(execution, liquidate_at_end=True)
    if case == 'quantity_step': execution = replace(execution, quantity_step=D(2))
    if case == 'min_quantity': execution = replace(execution, minimum_quantity=D(2))
    def forbidden(*args, **kwargs):
        pytest.fail('invalid input reached engine')
    monkeypatch.setattr(module, 'run_backtest', forbidden)
    with pytest.raises(ValueError):
        next(module.final_cost_backtests(cohort, predictions, model_report_ids=ids, base_profile=execution))


@pytest.mark.parametrize('case', ['subset', 'target', 'features', 'source', 'dataset', 'history'])
def test_inference_revalidates_source_cohort_before_loading(cohort, models, monkeypatch, case):
    module = analysis()
    if case == 'subset': cohort.rows = cohort.rows[:-1]
    if case == 'target': cohort.rows = (replace(cohort.rows[0], target_return=D(999)), *cohort.rows[1:])
    if case == 'features': cohort.rows = (replace(cohort.rows[0], features=(D(9),)*4), *cohort.rows[1:])
    if case == 'source': cohort.source_sha256 = 'bogus'
    if case == 'dataset': cohort.data = replace(cohort.data, dataset_id='sha256:'+'0'*64)
    if case == 'history':
        bars = list(cohort.data.candles)
        bars[7] = replace(bars[7], available_at=bars[8].close_time)
        from market_trader.normalization import normalize_candles
        cohort.data, = normalize_candles(bars, config=cohort.data.config).datasets
    def forbidden(*args, **kwargs):
        pytest.fail('invalid source reached model loader')
    monkeypatch.setattr(module, 'load_cnn_model', forbidden)
    monkeypatch.setattr(module, 'load_mlp_model', forbidden)
    with pytest.raises(ValueError):
        module.predict_final_models(cohort, models)


@pytest.mark.parametrize('api', ['inference', 'backtest'])
def test_unsafe_exit_source_rebuilt_before_loading_or_engine(cohort, monkeypatch, api):
    from market_trader.normalization import normalize_candles
    module = analysis()
    bars = list(cohort.data.candles)
    bars[9] = replace(bars[9], available_at=bars[10].close_time)
    cohort.data, = normalize_candles(tuple(bars), config=cohort.data.config).datasets
    # These are exactly the formerly admitted rows: only entry10's history
    # becomes noncausal. Old snapshot/window callbacks still describe old bars.
    cohort.rows = cohort.rows[:2] + cohort.rows[3:]
    def forbidden(*args, **kwargs):
        pytest.fail('engine-incompatible source reached model loader or backtest')
    monkeypatch.setattr(module, 'load_cnn_model', forbidden)
    monkeypatch.setattr(module, 'load_mlp_model', forbidden)
    monkeypatch.setattr(module, 'run_backtest', forbidden)
    with pytest.raises(ValueError, match='scheduled exit.*available'):
        if api == 'inference':
            module.predict_final_models(cohort, {'cnn': 'unused.json', 'mlp': 'unused.json'})
        else:
            next(replay(cohort))


@pytest.mark.parametrize('delayed_indices', [(8,), (8, 10)])
def test_safe_delayed_source_supports_frozen_inference(cohort, models, delayed_indices):
    from market_trader.final_data import cohort_from_dataset
    from market_trader.normalization import normalize_candles
    bars = list(cohort.data.candles)
    for index in delayed_indices:
        bars[index] = replace(bars[index], available_at=bars[index + 1].close_time)
    data, = normalize_candles(tuple(bars), config=cohort.data.config).datasets
    verified = cohort_from_dataset(data, source_sha256=cohort.source_sha256)
    predictions = analysis().predict_final_models(verified, models)
    assert len(verified.rows) == 24 - len(delayed_indices)
    assert verified.rows[0].entry_at == bars[8].open_time
    for values in predictions.values():
        assert len(values) == len(verified.rows)
        assert [p['at'] for p in values] == [r.decision_at.isoformat() for r in verified.rows]
        assert [p['actual'] for p in values] == [float(r.target_return) for r in verified.rows]


def test_frozen_generator_releases_labels_and_copies_model_ids(cohort):
    ids = {'cnn':'sha256:'+'a'*64, 'mlp':'sha256:'+'b'*64}
    predictions = forecasts(cohort)
    iterator = analysis().final_cost_backtests(cohort, predictions, model_report_ids=ids, base_profile=profile())
    first = next(iterator)
    ids['cnn'] = 'sha256:'+'c'*64
    for model_points in predictions.values():
        for p in model_points:
            p['actual'], p['predicted'] = 999., -999.
    remaining = list(iterator)
    assert all(report['strategy']['model_report_id'] == 'sha256:'+'a'*64
               for policy, _, report, _ in remaining if policy == 'cnn')
    assert [t['entry']['order']['decision_at'] for t in first[2]['trades']] == [
        t['entry']['order']['decision_at'] for t in remaining[0][2]['trades']]
    iterator = replay(cohort)
    next(iterator)
    assert not {'cohort', 'predictions', 'checked', 'row'} & set(iterator.gi_frame.f_locals.keys())
    iterator.close()


def test_ledger_binding_uses_rebuilt_snapshot_not_caller_snapshot(cohort):
    from market_trader.final_data import cohort_from_dataset
    expected = cohort_from_dataset(cohort.data, source_sha256=cohort.source_sha256).snapshot()
    cohort.snapshot = lambda: {'row_digest':'forged caller metadata'}
    iterator = replay(cohort)
    _, _, report, _ = next(iterator)
    assert report['cohort'] == expected
    iterator.close()


def test_sma_control_preserves_existing_exact_mean_semantics(cohort, monkeypatch):
    from market_trader.final_data import cohort_from_dataset
    from market_trader.normalization import normalize_candles
    from market_trader.backtesting import run_backtest
    base = D('2000000000000000000000000000')
    offsets = (18, -24, 9, 21, -14, 28, 4, 15)
    bars = tuple(replace(c, open=base, low=base-D(100), high=base+D(100),
                         close=base+D(offsets[i] if i < 8 else 0))
                 for i,c in enumerate(cohort.data.candles))
    data, = normalize_candles(bars, config=cohort.data.config).datasets
    verified = cohort_from_dataset(data, source_sha256=cohort.source_sha256)
    points = forecasts(verified)
    for rows in points.values():
        for p in rows:
            p['predicted'] = 0.
    calls = []
    class ControlObserved(Exception):
        pass
    def inspect(data, strategy, **kwargs):
        calls.append(1)
        if len(calls) == 7:
            captured = dict(zip(strategy.__code__.co_freevars,
                                (c.cell_contents for c in strategy.__closure__), strict=True))
            assert captured['forecasts'][verified.rows[0].decision_at] == 1
            raise ControlObserved
        return run_backtest(data, strategy, **kwargs)
    monkeypatch.setattr(analysis(), 'run_backtest', inspect)
    with pytest.raises(ControlObserved):
        list(replay(verified, points))


def test_fresh_process_inference_and_nine_ledgers_block_framework_imports(cohort, models, tmp_path):
    import subprocess
    from market_trader.artifacts import DatasetProvenance
    from market_trader.storage import save_dataset
    source = tmp_path/'only-synthetic-candles.json'
    save_dataset(source, cohort.data, provenance=DatasetProvenance('synthetic AP8C unit test'))
    script = '''
import importlib.abc, sys, json
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'numpy'):
            raise AssertionError('framework import: '+fullname)
sys.meta_path.insert(0, Block())
from pathlib import Path
from decimal import Decimal as D
from market_trader.final_analysis import predict_final_models, forecast_metrics, final_cost_backtests
from market_trader.final_data import cohort_from_dataset
from market_trader.storage import load_dataset
from market_trader.backtesting import ExecutionProfile
cohort = cohort_from_dataset(load_dataset(Path(sys.argv[1])).dataset, source_sha256='sha256:'+'f'*64)
points = predict_final_models(cohort, {'cnn':Path(sys.argv[2]), 'mlp':Path(sys.argv[3])})
for model_points in points.values():
    assert forecast_metrics(model_points)['row_count'] == len(cohort.rows)
profile = ExecutionProfile(initial_capital=D(100000), spread=D('2.0'), slippage=D('.1'), price_tick=D('.001'))
seen=[]
for policy, scenario, report, summary in final_cost_backtests(cohort, points,
    model_report_ids={'cnn':'sha256:'+'a'*64,'mlp':'sha256:'+'b'*64}, base_profile=profile):
    seen.append((policy,scenario))
    json.dumps((report,summary),allow_nan=False)
assert len(seen) == len(set(seen)) == 9
assert not any(name.split('.')[0] in ('numpy','torch') for name in sys.modules)
print('stdlib-only synthetic inference, metrics and nine ledgers verified')
'''
    result = subprocess.run([sys.executable, '-c', script, str(source), str(models['cnn']), str(models['mlp'])],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'stdlib-only synthetic inference, metrics and nine ledgers verified'
