"""Synthetic independent AP8C check calculations; never open reserved files."""
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D, localcontext, Context
import json
from types import SimpleNamespace

import pytest


def audit():
    from market_trader import final_audit
    return final_audit


@pytest.fixture
def cohort():
    from market_trader.calendars import SessionCalendar, TradingSession
    from market_trader.domain import Candle
    from market_trader.normalization import NormalizationConfig, normalize_candles
    from market_trader.training_data import TrainingExample, candle_features
    starts = (datetime(2025, 1, 2, 8, tzinfo=UTC), datetime(2025, 4, 2, 7, tzinfo=UTC))
    interval = timedelta(minutes=15)
    sessions = tuple(TradingSession(at, at + 34*interval) for at in starts)
    calendar = SessionCalendar('synthetic', datetime(2025, 1, 1, tzinfo=UTC),
                               datetime(2026, 1, 1, tzinfo=UTC), sessions)
    candles = tuple(Candle('deuidxeur', interval, at+i*interval, at+(i+1)*interval,
                           at+(i+1)*interval, D(100+i)+D('.0004'), D(102+i),
                           D(98+i), D(100+i)+D('.125'), D(1))
                    for at in starts for i in range(34))
    data, = normalize_candles(candles, config=NormalizationConfig(calendar)).datasets
    rows = []
    with localcontext(Context(prec=28)):
        for start in (0, 34):
            for i in range(start+8, start+32):
                history = candles[i-8:i]
                rows.append(TrainingExample(history[-1].close_time, candles[i].open_time,
                    candles[i+2].open_time, candles[i+2].available_at, candle_features(history),
                    (candles[i+2].open-candles[i].open)/candles[i].open))
    result = SimpleNamespace(data=data, rows=tuple(rows), source_sha256='sha256:'+'a'*64, audit={})
    result.window = lambda row: candles[next(i for i,c in enumerate(candles) if c.open_time == row.entry_at)-8:next(i for i,c in enumerate(candles) if c.open_time == row.entry_at)]
    result.snapshot = lambda: dict(protocol='ap8c-frozen-final-2025-v1',
        source_sha256=result.source_sha256, dataset_id=data.dataset_id, row_count=len(result.rows))
    return result


def points(cohort, predicted=.01):
    return [dict(at=r.decision_at.isoformat(), predicted=predicted, actual=float(r.target_return))
            for r in cohort.rows]


def test_forecasts_independent_source_backed_metrics(cohort):
    rows = points(cohort)
    expected_mae = sum(abs(p['predicted']-p['actual']) for p in rows)/len(rows)
    expected_rmse = (sum((p['predicted']-p['actual'])**2 for p in rows)/len(rows))**.5
    result = audit().audit_forecasts(cohort, rows)
    assert result['row_count'] == 48
    assert result['mae'] == pytest.approx(expected_mae)
    assert result['rmse'] == pytest.approx(expected_rmse)
    assert result['zero_mae'] == pytest.approx(sum(p['actual'] for p in rows)/len(rows))
    assert result['zero_rmse'] > result['zero_mae']
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('case', ['target', 'entry', 'exit', 'available', 'missing', 'duplicate',
                                  'history', 'year', 'source_open', 'source_close', 'partial', 'source_id'])
def test_forged_source_rows_rejected_even_when_actual_resealed(cohort, case):
    row = cohort.rows[0]
    if case == 'target':
        cohort.rows = (replace(row, target_return=D('.123')),)+cohort.rows[1:]
    elif case in ('entry', 'exit', 'available'):
        field = {'entry':'entry_at', 'exit':'exit_at', 'available':'target_available_at'}[case]
        cohort.rows = (replace(row, **{field:getattr(row, field)+timedelta(minutes=15)}),)+cohort.rows[1:]
    elif case == 'missing':
        cohort.rows = cohort.rows[1:]
    elif case == 'duplicate':
        cohort.rows = (row,)+cohort.rows
    elif case == 'history':
        cohort.window = lambda row: cohort.data.candles[:7]
    elif case == 'year':
        cohort.rows = (replace(row, decision_at=row.decision_at.replace(year=2024)),)+cohort.rows[1:]
    elif case in ('source_open', 'source_close'):
        bars = list(cohort.data.candles)
        bars[8] = replace(bars[8], **{case.removeprefix('source_'):D('NaN')})
        cohort.data = replace(cohort.data, candles=tuple(bars))
    elif case == 'partial':
        cohort.data = replace(cohort.data, candles=cohort.data.candles[:-1])
    elif case == 'source_id':
        cohort.source_sha256 = 'not-a-hash'
    with pytest.raises(ValueError):
        audit().audit_forecasts(cohort, points(cohort))


@pytest.mark.parametrize('case', ['bool', 'nan', 'inf', 'actual', 'duplicate', 'missing',
                                  'offset', 'naive', 'nonstring', 'extra', 'overflow', 'space'])
def test_invalid_forecasts_rejected(cohort, case):
    values = points(cohort)
    if case == 'bool': values[0]['predicted'] = True
    if case == 'nan': values[0]['predicted'] = float('nan')
    if case == 'inf': values[0]['actual'] = float('inf')
    if case == 'actual': values[0]['actual'] = .987
    if case == 'duplicate': values[1] = values[0]
    if case == 'missing': values.pop()
    if case == 'offset': values[0]['at'] = '2025-01-02T11:00:00+01:00'
    if case == 'naive': values[0]['at'] = '2025-01-02T10:00:00'
    if case == 'nonstring': values[0]['at'] = True
    if case == 'extra': values[0]['future'] = 1
    if case == 'overflow': values[0]['predicted'] = 10**1000
    if case == 'space': values[0]['at'] = values[0]['at'].replace('T', ' ')
    with pytest.raises(ValueError):
        audit().audit_forecasts(cohort, values)


def test_scaled_rmse_does_not_overflow_squares(cohort):
    result = audit().audit_forecasts(cohort, points(cohort, 1e200))
    assert result['rmse'] == pytest.approx(1e200)
    assert result['mae'] == pytest.approx(1e200)


def test_largest_finite_forecast_stays_finite(cohort):
    import sys
    result = audit().audit_forecasts(cohort, points(cohort, sys.float_info.max))
    assert result['mae'] == sys.float_info.max
    assert result['rmse'] == sys.float_info.max


def ledger(cohort, scenario='baseline', policy='cnn', trading=True, initial=D(100000)):
    from market_trader.backtesting import ExecutionProfile, run_backtest
    from market_trader.robustness_analysis import _frozen_strategy, _json_value
    from market_trader.reporting import BACKTEST_REPORT_FORMAT
    factor = {'half':D('.5'), 'baseline':D(1), 'double':D(2)}[scenario]
    profile = ExecutionProfile(initial_capital=initial, spread=D('2.0')*factor,
        slippage=D('.1')*factor, price_tick=D('.001'))
    forecasts = {row.decision_at:.01 if trading else 0 for row in cohort.rows}
    result = run_backtest(cohort.data, _frozen_strategy(cohort.data, forecasts),
                          lookback=8, profile=profile)
    report = asdict(result)
    report['execution'] = report.pop('profile')
    report.update(format=BACKTEST_REPORT_FORMAT, cohort=cohort.snapshot(),
        protocol='ap8c-frozen-final-2025-v1', source_sha256=cohort.source_sha256,
        provenance={'source_sha256':cohort.source_sha256},
        strategy=dict(name='ap8c_frozen_forecasts_long', policy=policy, kind=policy, lookback=8,
            horizon_bars=2, entry_threshold=D(0), quantity=D(1), scenario=scenario, factor=factor,
            model_report_id='sha256:'+'b'*64, forecast_digest='sha256:'+'c'*64))
    return json.loads(json.dumps(report, default=_json_value))


@pytest.mark.parametrize('scenario', ['half', 'baseline', 'double'])
@pytest.mark.parametrize('trading', [True, False])
def test_source_backed_ledger_summary_matches_existing_projection(cohort, scenario, trading):
    from market_trader.reference import trading_summary
    report = ledger(cohort, scenario, trading=trading)
    result = audit().audit_ledger(cohort, report)
    assert result == trading_summary(report, year=2025)
    assert len(result['months']) == 12
    assert result['months'][1]['trade_count'] == 0
    assert result['trade_count'] == (16 if trading else 0)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('case', ['dataset', 'source', 'cohort', 'protocol', 'policy', 'scenario',
    'factor', 'lookback_bool', 'horizon', 'threshold', 'quantity', 'spread', 'slippage',
    'capital', 'commission', 'tick', 'step', 'minimum', 'short', 'liquidation', 'format',
    'fill_reference', 'fill_price', 'fill_fee', 'fill_quantity', 'fill_bool', 'fill_nan',
    'trade_gross', 'trade_net', 'trade_copy', 'fill_order', 'entry_action', 'plan_price',
    'decision', 'exit_decision', 'exit_early', 'accounts_missing', 'account_clock',
    'balance', 'equity', 'realized', 'unrealized', 'return', 'drawdown', 'pending',
    'position', 'rejection', 'oversized'])
def test_ledger_rejects_resealed_contradictions(cohort, case):
    report = ledger(cohort)
    def fill(key, value):
        report['fills'][0][key] = value
        report['trades'][0]['entry'][key] = value
    if case == 'dataset': report['dataset_id'] = 'sha256:'+'f'*64
    elif case == 'source': report['provenance']['source_sha256'] = 'sha256:'+'f'*64
    elif case == 'cohort': report['cohort']['row_count'] -= 1
    elif case == 'protocol': report['cohort']['protocol'] = 'other'
    elif case == 'policy': report['strategy']['policy'] = 'ridge'
    elif case == 'scenario': report['strategy']['scenario'] = 'free'
    elif case == 'factor': report['strategy']['factor'] = '2'
    elif case == 'lookback_bool': report['strategy']['lookback'] = True
    elif case == 'horizon': report['strategy']['horizon_bars'] = 1
    elif case == 'threshold': report['strategy']['entry_threshold'] = '0.1'
    elif case == 'quantity': report['strategy']['quantity'] = '2'
    elif case in ('spread','slippage','capital','commission','tick','step','minimum'):
        field = {'capital':'initial_capital','commission':'commission_rate','tick':'price_tick',
                 'step':'quantity_step','minimum':'minimum_quantity'}.get(case, case)
        report['execution'][field] = '3'
    elif case == 'short': report['execution']['allow_short'] = True
    elif case == 'liquidation': report['execution']['liquidate_at_end'] = True
    elif case == 'format': report['format'] = 'unrecognized'
    elif case == 'fill_reference': fill('reference_price','999')
    elif case == 'fill_price': fill('price','999')
    elif case == 'fill_fee': fill('fee','1')
    elif case == 'fill_quantity': fill('quantity','2')
    elif case == 'fill_bool': fill('quantity',True)
    elif case == 'fill_nan': fill('price','NaN')
    elif case == 'trade_gross': report['trades'][0]['gross_pnl'] = '999'
    elif case == 'trade_net': report['trades'][0]['net_pnl'] = '999'
    elif case == 'trade_copy': report['trades'][0]['entry']['price'] = '999'
    elif case == 'fill_order': report['fills'][0]['order'] = None; report['trades'][0]['entry']['order'] = None
    elif case == 'entry_action':
        report['fills'][0]['order']['signal']['action'] = 'ENTER_SHORT'
        report['trades'][0]['entry']['order']['signal']['action'] = 'ENTER_SHORT'
    elif case == 'plan_price':
        report['fills'][0]['order']['plan']['entry_price'] = '999'
        report['trades'][0]['entry']['order']['plan']['entry_price'] = '999'
    elif case == 'decision':
        report['fills'][0]['order']['decision_at'] = '2025-01-02T09:45:00+00:00'
        report['trades'][0]['entry']['order']['decision_at'] = '2025-01-02T09:45:00+00:00'
    elif case == 'exit_decision':
        report['fills'][1]['order']['decision_at'] = '2025-01-02T10:15:00+00:00'
        report['trades'][0]['exit']['order']['decision_at'] = '2025-01-02T10:15:00+00:00'
    elif case == 'exit_early':
        report['fills'][1]['candle_open_time'] = '2025-01-02T10:15:00+00:00'
        report['trades'][0]['exit']['candle_open_time'] = '2025-01-02T10:15:00+00:00'
    elif case == 'accounts_missing': report['accounts'].pop(1)
    elif case == 'account_clock': report['accounts'][1]['at'] = report['accounts'][0]['at']
    elif case in ('balance','equity','realized','unrealized'):
        field = {'realized':'realized_pnl','unrealized':'unrealized_pnl'}.get(case,case)
        report['accounts'][10][field] = '999'
    elif case == 'return': report['total_return'] = '999'
    elif case == 'drawdown': report['max_drawdown'] = '-1'
    elif case == 'pending': report['unfilled_order'] = {}
    elif case == 'position': report['position'] = {}
    elif case == 'rejection': report['rejections'] = [{}]
    elif case == 'oversized': report['fills'] = [report['fills'][0]]*50002
    with pytest.raises(ValueError):
        audit().audit_ledger(cohort, report)


@pytest.mark.parametrize('case', ['top_source', 'top_protocol', 'kind', 'name', 'digest',
                                  'model', 'sma_period', 'rejections_bool', 'rejections_none'])
def test_frozen_metadata_not_just_arithmetic(cohort, case):
    report = ledger(cohort)
    report['protocol'] = 'ap8c-frozen-final-2025-v1'
    report['source_sha256'] = cohort.source_sha256
    report['strategy']['kind'] = 'cnn'
    if case == 'top_source': report['source_sha256'] = 'sha256:'+'f'*64
    elif case == 'top_protocol': report['protocol'] = 'other'
    elif case == 'kind': report['strategy']['kind'] = 'sma'
    elif case == 'name': report['strategy']['name'] = 'new-strategy'
    elif case == 'digest': report['strategy']['forecast_digest'] = 'not-a-digest'
    elif case == 'model': report['strategy']['model_report_id'] = 'not-a-model'
    elif case == 'sma_period':
        report['strategy'].update(policy='sma', kind='sma', name='ap8c_sma4_8_long',
            control_id='ap1-sma4-8', sma_fast_period=5, sma_slow_period=8,
            control_input_digest='sha256:'+'e'*64)
    elif case == 'rejections_bool': report['rejections'] = False
    elif case == 'rejections_none': report['rejections'] = None
    with pytest.raises(ValueError):
        audit().audit_ledger(cohort, report)


def test_delayed_target_after_session_is_excluded_independently(cohort):
    from market_trader.final_data import cohort_from_dataset
    from market_trader.normalization import normalize_candles
    bars = list(cohort.data.candles)
    bars[33] = replace(bars[33], available_at=bars[33].available_at+timedelta(minutes=15))
    data, = normalize_candles(tuple(bars), config=cohort.data.config).datasets
    verified = cohort_from_dataset(data, source_sha256=cohort.source_sha256)
    assert len(verified.rows) == 47
    assert audit().audit_forecasts(verified, points(verified))['row_count'] == 47


def test_producer_all_nine_synthetic_ledgers_reconcile(cohort):
    from market_trader.final_data import cohort_from_dataset
    from market_trader.final_analysis import final_cost_backtests, forecast_metrics
    from market_trader.backtesting import ExecutionProfile
    verified = cohort_from_dataset(cohort.data, source_sha256=cohort.source_sha256)
    predictions = {'cnn':points(verified, .01), 'mlp':points(verified, -.01)}
    for kind in predictions:
        assert audit().audit_forecasts(verified, predictions[kind]) == pytest.approx(forecast_metrics(predictions[kind]))
    profile = ExecutionProfile(initial_capital=D(100000), spread=D('2.0'), slippage=D('.1'), price_tick=D('.001'))
    observed = set()
    for policy, scenario, report, summary in final_cost_backtests(verified, predictions,
            model_report_ids={'cnn':'sha256:'+'b'*64,'mlp':'sha256:'+'c'*64}, base_profile=profile):
        assert audit().audit_ledger(verified, report) == summary
        observed.add((policy, scenario))
    assert observed == {(policy, scenario) for policy in ('cnn','mlp','sma') for scenario in ('half','baseline','double')}


def test_delayed_exit_reproduction_is_rejected_by_independent_ledger_audit(cohort):
    from market_trader.final_data import cohort_from_dataset
    from market_trader.normalization import normalize_candles
    bars = list(cohort.data.candles)
    bars[9] = replace(bars[9], available_at=bars[10].close_time)
    cohort.data, = normalize_candles(tuple(bars), config=cohort.data.config).datasets
    # Reconstruct the formerly admitted source-backed rows, without using the
    # now-stricter producer constructor or trusting its eligibility logic.
    cohort.rows = cohort.rows[:2] + cohort.rows[3:]
    histories = {bars[i].open_time: tuple(bars[i-8:i]) for i in range(8, len(bars))}
    cohort.window = lambda row: histories[row.entry_at]
    cohort.snapshot = lambda: dict(protocol='ap8c-frozen-final-2025-v1',
        source_sha256=cohort.source_sha256, dataset_id=cohort.data.dataset_id,
        row_count=len(cohort.rows))
    assert audit().audit_forecasts(cohort, points(cohort))['row_count'] == 47
    report = ledger(cohort)
    first = report['trades'][0]
    assert first['entry']['candle_open_time'] == bars[8].open_time.isoformat()
    assert first['exit']['candle_open_time'] == bars[11].open_time.isoformat()
    with pytest.raises(ValueError, match='horizon|exit'):
        audit().audit_ledger(cohort, report)
    with pytest.raises(ValueError, match='scheduled exit.*available'):
        cohort_from_dataset(cohort.data, source_sha256=cohort.source_sha256)


@pytest.mark.parametrize('delayed_indices', [(8,), (8, 10)])
def test_safe_delayed_source_all_nine_ledgers_reconcile(cohort, delayed_indices):
    from market_trader.final_data import cohort_from_dataset
    from market_trader.final_analysis import final_cost_backtests
    from market_trader.backtesting import ExecutionProfile
    from market_trader.normalization import normalize_candles
    bars = list(cohort.data.candles)
    for index in delayed_indices:
        bars[index] = replace(bars[index], available_at=bars[index + 1].close_time)
    data, = normalize_candles(tuple(bars), config=cohort.data.config).datasets
    verified = cohort_from_dataset(data, source_sha256=cohort.source_sha256)
    assert len(verified.rows) == 48 - len(delayed_indices)
    predictions = {'cnn': points(verified), 'mlp': points(verified, -.01)}
    for values in predictions.values():
        assert audit().audit_forecasts(verified, values)['row_count'] == len(verified.rows)
    profile = ExecutionProfile(initial_capital=D(100000), spread=D('2.0'), slippage=D('.1'), price_tick=D('.001'))
    observed = set()
    for policy, scenario, report, summary in final_cost_backtests(verified, predictions,
            model_report_ids={'cnn': 'sha256:'+'b'*64, 'mlp': 'sha256:'+'c'*64}, base_profile=profile):
        assert report['cohort'] == verified.snapshot()
        assert audit().audit_ledger(verified, report) == summary
        observed.add((policy, scenario))
        for trade in report['trades']:
            assert (datetime.fromisoformat(trade['exit']['candle_open_time'])
                    - datetime.fromisoformat(trade['entry']['candle_open_time'])) == timedelta(minutes=30)
        if policy != 'mlp':
            assert report['trades'][0]['entry']['candle_open_time'] == bars[8].open_time.isoformat()
            assert report['trades'][0]['exit']['candle_open_time'] == bars[10].open_time.isoformat()
    assert observed == {(p, s) for p in ('cnn', 'mlp', 'sma') for s in ('half', 'baseline', 'double')}


def test_source_backed_fills_cannot_exceed_available_capital(cohort):
    from market_trader.final_data import cohort_from_dataset
    from market_trader.normalization import normalize_candles
    bars = tuple(replace(bar, **{key:getattr(bar,key)+D(200000)
                                for key in ('open','high','low','close')}) for bar in cohort.data.candles)
    data, = normalize_candles(bars, config=cohort.data.config).datasets
    verified = cohort_from_dataset(data, source_sha256=cohort.source_sha256)
    report = ledger(verified, initial=D(300000))
    report['execution']['initial_capital'] = '100000'
    with localcontext(Context(prec=28)):
        peak, dd = D(100000), D(0)
        for account in report['accounts']:
            for field in ('balance', 'equity'):
                account[field] = str(D(account[field])-D(200000))
            equity = D(account['equity'])
            peak = max(peak, equity)
            dd = min(dd, (equity-peak)/peak)
        report['max_drawdown'] = str(dd)
        report['total_return'] = str((D(report['accounts'][-1]['equity'])-D(100000))/D(100000))
    with pytest.raises(ValueError, match='capital'):
        audit().audit_ledger(verified, report)


def test_audit_has_no_producer_arithmetic_dependency(cohort, monkeypatch):
    import market_trader.backtesting as backtesting
    import market_trader.reference as reference
    import market_trader.report_validation as validation
    import market_trader.final_analysis as analysis
    report = ledger(cohort)
    expected = reference.trading_summary(report, year=2025)
    def forbidden(*args, **kwargs):
        raise AssertionError('producer arithmetic must not establish independent truth')
    monkeypatch.setattr(backtesting, 'run_backtest', forbidden)
    monkeypatch.setattr(reference, 'trading_summary', forbidden)
    monkeypatch.setattr(validation, 'validate_ledger', forbidden)
    monkeypatch.setattr(analysis, 'forecast_metrics', forbidden)
    assert audit().audit_ledger(cohort, report) == expected
    assert audit().audit_forecasts(cohort, points(cohort))['row_count'] == 48
