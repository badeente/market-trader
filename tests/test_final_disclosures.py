"""Synthetic projections only; never read reserved data or perform inference."""
import math

import pytest
from decimal import Context, Decimal, localcontext
from tests.test_final_audit import cohort, ledger


def expected_curve(report):
    with localcontext(Context(prec=28)):
        peak = Decimal(report['execution']['initial_capital'])
        rows = []
        for index, account in enumerate(report['accounts']):
            equity = Decimal(account['equity'])
            peak = max(peak, equity)
            rows.append(dict(source_index=index, at=account['at'], equity=account['equity'],
                drawdown_points=str(peak-equity), drawdown_fraction=str((equity-peak)/peak)))
        return rows


def test_ledger_projects_full_accounts_and_continuous_quarters(cohort):
    from market_trader.final_disclosures import ledger_disclosures
    from market_trader.reference import trading_summary
    report = ledger(cohort)
    summary = trading_summary(report, year=2025)
    result = ledger_disclosures(report)
    assert result['curve'] == dict(original_points=len(report['accounts']), shown_points=len(report['accounts']),
        sampling='chronological-bucket-extrema-v1', points=expected_curve(report))
    for index, quarter in enumerate(result['quarters']):
        months = summary['months'][index*3:index*3+3]
        assert quarter == dict(quarter=f'2025-Q{index+1}',
            trade_count=sum(m['trade_count'] for m in months),
            **{key:str(sum(Decimal(m[key]) for m in months))
               for key in ('net_points', 'reference_points', 'modeled_cost_points')})
    # The second session does not get a fresh capital/peak at the quarter boundary.
    april = next(p for p in result['curve']['points'] if p['at'].startswith('2025-04'))
    assert Decimal(april['equity']) != Decimal(report['execution']['initial_capital'])


def test_initial_undated_account_is_preserved_without_changing_continuous_totals(cohort):
    from market_trader.final_disclosures import ledger_disclosures
    report = ledger(cohort)
    expected = ledger_disclosures(report)['quarters']
    report['accounts'].insert(0, dict(report['accounts'][0], at=None))
    result = ledger_disclosures(report)
    assert result['quarters'] == expected
    assert result['curve']['points'] == expected_curve(report)
    assert result['curve']['points'][0]['at'] is None


def test_bounded_sampling_preserves_full_curve_drawdowns_and_extrema():
    from datetime import date, timedelta
    from market_trader.final_data import cohort_from_dataset
    from market_trader.final_disclosures import ledger_disclosures
    from tests.test_final_data import synthetic_dataset
    days = [(date(2025, 1, 2)+timedelta(days=i)).isoformat() for i in range(35)
            if (date(2025, 1, 2)+timedelta(days=i)).weekday() < 5]
    from dataclasses import replace
    data = synthetic_dataset(days)
    candles = []
    for index, candle in enumerate(data.candles):
        day, bar = divmod(index, 34)
        price = Decimal(10000) + Decimal(bar)*(200 if day < 10 else -200)
        mark = price + (300 if bar % 2 else -300)
        candles.append(replace(candle, open=price, close=mark,
            high=max(price, mark)+1, low=min(price, mark)-1))
    from market_trader.normalization import normalize_candles
    data, = normalize_candles(tuple(candles), config=data.config, requests=(data.request,)).datasets
    report = ledger(cohort_from_dataset(data, source_sha256='sha256:'+'a'*64))
    full = expected_curve(report)
    result = ledger_disclosures(report)
    curve = result['curve']
    assert curve['original_points'] == len(full) > 512
    assert curve['shown_points'] == len(curve['points']) <= 512
    assert curve['points'] == [full[p['source_index']] for p in curve['points']]
    indices = [p['source_index'] for p in curve['points']]
    assert indices == sorted(set(indices))
    assert indices[0] == 0 and indices[-1] == len(full)-1
    for key, extreme in [('equity', min), ('equity', max), ('drawdown_points', max), ('drawdown_fraction', min)]:
        assert extreme(Decimal(p[key]) for p in curve['points']) == extreme(Decimal(p[key]) for p in full)
    assert result == ledger_disclosures(report)
    # Full running peak, not peaks computed after selecting accounts.
    assert any(Decimal(p['drawdown_points']) > 0 for p in curve['points'])
    with localcontext(Context(prec=6)):
        assert result == ledger_disclosures(report)


@pytest.mark.parametrize('field,value', [('max_drawdown', '-0.5'), ('total_return', '0.5')])
def test_ledger_rejects_stale_annual_equity_summary(cohort, field, value):
    from market_trader.final_disclosures import ledger_disclosures
    report = ledger(cohort)
    report[field] = value
    with pytest.raises(ValueError):
        ledger_disclosures(report)


def test_empty_initial_account_has_four_zero_quarters(cohort):
    from market_trader.final_disclosures import ledger_disclosures
    report = ledger(cohort, trading=False)
    report['accounts'] = [dict(report['accounts'][0], at=None)]
    result = ledger_disclosures(report)
    assert result['curve']['original_points'] == result['curve']['shown_points'] == 1
    assert result['curve']['points'] == expected_curve(report)
    assert result['quarters'] == [dict(quarter=f'2025-Q{i}', trade_count=0,
        net_points='0', reference_points='0', modeled_cost_points='0') for i in range(1, 5)]


@pytest.mark.parametrize('case', ['bool', 'nan', 'infinity', 'stale', 'duplicate', 'reverse', 'bad-date', 'empty', 'extra'])
def test_forecast_slices_validate_all_rows_before_projection(case):
    from market_trader.final_disclosures import forecast_disclosures
    points = [dict(at='2025-01-02T10:00:00+00:00', predicted=0., actual=0.),
              dict(at='2025-04-02T10:00:00+00:00', predicted=1., actual=.5)]
    if case == 'bool': points[1]['actual'] = True
    elif case == 'nan': points[1]['predicted'] = float('nan')
    elif case == 'infinity': points[1]['predicted'] = float('inf')
    elif case == 'stale': points[1]['at'] = '2024-04-02T10:00:00+00:00'
    elif case == 'duplicate': points[1] = dict(points[0])
    elif case == 'reverse': points.reverse()
    elif case == 'bad-date': points[1]['at'] = '2025-02-31T10:00:00+00:00'
    elif case == 'empty': points = []
    else: points[1]['forged'] = True
    with pytest.raises(ValueError):
        forecast_disclosures(points)


@pytest.mark.parametrize('case', ['bool', 'nan', 'infinity', 'stale', 'duplicate', 'reverse', 'bad-date',
                                 'undated-middle', 'empty', 'stale-equity'])
def test_ledger_disclosures_reject_invalid_full_accounts(cohort, case):
    from market_trader.final_disclosures import ledger_disclosures
    report = ledger(cohort)
    if case == 'bool': report['accounts'][1]['equity'] = True
    elif case == 'nan': report['accounts'][1]['equity'] = 'NaN'
    elif case == 'infinity': report['accounts'][1]['equity'] = 'Infinity'
    elif case == 'stale': report['accounts'][0]['at'] = '2024-01-01T10:00:00+00:00'
    elif case == 'duplicate': report['accounts'][1]['at'] = report['accounts'][0]['at']
    elif case == 'reverse': report['accounts'].reverse()
    elif case == 'bad-date': report['accounts'][1]['at'] = '2025-02-31T10:00:00+00:00'
    elif case == 'undated-middle': report['accounts'][1]['at'] = None
    elif case == 'empty': report['accounts'] = []
    else: report['accounts'][1]['equity'] = '123456'
    with pytest.raises(ValueError):
        ledger_disclosures(report)


def test_forecast_slices_score_underlying_rows_and_empty_periods():
    from market_trader.final_disclosures import forecast_disclosures
    points = [dict(at='2025-01-02T10:00:00+00:00', predicted=3., actual=0.),
              dict(at='2025-02-02T10:00:00+00:00', predicted=0., actual=4.),
              dict(at='2025-02-03T10:00:00+00:00', predicted=0., actual=0.)]
    result = forecast_disclosures(points)
    assert len(result['months']) == 12
    assert len(result['quarters']) == 4
    assert result['months'][0] == dict(key='2025-01', row_count=1, mae=3., rmse=3., zero_mae=0., zero_rmse=0.)
    assert result['months'][1]['rmse'] == pytest.approx(math.sqrt(8))
    assert result['quarters'][0] == dict(key='2025-Q1', row_count=3, mae=pytest.approx(7/3),
        rmse=pytest.approx(math.sqrt(25/3)), zero_mae=pytest.approx(4/3), zero_rmse=pytest.approx(math.sqrt(16/3)))
    assert result['quarters'][1] == dict(key='2025-Q2', row_count=0, mae=None, rmse=None, zero_mae=None, zero_rmse=None)
    assert result['months'][-1]['key'] == '2025-12'
    assert result['quarters'][-1]['key'] == '2025-Q4'
