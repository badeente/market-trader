"""Pure AP8C disclosures from existing forecasts and continuous annual ledgers.

No model, raw-source or engine invocation. Slices are descriptive projections,
not separate experiments; drawdowns are computed on all accounts before sampling.
"""
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext

from market_trader.final_analysis import _validated_points, forecast_metrics
from market_trader.reference import trading_summary
from market_trader.report_validation import number, timestamp, validate_ledger


def ledger_disclosures(report):
    """Project reconciled continuous accounts and quarterly closed-trade totals."""
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        accounts = report['accounts']
        if type(accounts) is not list or not 1 <= len(accounts) <= 50001:
            raise ValueError('bounded nonempty account history required')
        initial = number(report['execution']['initial_capital'])
        normalized = report
        if accounts[0]['at'] is None and len(accounts) > 1:
            # The legacy validator allows undated history only when empty.
            # Validate an optional explicit initial snapshot separately, then
            # reconcile every dated account against the unchanged fills/trades.
            initial_only = dict(report, accounts=accounts[:1], fills=[], trades=[], position=None)
            validate_ledger(initial_only)
            normalized = dict(report, accounts=accounts[1:])
        if len(accounts) == 1 and accounts[0]['at'] is None:
            validate_ledger(report)
            if report['position'] is not None or report['unfilled_order'] is not None or report['rejections']:
                raise ValueError('final ledger must be closed and unrejected')
            summary = dict(months=[dict(trade_count=0, net_points='0', reference_points='0',
                modeled_cost_points='0') for _ in range(12)])
        else:
            summary = trading_summary(normalized, year=2025)
        peak = initial
        curve = []
        for index, account in enumerate(accounts):
            at = account['at']
            if at is not None and timestamp(at).year != 2025:
                raise ValueError('account outside final year')
            equity = number(account['equity'])
            peak = max(peak, equity)
            curve.append(dict(source_index=index, at=at, equity=account['equity'],
                drawdown_points=str(peak-equity), drawdown_fraction=str((equity-peak)/peak)))
        if (number(report['max_drawdown']) != min(number(p['drawdown_fraction']) for p in curve)
                or number(report['total_return']) != (number(accounts[-1]['equity'])-initial)/initial):
            raise ValueError('annual return/drawdown differs from full account curve')
        quarters = []
        for quarter in range(1, 5):
            months = summary['months'][(quarter-1)*3:quarter*3]
            quarters.append(dict(quarter=f'2025-Q{quarter}', trade_count=sum(m['trade_count'] for m in months),
                **{key:str(sum(number(m[key]) for m in months))
                   for key in ('net_points', 'reference_points', 'modeled_cost_points')}))
        selected = _sample_curve(curve)
        return dict(quarters=quarters, curve=dict(original_points=len(curve), shown_points=len(selected),
            sampling='chronological-bucket-extrema-v1', points=selected))


def _sample_curve(curve):
    """Keep endpoints/global extrema plus 126 chronological buckets' extrema.

    At most six mandatory indices + four per bucket = 510 points. First ties
    win deterministically. Every value/peak is derived before this selection.
    """
    if len(curve) <= 512:
        return curve
    criteria = (('equity', min), ('equity', max),
                ('drawdown_points', max), ('drawdown_fraction', min))
    def extrema(indices):
        return {choose(indices, key=lambda i: Decimal(curve[i][key])) for key, choose in criteria}
    chosen = {0, len(curve)-1} | extrema(range(len(curve)))
    for bucket in range(126):
        chosen.update(extrema(range(bucket*len(curve)//126, (bucket+1)*len(curve)//126)))
    return [curve[index] for index in sorted(chosen)]


def forecast_disclosures(points):
    """Score all original rows in each calendar slice; never average slice RMSEs."""
    checked = _validated_points(points)
    def slices(quarterly):
        result = []
        for period in range(1, 5 if quarterly else 13):
            selected = [point for point, (at, _, _) in zip(points, checked, strict=True)
                        if ((at.month-1)//3+1 if quarterly else at.month) == period]
            metrics = forecast_metrics(selected) if selected else dict(
                row_count=0, mae=None, rmse=None, zero_mae=None, zero_rmse=None)
            result.append(dict(key=f'2025-Q{period}' if quarterly else f'2025-{period:02}', **metrics))
        return result
    return dict(months=slices(False), quarters=slices(True))
