"""Independent AP8C numerical checks, not strategy replay or model inference.

Only caller-supplied, bounded in-memory source candles are inspected. The parent
verifies artifact identities and replays strategy decisions separately.
"""
from datetime import UTC, datetime, timedelta
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
import math
import re
from fractions import Fraction
from zoneinfo import ZoneInfo

from market_trader.calendars import SessionCalendar

_START = datetime(2025, 1, 1, tzinfo=UTC)
_END = datetime(2026, 1, 1, tzinfo=UTC)
_CONTEXT = Context(prec=28, rounding=ROUND_HALF_EVEN)
_LIMIT = 50000


def _clock(value):
    if isinstance(value, str):
        if len(value) > 40 or re.fullmatch(
                r'2025-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)', value) is None:
            raise ValueError('ISO final-year UTC timestamp required')
        try:
            value = datetime.fromisoformat(value)
        except ValueError as error:
            raise ValueError('invalid timestamp') from error
    if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
        raise ValueError('explicit UTC timestamp required')
    if not _START <= value < _END:
        raise ValueError('timestamp outside final year')
    return value


def _decimal(value):
    if type(value) not in (str, int, float, Decimal):
        raise ValueError('finite numeric value required, not bool')
    if isinstance(value, str) and len(value) > 160:
        raise ValueError('oversized decimal')
    try:
        result = Decimal(str(value))
    except (ValueError, ArithmeticError) as error:
        raise ValueError('invalid decimal') from error
    if (not result.is_finite() or len(result.as_tuple().digits) > 128
            or abs(result.as_tuple().exponent) > 128 or abs(result.adjusted()) > 128):
        raise ValueError('nonfinite or unbounded decimal')
    return result


def _source(cohort):
    """Independently derive eligible target windows from complete source days."""
    data, rows = cohort.data, cohort.rows
    bars = data.candles
    if (type(bars) is not tuple or not 1 <= len(bars) <= _LIMIT
            or type(rows) is not tuple or not 1 <= len(rows) <= _LIMIT):
        raise ValueError('source candles and rows must be bounded nonempty tuples')
    if not isinstance(cohort.source_sha256, str) or not re.fullmatch(r'sha256:[0-9a-f]{64}', cohort.source_sha256):
        raise ValueError('invalid source identity')
    interval = timedelta(minutes=15)
    calendar = data.config.calendar
    if (data.instrument != 'deuidxeur' or data.interval != interval
            or not isinstance(calendar, SessionCalendar) or data.quality.gaps
            or calendar.coverage_start != _START or calendar.coverage_end != _END
            or len(calendar.sessions) > _LIMIT):
        raise ValueError('source scope differs from final-year protocol')
    berlin = ZoneInfo('Europe/Berlin')
    groups = {}
    previous = None
    for bar in bars:
        at = _clock(bar.open_time)
        _clock(bar.close_time)
        _clock(bar.available_at)
        if (previous is not None and at <= previous or bar.instrument != data.instrument
                or bar.interval != interval or bar.close_time != at+interval
                or bar.available_at < bar.close_time):
            raise ValueError('invalid source candle clocks or series')
        prices = [_decimal(getattr(bar, field)) for field in ('open', 'high', 'low', 'close')]
        op, hi, lo, cl = prices
        if min(prices) <= 0 or not lo <= min(op, cl) <= max(op, cl) <= hi or _decimal(bar.volume) < 0:
            raise ValueError('invalid source OHLCV')
        groups.setdefault(at.astimezone(berlin).date(), []).append(bar)
        previous = at
    sessions = {}
    previous = None
    for session in calendar.sessions:
        start, end = _clock(session.open_time), _clock(session.close_time)
        local = start.astimezone(berlin)
        if (previous is not None and start < previous or local.weekday() >= 5
                or (local.hour, local.minute, local.second, local.microsecond) != (9, 0, 0, 0)
                or end-start != 34*interval):
            raise ValueError('invalid research session')
        sessions[local.date()] = session
        previous = end
    if set(groups) != set(sessions):
        raise ValueError('observed days differ from source calendar')
    expected = []
    for day, candles in groups.items():
        session = sessions[day]
        if len(candles) != 34 or any(c.open_time != session.open_time+i*interval for i,c in enumerate(candles)):
            raise ValueError('incomplete research session')
        for i in range(8, 32):
            history, future = tuple(candles[i-8:i]), candles[i:i+3]
            at = history[-1].close_time
            if (any(c.available_at > at for c in history)
                    or max(c.available_at for c in future) > session.close_time):
                continue
            expected.append((history, future))
    if len(expected) != len(rows):
        raise ValueError('source cohort omits or duplicates eligible rows')
    with localcontext(_CONTEXT):
        for row, (history, future) in zip(rows, expected, strict=True):
            for field in ('decision_at', 'entry_at', 'exit_at', 'target_available_at'):
                _clock(getattr(row, field))
            target = (future[2].open-future[0].open)/future[0].open
            if (row.decision_at != history[-1].close_time or row.entry_at != future[0].open_time
                    or row.exit_at != future[2].open_time
                    or row.target_available_at != max(c.available_at for c in future)
                    or _decimal(row.target_return) != target
                    or cohort.window(row) != history):
                raise ValueError('row clocks, history or target differs from source candles')
    return bars, {row.decision_at: row for row in rows}


def audit_forecasts(cohort, points):
    """Check every source target, then compute errors without producer helpers."""
    _source(cohort)
    if type(points) not in (list, tuple) or not 1 <= len(points) <= _LIMIT:
        raise ValueError('forecasts must be a bounded nonempty sequence')
    if len(points) != len(cohort.rows):
        raise ValueError('forecast count differs from source rows')
    errors, actuals = [], []
    for row, point in zip(cohort.rows, points, strict=True):
        if type(point) is not dict or set(point) != {'at', 'actual', 'predicted'}:
            raise ValueError('invalid forecast fields')
        if not isinstance(point['at'], str) or _clock(point['at']) != row.decision_at:
            raise ValueError('forecast clock differs from source row')
        predicted, actual = point['predicted'], point['actual']
        try:
            valid = all(type(v) in (int, float) and math.isfinite(v) for v in (predicted, actual))
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError('forecast values must be finite numbers, not booleans')
        if actual != float(row.target_return):
            raise ValueError('forecast actual differs from source target')
        error = predicted-actual
        if not math.isfinite(error):
            raise ValueError('forecast error overflow')
        errors.append(abs(error))
        actuals.append(abs(actual))
    count = len(errors)
    def metrics(values):
        # Decimal accumulation is independent of the producer's normalized
        # float scorer and cannot overflow when finite errors are squared.
        with localcontext(Context(prec=80, rounding=ROUND_HALF_EVEN)):
            total = squares = Decimal(0)
            for value in values:
                exact = Decimal.from_float(float(value))
                total += exact
                squares += exact*exact
            return float(total/count), float((squares/count).sqrt())
    mae, rmse = metrics(errors)
    zero_mae, zero_rmse = metrics(actuals)
    return dict(row_count=count, mae=mae, rmse=rmse, zero_mae=zero_mae, zero_rmse=zero_rmse)


def _price(reference, execution, side):
    """Exact rational offset/grid, followed by engine's Decimal tick product."""
    offset = Fraction(_decimal(execution['spread']))/2 + Fraction(_decimal(execution['slippage']))
    tick = _decimal(execution['price_tick'])
    units = (Fraction(reference)+(offset if side == 'buy' else -offset))/Fraction(tick)
    steps = math.ceil(units) if side == 'buy' else math.floor(units)
    with localcontext(_CONTEXT) as context:
        context.prec = max(28, len(str(abs(steps)))+len(tick.as_tuple().digits))
        price = Decimal(steps)*tick
    if price <= 0:
        raise ValueError('nonpositive execution price')
    return price


def _account(actual, at, balance, equity, realized, unrealized):
    if _clock(actual['at']) != at:
        raise ValueError('account clock differs from source close')
    for key, expected in (('balance', balance), ('equity', equity),
                          ('realized_pnl', realized), ('unrealized_pnl', unrealized)):
        if _decimal(actual[key]) != expected:
            raise ValueError(f'account {key} differs from independent source mark')


def audit_ledger(cohort, report):
    """Reconcile recorded fills and all account marks, not strategy decisions.

    This is deliberately not a second simulator: supplied fill events are the
    only trades counted. The parent's same-engine replay establishes that no
    eligible strategy actions were omitted or added.
    """
    try:
        with localcontext(_CONTEXT):
            return _ledger(cohort, report)
    except (KeyError, TypeError, IndexError, ArithmeticError) as error:
        raise ValueError('invalid numerical ledger') from error


def _metadata(cohort, report):
    from market_trader.reporting import BACKTEST_REPORT_FORMAT
    if (report['format'] != BACKTEST_REPORT_FORMAT
            or report['cohort'] != cohort.snapshot()
            or report['cohort']['protocol'] != 'ap8c-frozen-final-2025-v1'
            or report['protocol'] != 'ap8c-frozen-final-2025-v1'
            or report['source_sha256'] != cohort.source_sha256
            or report['provenance']['source_sha256'] != cohort.source_sha256):
        raise ValueError('ledger format/cohort/source identity mismatch')
    strategy = report['strategy']
    policy = strategy['policy']
    if policy not in ('cnn', 'mlp', 'sma') or strategy['kind'] != policy:
        raise ValueError('unapproved final policy')
    expected_name = 'ap8c_sma4_8_long' if policy == 'sma' else 'ap8c_frozen_forecasts_long'
    if strategy['name'] != expected_name:
        raise ValueError('unapproved final strategy')
    digest_fields = ('control_input_digest',) if policy == 'sma' else ('model_report_id', 'forecast_digest')
    for key in digest_fields:
        if type(strategy[key]) is not str or re.fullmatch(r'sha256:[0-9a-f]{64}', strategy[key]) is None:
            raise ValueError('invalid model/input digest')
    if policy == 'sma':
        if (strategy['control_id'] != 'ap1-sma4-8'
                or type(strategy['sma_fast_period']) is not int or strategy['sma_fast_period'] != 4
                or type(strategy['sma_slow_period']) is not int or strategy['sma_slow_period'] != 8
                or 'model_report_id' in strategy or 'forecast_digest' in strategy):
            raise ValueError('unapproved SMA control')
    factors = {'half':Decimal('.5'), 'baseline':Decimal(1), 'double':Decimal(2)}
    factor = factors.get(strategy['scenario'])
    if factor is None or _decimal(strategy['factor']) != factor:
        raise ValueError('unapproved final cost scenario or factor')
    for key, value in (('lookback', 8), ('horizon_bars', 2)):
        if type(strategy[key]) is not int or strategy[key] != value:
            raise ValueError('unapproved strategy history/horizon')
    if _decimal(strategy['quantity']) != 1 or _decimal(strategy['entry_threshold']) != 0:
        raise ValueError('unapproved quantity/entry threshold')
    execution = report['execution']
    expected = dict(initial_capital=Decimal(100000), price_tick=Decimal('.001'),
        quantity_step=Decimal(1), minimum_quantity=Decimal(0), spread=Decimal('2.0')*factor,
        slippage=Decimal('.1')*factor, commission_rate=Decimal(0))
    if set(execution) != set(expected) | {'allow_short', 'liquidate_at_end'}:
        raise ValueError('execution fields differ from frozen protocol')
    if execution['allow_short'] is not False or execution['liquidate_at_end'] is not False:
        raise ValueError('shorts and end liquidation are forbidden')
    if any(_decimal(execution[key]) != value for key, value in expected.items()):
        raise ValueError('execution differs from frozen cost scenario')


def _order(fill, row, source, execution, side):
    order = fill['order']
    at = _clock(fill['candle_open_time'])
    if _clock(order['decision_at']) != at:
        raise ValueError('order must execute at the next source open after decision')
    signal = order['signal']
    if signal['action'] != ('ENTER_LONG' if side == 'buy' else 'EXIT'):
        raise ValueError('unexpected fill order action')
    for field in ('stop', 'target', 'stop_distance', 'risk_fraction'):
        if signal[field] is not None:
            raise ValueError('stop/target/risk tuning forbidden')
    if side == 'sell':
        if signal['quantity'] is not None or order['plan'] is not None:
            raise ValueError('exit has entry sizing/plan')
        return
    if row is None or row.entry_at != at or _decimal(signal['quantity']) != 1:
        raise ValueError('entry is not a source-eligible fixed-quantity order')
    plan = order['plan']
    previous = source.get(at-timedelta(minutes=15))
    if previous is None or previous.available_at > at:
        raise ValueError('entry lacks a completed available source candle')
    if _decimal(plan['quantity']) != 1 or _decimal(plan['entry_price']) != _price(previous.close, execution, 'buy'):
        raise ValueError('entry plan differs from source-close decision price')
    if any(plan[field] is not None for field in ('stop', 'planned_stop_risk', 'risk_budget')):
        raise ValueError('unapproved entry plan protection/risk')


def _ledger(cohort, report):
    bars, rows = _source(cohort)
    _metadata(cohort, report)
    if report['dataset_id'] != cohort.data.dataset_id:
        raise ValueError('ledger dataset differs from source')
    execution = report['execution']
    initial = _decimal(execution['initial_capital'])
    fills, trades, accounts = report['fills'], report['trades'], report['accounts']
    if any(type(values) is not list or len(values) > _LIMIT+1 for values in (fills, trades, accounts)):
        raise ValueError('ledger arrays must be bounded lists')
    if len(accounts) != len(bars)+1 or len(fills) != 2*len(trades):
        raise ValueError('ledger cardinality differs from source')
    if (report['position'] is not None or report['unfilled_order'] is not None
            or type(report['rejections']) is not list or report['rejections']):
        raise ValueError('final-year ledger must be closed without rejected or pending orders')
    months = [dict(month=f'2025-{m:02}', trade_count=0, net_points=Decimal(0),
                   reference_points=Decimal(0), modeled_cost_points=Decimal(0)) for m in range(1,13)]
    source = {bar.open_time:bar for bar in bars}
    events = {}
    wins = 0
    previous_exit = None
    for index, trade in enumerate(trades):
        entry, exit_fill = fills[2*index:2*index+2]
        entry_at, exit_at = _clock(entry['candle_open_time']), _clock(exit_fill['candle_open_time'])
        row = rows.get(entry_at)
        if (row is None or exit_at != row.exit_at
                or previous_exit is not None and entry_at <= previous_exit):
            raise ValueError('trade chronology/horizon differs from eligible source target')
        previous_exit = exit_at
        _order(entry, row, source, execution, 'buy')
        _order(exit_fill, row, source, execution, 'sell')
        if trade['entry'] != entry or trade['exit'] != exit_fill:
            raise ValueError('trade fills differ from ledger fills')
        for fill, side, reason in ((entry, 'buy', 'entry'), (exit_fill, 'sell', 'exit')):
            at = _clock(fill['candle_open_time'])
            bar = source.get(at)
            if (bar is None or fill['side'] != side or fill['reason'] != reason
                    or fill['phase'] != 'open' or fill['intrabar_ambiguous'] is not False
                    or _decimal(fill['quantity']) != 1):
                raise ValueError('fill violates source or fixed long quantity/open policy')
            if _decimal(fill['reference_price']) != bar.open:
                raise ValueError('fill reference price differs from source open')
            price = _price(bar.open, execution, side)
            if _decimal(fill['price']) != price or _decimal(fill['fee']) != price*Decimal(1)*_decimal(execution['commission_rate']):
                raise ValueError('fill price/fee differs from independent cost/grid calculation')
            if at in events:
                raise ValueError('overlapping fill clocks')
            events[at] = fill
        gross = (_decimal(exit_fill['price'])-_decimal(entry['price']))*Decimal(1)
        net = gross-_decimal(entry['fee'])-_decimal(exit_fill['fee'])
        if _decimal(trade['gross_pnl']) != gross or _decimal(trade['net_pnl']) != net:
            raise ValueError('trade P&L differs from recorded fills')
        reference = (_decimal(exit_fill['reference_price'])-_decimal(entry['reference_price']))*Decimal(1)
        month = months[_clock(exit_fill['candle_open_time']).astimezone(ZoneInfo('Europe/Berlin')).month-1]
        month['trade_count'] += 1
        month['net_points'] += net
        month['reference_points'] += reference
        month['modeled_cost_points'] += reference-net
        wins += net > 0
    realized = Decimal(0)
    position = None
    _account(accounts[0], bars[0].open_time, initial, initial, realized, Decimal(0))
    peak = initial
    drawdown = fraction = Decimal(0)
    mark = None
    releases = iter(sorted(bars, key=lambda bar:bar.available_at))
    release = next(releases, None)
    newest = None
    for index, bar in enumerate(bars):
        fill = events.get(bar.open_time)
        if fill is not None:
            if fill['side'] == 'buy':
                if position is not None:
                    raise ValueError('entry while position open')
                if _decimal(fill['price'])*Decimal(1)+_decimal(fill['fee']) > initial+realized:
                    raise ValueError('entry exceeds available capital')
                position = fill
            else:
                if position is None:
                    raise ValueError('exit without open position')
                realized += (_decimal(fill['price'])-_decimal(position['price']))*Decimal(1)-_decimal(position['fee'])-_decimal(fill['fee'])
                position = None
        while release is not None and release.available_at <= bar.close_time:
            if newest is None or release.open_time > newest:
                newest, mark = release.open_time, release.close
            release = next(releases, None)
        balance = initial+realized
        unrealized = Decimal(0)
        if position is not None:
            balance -= _decimal(position['fee'])
            if mark is not None:
                unrealized = (mark-_decimal(position['price']))*Decimal(1)
        equity = balance+unrealized
        _account(accounts[index+1], bar.close_time, balance, equity, realized, unrealized)
        peak = max(peak, equity)
        drawdown = max(drawdown, peak-equity)
        fraction = min(fraction, (equity-peak)/peak)
    if position is not None:
        raise ValueError('unclosed source position')
    net = sum(m['net_points'] for m in months)
    if realized != net or _decimal(report['total_return']) != (equity-initial)/initial or _decimal(report['max_drawdown']) != fraction:
        raise ValueError('annual account/return/drawdown differs from independent calculation')
    count = len(trades)
    return dict(trade_count=count, net_points=str(net),
        reference_points=str(sum(m['reference_points'] for m in months)),
        modeled_cost_points=str(sum(m['modeled_cost_points'] for m in months)),
        max_drawdown_points=str(drawdown), max_drawdown_fraction=report['max_drawdown'],
        win_fraction=str(Decimal(wins)/count) if count else None,
        months=[{key:str(value) if isinstance(value, Decimal) else value for key,value in m.items()} for m in months])
