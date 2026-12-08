"""AP8C frozen final-year inference and shared-engine ledgers, without fits."""
from dataclasses import asdict, replace
from datetime import datetime
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from hashlib import sha256
from fractions import Fraction
import json
from pathlib import Path

from market_trader._dataset_codec import json_bytes
from market_trader._numeric import mean_decimals
from market_trader.backtesting import ExecutionProfile, _validate_profile, run_backtest
from market_trader.chart_images import render_candles
from market_trader.final_data import PROTOCOL, cohort_from_dataset
from market_trader.reference import trading_summary
from market_trader.reporting import BACKTEST_REPORT_FORMAT
from market_trader.robustness_analysis import _frozen_strategy, _json_value
from market_trader.image_pixels_v1 import block_sums
from market_trader.image_neural import load_cnn_model
from market_trader.neural import load_mlp_model
import math
import re


def predict_final_models(cohort, model_paths):
    """Use frozen strict JSON loaders and causal stdlib kernels on every row.

    Parent binds original file/report identities; this never fits or calls the
    old year-restricted SavedCNNModel.predict_window wrapper.
    """
    cohort = _checked_cohort(cohort)
    if type(model_paths) is not dict or set(model_paths) != {'cnn', 'mlp'}:
        raise ValueError('exactly cnn and mlp model paths are required')
    models = {'cnn': load_cnn_model(Path(model_paths['cnn'])),
              'mlp': load_mlp_model(Path(model_paths['mlp']))}
    for saved in models.values():
        if saved.instrument != cohort.data.instrument or saved.interval != cohort.data.interval:
            raise ValueError('saved model instrument or interval mismatch')
    points = {'cnn': [], 'mlp': []}
    for row, history in _histories(cohort):
        predicted = models['cnn'].model.predict_sums(block_sums(render_candles(
            history, decision_at=row.decision_at)))
        points['cnn'].append(dict(at=row.decision_at.isoformat(), predicted=_finite(predicted),
                                  actual=float(row.target_return)))
        points['mlp'].append(dict(at=row.decision_at.isoformat(),
            predicted=_finite(models['mlp'].model.predict(row.features)), actual=float(row.target_return)))
    for rows in points.values():
        _validated_points(rows)
    return points


def _checked_cohort(cohort):
    """Rebuild pure source eligibility/labels; never trust a caller snapshot."""
    verified = cohort_from_dataset(cohort.data, source_sha256=cohort.source_sha256)
    if type(cohort.rows) is not tuple or not 1 <= len(cohort.rows) <= 50000 or cohort.rows != verified.rows:
        raise ValueError('cohort rows must exactly match verified final source')
    for row, history in _histories(verified):
        if len(history) != 8 or any(c.available_at > row.decision_at for c in history):
            raise ValueError('cohort contains noncausal historical inputs')
    return verified


def _histories(cohort):
    """Index a rebuilt source once, avoiding quadratic per-row membership scans."""
    bars = cohort.data.candles
    by_close = {bar.close_time: index for index, bar in enumerate(bars)}
    for row in cohort.rows:
        end = by_close[row.decision_at]+1
        yield row, bars[end-8:end]


def final_cost_backtests(cohort, predictions, *, model_report_ids, base_profile: ExecutionProfile):
    """Yield exactly cnn/mlp/sma × half/baseline/double shared-engine ledgers.

    Source revalidation and both full-cohort checks complete before any engine
    invocation. Strategy closures contain only causal decision->scalar signals.
    Caller binds original model identities and the protocol's execution profile.
    """
    cohort = _checked_cohort(cohort)
    data = cohort.data
    binding = cohort.snapshot()
    if type(predictions) is not dict or set(predictions) != {'cnn', 'mlp'}:
        raise ValueError('predictions require exactly cnn and mlp')
    if type(model_report_ids) is not dict or set(model_report_ids) != {'cnn', 'mlp'} or any(
            type(value) is not str or re.fullmatch(r'sha256:[0-9a-f]{64}', value) is None
            for value in model_report_ids.values()):
        raise ValueError('model_report_ids require exactly two canonical sha256 identifiers')
    model_report_ids = dict(model_report_ids)
    if not isinstance(base_profile, ExecutionProfile):
        raise ValueError('base_profile must be an ExecutionProfile')
    _validate_profile(base_profile)
    if (base_profile.allow_short or base_profile.liquidate_at_end
            or Fraction(1) % Fraction(base_profile.quantity_step) or base_profile.minimum_quantity > 1):
        raise ValueError('final policies require long-only quantity1 with timed exits')
    inputs = {}
    for kind in ('cnn', 'mlp'):
        checked = _validated_points(predictions[kind])
        if len(checked) != len(cohort.rows) or any(
                at != row.decision_at or actual != float(row.target_return)
                for (at, _, actual), row in zip(checked, cohort.rows, strict=True)):
            raise ValueError('forecasts must exactly match every verified cohort decision and actual')
        inputs[kind] = {at: predicted for at, predicted, _ in checked}
    del checked
    # Control inputs contain only the eight closed historical closes, not targets.
    control = {}
    for row, history in _histories(cohort):
        closes = tuple(c.close for c in history)
        control[row.decision_at] = int(mean_decimals(closes[-4:]) > mean_decimals(closes))
    inputs['sma'] = control
    del control, predictions, cohort, row, closes, history
    for policy in ('cnn', 'mlp', 'sma'):
        forecasts = inputs[policy]
        digest = 'sha256:'+sha256(json_bytes([
            dict(at=at.isoformat(), predicted=predicted) for at, predicted in forecasts.items()
        ])).hexdigest()
        for scenario, factor in (('half', Decimal('.5')), ('baseline', Decimal(1)), ('double', Decimal(2))):
            precision = max(28, *(len(cost.as_tuple().digits)+1 for cost in
                (base_profile.spread, base_profile.slippage, base_profile.commission_rate)))
            with localcontext(Context(prec=precision, rounding=ROUND_HALF_EVEN)):
                profile = replace(base_profile, spread=base_profile.spread*factor,
                    slippage=base_profile.slippage*factor, commission_rate=base_profile.commission_rate*factor)
            result = run_backtest(data, _frozen_strategy(data, forecasts), lookback=8, profile=profile)
            report = asdict(result)
            del result
            report['execution'] = report.pop('profile')
            strategy = dict(name='ap8c_frozen_forecasts_long' if policy != 'sma' else 'ap8c_sma4_8_long',
                kind=policy, policy=policy, scenario=scenario, factor=factor, lookback=8, horizon_bars=2,
                quantity=Decimal(1), entry_threshold=Decimal(0))
            if policy == 'sma':
                strategy.update(control_id='ap1-sma4-8', sma_fast_period=4, sma_slow_period=8,
                                control_input_digest=digest)
            else:
                strategy.update(model_report_id=model_report_ids[policy], forecast_digest=digest)
            report.update(format=BACKTEST_REPORT_FORMAT, protocol=PROTOCOL, strategy=strategy,
                cohort=binding, source_sha256=binding['source_sha256'],
                provenance=dict(source='verified AP8C final cohort', source_sha256=binding['source_sha256']),
                runtime=dict(execution='existing run_backtest; frozen causal inputs; no fitting'))
            report = json.loads(json_bytes(report, default=_json_value))
            summary = trading_summary(report, year=2025)
            yield policy, scenario, report, summary
            del report, summary


def _finite(value):
    try:
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('forecast values must be finite numbers, not bools')
        return float(value)
    except OverflowError as error:
        raise ValueError('forecast number outside finite range') from error


def _validated_points(points):
    if type(points) is not list or not 1 <= len(points) <= 50000:
        raise ValueError('points must be a bounded nonempty list')
    result, previous = [], None
    for point in points:
        if type(point) is not dict or set(point) != {'at', 'predicted', 'actual'}:
            raise ValueError('forecast rows require exactly at, predicted, actual')
        text = point['at']
        if type(text) is not str or re.fullmatch(
                r'2025-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)', text) is None:
            raise ValueError('forecast timestamp must be ISO UTC 2025')
        at = datetime.fromisoformat(text)
        if previous is not None and at <= previous:
            raise ValueError('forecast timestamps must be unique and chronological')
        predicted, actual = _finite(point['predicted']), _finite(point['actual'])
        if not math.isfinite(predicted-actual):
            raise ValueError('forecast error outside finite range')
        result.append((at, predicted, actual))
        previous = at
    return result


def forecast_metrics(points):
    """Score all unique final-year points against their labels and zero return."""
    rows = _validated_points(points)
    count = len(rows)
    def errors(values):
        scale = max(values)
        if not scale:
            return 0., 0.
        mean = min(1., math.fsum(x/scale for x in values)/count)
        square = min(1., math.fsum((x/scale)**2/count for x in values))
        return scale*mean, scale*math.sqrt(square)
    mae, rmse = errors([abs(p-a) for _, p, a in rows])
    zero_mae, zero_rmse = errors([abs(a) for _, _, a in rows])
    return dict(row_count=count, mae=mae, rmse=rmse, zero_mae=zero_mae, zero_rmse=zero_rmse)
