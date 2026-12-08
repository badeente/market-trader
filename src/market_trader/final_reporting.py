"""Pure AP8C presentation; no artifact access, model execution or acceptance claim."""
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext

from datetime import datetime, timedelta
import re

from market_trader.cnn_settings import canonical_cnn_settings, _exact
from market_trader.experiment_config import canonical_model_settings
from market_trader.robustness_reporting import (
    _table, _text, _object, _integer, _label, _metrics, _history, _cost_number, _close,
)

PROTOCOL = 'ap8c-frozen-final-2025-v1'
_MAX_BYTES = 8 * 1024 * 1024
_POLICIES = ('cnn', 'mlp', 'sma')
_SCENARIOS = ('half', 'baseline', 'double')
_ERRORS = ('mae', 'rmse', 'zero_mae', 'zero_rmse')
_COSTS = ('trade_count', 'net_points', 'reference_points', 'modeled_cost_points',
          'max_drawdown_points', 'max_drawdown_fraction', 'win_fraction')
_MONTH = ('month', 'trade_count', 'net_points', 'reference_points', 'modeled_cost_points')


def render_final_report(study: dict) -> bytes:
    """Return bounded, standalone UTF-8 HTML from a complete supplied study."""
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        _validate(study)
        return _render(study)


def _exact_keys(value, keys):
    _object(value, keys)
    if len(value) != len(keys):
        raise ValueError('unexpected model, policy or scenario fields')


def _hash(value, *, prefix=True):
    pattern = r'sha256:[0-9a-f]{64}' if prefix else r'[0-9a-f]{64}'
    if type(value) is not str or re.fullmatch(pattern, value) is None:
        raise ValueError('invalid SHA256 identity')


def _stamp(value):
    if type(value) is not str or not 25 <= len(value) <= 32:
        raise ValueError('expected bounded UTC timestamp')
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError('invalid UTC timestamp') from None
    if stamp.utcoffset() != timedelta(0) or stamp.isoformat() != value:
        raise ValueError('expected canonical explicit UTC timestamp')
    return stamp


def _decimal(value):
    if type(value) is int and value.bit_length() > 1024:
        raise ValueError('unbounded integer')
    number = _cost_number(value)
    # Include zero: Decimal can preserve an enormous exponent even on zero.
    if not -308 <= number.adjusted() <= 308:
        raise ValueError('unbounded numeric exponent')
    return number


def _cohort(value):
    _object(value, ('protocol','source_sha256','dataset_id','feature_names','row_count','row_digest',
                    'first_decision_at','last_decision_at','last_target_available_at','excluded_boundary_rows'))
    if value['protocol'] != PROTOCOL:
        raise ValueError('invalid cohort protocol')
    _hash(value['source_sha256'])
    _hash(value['dataset_id']); _hash(value['row_digest'])
    names = value['feature_names']
    if type(names) is not list or names != ['return_1','window_return','range_fraction','close_vs_mean']:
        raise ValueError('invalid frozen feature recipe')
    count = _integer(value['row_count'], 1)
    if count + _integer(value['excluded_boundary_rows']) > 50000:
        raise ValueError('cohort exceeds row bound')
    first,last,target = [_stamp(value[k]) for k in ('first_decision_at','last_decision_at','last_target_available_at')]
    if not (first.year == last.year == target.year == 2025 and first <= last < target
            and (count == 1) == (first == last)):
        raise ValueError('invalid final-year cohort chronology')
    return count


def _summary(value, rows):
    _object(value, (*_COSTS,'months'))
    count = _integer(value['trade_count'], maximum=rows)
    nums = {k:_decimal(value[k]) for k in _COSTS if k not in ('trade_count','win_fraction')}
    if nums['modeled_cost_points'] < 0 or nums['max_drawdown_points'] < 0 or nums['max_drawdown_fraction'] > 0:
        raise ValueError('invalid costs/drawdown')
    if count == 0:
        if value['win_fraction'] is not None or any(nums.values()):
            raise ValueError('empty annual ledger requires zero totals and null win fraction')
    elif not 0 <= _decimal(value['win_fraction']) <= 1:
        raise ValueError('invalid win fraction')
    months = value['months']
    if type(months) is not list or len(months) != 12:
        raise ValueError('exactly twelve monthly disclosures required')
    totals = {k:Decimal(0) for k in _MONTH[2:]}
    trades = 0
    for index,month in enumerate(months, 1):
        _object(month, _MONTH)
        if type(month['month']) is not str or month['month'] != f'2025-{index:02}':
            raise ValueError('invalid final-year month/order')
        n = _integer(month['trade_count'], maximum=rows)
        values = {k:_decimal(month[k]) for k in totals}
        if (values['modeled_cost_points'] < 0 or
                not _close(values['reference_points']-values['modeled_cost_points'],values['net_points']) or
                (not n and any(values.values()))):
            raise ValueError('inconsistent monthly totals')
        trades += n
        for k in totals:
            totals[k] += values[k]
    if trades != count or any(not _close(totals[k],nums[k]) for k in totals):
        raise ValueError('annual/monthly totals disagree')
    if not _close(nums['reference_points']-nums['modeled_cost_points'],nums['net_points']):
        raise ValueError('annual reference/cost/net mismatch')


def _settings(value, kind):
    settings = _object(value, ('max_epochs','patience','min_delta'))
    policy = (canonical_cnn_settings() if kind == 'cnn' else
              canonical_model_settings({'kind':'mlp', 'max_epochs':20}))
    # The complete CNN policy has 32 fields; saved fit metadata adds seed.
    if len(settings) > len(policy) + 1:
        raise ValueError('unbounded settings')
    for key,item in settings.items():
        _label(key)
        if key == 'seed':
            _integer(item, maximum=0)
        elif key not in policy:
            raise ValueError('unknown model setting')
        elif type(policy[key]) in (list, bool):
            # Exact schema lengths/types bound lists before traversal and reject
            # numeric bool aliases, including inside input_shape/layers/betas.
            if not _exact(item, policy[key]):
                raise ValueError('invalid frozen nested or boolean setting')
        elif type(item) is str:
            _label(item)
        else:
            _decimal(item)
    return settings


def _model(value):
    _object(value, ('model_kind','run_id','report_id','file_sha256','training','settings'))
    kind = value['model_kind']
    if type(kind) is not str or kind not in ('cnn','mlp'):
        raise ValueError('invalid model kind')
    _label(value['run_id']); _hash(value['report_id']); _hash(value['file_sha256'], prefix=False)
    settings = _settings(value['settings'], kind)
    training = _object(value['training'], ('row_count','epoch_history','best_epoch','stopping_reason'))
    train_count = _integer(training['row_count'], 1, 1000000)
    if 'fit_settings' in training:
        saved = _settings(training['fit_settings'], kind)
        if {k:v for k,v in saved.items() if k != 'seed'} != {k:v for k,v in settings.items() if k != 'seed'}:
            raise ValueError('contradictory saved settings')
    _history(dict(training={**training,'fit_settings':settings},model_kind=kind,seed=0,training_rows=train_count))
    if (len(training['epoch_history']),training['best_epoch']) != ((6,1) if kind == 'cnn' else (20,20)):
        raise ValueError('not the original selected reference checkpoint')
    for key in ('first_decision_at','last_target_available_at'):
        if key in training and not 2021 <= _stamp(training[key]).year <= 2023:
            raise ValueError('training timestamps outside original fit period')
    return kind


def _calendar(value, field, keys, columns):
    if type(value) is not list or len(value) != len(keys):
        raise ValueError('invalid bounded calendar disclosure')
    for row, key in zip(value, keys):
        _exact_keys(row, columns)
        if type(row[field]) is not str or row[field] != key:
            raise ValueError('invalid calendar disclosure order')
    return value


def _forecast_breakdowns(study, rows):
    _exact_keys(study['forecast_breakdowns'], ('cnn','mlp'))
    for kind in ('cnn','mlp'):
        slices = study['forecast_breakdowns'][kind]
        _exact_keys(slices, ('months','quarters'))
        for name, keys in (('months',[f'2025-{i:02}' for i in range(1,13)]),
                           ('quarters',[f'2025-Q{i}' for i in range(1,5)])):
            values = _calendar(slices[name], 'key', keys, ('key','row_count',*_ERRORS))
            for row in values:
                for key in _ERRORS:
                    if row[key] is not None:
                        _decimal(row[key])
                _metrics(row)
            if sum(row['row_count'] for row in values) != rows:
                raise ValueError('forecast breakdown counts disagree')
        for index, quarter in enumerate(slices['quarters']):
            _aggregate_errors(slices['months'][index*3:index*3+3], quarter)
        _aggregate_errors(slices['quarters'], study['forecast'][kind])
    for name in ('months','quarters'):
        for cnn,mlp in zip(study['forecast_breakdowns']['cnn'][name], study['forecast_breakdowns']['mlp'][name]):
            if any(cnn[k] != mlp[k] for k in ('row_count','zero_mae','zero_rmse')):
                raise ValueError('breakdown common cohort/zero comparator mismatch')


def _aggregate_errors(values, total):
    count = sum(row['row_count'] for row in values)
    if count != total['row_count']:
        raise ValueError('forecast aggregate count mismatch')
    if not count:
        return
    for key in _ERRORS:
        squared = 'rmse' in key
        aggregate = sum(((_decimal(row[key]) ** (2 if squared else 1)) * row['row_count']
                         for row in values if row['row_count']), Decimal(0)) / count
        if squared:
            aggregate = aggregate.sqrt()
        if not _close(aggregate, _decimal(total[key])):
            raise ValueError('forecast aggregate errors mismatch')


def _trading_disclosures(study):
    _exact_keys(study['trading_disclosures'], _POLICIES)
    for policy in _POLICIES:
        _exact_keys(study['trading_disclosures'][policy], _SCENARIOS)
        for scenario in _SCENARIOS:
            data = study['trading_disclosures'][policy][scenario]
            summary = study['trading'][policy][scenario]
            _exact_keys(data, ('quarters','curve'))
            quarters = _calendar(data['quarters'], 'quarter', [f'2025-Q{i}' for i in range(1,5)],
                                 ('quarter',*_MONTH[1:]))
            for i,quarter in enumerate(quarters):
                months = summary['months'][i*3:i*3+3]
                if _integer(quarter['trade_count']) != sum(m['trade_count'] for m in months):
                    raise ValueError('quarter trade counts disagree')
                for key in _MONTH[2:]:
                    if not _close(_decimal(quarter[key]), sum((_decimal(m[key]) for m in months), Decimal(0))):
                        raise ValueError('quarter continuous ledger totals disagree')
            _curve(data['curve'], summary)


def _curve(curve, summary):
    _exact_keys(curve, ('original_points','shown_points','sampling','points'))
    original = _integer(curve['original_points'], 1, 50001)
    shown = _integer(curve['shown_points'], 1, min(512,original))
    if type(curve['sampling']) is not str or curve['sampling'] != 'chronological-bucket-extrema-v1':
        raise ValueError('unknown curve sampling')
    points = curve['points']
    if type(points) is not list or len(points) != shown or (original > 1 and shown < 2):
        raise ValueError('bounded curve points required')
    last_index = -1; last_at = None; peak = Decimal(100000)
    values = []
    for i,point in enumerate(points):
        _exact_keys(point, ('source_index','at','equity','drawdown_points','drawdown_fraction'))
        index = _integer(point['source_index'], 0, original-1)
        if index <= last_index or (shown == original and index != i):
            raise ValueError('invalid curve source chronology')
        at = point['at']
        if at is None:
            if i != 0 or index != 0:
                raise ValueError('only initial account can be undated')
        else:
            at = _stamp(at)
            if at.year != 2025 or (last_at is not None and at <= last_at):
                raise ValueError('invalid curve timestamp chronology')
            last_at = at
        # Account/Decimal fields are source-preserving strings, not floats/bools.
        for key in ('equity','drawdown_points','drawdown_fraction'):
            if type(point[key]) is not str:
                raise ValueError('curve numbers must preserve Decimal source strings')
        equity,dd,fraction = [_decimal(point[k]) for k in ('equity','drawdown_points','drawdown_fraction')]
        if dd < 0 or fraction > 0 or equity+dd <= 0:
            raise ValueError('invalid curve drawdown')
        peak = max(peak,equity)
        inferred_peak = equity+dd
        if inferred_peak < peak and not _close(inferred_peak,peak):
            raise ValueError('curve drawdown omits observed peak')
        if (shown == original and not _close(inferred_peak,peak)) or not _close(fraction,-dd/inferred_peak):
            raise ValueError('curve full-peak drawdown mismatch')
        if point['at'] is None and (equity != 100000 or dd or fraction):
            raise ValueError('invalid initial account')
        peak = max(peak,inferred_peak)
        values.append((equity,dd,fraction,inferred_peak))
        last_index = index
    if points[0]['source_index'] != 0 or points[-1]['source_index'] != original-1:
        raise ValueError('curve endpoints must be retained')
    if not _close(values[-1][0], Decimal(100000)+_decimal(summary['net_points'])):
        raise ValueError('curve ending equity disagrees with annual ledger')
    if (not _close(max(v[1] for v in values), _decimal(summary['max_drawdown_points'])) or
            not _close(min(v[2] for v in values), _decimal(summary['max_drawdown_fraction']))):
        raise ValueError('curve omits annual maximum drawdown extrema')
    global_peak = max(Decimal(100000), max(v[0] for v in values))
    if any(v[3] > global_peak and not _close(v[3],global_peak) for v in values):
        raise ValueError('sampled curve omits full equity peak')


def _trajectory_chart(policy, scenario, curve, field):
    """Fixed-size scroll-contained axes; all coordinates use bounded Decimal ratios."""
    label = policy+' / '+scenario
    kind = 'equity' if field == 'equity' else 'drawdown'
    points = curve['points']
    values = [_decimal(p[field]) for p in points]
    low,high = min(values),max(values)
    if low == high:
        margin = max(Decimal(1),abs(low)/100)
        low -= margin; high += margin
    span = high-low
    last = max(1,curve['original_points']-1)
    coords = ' '.join(f'{Decimal(140)+Decimal(p["source_index"])*580/last:.3f},'
                      f'{Decimal(220)-(value-low)*180/span:.3f}' for p,value in zip(points,values))
    unit = 'Equity (simulated account points)' if field == 'equity' else 'Drawdown (points; positive loss)'
    title = label+' '+kind+' trajectory'
    result = ['<figure class="chart-scroll" tabindex="0" aria-label="'+_text(title)+'"><figcaption>'+_text(title)+'</figcaption>',
              '<svg viewBox="0 0 760 300" width="760" height="300" role="img" data-policy="'+_text(policy)+
              '" data-scenario="'+_text(scenario)+'" data-kind="'+kind+'" aria-label="'+_text(title)+'">',
              '<title>'+_text(title)+'</title><text x="140" y="22">'+_text(unit)+'</text>',
              '<path d="M140 40 V220 H720" fill="none" stroke="#b6c8d8"/>']
    for y,value in ((40,high),(130,(high+low)/2),(220,low)):
        result.append(f'<path d="M140 {y} H720" stroke="#698195"/><text x="128" y="{y+5}" text-anchor="end">'+_text(format(value,'.5g'))+'</text>')
    result.append('<polyline fill="none" stroke="#ffd479" stroke-width="2" points="'+coords+'"/>')
    for x,point,anchor in ((140,points[0],'start'),(720,points[-1],'end')):
        stamp = 'Initial account' if point['at'] is None else point['at'][:10]
        result.append(f'<text x="{x}" y="246" text-anchor="{anchor}">'+_text(stamp)+'</text>')
    result.append('<text x="430" y="280" text-anchor="middle">UTC chronology (source account index)</text></svg></figure>')
    return ''.join(result)


def _development_context(context):
    _exact_keys(context, ('format','entries','final_stage'))
    if type(context['format']) is not str or context['format'] != 'market-trader.ap8c-development-context.v1':
        raise ValueError('invalid development context format')
    entries = context['entries']
    if type(entries) is not list or len(entries) != 2:
        raise ValueError('exactly AP8A/AP8B development entries required')
    hashes = []; roles = []
    for entry,stage in zip(entries, ('AP8A','AP8B')):
        _exact_keys(entry, ('stage','period','role','study_sha256','report_sha256','run_count','new_fit_count'))
        if (type(entry['stage']) is not str or type(entry['period']) is not str or
                entry['stage'] != stage or entry['period'] != '2024'):
            raise ValueError('invalid historical development stage/period')
        roles.append(_label(entry['role']))
        for key in ('study_sha256','report_sha256'):
            _hash(entry[key], prefix=False); hashes.append(entry[key])
        _integer(entry['run_count'], 1, 1000)
        if _integer(entry['new_fit_count']) != 4:
            raise ValueError('historical new fit count must be four')
    if len(set(hashes)) != 4 or roles[0] == roles[1]:
        raise ValueError('duplicate historical evidence identities/roles')
    final = context['final_stage']
    _exact_keys(final, ('stage','period','role'))
    if (any(type(final[k]) is not str for k in ('stage','period','role')) or
            final != dict(stage='AP8C',period='2025',role='frozen final evaluation; no outcome-driven tuning')):
        raise ValueError('invalid frozen final evidence role')


def _validate(study):
    _object(study, ('format','protocol','status','test_metrics_computed','reserved_test_accessed','real_fit_count',
                    'period','cohort','models','forecast','trading','no_trade','limitations',
                    'forecast_breakdowns','trading_disclosures','development_context'))
    for key,expected in (('format','market-trader.ap8c-study.v1'),('protocol',PROTOCOL),('status','complete')):
        if type(study[key]) is not str or study[key] != expected:
            raise ValueError('invalid study '+key)
    if study['test_metrics_computed'] is not True or study['reserved_test_accessed'] is not True:
        raise ValueError('final results require explicit observed-test flags')
    if _integer(study['real_fit_count']) != 0:
        raise ValueError('no fits permitted')
    if type(study['period']) is not dict or study['period'] != dict(train='2021-2023',selection='2024',test='2025'):
        raise ValueError('invalid frozen periods')
    rows = _cohort(study['cohort'])
    if type(study['models']) is not list or len(study['models']) != 2:
        raise ValueError('exactly two models required')
    kinds = [_model(model) for model in study['models']]
    if set(kinds) != {'cnn','mlp'}:
        raise ValueError('duplicate or omitted model')
    for field in ('run_id','report_id','file_sha256'):
        if study['models'][0][field] == study['models'][1][field]:
            raise ValueError('duplicate model identity')
    _exact_keys(study['forecast'], ('cnn','mlp'))
    for kind in ('cnn','mlp'):
        if _metrics(study['forecast'][kind]) != rows:
            raise ValueError('forecast/cohort row mismatch')
    if any(study['forecast']['cnn'][k] != study['forecast']['mlp'][k] for k in ('zero_mae','zero_rmse')):
        raise ValueError('zero comparator differs between models')
    _forecast_breakdowns(study, rows)
    _exact_keys(study['trading'], _POLICIES)
    for policy in _POLICIES:
        _exact_keys(study['trading'][policy], _SCENARIOS)
        for scenario in _SCENARIOS:
            _summary(study['trading'][policy][scenario], rows)
    _trading_disclosures(study)
    _development_context(study['development_context'])
    control = _object(study['no_trade'], ('trade_count','net_points','max_drawdown_points'))
    if _integer(control['trade_count']) != 0 or any(_decimal(control[k]) != 0 for k in ('net_points','max_drawdown_points')):
        raise ValueError('no-trade reference must be zero')
    limitations = study['limitations']
    if type(limitations) is not list or len(limitations) > 100:
        raise ValueError('unbounded limitations')
    for item in limitations:
        _label(item)


def _render(study):
    parts = ['''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AP8C frozen final test</title><style>
*{box-sizing:border-box}body{margin:0;background:#101820;color:#e7eef5;font:16px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:1.5rem;min-width:0}section,details{margin:1rem 0;padding:1rem;border:1px solid #698195}
h1,h2,h3,p,li,summary{overflow-wrap:anywhere}.table-scroll{display:block;min-width:0;max-width:100%;overflow-x:auto;margin:1rem 0}
.table-scroll table{border-collapse:collapse;min-width:55rem;width:100%}
th{min-width:7rem;white-space:normal;overflow-wrap:normal}td{white-space:nowrap;overflow-wrap:normal}
.metadata td{min-width:15rem;max-width:24rem;white-space:normal;overflow-wrap:anywhere}
td,th{padding:.6rem;text-align:left;vertical-align:top;border-bottom:1px solid #698195}
caption{text-align:left;font-weight:bold}summary{cursor:pointer;font-weight:bold}
.chart-scroll{display:block;margin:1rem 0;max-width:100%;overflow-x:auto}.chart-scroll svg{display:block;min-width:760px;background:#101820}.chart-scroll text{fill:#e7eef5;font:14px system-ui,sans-serif}
:focus-visible{outline:3px solid #ffd479;outline-offset:3px}
@media(max-width:640px){main{padding:.6rem}section,details{padding:.6rem}td,th{padding:.4rem;font-size:.85rem}}
</style></head><body><main><h1>AP8C frozen final test — 2025</h1>
<section><h2>Interpretation and verification boundary</h2>
<p>2025 is now observed: not an untouched test for later choices influenced by these results.
No refit or tuning on 2025. No new fits: 0. Fit/scalers: 2021-2023; original 2024-selected checkpoints, not trained on 2025.</p>
<p>Unverified until parent receipt. Rendering checks supplied summaries, not source integrity, inference,
ledger completeness, same-code replay or independent arithmetic. No independent-passed badge is inferred.</p>
<p>RMSE (bp) is primary; MAE (bp) is secondary, both versus the zero-return forecast.
Forecast errors are not profit; no statistical significance or robust profitability is established by one year.</p>
<p>baseline costs are primary; all half/baseline/double scenarios are reported, not selected for favorable results.
The bid source plus synthetic costs does not reconstruct historical ask fills or broker conditions.
Results are simulated points per fixed unit, not euros or promised returns. No deployment recommendation.</p>
<p>Eight closed m15 bars, horizon two, strict positive forecast entry, long-only quantity one;
SMA4 &gt; SMA8 is a fixed trading control. SMA forecast: N/A — no numeric return forecast or MAE.
Image and numeric inputs are not information-equivalent.</p>
<p>UTC final interval [2025-01-01T00:00:00+00:00, 2026-01-01T00:00:00+00:00).
Europe/Berlin research sessions, weekdays 09:00–17:30; complete-day selection bias may remain.
All twelve months derive from one continuous annual ledger per policy/scenario, flat start, no monthly resets.
Costs scale only spread/slippage/commission by 0.5 / 1 / 2; baseline spread 2.0, slippage 0.1 per fill, commission 0.</p></section>''']
    parts.append('<section><h2>AP8A / AP8B / AP8C evidence roles</h2><p>AP8A and AP8B are historical development research on 2024; '
                 'AP8C is frozen final evaluation on 2025. These different periods are not a fair performance ranking. '
                 'Historical results did not authorize outcome-driven tuning of this final evaluation.</p>')
    context = study['development_context']
    columns = ('stage','period','role','study_sha256','report_sha256','run_count','new_fit_count')
    parts.append(_table('AP8A / AP8B historical development evidence', columns,
        [tuple(entry[k] for k in columns) for entry in context['entries']], css_class='metadata'))
    for entry in context['entries']:
        stage = entry['stage'].lower()
        parts.append('<p>'+_text(entry['stage'])+' sources: <a href="'+stage+'-development-study.json">development study JSON</a>; '
                     '<a href="'+stage+'-development-report.html">development report HTML</a>. '
                     'SHA256 identities are listed above; links are evidence, not a verification receipt.</p>')
    parts.append(_table('AP8C evidence role', ('stage','period','role'),
        [tuple(context['final_stage'][k] for k in ('stage','period','role'))], css_class='metadata'))
    parts.append('<p>AP8C source: <a href="study.json">frozen final study JSON</a>. '
                 'Source-linked evidence does not substitute for the separate verification receipt.</p></section>')
    parts.append(_table('Forecast errors (bp)', ('model','rows','MAE (bp)','RMSE (bp)','zero MAE (bp)','zero RMSE (bp)'),
        [(kind, study['forecast'][kind]['row_count'], *(Decimal(str(study['forecast'][kind][k]))*10000 for k in _ERRORS))
         for kind in ('cnn','mlp')]))
    for kind in ('cnn','mlp'):
        for name in ('months','quarters'):
            parts.append(_table(kind+' forecast '+name+' (bp)',
                ('period','rows','MAE (bp)','RMSE (bp)','zero MAE (bp)','zero RMSE (bp)'),
                [(row['key'],row['row_count'],*(None if row[k] is None else _decimal(row[k])*10000 for k in _ERRORS))
                 for row in study['forecast_breakdowns'][kind][name]]))
    rows = [(policy, scenario, *(study['trading'][policy][scenario][k]
             if study['trading'][policy][scenario][k] is not None else 'N/A (no trades)' for k in _COSTS))
            for policy in _POLICIES for scenario in _SCENARIOS]
    parts.append(_table('Primary baseline-cost comparison', ('policy','scenario',*_COSTS), [r for r in rows if r[1]=='baseline']))
    parts.append(_table('All nine trading scenarios (simulated points)', ('policy','scenario',*_COSTS), rows))
    parts.append(_table('No-trade zero control', ('trade_count','net_points','max_drawdown_points'),
                        [tuple(study['no_trade'][k] for k in ('trade_count','net_points','max_drawdown_points'))]))
    parts.append('<details><summary>Protocol, cohort and original selected checkpoints</summary>')
    parts.append('<p>Protocol: '+_text(study['protocol'])+'</p>')
    cohort_fields = ('source_sha256','dataset_id','row_digest','row_count','feature_names','first_decision_at',
                     'last_decision_at','last_target_available_at','excluded_boundary_rows')
    parts.append(_table('Cohort evidence', ('field','value'),
                        [(k,study['cohort'][k]) for k in cohort_fields], css_class='metadata'))
    for model in sorted(study['models'], key=lambda m:m['model_kind']):
        kind = model['model_kind']
        training = model['training']
        parts.append(_table(kind+' frozen identifiers', ('run_id','report_id','file_sha256'),
                            [(model['run_id'],model['report_id'],model['file_sha256'])], css_class='metadata'))
        parts.append('<h3>'+_text(kind)+' original 2024-selected checkpoint: '+_text(training['best_epoch'])+'</h3>')
        parts.append('<p>Actual epochs: '+_text(len(training['epoch_history']))+'; stopping reason: '+_text(training['stopping_reason'])+'</p>')
        parts.append(_table(kind+' original settings', ('field','value'),
                            [(k,v) for k,v in model['settings'].items()], css_class='metadata'))
        parts.append(_table(kind+' original epoch history', ('epoch','training MSE (scaled target)','selection MSE (scaled target)'),
            [(h['epoch'],h.get('training_mse',h.get('train_mse')),h['validation_mse']) for h in training['epoch_history']]))
    parts.append('<p>validation_mse is original 2024 selection loss, not 2025 forecast error.</p></details>')
    parts.append('<details><summary>All policy/scenario monthly disclosures</summary>')
    for policy in _POLICIES:
        for scenario in _SCENARIOS:
            parts.append(_table(policy+' / '+scenario+' monthly totals', _MONTH,
                [tuple(month[k] for k in _MONTH) for month in study['trading'][policy][scenario]['months']]))
    parts.append('</details><section><h2>Continuous annual ledger trajectories and quarters</h2>')
    parts.append('<p>Descriptive projections only; no quarterly resets or subgroup tuning. '
                 'All nine scenarios are retained; drawdown calculated from the full curve before sampling. '
                 'Sampling preserves endpoints, global equity extrema and maximum point/fraction drawdowns; '
                 'straight lines connect displayed samples, not every original account snapshot.</p>')
    for policy in _POLICIES:
        for scenario in ('baseline','half','double'):
            data = study['trading_disclosures'][policy][scenario]
            curve = data['curve']; label = policy+' / '+scenario
            if scenario != 'baseline':
                parts.append('<details><summary>'+_text(label)+' supporting cost sensitivity</summary>')
            else:
                parts.append('<section><h3>'+_text(label)+' primary baseline trajectory</h3>')
            parts.append(_table(label+' quarterly totals', ('quarter',*_MONTH[1:]),
                [tuple(row[k] for k in ('quarter',*_MONTH[1:])) for row in data['quarters']]))
            parts.append('<p>Original points: '+_text(curve['original_points'])+'; shown points: '+_text(curve['shown_points'])+
                         '; sampling: '+_text(curve['sampling'])+'.</p>')
            for field in ('equity','drawdown_points'):
                parts.append(_trajectory_chart(policy, scenario, curve, field))
            columns = ('source_index','at','equity','drawdown_points','drawdown_fraction')
            parts.append(_table(label+' sampled trajectory points', columns,
                [tuple('Initial account' if p[k] is None else p[k] for k in columns) for p in curve['points']]))
            parts.append('</section>' if scenario == 'baseline' else '</details>')
    parts.append('</section><section><h2>Declared limitations</h2><ul>'+''.join('<li>'+_text(x)+'</li>' for x in study['limitations'])+'</ul></section></main></body></html>')
    result = ''.join(parts).encode('utf-8')
    if len(result) > _MAX_BYTES:
        raise ValueError('report exceeds 8 MiB')
    return result
