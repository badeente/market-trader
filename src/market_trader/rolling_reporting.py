"""AP8B standalone presentation of supplied, upstream-verified rolling results.

No artifact reads, inference, training, network, or third-party dependencies.
"""
from datetime import datetime, timedelta
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
import re

from market_trader.robustness_reporting import (
    _table, _text, _object, _integer, _label, _metrics, _history, _cost_summary, _cost_number,
)

_MAX_BYTES = 8 * 1024 * 1024
_ERRORS = ('mae', 'rmse', 'zero_mae', 'zero_rmse')
_COSTS = ('trade_count', 'net_points', 'reference_points', 'modeled_cost_points',
          'max_drawdown_points', 'max_drawdown_fraction', 'win_fraction')


def render_rolling_report(study: dict) -> bytes:
    """Render a complete four-run study as bounded UTF-8 HTML bytes."""
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        return _render(study)


_SOURCE_IDS = ('identity','dataset_id','dataset_artifact_id','training_data_id')
_PARTITIONS = ('train','selection','score')
_STAMPS = ('first_decision_at','last_decision_at','last_target_available_at')


def _stamp(value):
    if type(value) is not str or not 25 <= len(value) <= 32:
        raise ValueError('expected bounded ISO UTC timestamp')
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError('invalid timestamp') from None
    if stamp.utcoffset() != timedelta(0) or value not in (stamp.isoformat(),stamp.isoformat(timespec='microseconds')):
        raise ValueError('timestamp must be canonical ISO UTC +00:00')
    return stamp


def _hash(value):
    if type(value) is not str or re.fullmatch(r'sha256:[0-9a-f]{64}',value) is None:
        raise ValueError('expected sha256 identifier')


def _cohort(snapshot, window):
    _object(snapshot, ('protocol','window','spec','source_config','partitions','excluded_boundary_rows',*_SOURCE_IDS))
    if snapshot['protocol'] != 'ap8b-rolling-development-v1':
        raise ValueError('invalid cohort protocol')
    dates = (('2021-01-01','2023-01-01','2024-01-01','2024-07-01') if window == 'A'
             else ('2021-01-01','2024-01-01','2024-07-01','2025-01-01'))
    expected = dict(name=window, **dict(zip(('train_start','selection_start','score_start','score_end'),
                         (date+'T00:00:00+00:00' for date in dates))))
    if snapshot['window'] != window or type(snapshot['spec']) is not dict or snapshot['spec'] != expected:
        raise ValueError('cohort window does not match frozen dates')
    for key in _SOURCE_IDS:
        _hash(snapshot[key])
    config = _object(snapshot['source_config'], ('lookback_bars','horizon_bars','validation_start','test_start'))
    if (_integer(config['lookback_bars']) != 8 or _integer(config['horizon_bars']) != 2
            or _stamp(config['validation_start']) != datetime.fromisoformat('2024-01-01T00:00:00+00:00')
            or _stamp(config['test_start']) != datetime.fromisoformat('2025-01-01T00:00:00+00:00')):
        raise ValueError('invalid original source configuration')
    total = _integer(snapshot['excluded_boundary_rows'])
    partitions = _object(snapshot['partitions'], _PARTITIONS)
    cuts = [_stamp(expected[k]) for k in ('train_start','selection_start','score_start','score_end')]
    for key,low,high in zip(_PARTITIONS,cuts,cuts[1:]):
        row = _object(partitions[key], ('row_count','row_digest',*_STAMPS))
        count = _integer(row['row_count'], 1)
        total += count
        _hash(row['row_digest'])
        first,last,target = (_stamp(row[k]) for k in _STAMPS)
        if not low <= first <= last < target < high or (count == 1) != (first == last):
            raise ValueError('partition dates/counts do not match causal window boundaries')
    if total > 50000:
        raise ValueError('cohort exceeds 50000 rows')
    return snapshot


def _validate(study):
    _object(study, ('format','protocol','status','reserved_test_accessed','independent_final_test','new_fit_count','runs'))
    for key, expected in (('format','market-trader.ap8b-study.v1'),('protocol','ap8b-rolling-development-v1'),('status','complete')):
        if type(study[key]) is not str or study[key] != expected:
            raise ValueError('invalid study '+key)
    if study['reserved_test_accessed'] is not False or study['independent_final_test'] is not False:
        raise ValueError('reserved test must remain closed; development only')
    if _integer(study['new_fit_count']) != 4:
        raise ValueError('exactly four new fits required')
    if type(study['runs']) is not list or len(study['runs']) != 4:
        raise ValueError('exactly four runs required')
    limitations = study.get('limitations', [])
    if type(limitations) is not list or len(limitations) > 100:
        raise ValueError('invalid bounded limitations list')
    for value in limitations:
        _label(value)
    pairs, identifiers, models = set(), set(), set()
    sources, windows = set(), {}
    for run in study['runs']:
        _object(run, ('window','model_kind','run_id','model_report_id','cohort','training','forecast','costs'))
        window, kind = run['window'], run['model_kind']
        if type(window) is not str or window not in ('A','B') or type(kind) is not str or kind not in ('cnn','mlp'):
            raise ValueError('invalid window/model kind')
        if (window,kind) in pairs:
            raise ValueError('duplicate window/model pair')
        pairs.add((window,kind))
        for key, seen in (('run_id',identifiers),('model_report_id',models)):
            label = _label(run[key])
            if label in seen:
                raise ValueError('duplicate '+key)
            seen.add(label)
        if 'status' in run and run['status'] != 'complete':
            raise ValueError('incomplete run')
        if 'seed' in run and _integer(run['seed'], maximum=0) != 0:
            raise ValueError('only seed 0 is permitted')
        partitions = _cohort(run['cohort'], window)['partitions']
        snapshot = run['cohort']
        sources.add(tuple(snapshot[k] for k in _SOURCE_IDS[1:]))
        signature = (snapshot['identity'],snapshot['excluded_boundary_rows'],
                     *(partitions[p][k] for p in _PARTITIONS for k in ('row_count','row_digest',*_STAMPS)))
        if window in windows and windows[window] != signature:
            raise ValueError('model families must use the identical window cohort')
        windows[window] = signature
        train_count = _integer(partitions['train']['row_count'], 1)
        score_count = _integer(partitions['score']['row_count'], 1)
        if _metrics(run['forecast']) != score_count:
            raise ValueError('forecast row count must match scored cohort')
        _history(dict(training=run['training'], model_kind=kind, seed=0, training_rows=train_count))
        for field in ('first_decision_at','last_target_available_at'):
            if field in run['training'] and run['training'][field] != partitions['train'][field]:
                raise ValueError('training stamps must match fit partition')
        _object(run['costs'], ('half','baseline','double'))
        for summary in (run['costs'][k] for k in ('half','baseline','double')):
            _object(summary, (*_COSTS,'months'))
            if type(summary['months']) is not list or len(summary['months']) != 12:
                raise ValueError('expected twelve bounded calendar months')
            numeric_fields = ('net_points','reference_points','modeled_cost_points')
            values = [summary[k] for k in _COSTS if k != 'trade_count' and summary[k] is not None]
            for month in summary['months']:
                _object(month, numeric_fields)
                values.extend(month[k] for k in numeric_fields)
            if any(not -308 <= _cost_number(value).adjusted() <= 308 for value in values):
                raise ValueError('cost number exponent exceeds bound (including zero)')
            _cost_summary(summary)
            if summary['trade_count'] > score_count:
                raise ValueError('trade count exceeds scored decisions')
            for row in summary['months']:
                in_scope = ('2024-01' <= row['month'] <= '2024-06') if window == 'A' else ('2024-07' <= row['month'] <= '2024-12')
                if not in_scope and row['trade_count']:
                    raise ValueError('trade month is outside scored window')
    if len(sources) != 1:
        raise ValueError('all runs must share the same sealed development sources')


def _render(study):
    _validate(study)
    parts = ['''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AP8B rolling development</title><style>
*{box-sizing:border-box}body{margin:0;background:#101820;color:#e7eef5;font:16px/1.5 system-ui,sans-serif}
main{max-width:1200px;margin:auto;padding:1.5rem}h1,h2,h3,p,li,td,th,summary{overflow-wrap:anywhere}
section,details{margin:1rem 0;padding:1rem;border:1px solid #698195;border-radius:.4rem}
.table-scroll{display:block;min-width:0;max-width:100%;overflow-x:auto;margin:1rem 0}
.table-scroll table{border-collapse:collapse;min-width:55rem;width:100%}
.table-scroll th{min-width:7rem;white-space:normal;word-break:normal;overflow-wrap:normal}
.table-scroll td{white-space:nowrap;word-break:normal;overflow-wrap:normal}
.ap8b-identifiers td{min-width:15rem;max-width:20rem;white-space:normal;overflow-wrap:anywhere}
.ap8b-evidence td:nth-child(2){min-width:15rem;max-width:20rem;white-space:normal;overflow-wrap:anywhere}
td,th{padding:.6rem;text-align:left;vertical-align:top;border-bottom:1px solid #526776}
caption{text-align:left;font-weight:bold;padding:.5rem}summary{cursor:pointer;font-weight:bold}
:focus-visible{outline:3px solid #ffd479;outline-offset:3px}.warning{border-left:5px solid #ffd479;padding:1rem}
@media(max-width:640px){main{padding:.6rem}section,details{padding:.6rem}td,th{padding:.4rem;font-size:.85rem}}
</style></head><body><main><h1>AP8B rolling development</h1>
<section class="warning"><h2>Development-only interpretation</h2>
<p>2024 retrospective development: NOT an independent final test. 2025 remains closed.</p>
<p>Separate flat-start windows: NOT a continuous portfolio. Images and numeric representations are not information-equivalent.</p>
<p>All four fixed-seed-0 runs are shown, including unfavorable results. No best-run ranking or statistical significance claim.
Forecast errors do not establish profitability. Trade totals are simulated points, not euros.</p>
<p>CNN: max 20 epochs, patience 5. MLP: max 20 epochs, patience 10. Both use min_delta 0.000001 for patience;
the checkpoint is the earliest actual minimum selection MSE, including sub-min_delta improvements.
The stopping policies differ. No additive feature attribution is inferred.</p>
<p>Fixed causal recipes: eight m15 bars, horizon two, long-only fixed quantity one, threshold zero.
Scalers use fit rows only; checkpoints use selection rows, never scored rows.</p>
<p>Modeled-cost scenarios 0.5 / 1 / 2 scale spread, slippage and commission only, reusing frozen forecasts and the existing ledger.
Tick rounding need not scale proportionally. Each window starts flat; no reset accounts are concatenated.</p>
<p>The formatter checks summary consistency, not source integrity, saved-model inference, or actual ledger replay.
Those require upstream verification; rendering does not establish acceptance.</p></section>''']
    parts.append('<section><h2>Declared limitations</h2><ul>'+(''.join('<li>'+_text(x)+'</li>' for x in study.get('limitations',[])) or '<li>None declared; protocol limitations still apply.</li>')+'</ul></section>')
    runs = sorted(study['runs'], key=lambda r:(r['window'],r['model_kind']))
    parts.append('<section><h2>Side-by-side development comparison</h2>')
    parts.append(_table('All four runs — forecast comparison (bp)',
        ('window','model','scored rows','MAE (bp)','RMSE (bp)','zero-return MAE (bp)','zero-return RMSE (bp)'),
        [(r['window'],r['model_kind'],r['forecast']['row_count'],
          *(Decimal(str(r['forecast'][k]))*10000 for k in _ERRORS)) for r in runs]))
    parts.append(_table('All four runs — simulated trading comparison',
        ('window','model','scenario',*_COSTS),
        [(r['window'],r['model_kind'],s,
          *(r['costs'][s][k] if r['costs'][s][k] is not None else 'None (no trades)' for k in _COSTS))
         for r in runs for s in ('half','baseline','double')]))
    parts.append('</section>')
    for run in runs:
        parts.append('<section><h2>Window '+_text(run['window'])+' / '+_text(run['model_kind'].upper())+'</h2>')
        parts.append(_table('Run identifiers', ('run ID','model report ID'), [(run['run_id'],run['model_report_id'])], css_class='ap8b-identifiers'))
        cohort = run['cohort']
        spec = cohort['spec']
        parts.append('<p>UTC partitions [inclusive, exclusive). Excluded boundary rows: '+_text(cohort['excluded_boundary_rows'])+'</p>')
        parts.append(_table('Frozen window dates and counts', ('partition','inclusive start (UTC)','exclusive end (UTC)','rows'),
            [(title,spec[left],spec[right],cohort['partitions'][key]['row_count']) for key,title,left,right in (
                ('train','Fit/scalers','train_start','selection_start'),
                ('selection','Checkpoint selection','selection_start','score_start'),
                ('score','Scored forward period','score_start','score_end'))]))
        parts.append(_table('Source identifiers', _SOURCE_IDS, [(cohort[k] for k in _SOURCE_IDS)], css_class='ap8b-identifiers'))
        parts.append(_table('Partition evidence', ('partition','row digest',*_STAMPS),
            [(key,cohort['partitions'][key]['row_digest'],*(cohort['partitions'][key][k] for k in _STAMPS)) for key in _PARTITIONS],
            css_class='ap8b-evidence'))
        parts.append(_table('Forecast errors (bp)', ('scored rows','MAE (bp)','RMSE (bp)','zero-return MAE (bp)','zero-return RMSE (bp)'),
            [(run['forecast']['row_count'], *(Decimal(str(run['forecast'][k]))*10000 for k in _ERRORS))]))
        parts.append('<details><summary>Actual history and all modeled-cost scenarios</summary><h3>Actual training history</h3><p>Best checkpoint: '+_text(run['training']['best_epoch'])+'; stopping reason: '+_text(run['training']['stopping_reason'])+'</p>')
        parts.append(_table('Actual epoch losses', ('epoch','training MSE (scaled target)','selection MSE (scaled target)'),
            [(h['epoch'],h.get('training_mse',h.get('train_mse')),h['validation_mse']) for h in run['training']['epoch_history']]))
        parts.append('<p>validation_mse is selection loss, not scored-period error.</p>')
        parts.append(_table('Trading / costs (simulated points, not euros)', ('scenario',)+_COSTS,
            [(s, *(run['costs'][s][k] if run['costs'][s][k] is not None else 'None (no trades)' for k in _COSTS)) for s in ('half','baseline','double')]))
        for scenario in ('half','baseline','double'):
            parts.append(_table(scenario+' monthly trade totals (one flat-start window)',
                ('month','trade_count','net_points','reference_points','modeled_cost_points'),
                [tuple(m[k] for k in ('month','trade_count','net_points','reference_points','modeled_cost_points'))
                 for m in run['costs'][scenario]['months']]))
        parts.append('</details></section>')
    parts.append('</main></body></html>')
    result = ''.join(parts).encode('utf-8')
    if len(result) > _MAX_BYTES:
        raise ValueError('report exceeds 8 MiB')
    return result
