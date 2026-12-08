"""Synthetic dictionaries only: no sources, models, fitting or pipeline calls."""
import copy
from decimal import Decimal
from html import unescape
import importlib
import importlib.util
import re

import pytest

PROTOCOL = 'ap8c-frozen-final-2025-v1'
POLICIES = ('cnn', 'mlp', 'sma')
SCENARIOS = ('half', 'baseline', 'double')
COSTS = ('trade_count', 'net_points', 'reference_points', 'modeled_cost_points',
         'max_drawdown_points', 'max_drawdown_fraction', 'win_fraction')
MONTH = ('month', 'trade_count', 'net_points', 'reference_points', 'modeled_cost_points')


def study_fixture() -> dict:
    models = []
    for kind in ('cnn', 'mlp'):
        cnn = kind == 'cnn'
        history = [dict(epoch=i, train_mse=1/i, validation_mse=(1+i/10 if cnn else 1/i))
                   for i in range(1, 7 if cnn else 21)]
        models.append(dict(model_kind=kind, run_id='synthetic-'+kind,
            report_id='sha256:'+('a' if cnn else 'b')*64, file_sha256=('c' if cnn else 'd')*64,
            training=dict(row_count=18528, best_epoch=1 if cnn else 20,
                stopping_reason='early_stopping' if cnn else 'max_epochs', epoch_history=history),
            settings=dict(max_epochs=20, patience=5 if cnn else 10, min_delta='0.000001', seed=0)))
    trading = {}
    for p, policy in enumerate(POLICIES, 1):
        trading[policy] = {}
        for s, scenario in enumerate(SCENARIOS, 1):
            months = [dict(month=f'2025-{m:02}', trade_count=1, net_points=str(m*p-10*s),
                reference_points=str(m*p), modeled_cost_points=str(10*s)) for m in range(1, 13)]
            summary = dict(trade_count=12, max_drawdown_points='150', max_drawdown_fraction='-0.0015',
                           win_fraction='0.25', months=months)
            summary.update({k:str(sum(Decimal(m[k]) for m in months)) for k in MONTH[2:]})
            trading[policy][scenario] = summary
    metrics = dict(row_count=120, mae=.0001, rmse=.0002, zero_mae=.0003, zero_rmse=.0004)
    study = dict(format='market-trader.ap8c-study.v1', protocol=PROTOCOL, status='complete',
        test_metrics_computed=True, reserved_test_accessed=True, real_fit_count=0,
        period=dict(train='2021-2023', selection='2024', test='2025'),
        cohort=dict(protocol=PROTOCOL, source_sha256='sha256:'+'e'*64, dataset_id='sha256:'+'f'*64,
            feature_names=['return_1', 'window_return', 'range_fraction', 'close_vs_mean'], row_count=120, row_digest='sha256:'+'1'*64,
            first_decision_at='2025-01-02T09:00:00+00:00', last_decision_at='2025-12-30T15:00:00+00:00',
            last_target_available_at='2025-12-30T15:45:00+00:00', excluded_boundary_rows=3),
        models=models, forecast=dict(cnn=copy.deepcopy(metrics), mlp=copy.deepcopy(metrics)),
        trading=trading, no_trade=dict(trade_count=0, net_points='0', max_drawdown_points='0'),
        limitations=['Synthetic fixture only.'])
    add_synthetic_disclosures(study)
    return study


def add_synthetic_disclosures(study):
    """Independent constant-error forecasts and monthly account snapshots."""
    study['forecast_breakdowns'] = {}
    for kind in ('cnn', 'mlp'):
        metrics = study['forecast'][kind]
        study['forecast_breakdowns'][kind] = {
            name:[dict(key=f'2025-{prefix}{i:0{width}}', row_count=count,
                       **{k:metrics[k] for k in ('mae','rmse','zero_mae','zero_rmse')})
                  for i in range(1, size+1)]
            for name,prefix,width,count,size in [('months','',2,10,12),('quarters','Q',1,30,4)]}
    study['trading_disclosures'] = {}
    for policy in POLICIES:
        study['trading_disclosures'][policy] = {}
        for scenario in SCENARIOS:
            summary = study['trading'][policy][scenario]
            quarters = []
            for i in range(4):
                months = summary['months'][i*3:i*3+3]
                quarters.append(dict(quarter=f'2025-Q{i+1}',
                    trade_count=sum(m['trade_count'] for m in months),
                    **{k:str(sum(Decimal(m[k]) for m in months)) for k in MONTH[2:]}))
            equity = peak = Decimal(100000)
            points: list[dict] = [dict(source_index=0, at=None, equity='100000', drawdown_points='0', drawdown_fraction='0')]
            for i,month in enumerate(summary['months'],1):
                equity += Decimal(month['net_points']); peak = max(peak,equity)
                points.append(dict(source_index=i, at=f'2025-{i:02}-28T16:00:00+00:00',
                    equity=str(equity), drawdown_points=str(peak-equity), drawdown_fraction=str((equity-peak)/peak)))
            summary['max_drawdown_points'] = str(max(Decimal(p['drawdown_points']) for p in points))
            summary['max_drawdown_fraction'] = str(min(Decimal(p['drawdown_fraction']) for p in points))
            study['trading_disclosures'][policy][scenario] = dict(quarters=quarters,curve=dict(
                original_points=len(points), shown_points=len(points), sampling='chronological-bucket-extrema-v1',points=points))
    study['development_context'] = dict(format='market-trader.ap8c-development-context.v1', entries=[
        dict(stage=stage,period='2024',role=role,study_sha256=str(i)*64,report_sha256=str(i+2)*64,
             run_count=8 if i==1 else 4,new_fit_count=4)
        for i,stage,role in [(1,'AP8A','seed stability development research'),(2,'AP8B','window robustness development research')]],
        final_stage=dict(stage='AP8C',period='2025',role='frozen final evaluation; no outcome-driven tuning'))


def test_forecast_month_quarter_presentations_are_complete_and_in_bp():
    study = study_fixture()
    text = render(study).decode()
    for kind in ('cnn','mlp'):
        for slice_name in ('months','quarters'):
            assert table_rows(text, f'{kind} forecast {slice_name} (bp)') == [
                [r['key'],str(r['row_count']),*(str(Decimal(str(r[k]))*10000) for k in ('mae','rmse','zero_mae','zero_rmse'))]
                for r in study['forecast_breakdowns'][kind][slice_name]]
    del study['forecast_breakdowns']
    with pytest.raises(ValueError): render(study)


def test_nine_quarter_totals_and_full_equity_drawdown_series_presented():
    import xml.etree.ElementTree as ET
    study = study_fixture(); text = render(study).decode()
    for policy in POLICIES:
        for scenario in SCENARIOS:
            data = study['trading_disclosures'][policy][scenario]
            assert table_rows(text, f'{policy} / {scenario} quarterly totals') == [
                [str(row[k]) for k in ('quarter',*MONTH[1:])] for row in data['quarters']]
            assert table_rows(text, f'{policy} / {scenario} sampled trajectory points') == [
                [str(p[k]) if p[k] is not None else 'Initial account' for k in
                 ('source_index','at','equity','drawdown_points','drawdown_fraction')] for p in data['curve']['points']]
    svgs = re.findall(r'<svg\b.*?</svg>', text)
    assert len(svgs) == 18
    identities = set()
    for snippet in svgs:
        svg = ET.fromstring(snippet)
        identity = tuple(svg.attrib[k] for k in ('data-policy','data-scenario','data-kind'))
        identities.add(identity)
        assert svg.attrib['role'] == 'img'
        title = svg.find('title'); assert title is not None
        assert title.text == f'{identity[0]} / {identity[1]} {identity[2]} trajectory'
        assert svg.attrib['aria-label'] == title.text
        assert svg.attrib['viewBox'] == '0 0 760 300'
        polyline = svg.find('polyline'); assert polyline is not None
        points = polyline.attrib['points'].split()
        assert len(points) == 13
        for point in points:
            x,y = map(Decimal,point.split(','))
            assert x.is_finite() and y.is_finite() and 140 <= x <= 720 and 40 <= y <= 220
        labels = [node.text or '' for node in svg.findall('text')]
        assert any('UTC' in label for label in labels)
        assert any('2025-' in label for label in labels)
        assert any('Initial' in label for label in labels)
    assert identities == {(p,s,k) for p in POLICIES for s in SCENARIOS for k in ('equity','drawdown')}
    assert text.count('<details>') == 8
    assert text.count('Original points: 13; shown points: 13') == 9
    assert 'drawdown calculated from the full curve before sampling' in text
    assert 'chronological-bucket-extrema-v1' in text
    del study['trading_disclosures']
    with pytest.raises(ValueError): render(study)


def test_source_linked_development_roles_are_separate_from_frozen_final_evidence():
    study = study_fixture(); text = render(study).decode()
    columns = ('stage','period','role','study_sha256','report_sha256','run_count','new_fit_count')
    assert table_rows(text,'AP8A / AP8B historical development evidence') == [
        [str(row[k]) for k in columns] for row in study['development_context']['entries']]
    for stage in ('ap8a','ap8b'):
        for artifact in ('study.json','report.html'):
            assert f'href="{stage}-development-{artifact}"' in text
    assert 'different periods are not a fair performance ranking' in text
    assert 'frozen final evaluation; no outcome-driven tuning' in text
    assert 'AP8C evidence role' in text
    assert 'href="study.json"' in text
    del study['development_context']
    with pytest.raises(ValueError): render(study)


def test_sampled_full_curve_peak_cannot_regress_between_samples():
    study = study_fixture()
    summary = study['trading']['cnn']['half']
    curve = study['trading_disclosures']['cnn']['half']['curve']
    curve.update(original_points=20,shown_points=5,points=[
        dict(source_index=i,at=at,equity=str(e),drawdown_points=str(dd),drawdown_fraction=str(-Decimal(dd)/(Decimal(e)+dd)))
        for i,at,e,dd in [(0,None,100000,0),(4,'2025-01-28T16:00:00+00:00',99990,110),
                          (8,'2025-02-28T16:00:00+00:00',99980,20),
                          (12,'2025-03-28T16:00:00+00:00',100100,0),
                          (19,'2025-12-28T16:00:00+00:00',99958,142)]])
    summary.update(max_drawdown_points='142',max_drawdown_fraction=str(-Decimal(142)/100100))
    # Each fraction is locally consistent and all global extrema/endpoints match;
    # only a regressing inferred full running peak exposes the stale disclosure.
    with pytest.raises(ValueError): render(study)


@pytest.mark.parametrize('kind', ['cnn','mlp'])
@pytest.mark.parametrize('mode', ['missing','extra','count','quarter_count','rmse','zero','order','empty','bool','nan','overflow'])
def test_forecast_disclosures_reject_stale_unbounded_and_incomplete_slices(kind, mode):
    study = study_fixture(); data = study['forecast_breakdowns'][kind]; row = data['months'][0]
    if mode == 'missing': del data['quarters']
    elif mode == 'extra': data['favorable'] = []
    elif mode == 'count': row['row_count'] = 11
    elif mode == 'quarter_count': data['quarters'][0]['row_count'] = 31
    elif mode == 'rmse': data['quarters'][0]['rmse'] = .00021
    elif mode == 'zero': row['zero_mae'] = .00031
    elif mode == 'order': row['key'] = '2024-01'
    elif mode == 'empty': row['row_count'] = 0
    elif mode == 'bool': row['mae'] = True
    elif mode == 'nan': row['mae'] = float('nan')
    elif mode == 'overflow': row['mae'] = 1 << 1025
    with pytest.raises(ValueError): render(study)


@pytest.mark.parametrize('policy', POLICIES)
@pytest.mark.parametrize('scenario', SCENARIOS)
@pytest.mark.parametrize('mode', ['quarter','quarter_count','quarter_bool','missing','shown','original','oversize','sampling',
    'index','timestamp','none','equity','drawdown','fraction','endpoint','omitted_extremum','nan','bool'])
def test_every_trajectory_and_quarter_disclosure_fails_closed(policy, scenario, mode):
    study = study_fixture(); data = study['trading_disclosures'][policy][scenario]; curve = data['curve']
    if mode == 'quarter': data['quarters'][0]['net_points'] = '999'
    elif mode == 'quarter_count': data['quarters'][0]['trade_count'] = 4
    elif mode == 'quarter_bool': data['quarters'][0]['trade_count'] = True
    elif mode == 'missing': del data['curve']
    elif mode == 'shown': curve['shown_points'] = True
    elif mode == 'original': curve['original_points'] = 50002
    elif mode == 'oversize': curve.update(original_points=513, shown_points=513, points=[curve['points'][0]]*513)
    elif mode == 'sampling': curve['sampling'] = 'favorable-only'
    elif mode == 'index': curve['points'][1]['source_index'] = 0
    elif mode == 'timestamp': curve['points'][1]['at'] = '2024-01-28T16:00:00+00:00'
    elif mode == 'none': curve['points'][1]['at'] = None
    elif mode == 'equity': curve['points'][-1]['equity'] = '100001'
    elif mode == 'drawdown': curve['points'][1]['drawdown_points'] = '-1'
    elif mode == 'fraction': curve['points'][1]['drawdown_fraction'] = '0.1'
    elif mode == 'endpoint': curve['original_points'] += 1
    elif mode == 'omitted_extremum': study['trading'][policy][scenario]['max_drawdown_points'] = '999'
    elif mode == 'nan': curve['points'][1]['equity'] = 'NaN'
    elif mode == 'bool': curve['points'][1]['equity'] = True
    with pytest.raises(ValueError): render(study)


@pytest.mark.parametrize('mode', ['missing','format','count','stage','year','role','duplicate_role','hash','duplicate_hash','fit_bool','fit','runs','final'])
def test_historical_context_requires_bounded_distinct_development_evidence(mode):
    study = study_fixture(); context = study['development_context']; entry = context['entries'][0]
    if mode == 'missing': del context['entries']
    elif mode == 'format': context['format'] = 'wrong'
    elif mode == 'count': context['entries'] *= 2
    elif mode == 'stage': entry['stage'] = 'AP8C'
    elif mode == 'year': entry['period'] = '2025'
    elif mode == 'role': entry['role'] = 'x'*4097
    elif mode == 'duplicate_role': entry['role'] = context['entries'][1]['role']
    elif mode == 'hash': entry['study_sha256'] = 'sha256:'+'1'*64
    elif mode == 'duplicate_hash': entry['study_sha256'] = context['entries'][1]['study_sha256']
    elif mode == 'fit_bool': entry['new_fit_count'] = True
    elif mode == 'fit': entry['new_fit_count'] = 0
    elif mode == 'runs': entry['run_count'] = 1001
    elif mode == 'final': context['final_stage']['role'] = 'winner selected on 2025'
    with pytest.raises(ValueError): render(study)


def test_empty_slices_and_pooled_rmse_are_explicit_not_averaged():
    import math
    study = study_fixture()
    for kind in ('cnn','mlp'):
        months: list[dict] = [dict(key=f'2025-{i:02}',row_count=0,mae=None,rmse=None,zero_mae=None,zero_rmse=None)
                             for i in range(1,13)]
        for row,mae,rmse in [(months[0],.0001,.0002),(months[1],.0003,.0004)]:
            row.update(row_count=60,mae=mae,rmse=rmse,zero_mae=.0005,zero_rmse=.0006)
        pooled = dict(row_count=120,mae=.0002,rmse=math.sqrt((.0002**2+.0004**2)/2),zero_mae=.0005,zero_rmse=.0006)
        quarters = [dict(key='2025-Q1',**pooled)] + [
            dict(key=f'2025-Q{i}',row_count=0,mae=None,rmse=None,zero_mae=None,zero_rmse=None) for i in range(2,5)]
        study['forecast'][kind] = pooled
        study['forecast_breakdowns'][kind] = dict(months=months,quarters=quarters)
    text = render(study).decode()
    for kind in ('cnn','mlp'):
        assert table_rows(text,f'{kind} forecast months (bp)')[2] == ['2025-03','0',*['None (empty slice)']*4]
        assert table_rows(text,f'{kind} forecast quarters (bp)')[1] == ['2025-Q2','0',*['None (empty slice)']*4]
    study['forecast_breakdowns']['cnn']['quarters'][0]['rmse'] = .0003
    with pytest.raises(ValueError): render(study)


def test_512_samples_reconcile_every_svg_point_and_original_count():
    import xml.etree.ElementTree as ET
    from datetime import datetime, timedelta, timezone
    study = study_fixture(); data = study['trading_disclosures']['cnn']['half']
    net = Decimal(study['trading']['cnn']['half']['net_points'])
    full = []
    for i in range(2049):
        equity = Decimal(100000)+net*i/2048
        full.append(dict(source_index=i,at=None if not i else (datetime(2025,1,1,tzinfo=timezone.utc)+timedelta(minutes=i)).isoformat(),
            equity=str(equity),drawdown_points=str(Decimal(100000)-equity),drawdown_fraction=str((equity-100000)/100000)))
    samples = [full[i*2048//511] for i in range(512)]
    data['curve'].update(original_points=2049,shown_points=512,points=samples)
    study['trading']['cnn']['half'].update(max_drawdown_points=str(-net),max_drawdown_fraction=str(net/100000))
    text = render(study).decode()
    assert 'Original points: 2049; shown points: 512' in text
    assert len(table_rows(text,'cnn / half sampled trajectory points')) == 512
    for field,suffix in [('equity','equity'),('drawdown_points','drawdown')]:
        snippets = re.findall(r'<svg\b.*?</svg>',text)
        svg = next(ET.fromstring(s) for s in snippets if f'cnn / half {suffix} trajectory' in s)
        polyline = svg.find('polyline'); assert polyline is not None
        coords = polyline.attrib['points'].split(); assert len(coords) == 512
        low = min(Decimal(p[field]) for p in samples); high = max(Decimal(p[field]) for p in samples)
        for sample,xy in zip(samples,coords,strict=True):
            x,y = map(Decimal,xy.split(','))
            expected_x = Decimal(140)+Decimal(sample['source_index'])*580/2048
            expected_y = Decimal(220)-(Decimal(sample[field])-low)*180/(high-low)
            assert abs(x-expected_x) <= Decimal('.0005') and abs(y-expected_y) <= Decimal('.0005')
    # The renderer cannot silently shorten an oversized projection itself.
    data['curve'].update(shown_points=513,points=samples+[samples[-1]])
    with pytest.raises(ValueError): render(study)


def test_single_initial_snapshot_zero_year_has_finite_flat_chart_axes():
    study = study_fixture()
    for costs in study['trading'].values():
        for summary in costs.values():
            summary.update(trade_count=0,net_points='0',reference_points='0',modeled_cost_points='0',
                           max_drawdown_points='0',max_drawdown_fraction='0',win_fraction=None)
            for month in summary['months']:
                month.update(trade_count=0,net_points='0',reference_points='0',modeled_cost_points='0')
    add_synthetic_disclosures(study)
    for policy in POLICIES:
        for scenario in SCENARIOS:
            curve = study['trading_disclosures'][policy][scenario]['curve']
            curve.update(original_points=1,shown_points=1,points=curve['points'][:1])
    text = render(study).decode()
    assert len(re.findall('<svg ',text)) == 18
    assert text.count('points="140.000,130.000"') == 18
    assert text.count('Original points: 1; shown points: 1') == 9
    assert not re.search(r'NaN|Infinity|<script|<img',text)


@pytest.mark.parametrize('path', [
    ('trading_disclosures','cnn','half','curve','sampling'), ('development_context','format'),
    ('development_context','entries',0,'stage'), ('development_context','entries',0,'period'),
    ('development_context','final_stage','stage'), ('development_context','final_stage','period'),
    ('development_context','final_stage','role')])
def test_disclosure_enum_fields_do_not_accept_nonstring_equality_aliases(path):
    class Alias:
        def __eq__(self, other): return True
        def __ne__(self, other): return False
        def __str__(self): return 'forged'
    study = study_fixture(); target = study
    for key in path[:-1]: target = target[key]
    target[path[-1]] = Alias()
    with pytest.raises(ValueError): render(study)


def render(study=None):
    assert importlib.util.find_spec('market_trader.final_reporting'), 'AP8C renderer missing'
    return importlib.import_module('market_trader.final_reporting').render_final_report(
        study_fixture() if study is None else study)


def table_rows(text, caption):
    match = re.search('<caption>'+re.escape(caption)+'</caption>.*?<tbody>(.*?)</tbody>', text)
    assert match, caption
    return [[unescape(c) for c in re.findall(r'<td>(.*?)</td>', row)]
            for row in re.findall(r'<tr>(.*?)</tr>', match[1])]


def test_cohort_source_requires_canonical_prefixed_sha256_token():
    study = study_fixture()
    study['cohort']['source_sha256'] = 'sha256:' + 'e'*64
    assert isinstance(render(study), bytes)
    study['cohort']['source_sha256'] = 'e'*64
    with pytest.raises(ValueError):
        render(study)


def test_complete_two_models_nine_scenarios_exact_varied_monthly_rows():
    study = study_fixture()
    document = render(study)
    assert isinstance(document, bytes)
    text = document.decode()
    assert len(document) <= 8*1024*1024
    errors = table_rows(text, 'Forecast errors (bp)')
    assert errors == [[kind, '120', '1.0000', '2.0000', '3.0000', '4.0000'] for kind in ('cnn', 'mlp')]
    expected = [[policy, scenario, *(str(study['trading'][policy][scenario][k]) for k in COSTS)]
                for policy in POLICIES for scenario in SCENARIOS]
    assert table_rows(text, 'All nine trading scenarios (simulated points)') == expected
    assert table_rows(text, 'Primary baseline-cost comparison') == [r for r in expected if r[1] == 'baseline']
    for policy in POLICIES:
        for scenario in SCENARIOS:
            assert table_rows(text, f'{policy} / {scenario} monthly totals') == [
                [str(month[k]) for k in MONTH] for month in study['trading'][policy][scenario]['months']]
    for model in study['models']:
        assert model['run_id'] in text and model['report_id'] in text and model['file_sha256'] in text
        assert len(table_rows(text, model['model_kind']+' original epoch history')) == len(model['training']['epoch_history'])
    for token in ('2025 is now observed', 'not an untouched test', 'No refit or tuning on 2025',
                  '2021-2023', '2024-selected', 'SMA forecast: N/A', 'No-trade zero control',
                  'baseline costs are primary', 'not information-equivalent', 'complete-day selection bias',
                  'bid source', 'synthetic costs', 'not euros', 'no statistical significance',
                  'Unverified until parent receipt', 'one continuous annual ledger', 'No new fits: 0'):
        assert token in text
    assert table_rows(text, 'No-trade zero control') == [['0', '0', '0']]
    assert text.count('<details>') >= 2


@pytest.mark.parametrize('field,value', [
    ('format', 'wrong'), ('protocol', 'wrong'), ('status', 'failed'),
    ('test_metrics_computed', 1), ('test_metrics_computed', False),
    ('reserved_test_accessed', 1), ('reserved_test_accessed', False),
    ('real_fit_count', True), ('real_fit_count', 1), ('period', {}),
    ('limitations', [False]), ('limitations', ['x']*101), ('limitations', ['x'*4097]),
    ('limitations', ['\ud800']), ('models', []), ('models', [dict()]*3),
])
def test_invalid_root_values_fail_closed(field, value):
    study = study_fixture(); study[field] = value
    with pytest.raises(ValueError): render(study)


@pytest.mark.parametrize('field', tuple(study_fixture()))
def test_every_required_root_field_is_required(field):
    study = study_fixture(); del study[field]
    with pytest.raises(ValueError): render(study)


@pytest.mark.parametrize('policy', POLICIES)
@pytest.mark.parametrize('scenario', SCENARIOS)
@pytest.mark.parametrize('mode', ['missing', 'extra', 'bool', 'nonfinite', 'total', 'month', 'count'])
def test_all_nine_scenarios_fail_closed(policy, scenario, mode):
    study = study_fixture(); costs = study['trading'][policy]; summary = costs[scenario]
    if mode == 'missing': del costs[scenario]
    elif mode == 'extra': costs['favorable'] = copy.deepcopy(summary)
    elif mode == 'bool': summary['net_points'] = True
    elif mode == 'nonfinite': summary['max_drawdown_points'] = 'NaN'
    elif mode == 'total': summary['net_points'] = '999'
    elif mode == 'month': summary['months'][0]['month'] = '2024-01'
    elif mode == 'count': summary['trade_count'] = True
    with pytest.raises(ValueError): render(study)


@pytest.mark.parametrize('mutation', [
    lambda s:s['models'].__setitem__(1, copy.deepcopy(s['models'][0])),
    lambda s:s['models'][0].update(model_kind=True),
    lambda s:s['models'][0].update(report_id='bad'),
    lambda s:s['models'][0].update(file_sha256='bad'),
    lambda s:s['models'][0]['training'].update(best_epoch=True),
    lambda s:s['models'][0]['training'].update(best_epoch=2),
    lambda s:s['models'][0]['training'].update(epoch_history=[{}]*100000),
    lambda s:s['models'][0]['settings'].update(seed=True),
    lambda s:s['models'][0]['settings'].update(patience=10),
    lambda s:s['forecast'].update(sma={}),
    lambda s:s['trading'].update(ridge={}),
    lambda s:s['forecast']['cnn'].update(row_count=True),
    lambda s:s['forecast']['cnn'].update(row_count=121),
    lambda s:s['forecast']['cnn'].update(mae=True),
    lambda s:s['forecast']['cnn'].update(mae=float('nan')),
    lambda s:s['forecast']['cnn'].update(rmse=float('inf')),
    lambda s:s['forecast']['cnn'].update(mae=-1),
    lambda s:s['forecast']['cnn'].update(zero_mae=.00031),
    lambda s:s['cohort'].update(row_count=0),
    lambda s:s['cohort'].update(row_count=True),
    lambda s:s['cohort'].update(source_sha256='bad'),
    lambda s:s['cohort'].update(row_digest='bad'),
    lambda s:s['cohort'].update(excluded_boundary_rows=True),
    lambda s:s['cohort'].update(feature_names=['wrong']*4),
    lambda s:s['cohort'].update(last_target_available_at='2026-01-01T00:00:00+00:00'),
    lambda s:s['cohort'].update(first_decision_at='2025-01-02T09:00:00'),
    lambda s:s['no_trade'].update(net_points='1'),
    lambda s:s['no_trade'].update(trade_count=False),
    lambda s:s['no_trade'].update(max_drawdown_points='NaN'),
])
def test_nested_model_forecast_cohort_controls_fail_closed(mutation):
    study = study_fixture(); mutation(study)
    with pytest.raises(ValueError): render(study)


@pytest.mark.parametrize('value', ['0e9999999999999999', '0e-9999999999999999', '1e309', '1e-309', True, float('inf')])
def test_numbers_bounded_before_decimal_expansion(value):
    study = study_fixture(); study['trading']['sma']['double']['months'][0]['net_points'] = value
    with pytest.raises(ValueError): render(study)


def test_escaped_pure_selfcontained_deterministic_and_scrollable(monkeypatch):
    import socket
    from html import escape
    from decimal import Inexact, localcontext
    module = importlib.import_module('market_trader.final_reporting')
    study = study_fixture()
    hostile = '</summary><script>alert("x")</script><img src=x onerror=x>&'
    study['models'][0]['run_id'] = hostile; study['limitations'] = [hostile]
    # Extra root/proof metadata is intentionally ignored, never used to assert verification.
    study['proof'] = {'independent_passed': True, 'payload': object()}
    before = copy.deepcopy({k:v for k,v in study.items() if k != 'proof'})
    with monkeypatch.context() as m:
        m.setattr('builtins.open', lambda *a, **k: (_ for _ in ()).throw(AssertionError('file access')))
        m.setattr(socket, 'socket', lambda *a, **k: (_ for _ in ()).throw(AssertionError('network')))
        doc = render(study)
    text = doc.decode()
    assert escape(hostile, quote=True) in text
    assert {k:v for k,v in study.items() if k != 'proof'} == before
    for token in ('<script', '<img', '<iframe', '<link', 'http://', 'https://'):
        assert token not in text
    assert 'overflow-x:auto' in text and 'min-width:55rem' in text
    assert 'tabindex="0"' in text and '<summary>' in text and ':focus-visible' in text
    assert text.count('<table') == text.count('role="region"')
    with localcontext() as ctx:
        ctx.prec=2; ctx.Emax=2; ctx.traps[Inexact]=True
        assert render(study) == doc
    monkeypatch.setattr(module, '_MAX_BYTES', 1)
    with pytest.raises(ValueError, match='8 MiB'): render(study)


def test_original_policy_settings_without_seed_match_training_fit_settings():
    study = study_fixture()
    for model in study['models']:
        model['training']['fit_settings'] = copy.deepcopy(model['settings'])
        del model['settings']['seed']
    assert render(study)


@pytest.mark.parametrize('kind', ['cnn', 'mlp'])
@pytest.mark.parametrize('settings_seed', [False, True])
def test_canonical_original_fit_settings_render_without_model_weights(kind, settings_seed):
    from market_trader.cnn_settings import canonical_cnn_settings
    from market_trader.experiment_config import canonical_model_settings
    study = study_fixture()
    model = next(m for m in study['models'] if m['model_kind'] == kind)
    policy = (canonical_cnn_settings() if kind == 'cnn' else
              canonical_model_settings({'kind':'mlp', 'max_epochs':20}))
    model['settings'] = copy.deepcopy(policy)
    model['training']['fit_settings'] = {**copy.deepcopy(policy), 'seed':0}
    if settings_seed:
        model['settings']['seed'] = 0
    before = copy.deepcopy(study)
    document = render(study)
    assert table_rows(document.decode(), kind+' original settings') == [
        [key, str(value)] for key, value in model['settings'].items()]
    assert study == before
    assert document == render(study)


@pytest.mark.parametrize('target', ['settings', 'saved'])
@pytest.mark.parametrize('field,value', [
    ('input_shape', [3, 24, 32, 1]), ('input_shape', [3, '24', 32]),
    ('input_shape', [3]*10000), ('input_shape', {'shape':[3, 24, 32]}),
    ('betas', ['0.9', float('nan')]), ('betas', [['0.9'], '0.999']),
    ('amsgrad', 0), ('amsgrad', True), ('foreach', 'False'),
    ('deterministic', 1), ('deterministic', False),
    ('padding', False), ('output_units', True), ('seed', False), ('seed', 1),
    ('batch_size', 1 << 1025), ('batch_size', float('inf')),
    ('architecture', 'x'*4097), ('architecture', '\ud800'),
    ('unknown', []),
])
def test_canonical_cnn_settings_reject_invalid_nested_values_in_both_copies(target, field, value):
    from market_trader.cnn_settings import canonical_cnn_settings
    study = study_fixture()
    model = study['models'][0]
    model['settings'] = {**canonical_cnn_settings(), 'seed':0}
    model['training']['fit_settings'] = copy.deepcopy(model['settings'])
    settings = model['settings'] if target == 'settings' else model['training']['fit_settings']
    settings[field] = value
    with pytest.raises(ValueError):
        render(study)


@pytest.mark.parametrize('kind', ['cnn', 'mlp'])
@pytest.mark.parametrize('target', ['settings', 'saved'])
def test_model_settings_field_count_is_bounded_by_canonical_schema(kind, target):
    from market_trader.cnn_settings import canonical_cnn_settings
    from market_trader.experiment_config import canonical_model_settings
    study = study_fixture()
    model = next(m for m in study['models'] if m['model_kind'] == kind)
    policy = (canonical_cnn_settings() if kind == 'cnn' else
              canonical_model_settings({'kind':'mlp', 'max_epochs':20}))
    model['settings'] = {**policy, 'seed':0}
    model['training']['fit_settings'] = copy.deepcopy(model['settings'])
    settings = model['settings'] if target == 'settings' else model['training']['fit_settings']
    settings['one_over_schema_bound'] = 0
    with pytest.raises(ValueError, match='unbounded settings'):
        render(study)


def test_saved_mlp_layers_reject_bool_alias_for_unit_width():
    from market_trader.experiment_config import canonical_model_settings
    study = study_fixture()
    model = study['models'][1]
    model['settings'] = canonical_model_settings({'kind':'mlp', 'max_epochs':20})
    model['training']['fit_settings'] = copy.deepcopy(model['settings'])
    model['training']['fit_settings']['layers'][-1] = True
    with pytest.raises(ValueError):
        render(study)


def test_every_required_nested_field_is_required():
    study = study_fixture()
    paths = [('cohort',), ('no_trade',), ('forecast_breakdowns',), ('trading_disclosures',),
             ('development_context',), ('development_context','final_stage')]
    for i in range(2):
        paths.append(('development_context','entries',i))
    for kind in ('cnn','mlp'):
        paths.append(('forecast_breakdowns',kind))
        for name in ('months','quarters'):
            paths.append(('forecast_breakdowns',kind,name,0))
    for index in range(2):
        paths.extend([('models',index), ('models',index,'training'), ('models',index,'settings'),
                      ('models',index,'training','epoch_history',0)])
    paths.extend([('forecast',kind) for kind in ('cnn','mlp')])
    for policy in POLICIES:
        paths.append(('trading_disclosures',policy))
        for scenario in SCENARIOS:
            paths.extend([('trading',policy,scenario),('trading',policy,scenario,'months',0),
                          ('trading_disclosures',policy,scenario), ('trading_disclosures',policy,scenario,'quarters',0),
                          ('trading_disclosures',policy,scenario,'curve'), ('trading_disclosures',policy,scenario,'curve','points',0)])
    for path in paths:
        obj = study
        for key in path: obj = obj[key]
        for field in obj:
            if path[-1] == 'settings' and field == 'seed':
                continue  # Older saved policies store seed only in training.fit_settings.
            mutated = copy.deepcopy(study); target = mutated
            for key in path: target = target[key]
            del target[field]
            with pytest.raises(ValueError): render(mutated)


def test_no_trade_year_and_extreme_finite_forecasts_remain_explicit():
    study = study_fixture()
    for metric in study['forecast'].values():
        metric.update({key:1e308 for key in ('mae','rmse','zero_mae','zero_rmse')})
    for costs in study['trading'].values():
        for summary in costs.values():
            summary.update(trade_count=0,net_points='0',reference_points='0',modeled_cost_points='0',
                           max_drawdown_points='0',max_drawdown_fraction='0',win_fraction=None)
            for month in summary['months']:
                month.update(trade_count=0,net_points='0',reference_points='0',modeled_cost_points='0')
    add_synthetic_disclosures(study)
    text = render(study).decode()
    assert 'N/A (no trades)' in text and 'Infinity' not in text


def test_framework_free_in_isolated_interpreter():
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    code = ('import sys,json; sys.path.insert(0,'+repr(str(root/'src'))+'); '
            'from market_trader.final_reporting import render_final_report; '
            'assert not any(x.split(".")[0] in ("torch","numpy","pandas") for x in sys.modules); '
            'print(len(render_final_report(json.loads('+repr(json.dumps(study_fixture()))+'))))')
    result = subprocess.run([sys.executable,'-I','-S','-c',code],capture_output=True,text=True,timeout=10)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout) > 0


def test_ignored_cohort_metadata_is_never_stringified_and_saved_settings_bounded():
    study = study_fixture()
    class Poison:
        def __str__(self):
            raise AssertionError('ignored metadata rendered')
    study['cohort']['unused'] = Poison()
    assert render(study)
    study['models'][0]['training']['fit_settings'] = dict(study['models'][0]['settings'])
    study['models'][0]['training']['fit_settings'].update({str(i):0 for i in range(33)})
    with pytest.raises(ValueError): render(study)
