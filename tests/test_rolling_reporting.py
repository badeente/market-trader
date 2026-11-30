"""Synthetic-only AP8B standalone rendering contracts; no fitting or source reads."""
import copy
import importlib
import importlib.util
import unittest


PROTOCOL = 'ap8b-rolling-development-v1'


def study_fixture() -> dict:
    runs = []
    for window, selection, start, end in (
        ('A', '2023-01-01', '2024-01-01', '2024-07-01'),
        ('B', '2024-01-01', '2024-07-01', '2025-01-01'),
    ):
        spec = {k: v + 'T00:00:00+00:00' for k, v in dict(
            train_start='2021-01-01', selection_start=selection, score_start=start, score_end=end).items()}
        spec['name'] = window
        partitions = {}
        for key, date, count in (('train','2021-01-04',10), ('selection',selection,2), ('score',start,2)):
            partitions[key] = dict(row_count=count, row_digest='sha256:'+'a'*64,
                first_decision_at=date+'T09:00:00+00:00', last_decision_at=date+'T09:15:00+00:00',
                last_target_available_at=date+'T09:45:00+00:00')
        cohort = dict(protocol=PROTOCOL, window=window, spec=spec, identity='sha256:'+window.lower()*64,
            dataset_id='sha256:'+'c'*64, dataset_artifact_id='sha256:'+'d'*64,
            training_data_id='sha256:'+'e'*64,
            source_config=dict(lookback_bars=8,horizon_bars=2,validation_start='2024-01-01T00:00:00+00:00',test_start='2025-01-01T00:00:00+00:00'),
            partitions=partitions, excluded_boundary_rows=3)
        for kind in ('cnn','mlp'):
            costs = dict(trade_count=1, net_points='-1', reference_points='1', modeled_cost_points='2',
                max_drawdown_points='1', max_drawdown_fraction='-0.01', win_fraction='0',
                months=[dict(month=f'2024-{i:02}', trade_count=int(i == (1 if window == 'A' else 7)),
                    net_points='-1' if i == (1 if window == 'A' else 7) else '0',
                    reference_points='1' if i == (1 if window == 'A' else 7) else '0',
                    modeled_cost_points='2' if i == (1 if window == 'A' else 7) else '0') for i in range(1,13)])
            runs.append(dict(window=window, model_kind=kind, run_id=f'{window}-{kind}-run',
                model_report_id=f'{window}-{kind}-model', cohort=copy.deepcopy(cohort),
                training=dict(row_count=10, best_epoch=20, stopping_reason='max_epochs',
                    epoch_history=[dict(epoch=i, train_mse=1/i, validation_mse=1/i) for i in range(1,21)]),
                forecast=dict(row_count=2, mae=.0001, rmse=.0002, zero_mae=.0003, zero_rmse=.0004),
                costs={s:copy.deepcopy(costs) for s in ('half','baseline','double')}))
    return dict(format='market-trader.ap8b-study.v1', protocol=PROTOCOL, status='complete',
        reserved_test_accessed=False, independent_final_test=False, new_fit_count=4, runs=runs,
        limitations=['Synthetic only; not a fitted result.'])


class RollingReportingTests(unittest.TestCase):
    def render(self, study=None):
        self.assertIsNotNone(importlib.util.find_spec('market_trader.rolling_reporting'),
                             'AP8B standalone renderer is missing')
        renderer = importlib.import_module('market_trader.rolling_reporting')
        return renderer.render_rolling_report(study_fixture() if study is None else study)

    def test_complete_report_preserves_all_four_runs_and_development_limits(self):
        document = self.render()
        self.assertIsInstance(document, bytes)
        text = document.decode()
        for run in study_fixture()['runs']:
            self.assertIn(run['run_id'], text)
            self.assertIn(run['model_report_id'], text)
        for token in ('2024 retrospective development', 'NOT an independent final test',
                      '2025 remains closed', 'NOT a continuous portfolio', 'not information-equivalent',
                      'No best-run ranking', 'Forecast errors (bp)', 'simulated points, not euros',
                      'Best checkpoint: 20', 'half', 'baseline', 'double'):
            self.assertIn(token, text)
        self.assertEqual(text.count('<details>'), 4)
        self.assertLessEqual(len(document), 8*1024*1024)

    def test_rejects_noncomplete_identity_and_any_missing_duplicate_or_extra_run(self):
        mutations = [lambda s:s.update(format='wrong'), lambda s:s.update(protocol='wrong'),
            lambda s:s.update(status='failed'), lambda s:s.update(reserved_test_accessed=0),
            lambda s:s.update(independent_final_test=True), lambda s:s.update(new_fit_count=True),
            lambda s:s.update(new_fit_count=3), lambda s:s['runs'].pop(),
            lambda s:s['runs'].append(copy.deepcopy(s['runs'][0])),
            lambda s:s['runs'].__setitem__(1,copy.deepcopy(s['runs'][0])),
            lambda s:s['runs'][0].update(window=True),lambda s:s['runs'][0].update(model_kind='CNN'),
            lambda s:s['runs'][0].update(status='failed'),lambda s:s['runs'][0].update(seed=1),
            lambda s:s['runs'][0].update(run_id=''),lambda s:s['runs'][0].update(model_report_id=False),
            lambda s:s['runs'][1].update(run_id='A-cnn-run'),
            lambda s:s['runs'][1].update(model_report_id='A-cnn-model')]
        for i, mutate in enumerate(mutations):
            with self.subTest(case=i):
                study=study_fixture();mutate(study)
                with self.assertRaises(ValueError): self.render(study)

    def test_rejects_nonfinite_forecast_cost_and_false_training_history(self):
        mutations = [
            lambda r:r['forecast'].update(mae=True),lambda r:r['forecast'].update(rmse=float('nan')),
            lambda r:r['forecast'].update(zero_mae=float('inf')),lambda r:r['forecast'].update(mae=-1),
            lambda r:r['forecast'].update(row_count=0),lambda r:r['forecast'].update(row_count=3),
            lambda r:r['forecast'].update(mae='0.1'),lambda r:r['forecast'].update(mae=1),
            lambda r:r['training'].update(best_epoch=True),lambda r:r['training'].update(best_epoch=1),
            lambda r:r['training'].update(epoch_history=[]),lambda r:r['training'].update(row_count=11),
            lambda r:r['training']['epoch_history'][0].update(train_mse=False),
            lambda r:r['training']['epoch_history'][0].update(validation_mse=float('nan')),
            lambda r:r['training']['epoch_history'][1].update(epoch=1),
            lambda r:r['training'].update(stopping_reason='early_stopping'),
            lambda r:r['costs'].pop('double'),lambda r:r['costs']['half'].update(trade_count=True),
            lambda r:r['costs']['half'].update(net_points='NaN'),
            lambda r:r['costs']['half'].update(modeled_cost_points=True),
            lambda r:r['costs']['half'].update(max_drawdown_fraction='0.1'),
            lambda r:r['costs']['half'].update(net_points='999'),
            lambda r:r['costs']['half']['months'][0].update(trade_count=2),
            lambda r:r['costs']['half']['months'][0].update(month='2025-01'),
        ]
        for i, mutate in enumerate(mutations):
            with self.subTest(case=i):
                study=study_fixture();mutate(study['runs'][0])
                with self.assertRaises(ValueError): self.render(study)

    def test_table_local_scroll_intact_numbers_wrapping_identifiers_and_complete_rows(self):
        import re
        text=self.render().decode()
        self.assertIn('.table-scroll{display:block;min-width:0;max-width:100%;overflow-x:auto;', text)
        self.assertIn('.table-scroll table{border-collapse:collapse;min-width:55rem;width:100%}', text)
        self.assertIn('.table-scroll td{white-space:nowrap;word-break:normal;overflow-wrap:normal}',text)
        self.assertIn('.ap8b-identifiers td{min-width:15rem;max-width:20rem;white-space:normal;overflow-wrap:anywhere}',text)
        self.assertIn('@media(max-width:640px)',text)
        self.assertIn('.ap8b-evidence td:nth-child(2){min-width:15rem;max-width:20rem;white-space:normal;overflow-wrap:anywhere}',text)
        self.assertIn('<table class="ap8b-evidence"><caption>Partition evidence</caption>',text)
        regions=re.findall(r'<div class="table-scroll" role="region" tabindex="0" aria-label="([^"]+)">(<table.*?</table>)</div>',text)
        self.assertEqual(len(regions),text.count('<table'))
        for label,table in regions:
            self.assertIn('<caption>'+label+'</caption>',table)
            self.assertIn('<th scope="col">',table)
        monthly=re.findall(r'<caption>(half|baseline|double) monthly trade totals.*?<tbody>(.*?)</tbody>',text)
        self.assertEqual(len(monthly),12)
        self.assertEqual([len(re.findall('<tr>',body)) for _,body in monthly],[12]*12)
        history=re.findall(r'<caption>Actual epoch losses</caption>.*?<tbody>(.*?)</tbody>',text)
        self.assertEqual([body.count('<tr>') for body in history],[20]*4)
        self.assertIn('<td>1.0000</td>', text)
        self.assertIn('validation_mse is selection loss, not scored-period error',text)

    def test_monthly_html_rows_match_every_fixture_run_and_scenario(self):
        import re
        from html import unescape
        study=study_fixture()
        text=self.render(study).decode()
        sections=re.findall(r'<section><h2>Window ([AB]) / (CNN|MLP)</h2>(.*?)</section>',text)
        self.assertEqual([(window,kind.lower()) for window,kind,_ in sections],
                         [(run['window'],run['model_kind']) for run in study['runs']])
        fields=('month','trade_count','net_points','reference_points','modeled_cost_points')
        for run,(window,kind,section) in zip(study['runs'],sections):
            tables=re.findall(r'<caption>(half|baseline|double) monthly trade totals \(one flat-start window\)</caption>.*?<tbody>(.*?)</tbody>',section)
            self.assertEqual([scenario for scenario,_ in tables],['half','baseline','double'])
            for scenario,body in tables:
                with self.subTest(window=window,model=kind,scenario=scenario):
                    rows=[[unescape(cell) for cell in re.findall(r'<td>(.*?)</td>',row)]
                          for row in re.findall(r'<tr>(.*?)</tr>',body)]
                    expected=[[str(month[field]) for field in fields]
                              for month in run['costs'][scenario]['months']]
                    self.assertEqual(rows,expected)

    def test_escaped_bounded_text_size_guard_and_pure_deterministic_render(self):
        from html import escape
        from unittest.mock import patch
        import socket
        from market_trader import rolling_reporting
        study=study_fixture()
        hostile='</summary><script>alert("x")</script><img src=x onerror=x>&'
        study['runs'][0]['run_id']=hostile
        study['limitations']=[hostile]
        before=copy.deepcopy(study)
        with patch('builtins.open',side_effect=AssertionError('file read')), patch.object(socket,'socket',side_effect=AssertionError('network')):
            text=self.render(study).decode()
        self.assertIn(escape(hostile,quote=True),text)
        self.assertIn('<li>'+escape(hostile,quote=True)+'</li>',text)
        for token in ('<script','<img','<iframe','<link','https://','http://'):
            self.assertNotIn(token,text)
        self.assertEqual(study,before)
        self.assertEqual(text,self.render(study).decode())
        for mutate in (lambda s:s['runs'][0].update(run_id='x'*4097),
                       lambda s:s['runs'][0].update(run_id='\ud800'),
                       lambda s:s.update(limitations=['x']*101),lambda s:s.update(limitations=[False]),
                       lambda s:s.update(limitations='x'),lambda s:s['runs'][0]['training'].update(epoch_history=[{}]*100000)):
            study=study_fixture();mutate(study)
            with self.assertRaises(ValueError): self.render(study)
        with patch.object(rolling_reporting,'_MAX_BYTES',1):
            with self.assertRaisesRegex(ValueError,'8 MiB'): self.render()

    def test_framework_free_in_isolated_interpreter(self):
        import subprocess
        import sys
        from pathlib import Path
        root=Path(__file__).resolve().parents[1]
        code=f'''
import importlib.util
import sys
sys.path[:0]=[{str(root/'src')!r},{str(root)!r}]
from tests.test_rolling_reporting import study_fixture
from market_trader.rolling_reporting import render_rolling_report
assert not any(x.split('.')[0] in ('torch','numpy','pandas') for x in sys.modules)
assert all(importlib.util.find_spec(x) is None for x in ('torch','numpy','pandas'))
print(len(render_rolling_report(study_fixture())))
'''
        result=subprocess.run([sys.executable,'-I','-S','-c',code],capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertGreater(int(result.stdout),0)

    def test_snapshot_dates_sources_counts_and_partition_stamps_are_checked_and_shown(self):
        text=self.render().decode()
        for run in study_fixture()['runs']:
            snapshot=run['cohort']
            for key in ('identity','dataset_id','dataset_artifact_id','training_data_id'):
                self.assertIn(snapshot[key],text)
            for key in ('train_start','selection_start','score_start','score_end'):
                self.assertIn(snapshot['spec'][key],text)
            for partition in snapshot['partitions'].values():
                for key in ('row_digest','first_decision_at','last_decision_at','last_target_available_at'):
                    self.assertIn(partition[key],text)
        for token in ('[inclusive, exclusive)', 'Excluded boundary rows: 3', 'Fit/scalers', 'Checkpoint selection', 'Scored forward period'):
            self.assertIn(token,text)
        mutations=[lambda c:c.update(protocol='old'),lambda c:c['spec'].update(score_start='2024-02-01T00:00:00+00:00'),
            lambda c:c['spec'].update(name='B'),lambda c:c.update(excluded_boundary_rows=True),
            lambda c:c.update(dataset_id=False),lambda c:c.update(dataset_artifact_id='bad'),
            lambda c:c['partitions']['train'].update(row_count=50000),lambda c:c['partitions']['selection'].update(row_count=0),
            lambda c:c['partitions']['score'].update(row_count=True),
            lambda c:c['partitions']['train'].update(first_decision_at='2023-01-01T00:00:00+00:00'),
            lambda c:c['partitions']['score'].update(last_target_available_at='2024-07-01T00:00:00+00:00'),
            lambda c:c['partitions']['selection'].update(last_decision_at='2023-01-01T08:00:00'),
            lambda c:c['partitions']['selection'].update(row_digest='bad'),lambda c:c.pop('partitions')]
        for i,mutate in enumerate(mutations):
            with self.subTest(case=i):
                study=study_fixture();mutate(study['runs'][0]['cohort'])
                with self.assertRaises(ValueError): self.render(study)

    def test_cross_run_sources_and_window_cost_scope_must_be_coherent(self):
        mutations=[lambda s:s['runs'][1]['cohort'].update(identity='sha256:'+'f'*64),
            lambda s:s['runs'][2]['cohort'].update(dataset_artifact_id='sha256:'+'f'*64),
            lambda s:s['runs'][0]['training'].update(first_decision_at='2022-01-01T00:00:00+00:00'),
            lambda s:s['runs'][0]['training'].update(last_target_available_at='2025-01-01T00:00:00+00:00'),
            lambda s:s['runs'][0]['cohort']['source_config'].update(lookback_bars=True),
            lambda s:s['runs'][0]['cohort']['source_config'].update(horizon_bars=3),
            lambda s:s['runs'][0]['cohort']['source_config'].update(validation_start='2023-01-01T00:00:00+00:00'),
            lambda s:s['runs'][0]['costs']['half']['months'].__setitem__(slice(None),list(reversed(s['runs'][0]['costs']['half']['months'])))]
        # Move all points/trades outside A's scored half, keeping totals coherent.
        def outside_scope(study):
            months=study['runs'][0]['costs']['half']['months']
            for field in ('trade_count','net_points','reference_points','modeled_cost_points'):
                months[6][field],months[0][field]=months[0][field],months[6][field]
        mutations.append(outside_scope)
        for i, mutate in enumerate(mutations):
            with self.subTest(case=i):
                study=study_fixture();mutate(study)
                with self.assertRaises(ValueError): self.render(study)
        text=self.render().decode()
        for token in ('CNN: max 20 epochs, patience 5', 'MLP: max 20 epochs, patience 10',
                      'eight m15 bars', 'horizon two', 'long-only fixed quantity one',
                      '0.5 / 1 / 2', 'source integrity', 'actual ledger replay'):
            self.assertIn(token,text)

    def test_chronological_comparison_tables_show_unfavorable_run_without_ranking(self):
        import re
        from html import unescape
        study=study_fixture()
        run=study['runs'][-1]
        run['forecast'].update(mae=.9,rmse=.9)
        for cost in run['costs'].values():
            cost.update(net_points='-999',modeled_cost_points='1000')
            cost['months'][6].update(net_points='-999',modeled_cost_points='1000')
        study['runs'].reverse()
        text=self.render(study).decode()
        def table_rows(caption):
            table=re.search('<caption>'+re.escape(caption)+'</caption>.*?<tbody>(.*?)</tbody>',text)
            self.assertIsNotNone(table)
            return [[unescape(cell) for cell in re.findall(r'<td>(.*?)</td>',row)]
                    for row in re.findall(r'<tr>(.*?)</tr>',table.group(1))]
        forecasts=table_rows('All four runs — forecast comparison (bp)')
        self.assertEqual([row[:2] for row in forecasts],[['A','cnn'],['A','mlp'],['B','cnn'],['B','mlp']])
        self.assertEqual(len(forecasts),4)
        self.assertIn('9000.0',forecasts[-1])
        costs=table_rows('All four runs — simulated trading comparison')
        self.assertEqual(len(costs),12)
        self.assertEqual([row[2] for row in costs],['half','baseline','double']*4)
        self.assertEqual(sum('-999' in row for row in costs),3)
        self.assertNotIn('best run:',text.lower())

    def test_cost_numbers_have_bounded_exponents_even_for_zero(self):
        for value in ('0e9999999999999999','0e-9999999999999999','1e309','1e-309',float('nan'),True):
            with self.subTest(value=value):
                study=study_fixture();study['runs'][0]['costs']['half']['net_points']=value
                with self.assertRaises(ValueError): self.render(study)

    def test_rejects_coherent_zero_costs_with_unbounded_exponents(self):
        study=study_fixture()
        summary=study['runs'][0]['costs']['half']
        summary.update(trade_count=0,win_fraction=None,net_points='0e9999999999999999',reference_points='0e9999999999999999',
                       modeled_cost_points='0e9999999999999999',max_drawdown_points='0',max_drawdown_fraction='0')
        for month in summary['months']:
            month.update(trade_count=0,net_points='0',reference_points='0',modeled_cost_points='0')
        with self.assertRaises(ValueError): self.render(study)

    def test_actual_synthetic_data_owner_snapshots_render_without_dataset_access(self):
        from tests.test_rolling_data import source
        from market_trader.rolling_data import partition_cohort
        snapshots={window:partition_cohort(source(),window).snapshot() for window in ('A','B')}
        study=study_fixture()
        for run in study['runs']:
            run['cohort']=snapshots[run['window']]
            train=run['cohort']['partitions']['train']
            run['training'].update(row_count=train['row_count'],first_decision_at=train['first_decision_at'],
                                  last_target_available_at=train['last_target_available_at'])
            run['forecast']['row_count']=run['cohort']['partitions']['score']['row_count']
        text=self.render(study).decode()
        for snap in snapshots.values():
            self.assertIn(snap['identity'],text)

    def test_empty_trades_extreme_finite_errors_and_decimal_context_are_explicit(self):
        from decimal import localcontext, Inexact
        study=study_fixture()
        for run in study['runs']:
            run['forecast'].update({key:1e308 for key in ('mae','rmse','zero_mae','zero_rmse')})
            for cost in run['costs'].values():
                cost.update(trade_count=0,win_fraction=None,net_points='0',reference_points='0',
                            modeled_cost_points='0',max_drawdown_points='0',max_drawdown_fraction='0')
                for month in cost['months']:
                    month.update(trade_count=0,net_points='0',reference_points='0',modeled_cost_points='0')
        expected=self.render(study)
        self.assertIn('None (no trades)',expected.decode())
        self.assertNotIn('Infinity',expected.decode())
        with localcontext() as ctx:
            ctx.prec=2;ctx.Emax=2;ctx.traps[Inexact]=True
            self.assertEqual(self.render(study),expected)


if __name__ == '__main__':
    unittest.main()
