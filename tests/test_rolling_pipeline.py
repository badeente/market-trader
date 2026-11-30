"""Synthetic-only AP8B orchestration contract tests."""
import pytest


def test_exact_rolling_run_requests():
    from market_trader.rolling_pipeline import run_request
    for window in ('A', 'B'):
        for kind in ('cnn', 'mlp'):
            request = run_request(window, kind)
            assert request == {'protocol': 'ap8b-rolling-development-v1',
                               'window': window, 'model_kind': kind, 'seed': 0,
                               'reserved_test_accessed': False, 'independent_final_test': False}
    for window, kind in [('a', 'cnn'), ('A', 'ridge'), (True, 'cnn'), ('B ', 'mlp')]:
        with pytest.raises(ValueError):
            run_request(window, kind)


def rolling_sources(tmp_path):
    """Four short synthetic complete sessions, never actual market data."""
    from datetime import UTC, datetime, timedelta
    from decimal import Decimal
    from market_trader._dataset_codec import encode
    from market_trader.artifacts import DatasetProvenance
    from market_trader.calendars import SessionCalendar, TradingSession
    from market_trader.domain import Candle
    from market_trader.normalization import NormalizationConfig, normalize_candles
    from market_trader.storage import save_dataset
    from market_trader.training_data import TrainingConfig, build_open_training_data, FEATURE_NAMES, OPEN_TARGET_NAME, OPEN_TRAINING_DATA_FORMAT
    from tests.test_image_dataset import sealed
    starts = [datetime(y, m, d, 7 if m == 7 else 8, tzinfo=UTC)
              for y, m, d in [(2021, 1, 4), (2023, 1, 3), (2024, 1, 3), (2024, 7, 2)]]
    step = timedelta(minutes=15)
    calendar = SessionCalendar('synthetic rolling', datetime(2021, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC),
                               tuple(TradingSession(s, s+34*step) for s in starts))
    bars = tuple(Candle('deuidxeur', step, s+i*step, s+(i+1)*step, s+(i+1)*step,
                       Decimal(100+i), Decimal(104+i), Decimal(98+i), Decimal(101+i), Decimal(1))
                 for s in starts for i in range(34))
    data = normalize_candles(bars, config=NormalizationConfig(calendar)).datasets[0]
    dataset = tmp_path/'development.json'; training = tmp_path/'training.json'
    manifest = save_dataset(dataset, data, provenance=DatasetProvenance('synthetic rolling', ()))
    config = TrainingConfig(8, 2, datetime(2024, 1, 1, tzinfo=UTC), datetime(2025, 1, 1, tzinfo=UTC))
    rows = build_open_training_data(data, config, include_test=False)
    sealed(training, dict(format=OPEN_TRAINING_DATA_FORMAT, dataset_id=data.dataset_id,
           dataset_artifact_id=manifest.artifact_id, instrument=data.instrument,
           interval_microseconds=900000000, config=encode(config), feature_names=list(FEATURE_NAMES),
           target_name=OPEN_TARGET_NAME, splits={k: encode(getattr(rows, k)) for k in ('train', 'validation', 'test')}), 'training_data_id')
    return dataset, training


def test_score_dataset_is_scoped_to_exact_window_without_touching_source(tmp_path):
    from market_trader.rolling_pipeline import score_dataset
    from market_trader.storage import load_dataset
    from market_trader.image_training_data import prepare_image_cohort
    from datetime import UTC, datetime
    dataset, training = rolling_sources(tmp_path)
    source_bytes = dataset.read_bytes()
    source = prepare_image_cohort(dataset, training)
    for window, month in [('A', 1), ('B', 7)]:
        path = tmp_path/(window+'.json')
        manifest = score_dataset(source, window, path)
        scored = load_dataset(path)
        assert scored.manifest == manifest
        assert scored.dataset.config.calendar.coverage_start == datetime(2024, month, 1, tzinfo=UTC)
        assert all((c.open_time.month < 7) == (window == 'A') for c in scored.dataset.candles)
    assert dataset.read_bytes() == source_bytes


def test_forecast_metrics_reject_invalid_points_and_compute_real_errors():
    from market_trader.rolling_pipeline import forecast_metrics
    result = forecast_metrics([{'at': '2024-01-03T10:00:00+00:00', 'predicted': 0.0, 'actual': 0.1},
                               {'at': '2024-01-03T10:15:00+00:00', 'predicted': 0.2, 'actual': 0.1}])
    assert result['row_count'] == 2
    assert result['mae'] == pytest.approx(0.1)
    assert result['rmse'] == pytest.approx(0.1)
    assert result['zero_mae'] == pytest.approx(0.1)
    assert result['zero_rmse'] == pytest.approx(0.1)
    for points in [[], [{'at': '2024-01-03T10:00:00+00:00', 'predicted': True, 'actual': 0.1}],
                   [{'at': '2024-01-03T10:00:00+00:00', 'predicted': float('nan'), 'actual': 0.1}],
                   [{'at': '2025-01-03T10:00:00+00:00', 'predicted': 0.1, 'actual': 0.1}]]:
        with pytest.raises(ValueError):
            forecast_metrics(points)


def untrained_model(cohort, kind, *, cache_dir):
    """Explicit test double: real zero-weight JSON + true train-only scalers.

    No optimizer or market source is used; inference/ledger code is NOT mocked.
    """
    from statistics import fmean, pstdev
    from tests.test_rolling_models import document, cnn_document, seal
    from market_trader.rolling_models import rolling_predictions, _selection_metrics
    from market_trader._dataset_codec import json_bytes
    body = document() if kind == 'mlp' else cnn_document()
    body['cohort'] = cohort.snapshot()
    targets = tuple(float(r.target_return) for r in cohort.train)
    body['model'].update(target_mean=fmean(targets), target_scale=pstdev(targets) or 1.)
    if kind == 'mlp':
        cols = tuple(zip(*(tuple(map(float,r.features)) for r in cohort.train),strict=True))
        body['model'].update(means=[fmean(c) for c in cols],scales=[pstdev(c) or 1. for c in cols])
    body['training'].update({k:cohort.snapshot()['partitions']['train'][k] for k in
        ('row_count','first_decision_at','last_target_available_at')})
    import sys
    body['training']['runtime_versions']['python'] = sys.version.split()[0]
    body['selection']['row_count'] = len(cohort.selection)
    if kind == 'cnn':
        body['training']['inference_parity']['row_count'] = len(cohort.selection)
    cache_dir.mkdir()
    path = cache_dir/'untrained.json'
    path.write_bytes(json_bytes(seal(body)))
    points = rolling_predictions(path,cohort,split='selection')
    body['selection'] = _selection_metrics(points,kind)
    # A repeated, unchanged zero-weight checkpoint: derive BOTH losses from
    # source targets, not the schema-only document's invented decreasing curve.
    # Equal checkpoints exhaust the fixed policy's patience; first minimum wins.
    scale = pstdev(targets) or 1.
    training_mse = fmean(((body['model']['target_mean']-y)/scale)**2 for y in targets)
    selection_mse = fmean(((p['predicted']-p['actual'])/scale)**2 for p in points)
    body['training'].update(epoch_history=[dict(epoch=i,training_mse=training_mse,
        validation_mse=selection_mse) for i in range(1,body['settings']['patience']+2)],
        best_epoch=1,stopping_reason='early_stopping')
    return seal(body)


def registered_rolling(tmp_path, monkeypatch, pairs=(('A','mlp'),)):
    from market_trader import rolling_models as rm
    from market_trader.rolling_pipeline import execute_rolling_fit, run_request
    from market_trader.experiment_registry import register_run
    from market_trader.backtesting import ExecutionProfile
    from decimal import Decimal
    dataset, training = rolling_sources(tmp_path)
    root = tmp_path/'registry'
    profile = ExecutionProfile(spread=Decimal('0.2'),slippage=Decimal('0.1'),commission_rate=Decimal('0.001'))
    monkeypatch.setattr(rm,'fit_rolling_model',untrained_model)
    records = []
    for window,kind in pairs:
        records.append(register_run(root,run_request(window,kind), executor=lambda output,w=window,k=kind:
            execute_rolling_fit(dataset,training,window=w,model_kind=k,output=output,base_profile=profile)))
    return root,records,dataset,training,profile


def test_execute_and_verify_real_json_inference_and_shared_ledgers(tmp_path,monkeypatch):
    from market_trader import rolling_pipeline as rp
    assert hasattr(rp,'execute_rolling_fit'), 'rolling execution API missing'
    assert hasattr(rp,'verify_rolling_run'), 'rolling verification API missing'
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch)
    record = records[0]
    assert record['status'] == 'completed'
    entry = rp.verify_rolling_run(root,record['run_id'],dataset_path=dataset,training_path=training,base_profile=profile)
    assert entry['window'] == 'A' and entry['model_kind'] == 'mlp'
    assert entry['forecast']['row_count'] == entry['cohort']['partitions']['score']['row_count']
    assert set(entry['costs']) == {'half','baseline','double'}
    assert entry['training']['runtime_versions']['torch'] == 'synthetic'


def test_four_unique_verified_runs_publish_private_study_and_report(tmp_path,monkeypatch):
    from market_trader import rolling_pipeline as rp
    assert hasattr(rp,'build_rolling_study'), 'rolling study API missing'
    from market_trader.rolling_reporting import render_rolling_report
    import json, stat
    pairs = tuple((w,k) for w in ('A','B') for k in ('cnn','mlp'))
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch,pairs)
    ids = [r['run_id'] for r in records]
    study = rp.build_rolling_study(root,ids,tmp_path/'study',dataset_path=dataset,training_path=training,base_profile=profile)
    assert {(r['window'],r['model_kind']) for r in study['runs']} == set(pairs)
    assert study['new_fit_count'] == 4 and study['status'] == 'complete'
    assert study['reserved_test_accessed'] is False
    assert study['independent_final_test'] is False
    assert json.loads((tmp_path/'study'/'study.json').read_bytes()) == study
    assert (tmp_path/'study'/'report.html').read_bytes() == render_rolling_report(study)
    from hashlib import sha256
    manifest = read_json(tmp_path/'study'/'manifest.json')
    assert manifest == {'format':'market-trader.ap8b-study-manifest.v1','status':'complete',
        'artifacts':{name:'sha256:'+sha256((tmp_path/'study'/name).read_bytes()).hexdigest()
                     for name in ('study.json','report.html')}}
    assert stat.S_IMODE((tmp_path/'study').stat().st_mode) == 0o700
    with pytest.raises(FileExistsError):
        rp.build_rolling_study(root,ids,tmp_path/'study',dataset_path=dataset,training_path=training,base_profile=profile)
    for bad in [ids[:3],ids[:3]+ids[:1]]:
        with pytest.raises(ValueError):
            rp.build_rolling_study(root,bad,tmp_path/'bad',dataset_path=dataset,training_path=training,base_profile=profile)
    assert not (tmp_path/'bad').exists()
    # Fresh isolated installed/editable-core process: no pytest import
    # tricks, no source sys.path injection, and numerical imports forbidden.
    import subprocess, sys
    child = '''
import builtins, json, sys
original = builtins.__import__
def guarded(name,*args,**kwargs):
    if name.split('.')[0] in ('torch','numpy'):
        raise AssertionError('forbidden inference backend')
    return original(name,*args,**kwargs)
builtins.__import__ = guarded
from decimal import Decimal
from market_trader.backtesting import ExecutionProfile
from market_trader.rolling_pipeline import verify_rolling_run
from pathlib import Path
profile = ExecutionProfile(**{k:v if type(v) is bool else Decimal(v)
                             for k,v in json.loads(sys.argv[5]).items()})
entry = verify_rolling_run(Path(sys.argv[1]),sys.argv[2],dataset_path=Path(sys.argv[3]),
                           training_path=Path(sys.argv[4]),base_profile=profile)
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
print(json.dumps(entry))
'''
    from market_trader._dataset_codec import encode, json_bytes
    from dataclasses import asdict
    result = subprocess.run([sys.executable,'-I','-c',child,str(root),ids[0],str(dataset),str(training),
        json_bytes(asdict(profile),default=encode).decode()],capture_output=True,text=True,timeout=60,check=True)
    assert json.loads(result.stdout) == study['runs'][0]


def read_json(path):
    import json
    return json.loads(path.read_bytes())


def put_json(path,value):
    from market_trader._dataset_codec import json_bytes
    path.write_bytes(json_bytes(value))


def reseal_run(root,run_id):
    """Coherently update ALL hashes and registry projection, not a checksum test."""
    from hashlib import sha256
    from market_trader.experiment_registry import _selected_summary
    run = root/run_id; art = run/'artifacts'
    digest = lambda path:'sha256:'+sha256(path.read_bytes()).hexdigest()
    manifest = read_json(art/'manifest.json')
    manifest['artifacts'] = {name:digest(art/name) for name in manifest['artifacts']}
    put_json(art/'manifest.json',manifest)
    record = read_json(run/'run.json')
    record['config_sha256'] = digest(run/'config.json')
    record['manifest_sha256'] = digest(art/'manifest.json')
    record['summary'] = _selected_summary(read_json(art/'summary.json'))
    put_json(run/'run.json',record)
    from market_trader.experiment_registry import read_run
    assert read_run(root,run_id)['status'] == 'completed'


def rebuild_claims(root,run_id,profile):
    """Reseal model ID, selection/score claims and all three shared-engine ledgers.

    This deliberately trusts modified predictions for adversarial setup. The
    production verifier must independently reconstruct instead of trusting this.
    """
    from tests.test_rolling_models import seal
    from market_trader.rolling_models import _selection_metrics
    from market_trader.rolling_pipeline import forecast_metrics
    from market_trader.robustness_analysis import cost_backtests
    from datetime import datetime
    art = root/run_id/'artifacts'
    model = read_json(art/'model.json')
    selected = read_json(art/'selection-predictions.json')
    scored = read_json(art/'score-predictions.json')
    model['selection'] = _selection_metrics(selected,model['model_kind'])
    model = seal(model); put_json(art/'model.json',model)
    summary = read_json(art/'summary.json')
    summary['selection_forecast'] = model['selection']
    summary['model_report_id'] = model['report_id']
    summary['training'] = model['training']
    summary['forecast'] = summary['validation_forecast'] = forecast_metrics(scored)
    costs = {}
    for scenario,ledger,cost in cost_backtests(art/'score-dataset.json',scored,
            expected_decisions=tuple(datetime.fromisoformat(p['at']) for p in scored),
            model_report_id=model['report_id'],base_profile=profile):
        put_json(art/f'cost-{scenario}-backtest.json',ledger); costs[scenario] = cost
    summary['costs'] = costs; summary['trading'] = {model['model_kind']:costs['baseline']}
    from market_trader.storage import load_dataset
    data = load_dataset(art/'score-dataset.json')
    summary['validation_dataset_id'] = data.manifest.dataset_id
    summary['score_dataset_artifact_id'] = data.manifest.artifact_id
    for key in ('model_report_id','training','forecast','costs','cohort'):
        summary['study_entry'][key] = summary[key]
    put_json(art/'summary.json',summary)
    reseal_run(root,run_id)


@pytest.mark.parametrize('window,kind',[(w,k) for w in ('A','B') for k in ('cnn','mlp')])
def test_resealed_scaled_history_requires_selected_checkpoint_loss(tmp_path,monkeypatch,window,kind):
    from market_trader.rolling_pipeline import verify_rolling_run
    from market_trader.rolling_models import load_rolling_model
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch,((window,kind),))
    run_id = records[0]['run_id']; art = root/run_id/'artifacts'
    # Establish that the source-consistent unchanged-checkpoint trajectory passes.
    verify_rolling_run(root,run_id,dataset_path=dataset,training_path=training,base_profile=profile)
    model = read_json(art/'model.json')
    for epoch in model['training']['epoch_history']:
        for field in ('training_mse','validation_mse'):
            epoch[field] *= 1000
    put_json(art/'model.json',model)
    # Preserve stopping/minimum semantics; update model ID, summary, all ledgers,
    # manifest and registry so only the history/checkpoint binding is false.
    rebuild_claims(root,run_id,profile)
    assert load_rolling_model(art/'model.json').model_kind == kind
    with pytest.raises(ValueError,match='selected checkpoint.*history'):
        verify_rolling_run(root,run_id,dataset_path=dataset,training_path=training,base_profile=profile)


@pytest.mark.parametrize('split',['selection','score'])
def test_coherently_resealed_forecasts_metrics_model_and_ledgers_rejected(tmp_path,monkeypatch,split):
    from market_trader.rolling_pipeline import verify_rolling_run
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch)
    run_id = records[0]['run_id']; art = root/run_id/'artifacts'
    points = read_json(art/f'{split}-predictions.json')
    points[0]['predicted'] += 0.125
    put_json(art/f'{split}-predictions.json',points)
    rebuild_claims(root,run_id,profile)
    with pytest.raises(ValueError,match=split+' predictions'):
        verify_rolling_run(root,run_id,dataset_path=dataset,training_path=training,base_profile=profile)


def test_resealed_train_scaler_predictions_and_ledgers_rejected(tmp_path,monkeypatch):
    from tests.test_rolling_models import seal
    from market_trader.rolling_pipeline import verify_rolling_run
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch)
    run_id = records[0]['run_id']; art = root/run_id/'artifacts'
    model = read_json(art/'model.json'); model['model']['target_mean'] += 0.1
    put_json(art/'model.json',seal(model))
    for split in ('selection','score'):
        points = read_json(art/f'{split}-predictions.json')
        for p in points:
            p['predicted'] += 0.1
        put_json(art/f'{split}-predictions.json',points)
    rebuild_claims(root,run_id,profile)
    with pytest.raises(ValueError,match='train-only'):
        verify_rolling_run(root,run_id,dataset_path=dataset,training_path=training,base_profile=profile)


@pytest.mark.parametrize('scenario',['half','baseline','double'])
def test_resealed_full_ledger_semantics_not_only_trading_totals(tmp_path,monkeypatch,scenario):
    from market_trader.rolling_pipeline import verify_rolling_run
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch)
    run_id = records[0]['run_id']; art = root/run_id/'artifacts'
    path = art/f'cost-{scenario}-backtest.json'
    ledger = read_json(path)
    # Terminal state does not enter the trade totals shown by the report.
    ledger['unfilled_order'] = {'coherently_resealed':'fabricated terminal order'}
    put_json(path,ledger); reseal_run(root,run_id)
    with pytest.raises(ValueError,match='independent replay'):
        verify_rolling_run(root,run_id,dataset_path=dataset,training_path=training,base_profile=profile)


def test_valid_resealed_scoped_dataset_and_replayed_ledgers_still_require_source(tmp_path,monkeypatch):
    from dataclasses import replace
    from decimal import Decimal
    from market_trader.storage import load_dataset, save_dataset
    from market_trader.normalization import normalize_candles
    from market_trader.rolling_pipeline import verify_rolling_run
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch)
    run_id = records[0]['run_id']; art = root/run_id/'artifacts'
    path = art/'score-dataset.json'; stored = load_dataset(path)
    candles = stored.dataset.candles
    changed = (replace(candles[0],volume=candles[0].volume+Decimal(1)),*candles[1:])
    data = normalize_candles(changed,config=stored.dataset.config).datasets[0]
    path.unlink(); save_dataset(path,data,provenance=stored.manifest.provenance)
    rebuild_claims(root,run_id,profile)
    with pytest.raises(ValueError,match='source reconstruction'):
        verify_rolling_run(root,run_id,dataset_path=dataset,training_path=training,base_profile=profile)


@pytest.mark.parametrize('corruption',['symlink','fifo','oversize','directory','unexpected'])
def test_bound_regular_inventory_checked_before_generic_registry_read(tmp_path,monkeypatch,corruption):
    import os
    from market_trader import experiment_registry as registry
    from market_trader.rolling_pipeline import verify_rolling_run
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch)
    run_id = records[0]['run_id']; art = root/run_id/'artifacts'
    path = art/'score-predictions.json'
    if corruption == 'unexpected':
        (art/'foreign.json').write_text('{}')
    else:
        path.unlink()
        if corruption == 'symlink':
            path.symlink_to(training)
        elif corruption == 'fifo':
            os.mkfifo(path)
        elif corruption == 'directory':
            path.mkdir()
        else:
            with path.open('wb') as stream:
                stream.truncate(16*1024*1024+1)
    def forbidden(*args,**kwargs):
        raise AssertionError('generic read_run reached before bounded preflight')
    monkeypatch.setattr(registry,'read_run',forbidden)
    with pytest.raises(ValueError):
        verify_rolling_run(root,run_id,dataset_path=dataset,training_path=training,base_profile=profile)


def test_exact_config_cannot_be_reinterpreted_even_after_registry_reseal(tmp_path,monkeypatch):
    from market_trader.rolling_pipeline import verify_rolling_run
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch)
    run_id = records[0]['run_id']; path = root/run_id/'config.json'
    cfg = read_json(path); cfg['seed'] = False; put_json(path,cfg)
    reseal_run(root,run_id)
    with pytest.raises(ValueError,match='fixed request'):
        verify_rolling_run(root,run_id,dataset_path=dataset,training_path=training,base_profile=profile)


def test_study_does_not_render_until_all_four_runs_pass_semantic_acceptance(tmp_path,monkeypatch):
    from market_trader.rolling_pipeline import build_rolling_study
    from market_trader import rolling_reporting
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch,
        tuple((w,k) for w in ('A','B') for k in ('cnn','mlp')))
    ids = [r['run_id'] for r in records]
    art = root/ids[-1]/'artifacts'
    ledger = read_json(art/'cost-double-backtest.json')
    ledger['position'] = {'invented':'unreported terminal position'}
    put_json(art/'cost-double-backtest.json',ledger); reseal_run(root,ids[-1])
    def forbidden(*args,**kwargs):
        raise AssertionError('report accepted before model/ledger verification')
    monkeypatch.setattr(rolling_reporting,'render_rolling_report',forbidden)
    with pytest.raises(ValueError,match='independent replay'):
        build_rolling_study(root,ids,tmp_path/'study',dataset_path=dataset,training_path=training,base_profile=profile)
    assert not (tmp_path/'study').exists()


@pytest.mark.parametrize('unsafe',['registry','ancestor','source','symlink','traversal','foreign','public'])
def test_study_output_safety_before_any_verification_or_cleanup(tmp_path,monkeypatch,unsafe):
    from market_trader import rolling_pipeline as rp
    root = tmp_path/'registry'; root.mkdir(mode=0o700)
    dataset = tmp_path/'source.json'; dataset.write_text('sensitive source sentinel')
    training = tmp_path/'train.json'; training.write_text('training sentinel')
    parent = tmp_path/'private'; parent.mkdir(mode=0o700)
    if unsafe == 'registry':
        output = root/'study'
    elif unsafe == 'ancestor':
        output = tmp_path
    elif unsafe == 'source':
        output = dataset
    elif unsafe == 'symlink':
        link = tmp_path/'link'; link.symlink_to(parent,target_is_directory=True)
        output = link/'study'
    elif unsafe == 'traversal':
        output = parent/'..'/'study'
    elif unsafe == 'foreign':
        output = parent/'study'; output.mkdir(); (output/'foreign').write_text('do not delete')
    else:
        parent.chmod(0o755); output = parent/'study'
    def forbidden(*args,**kwargs):
        raise AssertionError('unsafe output reached verification')
    monkeypatch.setattr(rp,'verify_rolling_run',forbidden)
    from market_trader.backtesting import ExecutionProfile
    with pytest.raises((ValueError,OSError)):
        rp.build_rolling_study(root,['run-'+str(i)*32 for i in range(4)],output,
            dataset_path=dataset,training_path=training,base_profile=ExecutionProfile())
    assert dataset.read_text() == 'sensitive source sentinel'
    assert training.read_text() == 'training sentinel'
    if unsafe == 'foreign':
        assert (output/'foreign').read_text() == 'do not delete'


def test_producing_runtime_may_differ_but_numerics_still_match_exactly(tmp_path,monkeypatch):
    from tests.test_rolling_models import seal
    from market_trader.rolling_pipeline import verify_rolling_run
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch)
    run_id = records[0]['run_id']; art = root/run_id/'artifacts'
    model = read_json(art/'model.json')
    model['training']['runtime_versions']['python'] = '3.11.99'
    put_json(art/'model.json',seal(model))
    rebuild_claims(root,run_id,profile)
    summary = read_json(art/'summary.json')
    summary['runtime']['python'] = '3.11.99'
    summary['runtime']['market_trader'] = '0.0.synthetic-producer'
    summary['comparison_signature']['runtime'] = summary['runtime']
    put_json(art/'summary.json',summary)
    manifest = read_json(art/'manifest.json'); manifest['runtime'] = summary['runtime']
    put_json(art/'manifest.json',manifest)
    for scenario in ('half','baseline','double'):
        path = art/f'cost-{scenario}-backtest.json'; ledger = read_json(path)
        ledger['runtime'].update(python='3.11.99',market_trader='0.0.synthetic-producer')
        put_json(path,ledger)
    reseal_run(root,run_id)
    assert verify_rolling_run(root,run_id,dataset_path=dataset,training_path=training,base_profile=profile)['run_id'] == run_id


@pytest.mark.parametrize('window,kind',[(w,k) for w in ('A','B') for k in ('cnn','mlp')])
def test_execute_refuses_selected_checkpoint_history_mismatch_before_publish(tmp_path,monkeypatch,window,kind):
    from market_trader import rolling_models as rm
    from market_trader.rolling_pipeline import execute_rolling_fit
    from market_trader.backtesting import ExecutionProfile
    from tests.test_rolling_models import seal
    dataset,training = rolling_sources(tmp_path)
    def invalid(cohort,kind,*,cache_dir):
        body = untrained_model(cohort,kind,cache_dir=cache_dir)
        for epoch in body['training']['epoch_history']:
            for field in ('training_mse','validation_mse'):
                epoch[field] *= 1000
        return seal(body)
    monkeypatch.setattr(rm,'fit_rolling_model',invalid)
    with pytest.raises(ValueError,match='selected checkpoint.*history'):
        execute_rolling_fit(dataset,training,window=window,model_kind=kind,
            output=tmp_path/'artifacts',base_profile=ExecutionProfile())
    assert not (tmp_path/'artifacts').exists()


def test_fit_refuses_incoherent_producing_runtime_before_registry_completion(tmp_path,monkeypatch):
    from market_trader import rolling_models as rm
    from market_trader.rolling_pipeline import execute_rolling_fit
    from market_trader.backtesting import ExecutionProfile
    from tests.test_rolling_models import seal
    dataset,training = rolling_sources(tmp_path)
    def invalid(cohort,kind,*,cache_dir):
        body = untrained_model(cohort,kind,cache_dir=cache_dir)
        body['training']['runtime_versions']['python'] = 'not-the-producer'
        return seal(body)
    monkeypatch.setattr(rm,'fit_rolling_model',invalid)
    with pytest.raises(ValueError,match='runtime'):
        execute_rolling_fit(dataset,training,window='A',model_kind='mlp',
            output=tmp_path/'artifacts',base_profile=ExecutionProfile())
    assert not (tmp_path/'artifacts').exists()


def test_registry_record_seed_cannot_disagree_with_exact_seed0_request(tmp_path,monkeypatch):
    from market_trader.rolling_pipeline import verify_rolling_run
    root,records,dataset,training,profile = registered_rolling(tmp_path,monkeypatch)
    run_id = records[0]['run_id']; path = root/run_id/'run.json'
    record = read_json(path); record['seed'] = False; put_json(path,record)
    with pytest.raises(ValueError,match='seed'):
        verify_rolling_run(root,run_id,dataset_path=dataset,training_path=training,base_profile=profile)
