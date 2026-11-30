"""Additive AP8B rolling research orchestration; never reads reserved 2025."""
PROTOCOL = 'ap8b-rolling-development-v1'


def run_request(window, model_kind):
    if type(window) is not str or window not in ('A', 'B') or type(model_kind) is not str or model_kind not in ('cnn', 'mlp'):
        raise ValueError('AP8B requires exact A/B window and cnn/mlp model kind')
    return {'protocol': PROTOCOL, 'window': window, 'model_kind': model_kind,
            'seed': 0, 'reserved_test_accessed': False, 'independent_final_test': False}


def score_dataset(source, window, path):
    """New immutable score-only data artifact; flat-start window, never 2025."""
    from datetime import UTC, datetime
    from market_trader.artifacts import DatasetProvenance
    from market_trader.dukascopy_import import slice_session_dataset
    from market_trader.storage import save_dataset
    run_request(window, 'cnn')
    start = datetime(2024, 1 if window == 'A' else 7, 1, tzinfo=UTC)
    end = datetime(2024, 7, 1, tzinfo=UTC) if window == 'A' else datetime(2025, 1, 1, tzinfo=UTC)
    data = slice_session_dataset(source.data, start, end)
    if any(c.available_at >= end or c.open_time.year != 2024 for c in data.candles):
        raise ValueError('score dataset reaches outside the approved period')
    origin = DatasetProvenance('AP8B score-only window '+window, (), (source.data.dataset_id,))
    return save_dataset(path, data, provenance=origin)


def forecast_metrics(points):
    from market_trader.robustness_analysis import _validated_points
    from market_trader.baseline import _error_metrics
    rows = _validated_points(points)
    error = _error_metrics(tuple(p-y for _, p, y in rows))
    zero = _error_metrics(tuple(y for _, _, y in rows))
    return {'row_count': len(rows), **error, 'zero_mae': zero['mae'], 'zero_rmse': zero['rmse']}


# The current private owner must not replace files concurrently. Every external
# read is bounded and no-follow BEFORE invoking legacy unbounded readers.
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
import json
import os
import re
import stat
from tempfile import TemporaryDirectory
from market_trader._dataset_codec import json_bytes, encode
from market_trader.robustness_pipeline import _fit_json


_MIB = 1024 * 1024
_LIMITS = {
    'model.json': 2*_MIB, 'selection-predictions.json': 16*_MIB,
    'score-predictions.json': 16*_MIB, 'score-dataset.json': 128*_MIB,
    'summary.json': 8*_MIB, 'source-inputs.json': 2*_MIB,
    'manifest.json': _MIB,
    **{f'cost-{s}-backtest.json': 128*_MIB for s in ('half','baseline','double')},
}


def _plain(value):
    return json.loads(json_bytes(value, default=encode))


def _digest(raw):
    return 'sha256:' + sha256(raw).hexdigest()


def _equal(left, right, message):
    if json_bytes(left, default=encode) != json_bytes(right, default=encode):
        raise ValueError(message)


def _selected_checkpoint_history(model, cohort, selection):
    """Bind restored JSON predictions to the actual minimum's standardized MSE.

    For r=(p-y)/s and export error d=(p_json-p_native)/s, the loss
    perturbation is mean(2*r*d+d*d). CNN raw prediction parity bounds
    |p_json-p_native| by 1e-14+1e-13*|p_native|; target unscaling,
    restandardization and float64 reductions add rounding. We allow only a
    fixed abs=1e-10 / rel=1e-9 loss budget, not the raw prediction tolerance
    (which has different units). This conservative acceptance budget is NOT a
    universal conditioning guarantee: tiny train scales can amplify export
    error beyond it and must fail closed. Neither producer-declared parity
    error nor this budget relaxes forecast/summary/ledger equality.
    """
    from math import isclose, isfinite
    from statistics import fmean, pstdev
    scale = pstdev(float(row.target_return) for row in cohort.train) or 1.
    try:
        loss = fmean(((point['predicted']-float(row.target_return))/scale)**2
                     for point,row in zip(selection,cohort.selection,strict=True))
    except (OverflowError, ArithmeticError) as exc:
        raise ValueError('selected checkpoint loss cannot be bound to history') from exc
    training = model['training']
    declared = training['epoch_history'][training['best_epoch']-1]['validation_mse']
    if not isfinite(loss) or not isclose(loss,declared,abs_tol=1e-10,rel_tol=1e-9):
        raise ValueError('selected checkpoint loss differs from history validation_mse')


def _raw(path, limit):
    from market_trader.image_dataset import _directory, _read_at
    path = Path(path)
    with _directory(path.parent) as fd:
        info = path.lstat()
        if info.st_uid != os.getuid():
            raise ValueError('artifact must be owned by current user')
        return _read_at(fd, path.name, limit=limit)


def _write(path, value):
    with path.open('xb') as stream:
        stream.write(json_bytes(value, default=encode))


def _sources(dataset_path, training_path, base_profile):
    from market_trader.backtesting import ExecutionProfile
    from market_trader.robustness_analysis import _validate_inputs
    if type(base_profile) is not ExecutionProfile:
        raise ValueError('exact source ExecutionProfile required')
    # Use the shared execution-policy validation, including long-only flat start.
    from datetime import datetime, UTC
    stamp = datetime(2024,1,3,10,tzinfo=UTC)
    _validate_inputs([(stamp,0.,0.)], (stamp,), 'sha256:'+'0'*64, base_profile)
    files = {}
    for key, path in [('dataset',dataset_path), ('training',training_path)]:
        path = Path(path)
        raw = _raw(path,128*_MIB)
        files[key] = {'path':str(path.absolute()),'sha256':_digest(raw)}
    return _plain({'protocol':PROTOCOL, 'inputs':files, 'execution':asdict(base_profile)})


def _output(path, forbidden):
    from market_trader.image_dataset import _directory, _private
    path = Path(path).absolute()
    # Reject traversal even if Path.resolve would make it appear harmless.
    with _directory(path.parent) as fd:
        _private(fd, output_parent=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(str(path))
    for item in forbidden:
        item = Path(item).absolute()
        if path == item or item in path.parents or path in item.parents:
            raise ValueError('output must be outside registry and source inputs')
    return path


def _publish(holder, output):
    from market_trader.image_dataset import _directory, _private, _publish_directory
    with _directory(output.parent) as parent, _directory(holder) as container, _directory(holder/'bundle') as stage:
        _private(parent, output_parent=True)
        _private(stage)
        _publish_directory(holder,output,parent_fd=parent,stage_fd=stage,container_fd=container)


def _manifest(stage, runtime):
    files = {name:_digest(_raw(stage/name,limit)) for name,limit in _LIMITS.items() if name != 'manifest.json'}
    return {'format':'market-trader.ap2-manifest.v1','status':'complete',
            'test_metrics_computed':False,'runtime':runtime,'artifacts':files}


def _entry(window, kind, run_id, model, cohort, points, costs):
    return {'window':window,'model_kind':kind,'run_id':run_id,
            'model_report_id':model['report_id'],'cohort':cohort.snapshot(),
            'training':model['training'],'forecast':forecast_metrics(points),'costs':costs}


def _summary(request, entry, sources, runtime, score_manifest, selection):
    kind = request['model_kind']
    return _plain({'format':'market-trader.ap8b-run.v1',**request,**entry,
        'test_metrics_computed':False,'runtime':runtime,
        'training_rows':entry['cohort']['partitions']['train']['row_count'],
        # Registry compatibility: validation here is the scored forward cohort;
        # checkpoint-selection diagnostics are separately and explicitly named.
        'validation_rows':entry['forecast']['row_count'],
        'training_data_id':entry['cohort']['training_data_id'],
        'validation_dataset_id':score_manifest.dataset_id,
        'score_dataset_artifact_id':score_manifest.artifact_id,
        'selection_forecast':selection,'validation_forecast':entry['forecast'],
        'trading':{kind:entry['costs']['baseline']},'source_inputs':sources,
        'comparison_signature':{'protocol':PROTOCOL,'window':request['window'],
            'cohort_id':entry['cohort']['identity'],'execution':sources['execution'],
            'model_kind':kind,'runtime':runtime},'study_entry':entry})


def execute_rolling_fit(dataset_path, training_path, *, window, model_kind, output, base_profile):
    """One explicit fit; durable allocation/resource ownership is caller-owned."""
    from market_trader.rolling_data import prepare_rolling_cohort
    from market_trader.rolling_models import fit_rolling_model, load_rolling_model, rolling_predictions, verify_rolling_scalers, _selection_metrics
    from market_trader.robustness_analysis import cost_backtests
    from market_trader.reference_pipeline import _runtime, _source_id
    request = run_request(window,model_kind)
    sources = _sources(dataset_path,training_path,base_profile)
    cohort = prepare_rolling_cohort(dataset_path,training_path,window)
    output = _output(output,(dataset_path,training_path))
    runtime = _runtime()
    with TemporaryDirectory(prefix='.ap8b-fit-',dir=output.parent) as directory:
        holder = Path(directory); stage = holder/'bundle'; stage.mkdir(mode=0o700)
        model = fit_rolling_model(cohort,model_kind,cache_dir=holder/'fit-cache')
        _write(stage/'model.json',model)
        saved = load_rolling_model(stage/'model.json')
        verify_rolling_scalers(saved,cohort)
        _runtime_binding(runtime,model)
        if saved.model_kind != model_kind:
            raise ValueError('model kind differs from rolling request')
        selection = rolling_predictions(stage/'model.json',cohort,split='selection')
        _selected_checkpoint_history(model,cohort,selection)
        _equal(model['selection'],_selection_metrics(selection,model_kind),'selection metrics differ from reconstructed model')
        points = rolling_predictions(stage/'model.json',cohort)
        _write(stage/'selection-predictions.json',selection)
        _write(stage/'score-predictions.json',points)
        score_manifest = score_dataset(cohort.source,window,stage/'score-dataset.json')
        costs = {}
        for scenario,ledger,cost in cost_backtests(stage/'score-dataset.json',points,
                expected_decisions=tuple(r.decision_at for r in cohort.score),
                model_report_id=saved.report_id,base_profile=base_profile):
            _write(stage/f'cost-{scenario}-backtest.json',ledger); costs[scenario] = cost
        entry = _entry(window,model_kind,output.parent.name,model,cohort,points,costs)
        summary = _summary(request,entry,sources,runtime,score_manifest,_selection_metrics(selection,model_kind))
        _write(stage/'summary.json',summary); _write(stage/'source-inputs.json',sources)
        _equal(sources,_sources(dataset_path,training_path,base_profile),'source inputs changed during fit')
        if _source_id() != runtime['code_id']:
            raise ValueError('implementation changed during fit')
        _write(stage/'manifest.json',_manifest(stage,runtime))
        _publish(holder,output)
    return summary


def _inventory(registry, run_id):
    from market_trader.image_dataset import _directory, _private
    if type(run_id) is not str or re.fullmatch(r'run-[0-9a-f]{32}',run_id) is None:
        raise ValueError('invalid rolling run identifier')
    registry = Path(registry); run = registry/run_id; art = run/'artifacts'
    for path in (registry,run,art):
        with _directory(path) as fd:
            _private(fd)
    cfg = _fit_json(run/'config.json',_MIB)
    _raw(run/'run.json',_MIB)
    _equal(cfg,run_request(cfg.get('window'),cfg.get('model_kind')),'rolling configuration differs from fixed request')
    if set(p.name for p in art.iterdir()) != set(_LIMITS):
        raise ValueError('unexpected rolling artifact inventory')
    # lstat all entries first, before reading even the manifest.
    for name,limit in _LIMITS.items():
        info = (art/name).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid() or info.st_size > limit:
            raise ValueError('rolling artifact must be bounded current-owner regular file')
    manifest = _fit_json(art/'manifest.json',_MIB)
    if set(manifest.get('artifacts',{})) != set(_LIMITS)-{'manifest.json'}:
        raise ValueError('rolling manifest inventory mismatch')
    return cfg,art,manifest


def _runtime_binding(runtime, model):
    from market_trader.reference_pipeline import _runtime
    template = _runtime()
    if (type(runtime) is not dict or set(runtime) != set(template)
            or any(type(runtime.get(k)) is not str or not 0 < len(runtime[k]) <= 128 for k in ('python','market_trader','code_id'))
            or re.fullmatch(r'sha256:[0-9a-f]{64}',runtime['code_id']) is None
            or (runtime['git_head'] is not None and (type(runtime['git_head']) is not str or re.fullmatch(r'[0-9a-f]{40}',runtime['git_head']) is None))
            or (runtime['git_dirty'] is not None and type(runtime['git_dirty']) is not bool)
            or runtime['python'] != model['training']['runtime_versions']['python']):
        raise ValueError('rolling runtime binding mismatch')


def verify_rolling_run(registry, run_id, *, dataset_path, training_path, base_profile):
    """Accept only source-rebuilt forecasts, metrics and full shared-engine ledgers.

    Runtime metadata is checked against its declared producing runtime, not the
    installed verifier runtime. No numeric or semantic ledger fields are ignored.
    """
    from market_trader.experiment_registry import read_run, load_config_snapshot
    from market_trader.rolling_data import prepare_rolling_cohort
    from market_trader.rolling_models import load_rolling_model, rolling_predictions, verify_rolling_scalers, _selection_metrics
    from market_trader.robustness_analysis import cost_backtests
    cfg,art,manifest = _inventory(registry,run_id)  # BEFORE generic read_run
    manifest_id = _digest(_raw(art/'manifest.json',_MIB))
    record = read_run(Path(registry),run_id)
    if record['status'] != 'completed':
        raise ValueError('rolling run must be completed')
    if type(record.get('seed')) is not int or record['seed'] != 0:
        raise ValueError('rolling registry record must bind seed 0')
    _equal(cfg,load_config_snapshot(Path(registry),run_id),'rolling configuration changed')
    sources = _sources(dataset_path,training_path,base_profile)
    _equal(_fit_json(art/'source-inputs.json',2*_MIB),sources,'source inputs mismatch')
    cohort = prepare_rolling_cohort(dataset_path,training_path,cfg['window'])
    model = _fit_json(art/'model.json',2*_MIB); saved = load_rolling_model(art/'model.json')
    verify_rolling_scalers(saved,cohort)
    if saved.model_kind != cfg['model_kind']:
        raise ValueError('model/request kind mismatch')
    summary = _fit_json(art/'summary.json')
    runtime = summary['runtime']; _runtime_binding(runtime,model)
    _equal(manifest,_manifest(art,runtime),'rolling manifest/runtime mismatch')
    selection = rolling_predictions(art/'model.json',cohort,split='selection')
    _selected_checkpoint_history(model,cohort,selection)
    points = rolling_predictions(art/'model.json',cohort)
    _equal(_fit_json(art/'selection-predictions.json',16*_MIB),selection,'selection predictions differ from saved model')
    _equal(model['selection'],_selection_metrics(selection,cfg['model_kind']),'model selection metrics mismatch')
    _equal(_fit_json(art/'score-predictions.json',16*_MIB),points,'score predictions differ from saved model')
    # Recreate the entire score artifact from the verified original, including
    # calendar, candles, provenance and manifest; saved claimed IDs are insufficient.
    with TemporaryDirectory(prefix='.ap8b-verify-') as directory:
        expected = Path(directory)/'score.json'
        score_manifest = score_dataset(cohort.source,cfg['window'],expected)
        _equal(_fit_json(art/'score-dataset.json',128*_MIB),_fit_json(expected,128*_MIB),'score dataset differs from source reconstruction')
        costs = {}
        for scenario,replay,cost in cost_backtests(expected,points,
                expected_decisions=tuple(r.decision_at for r in cohort.score),
                model_report_id=saved.report_id,base_profile=base_profile):
            ledger = _fit_json(art/f'cost-{scenario}-backtest.json',128*_MIB)
            declared_runtime = {k:runtime[k] for k in ('python','market_trader')}
            declared_runtime['execution'] = 'existing run_backtest; frozen forecasts; no fitting'
            _equal(ledger.get('runtime'),declared_runtime,'cost ledger runtime mismatch')
            _equal({k:v for k,v in ledger.items() if k != 'runtime'},
                   {k:v for k,v in replay.items() if k != 'runtime'},'cost ledger differs from independent replay')
            costs[scenario] = cost
    entry = _entry(cfg['window'],cfg['model_kind'],run_id,model,cohort,points,costs)
    canonical = _summary(cfg,entry,sources,runtime,score_manifest,_selection_metrics(selection,cfg['model_kind']))
    _equal(summary,canonical,'rolling summary differs from verified projection')
    _equal(sources,_sources(dataset_path,training_path,base_profile),'source inputs changed during verification')
    _inventory(registry,run_id)
    if _digest(_raw(art/'manifest.json',_MIB)) != manifest_id or read_run(Path(registry),run_id)['manifest_sha256'] != manifest_id:
        raise ValueError('rolling manifest changed during verification')
    return entry


def build_rolling_study(registry, run_ids, output, *, dataset_path, training_path, base_profile):
    """Publish all four verified runs; never fit, rank, or join flat accounts."""
    from market_trader.experiment_registry import read_run
    from market_trader.reference_pipeline import _runtime
    from market_trader.rolling_reporting import render_rolling_report
    if (type(run_ids) not in (list,tuple) or len(run_ids) != 4
            or any(type(r) is not str for r in run_ids) or len(set(run_ids)) != 4):
        raise ValueError('rolling study requires four distinct completed run IDs')
    registry = Path(registry)
    output = _output(output,(registry,dataset_path,training_path))
    sources = _sources(dataset_path,training_path,base_profile)
    entries = []; receipts = {}; runtimes = {}
    for run_id in run_ids:
        _inventory(registry,run_id)
        receipts[run_id] = read_run(registry,run_id)['manifest_sha256']
        entry = verify_rolling_run(registry,run_id,dataset_path=dataset_path,
                                   training_path=training_path,base_profile=base_profile)
        entries.append(entry)
        runtimes[run_id] = _fit_json(registry/run_id/'artifacts'/'summary.json')['runtime']
    if {(e['window'],e['model_kind']) for e in entries} != {(w,k) for w in ('A','B') for k in ('cnn','mlp')}:
        raise ValueError('rolling study requires exactly one CNN/MLP for each A/B window')
    if len({r['code_id'] for r in runtimes.values()}) != 1:
        raise ValueError('rolling fits must use one frozen implementation')
    entries.sort(key=lambda e:(e['window'],e['model_kind']))
    runtime = _runtime()
    study = _plain({'format':'market-trader.ap8b-study.v1','protocol':PROTOCOL,
        'status':'complete','reserved_test_accessed':False,'independent_final_test':False,
        'new_fit_count':4,'runs':entries,'source_inputs':sources,
        'run_manifests':receipts,'fit_runtimes':runtimes,'analysis_runtime':runtime,
        'runtime_policy':'Ledger runtime provenance is checked against its producer; only runtime metadata is excluded from independent replay comparison. All numeric and semantic fields must match exactly.',
        'runtime_differences':{run_id:{k:{'fit':value,'analysis':runtime[k]}
            for k,value in fit.items() if value != runtime[k]} for run_id,fit in runtimes.items()},
        'limitations':['Retrospective 2024 development evidence, not an independent final test; 2025 remains closed.',
            'Each window is a separate flat-start account, not a continuous portfolio.',
            'Image and numeric representations are not information-equivalent.']})
    html = render_rolling_report(study)
    # Check exact source and completion identities again after all four replays
    # and rendering, not only while each individual run was being verified.
    _equal(sources,_sources(dataset_path,training_path,base_profile),'source inputs changed during study')
    for run_id,identity in receipts.items():
        _inventory(registry,run_id)
        if read_run(registry,run_id)['manifest_sha256'] != identity:
            raise ValueError('rolling manifest changed during study')
    with TemporaryDirectory(prefix='.ap8b-study-',dir=output.parent) as directory:
        holder = Path(directory); stage = holder/'bundle'; stage.mkdir(mode=0o700)
        _write(stage/'study.json',study)
        with (stage/'report.html').open('xb') as stream:
            stream.write(html)
        _write(stage/'manifest.json',{'format':'market-trader.ap8b-study-manifest.v1','status':'complete',
            'artifacts':{name:_digest(_raw(stage/name,16*_MIB)) for name in ('study.json','report.html')}})
        _publish(holder,output)
    return study
