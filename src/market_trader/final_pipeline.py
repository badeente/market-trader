"""AP8C immutable orchestration; no fits or invocation allocation.

The caller owns exclusive durable evaluation/replay claims, resource limits and
its controller seal. ``reference_snapshot`` is the approved JSON path (protocol
is its sibling), or {snapshot_path, protocol_path, approval_path, preflight_path}.
Default receipts live in runtime_base/acceptance/ap8c-20261204-v1. The accepted
development-only preflight must itself be bound by the caller's controller seal.
It attests the original reference_pair and exact train-only scaler check; this
module rechecks original model/manifest identities, not historical inference.
Only verify_final_study performs the second full final-year inference. Producer
and same-code replay are NOT called independent correctness checks. The separate
final_audit arithmetic is run only in the approved verification invocation.
"""
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import shutil
import stat
from tempfile import TemporaryDirectory

from market_trader._dataset_codec import encode, json_bytes, parse_json
from market_trader.rolling_pipeline import _raw, _plain, _equal, _output, _publish, _write

PROTOCOL = 'ap8c-frozen-final-2025-v1'
_KINDS = ('cnn','mlp')
_POLICIES = (*_KINDS,'sma')
_SCENARIOS = ('half','baseline','double')
_MIB = 1024*1024
# Disclosed, fixed comparison budget for separately implemented float arithmetic.
# Counts and every Decimal/string ledger summary field always compare exactly.
AUDIT_ABS_TOL = 1e-14
AUDIT_REL_TOL = 1e-12
_LIMITS = {
    'AP8C_REFERENCE_MODELS.json': _MIB, 'AP8C_FINAL_PROTOCOL.md': _MIB,
    'approval.json': _MIB, 'development-preflight.json': _MIB,
    'source-manifest.json': 2*_MIB, 'source-inputs.json': 2*_MIB,
    'final-dataset.json': 128*_MIB, 'import-audit.json': 8*_MIB,
    'cohort.json': 8*_MIB, 'study.json': 8*_MIB, 'report.html': 8*_MIB,
    'manifest.json': _MIB,
    'ap8a-development-study.json': 16*_MIB, 'ap8a-development-report.html': 8*_MIB,
    'ap8b-development-study.json': 16*_MIB, 'ap8b-development-report.html': 8*_MIB,
    'development-preservation-baseline.json': 2*_MIB,
    **{f'{k}-model.json': 2*_MIB for k in _KINDS},
    **{f'{k}-source-manifest.json': 2*_MIB for k in _KINDS},
    **{f'{k}-predictions.json': 16*_MIB for k in _KINDS},
    **{f'{k}-training-history.json': 2*_MIB for k in _KINDS},
    **{f'{p}-{s}-backtest.json': 128*_MIB for p in _POLICIES for s in _SCENARIOS},
}


def _digest(raw):
    return 'sha256:'+sha256(raw).hexdigest()


def _hex(value):
    if type(value) is not str or re.fullmatch(r'(?:sha256:)?[0-9a-f]{64}', value) is None:
        raise ValueError('canonical SHA256 identifier required')
    return value.removeprefix('sha256:')


def _json(path, limit):
    return parse_json(_raw(path,limit).decode('utf-8'),allow_floats=True)


def _relative(base, value):
    if type(value) is not str or not value or '\\' in value:
        raise ValueError('bounded relative path required')
    pieces = value.split('/')
    if any(p in ('','.','..') for p in pieces) or len(pieces)>8:
        raise ValueError('unsafe relative path')
    return Path(base).absolute().joinpath(*pieces)


def _import_source(*args, **kwargs):
    from market_trader.final_data import import_final_source
    return import_final_source(*args, **kwargs)


def _approved(reference_snapshot, runtime_base):
    root = Path(runtime_base).absolute()/'acceptance/ap8c-20261204-v1'
    if isinstance(reference_snapshot,(str,Path)):
        snapshot = Path(reference_snapshot).absolute()
        paths = dict(snapshot_path=snapshot,protocol_path=snapshot.parent/'AP8C_FINAL_PROTOCOL.md',
                     approval_path=root/'approval.json',preflight_path=root/'development-preflight.json')
    elif type(reference_snapshot) is dict:
        paths = {k:Path(v).absolute() for k,v in reference_snapshot.items()}
    else:
        raise ValueError('approved snapshot path required')
    if set(paths) != {'snapshot_path','protocol_path','approval_path','preflight_path'}:
        raise ValueError('exact snapshot/protocol/approval/preflight paths required')
    approval = _json(paths['approval_path'],_MIB)
    if (approval.get('approved_message') != '1578295280422490193'
            or type(approval.get('real_fits')) is not int or approval['real_fits'] != 0
            or type(approval.get('evaluation_invocations')) is not int or approval['evaluation_invocations'] != 1
            or type(approval.get('verification_invocations')) is not int or approval['verification_invocations'] != 1
            or approval.get('no_automatic_retry') is not True
            or approval.get('publication_commit_push') is not False):
        raise ValueError('explicit original protocol and reserved-source approval required')
    protocol_files = {}
    for key,name in [('snapshot_path','AP8C_REFERENCE_MODELS.json'),('protocol_path','AP8C_FINAL_PROTOCOL.md')]:
        raw = _raw(paths[key],_MIB)
        protocol_files[name] = sha256(raw).hexdigest()
    _equal(approval.get('protocol_files'),protocol_files,'approved protocol bytes changed')
    snapshot = _json(paths['snapshot_path'],_MIB)
    proof = _json(paths['preflight_path'],_MIB)
    if (proof.get('passed') is not True or proof.get('raw_reserved_source_opened') is not False
            or type(proof.get('real_fits')) is not int or proof['real_fits'] != 0):
        raise ValueError('accepted development-only preflight required')
    _hex(proof.get('reference_pair_id'))
    _equal(proof.get('protocol_files'),protocol_files,'preflight protocol mismatch')
    return paths,snapshot,proof,protocol_files


def _bindings(source_path, reference_snapshot, runtime_base):
    """All approvals/model/profile/source declarations checked BEFORE CSV open."""
    from market_trader.backtesting import ExecutionProfile
    from market_trader.image_neural import load_cnn_model
    from market_trader.neural import load_mlp_model
    paths,snapshot,proof,protocol_files = _approved(reference_snapshot,runtime_base)
    if (snapshot.get('instrument') != 'deuidxeur' or type(snapshot.get('interval_minutes')) is not int
            or snapshot['interval_minutes'] != 15 or type(snapshot.get('lookback_bars')) is not int
            or snapshot['lookback_bars'] != 8 or type(snapshot.get('horizon_bars')) is not int
            or snapshot['horizon_bars'] != 2 or snapshot.get('quantity') != '1'
            or snapshot.get('entry_threshold') != '0' or snapshot.get('additional_learned_models') != []):
        raise ValueError('frozen AP8C policy mismatch')
    expected_profile = dict(allow_short=False,commission_rate='0',initial_capital='100000',
        liquidate_at_end=False,minimum_quantity='0',price_tick='0.001',quantity_step='1',slippage='0.1',spread='2.0')
    _equal(snapshot.get('execution'),expected_profile,'frozen execution profile mismatch')
    _equal(proof.get('execution'),expected_profile,'preflight execution profile mismatch')
    profile = ExecutionProfile(**{k:v if type(v) is bool else Decimal(v) for k,v in expected_profile.items()})
    specs = snapshot.get('models')
    if (type(specs) is not list or len(specs) != 2 or any(type(s) is not dict for s in specs)
            or {s.get('model_kind') for s in specs} != set(_KINDS)
            or type(proof.get('models')) is not dict or set(proof['models']) != set(_KINDS)):
        raise ValueError('exactly two original reference models required')
    models = {}; model_paths = {}; inputs = {}; originals = {}; registries = []
    for spec in specs:
        kind = spec['model_kind']; run_id = spec.get('run_id')
        if type(run_id) is not str or re.fullmatch(r'run-[0-9a-f]{32}',run_id) is None:
            raise ValueError('invalid original run ID')
        if (spec.get('artifact') != kind+'-model.json' or type(spec.get('seed')) is not int
                or spec['seed'] != 0 or spec.get('training_period') != '2021-2023'
                or spec.get('checkpoint_selection_period') != '2024'):
            raise ValueError('original model policy mismatch')
        registry = _relative(runtime_base,spec['registry_relative_to_runtime_base'])
        registries.append(registry)
        art = registry/run_id/'artifacts'
        model_path = art/spec['artifact']; manifest_path = art/'manifest.json'
        raw = _raw(model_path,2*_MIB); manifest_raw = _raw(manifest_path,2*_MIB)
        if sha256(raw).hexdigest() != _hex(spec['file_sha256']) or sha256(manifest_raw).hexdigest() != _hex(spec['manifest_sha256']):
            raise ValueError('original model or manifest hash mismatch')
        manifest = parse_json(manifest_raw.decode(),allow_floats=True)
        if manifest.get('status') != 'complete' or manifest.get('artifacts',{}).get(spec['artifact']) != _digest(raw):
            raise ValueError('original manifest/model binding mismatch')
        # Legacy readers are invoked only AFTER bounded, no-follow raw reads.
        saved = (load_cnn_model if kind == 'cnn' else load_mlp_model)(model_path)
        body = parse_json(raw.decode(),allow_floats=True)
        training = body['training']; preflight = proof['models'][kind]
        if (saved.report_id != spec['report_id'] or body['format'] != spec['format']
                or saved.instrument != 'deuidxeur' or saved.config.lookback_bars != 8 or saved.config.horizon_bars != 2
                or type(spec.get('training_rows')) is not int or spec['training_rows'] != training['row_count']
                or type(spec.get('actual_epochs')) is not int or spec['actual_epochs'] != len(training['epoch_history'])
                or type(spec.get('selected_checkpoint')) is not int or spec['selected_checkpoint'] != training['best_epoch']
                or preflight.get('train_only_scalers_verified') is not True
                or preflight.get('run_id') != run_id or preflight.get('file_sha256') != spec['file_sha256']
                or preflight.get('report_id') != spec['report_id']
                or type(preflight.get('training_rows')) is not int or preflight['training_rows'] != training['row_count']
                or type(preflight.get('selection_rows')) is not int or preflight['selection_rows'] != body['validation']['row_count']
                or preflight.get('model_file') != str(model_path)):
            raise ValueError('original model/preflight/checkpoint identity mismatch')
        models[kind] = body; model_paths[kind] = model_path
        inputs[kind] = dict(run_id=run_id,report_id=saved.report_id,file_sha256=_digest(raw),manifest_sha256=_digest(manifest_raw))
        originals[kind+'-model.json'] = model_path
        originals[kind+'-source-manifest.json'] = manifest_path
    if proof['models']['cnn']['training_rows'] != proof['models']['mlp']['training_rows'] or proof['models']['cnn']['selection_rows'] != proof['models']['mlp']['selection_rows']:
        raise ValueError('reference models must share identical development cohort rows')
    declaration = snapshot['source_declaration']
    manifest_path = _relative(runtime_base,declaration['manifest_relative_to_runtime_base'])
    manifest_raw = _raw(manifest_path,2*_MIB)
    if sha256(manifest_raw).hexdigest() != _hex(declaration['manifest_sha256']):
        raise ValueError('source manifest differs from approved declaration')
    if (type(declaration.get('filename')) is not str or Path(declaration['filename']).name != declaration['filename']
            or declaration['filename'] in ('','.','..') or '\\' in declaration['filename']
            or type(declaration.get('declared_bytes')) is not int or not 1 <= declaration['declared_bytes'] <= 16*_MIB):
        raise ValueError('invalid source declaration filename/size')
    source = manifest_path.parent/declaration['filename']
    if Path(source_path).absolute() != source:
        raise ValueError('source path differs from approved declaration')
    source_hash = 'sha256:'+_hex(declaration['declared_sha256'])
    originals.update({'AP8C_REFERENCE_MODELS.json':paths['snapshot_path'],'AP8C_FINAL_PROTOCOL.md':paths['protocol_path'],
        'approval.json':paths['approval_path'],'development-preflight.json':paths['preflight_path'],
        'source-manifest.json':manifest_path})
    from market_trader.final_context import load_development_context
    development = load_development_context(runtime_base)
    originals.update(development['originals'])
    sources = _plain(dict(protocol=PROTOCOL,protocol_files=protocol_files,
        development_context=development['context'],source=dict(path=str(source),
        sha256=source_hash,bytes=declaration['declared_bytes'],manifest_sha256=_digest(manifest_raw)),
        models=inputs,execution=asdict(profile),reference_pair_id=proof['reference_pair_id'],
        preflight_sha256=_digest(_raw(paths['preflight_path'],_MIB)),approval_sha256=_digest(_raw(paths['approval_path'],_MIB))))
    return dict(models=models,model_paths=model_paths,profile=profile,originals=originals,sources=sources,
                snapshot=snapshot,source=source,forbidden=(*registries,manifest_path.parent))


def _unchanged(binding, source_path, reference_snapshot, runtime_base, runtime):
    from market_trader.reference_pipeline import _source_id
    fresh = _bindings(source_path,reference_snapshot,runtime_base)
    _equal(binding['sources'],fresh['sources'],'approved inputs changed during study')
    declared = binding['sources']['source']
    if _digest(_raw(source_path,16*_MIB)) != declared['sha256']:
        raise ValueError('raw source changed during study')
    if _source_id() != runtime['code_id']:
        raise ValueError('implementation changed during study')


def _save_final_dataset(cohort, path):
    from market_trader.artifacts import DatasetProvenance
    from market_trader.storage import save_dataset
    return save_dataset(path,cohort.data,provenance=DatasetProvenance('AP8C frozen final 2025',(),(cohort.source_sha256,)))


def _study(binding, cohort, forecast, trading, runtime, forecast_breakdowns, trading_disclosures):
    specs = {s['model_kind']:s for s in binding['snapshot']['models']}
    return _plain(dict(format='market-trader.ap8c-study.v1',protocol=PROTOCOL,status='complete',
        test_metrics_computed=True,reserved_test_accessed=True,real_fit_count=0,
        period=dict(train='2021-2023',selection='2024',test='2025'),cohort=cohort.snapshot(),
        models=[dict(model_kind=k,run_id=specs[k]['run_id'],report_id=binding['models'][k]['report_id'],
            file_sha256=specs[k]['file_sha256'],training=binding['models'][k]['training'],
            settings=binding['models'][k]['training']['fit_settings']) for k in _KINDS],
        forecast=forecast,trading=trading,forecast_breakdowns=forecast_breakdowns,
        trading_disclosures=trading_disclosures,development_context=binding['sources']['development_context'],
        no_trade=dict(trade_count=0,net_points='0',max_drawdown_points='0'),
        source_inputs=binding['sources'],runtime=runtime,
        verification_status='unverified; separate once-only verification receipt required',
        coverage=dict(producer='Canonical saved JSON inference and existing execution engine; no fit',
            replay='Separate full same-code source/model/forecast/nine-ledger replay, not independent correctness',
            independent='Separately implemented forecast and source-backed ledger arithmetic in verification only',
            forecast_float_tolerance=dict(abs=AUDIT_ABS_TOL,rel=AUDIT_REL_TOL),decimal_summaries='exact'),
        limitations=['2021–2023 fitting and 2024 checkpoint selection remain historical development evidence (AP8A/AP8B).',
            '2025 is now observed; no longer untouched for later outcome-influenced choices. No refit or 2025 tuning.',
            'Bid data plus symmetric synthetic costs are not reconstructed ask quotes or broker terms.',
            'Complete-day research-session filtering may introduce selection bias; missing days are not explained as holidays.',
            'Numeric features and chart images are different, not information-equivalent representations.',
            'One simulated year is not evidence of significance or robust profitability; no euro conversion, live recommendation or deployment.',
            'Baseline costs are primary; all half/baseline/double scenarios are reported, without favorable-scenario selection.',
            'SMA4/8 is a fixed trading control, not a numeric return forecast. No-trade is a separate zero reference.']))


def _manifest(stage, runtime):
    return dict(format='market-trader.ap8c-study-manifest.v1',protocol=PROTOCOL,status='complete',runtime=runtime,
                artifacts={name:_digest(_raw(stage/name,limit)) for name,limit in _LIMITS.items() if name!='manifest.json'})


def _inventory(bundle):
    from market_trader.image_dataset import _directory, _private
    bundle = Path(bundle).absolute()
    with _directory(bundle) as fd:
        _private(fd)
        if set(os.listdir(fd)) != set(_LIMITS):
            raise ValueError('unexpected final artifact inventory')
        # Inspect ALL types/links/owner/sizes before even parsing manifest JSON.
        for name,limit in _LIMITS.items():
            info = os.stat(name,dir_fd=fd,follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_uid!=os.getuid() or info.st_size>limit:
                raise ValueError('final artifact must be bounded current-owner regular file')
    manifest = _json(bundle/'manifest.json',_MIB)
    if set(manifest.get('artifacts',{})) != set(_LIMITS)-{'manifest.json'}:
        raise ValueError('final manifest inventory mismatch')
    _equal(manifest,_manifest(bundle,manifest.get('runtime')),'final manifest/hash mismatch')
    return manifest


def evaluate_final_study(source_path, reference_snapshot, runtime_base, output):
    """Exactly one source import/inference and nine engine paths; caller gated."""
    from market_trader.final_analysis import predict_final_models, forecast_metrics, final_cost_backtests
    from market_trader.final_reporting import render_final_report
    from market_trader.final_disclosures import forecast_disclosures, ledger_disclosures
    from market_trader.reference_pipeline import _runtime
    binding = _bindings(source_path,reference_snapshot,runtime_base)
    output = _output(output,(*binding['forbidden'],*binding['originals'].values(),source_path))
    runtime = _runtime()
    with TemporaryDirectory(prefix='.ap8c-evaluation-',dir=output.parent) as directory:
        holder=Path(directory); stage=holder/'bundle'; stage.mkdir(mode=0o700)
        for name,path in binding['originals'].items():
            shutil.copy2(path,stage/name,follow_symlinks=False)
            if _raw(stage/name,_LIMITS[name]) != _raw(path,_LIMITS[name]):
                raise ValueError('original artifact copy changed')
        cohort = _import_source(source_path,expected_sha256=binding['sources']['source']['sha256'],
                                expected_size=binding['sources']['source']['bytes'])
        _save_final_dataset(cohort,stage/'final-dataset.json')
        _write(stage/'cohort.json',cohort.snapshot()); _write(stage/'import-audit.json',cohort.audit)
        # Inference uses copied immutable originals, once, for both representations.
        paths = {k:stage/(k+'-model.json') for k in _KINDS}
        points = predict_final_models(cohort,paths)
        forecast = {}; trading = {p:{} for p in _POLICIES}
        forecast_breakdowns = {}; trading_disclosures = {p:{} for p in _POLICIES}
        for k in _KINDS:
            _write(stage/(k+'-predictions.json'),points[k])
            _write(stage/(k+'-training-history.json'),binding['models'][k]['training'])
            forecast[k] = forecast_metrics(points[k])
            forecast_breakdowns[k] = forecast_disclosures(points[k])
        seen=set()
        for policy,scenario,report,summary in final_cost_backtests(cohort,points,
                model_report_ids={k:binding['models'][k]['report_id'] for k in _KINDS},base_profile=binding['profile']):
            if (policy,scenario) not in {(p,s) for p in _POLICIES for s in _SCENARIOS} or (policy,scenario) in seen:
                raise ValueError('unexpected/duplicate final ledger')
            seen.add((policy,scenario)); trading[policy][scenario]=summary
            trading_disclosures[policy][scenario] = ledger_disclosures(report)
            _write(stage/f'{policy}-{scenario}-backtest.json',report)
        if len(seen)!=9:
            raise ValueError('exactly nine final ledgers required')
        study = _study(binding,cohort,forecast,trading,runtime,forecast_breakdowns,trading_disclosures)
        _write(stage/'study.json',study); _write(stage/'source-inputs.json',binding['sources'])
        html = render_final_report(study)
        if type(html) is not bytes or len(html)>8*_MIB:
            raise ValueError('bounded report bytes required')
        (stage/'report.html').write_bytes(html)
        _unchanged(binding,source_path,reference_snapshot,runtime_base,runtime)
        _write(stage/'manifest.json',_manifest(stage,runtime)); _inventory(stage)
        _publish(holder,output)
    return study


def _audit_metrics(produced, audited):
    if type(audited) is not dict or set(audited)!=set(produced):
        raise ValueError('independent forecast audit shape mismatch')
    for key,value in produced.items():
        if key=='row_count':
            if type(audited[key]) is not int or audited[key]!=value:
                raise ValueError('independent forecast audit count mismatch')
        elif (type(audited[key]) not in (int,float) or not math.isfinite(audited[key])
                or not math.isclose(value,audited[key],abs_tol=AUDIT_ABS_TOL,rel_tol=AUDIT_REL_TOL)):
            raise ValueError('independent forecast arithmetic mismatch')


def verify_final_study(bundle, source_path, reference_snapshot, runtime_base, verification_output):
    """Full source/model replay plus separate arithmetic audit; never write bundle."""
    from market_trader.final_analysis import predict_final_models, forecast_metrics, final_cost_backtests
    from market_trader.final_audit import audit_forecasts, audit_ledger
    from market_trader.final_reporting import render_final_report
    from market_trader.final_disclosures import forecast_disclosures, ledger_disclosures
    from market_trader.reference_pipeline import _runtime
    bundle=Path(bundle).absolute()
    # Artifact structural bounds precede ALL generic semantic validators/importers.
    manifest=_inventory(bundle); manifest_id=_digest(_raw(bundle/'manifest.json',_MIB))
    binding=_bindings(source_path,reference_snapshot,runtime_base)
    output=_output(verification_output,(bundle,source_path,*binding['forbidden'],*binding['originals'].values()))
    runtime=_runtime()
    _equal(manifest.get('runtime'),runtime,'verification must use exact frozen producer runtime/code')
    for name,path in binding['originals'].items():
        if _raw(bundle/name,_LIMITS[name]) != _raw(path,_LIMITS[name]):
            raise ValueError('stored original artifact differs from approved source: '+name)
    _equal(_json(bundle/'source-inputs.json',2*_MIB),binding['sources'],'source binding mismatch')
    cohort=_import_source(source_path,expected_sha256=binding['sources']['source']['sha256'],
                          expected_size=binding['sources']['source']['bytes'])
    _equal(_json(bundle/'cohort.json',8*_MIB),cohort.snapshot(),'final cohort differs from raw source')
    _equal(_json(bundle/'import-audit.json',8*_MIB),cohort.audit,'import audit differs from raw source')
    with TemporaryDirectory(prefix='.ap8c-verification-',dir=output.parent) as directory:
        holder=Path(directory); stage=holder/'bundle'; stage.mkdir(mode=0o700)
        replay_dataset=holder/'expected-dataset.json'; _save_final_dataset(cohort,replay_dataset)
        if _raw(bundle/'final-dataset.json',128*_MIB)!=_raw(replay_dataset,128*_MIB):
            raise ValueError('final dataset differs from raw-source reconstruction')
        # Only the approved replay performs this second full inference.
        points=predict_final_models(cohort,{k:bundle/(k+'-model.json') for k in _KINDS})
        forecast={}; trading={p:{} for p in _POLICIES}; audits={}
        forecast_breakdowns = {}; trading_disclosures = {p:{} for p in _POLICIES}
        for k in _KINDS:
            _equal(_json(bundle/(k+'-predictions.json'),16*_MIB),points[k],'forecasts differ from canonical saved model')
            _equal(_json(bundle/(k+'-training-history.json'),2*_MIB),binding['models'][k]['training'],'historical training history mismatch')
            forecast[k]=forecast_metrics(points[k]); audits[k]=audit_forecasts(cohort,points[k])
            forecast_breakdowns[k] = forecast_disclosures(points[k])
            _audit_metrics(forecast[k],audits[k])
        seen=set()
        for policy,scenario,replay,summary in final_cost_backtests(cohort,points,
                model_report_ids={k:binding['models'][k]['report_id'] for k in _KINDS},base_profile=binding['profile']):
            if (policy,scenario) in seen or policy not in _POLICIES or scenario not in _SCENARIOS:
                raise ValueError('unexpected replay ledger')
            seen.add((policy,scenario))
            ledger=_json(bundle/f'{policy}-{scenario}-backtest.json',128*_MIB)
            _equal(ledger,replay,'full ledger differs from same-engine replay')
            independent=audit_ledger(cohort,ledger)
            _equal(summary,independent,'independent Decimal ledger summary mismatch')
            trading[policy][scenario]=summary
            trading_disclosures[policy][scenario] = ledger_disclosures(replay)
        if len(seen)!=9:
            raise ValueError('exactly nine replay/audit ledgers required')
        study=_study(binding,cohort,forecast,trading,runtime,forecast_breakdowns,trading_disclosures)
        _equal(_json(bundle/'study.json',8*_MIB),study,'study metrics/history/source projection mismatch')
        if _raw(bundle/'report.html',8*_MIB)!=render_final_report(study):
            raise ValueError('report differs from verified study')
        _unchanged(binding,source_path,reference_snapshot,runtime_base,runtime)
        _equal(_inventory(bundle),manifest,'study artifact changed during verification')
        if _digest(_raw(bundle/'manifest.json',_MIB)) != manifest_id:
            raise ValueError('study manifest changed during verification')
        receipt=_plain(dict(format='market-trader.ap8c-verification.v1',protocol=PROTOCOL,status='passed',
            same_code_full_replay=True,independent_arithmetic_audit=True,audited_ledgers=len(seen),
            audited_forecasts=audits,forecast_float_tolerance=dict(abs=AUDIT_ABS_TOL,rel=AUDIT_REL_TOL),
            decimal_summary_comparison='exact; no numeric fields excluded',
            study_manifest_sha256=manifest_id,source_inputs=binding['sources'],runtime=runtime,
            real_fit_count=0,coverage=study['coverage']))
        _write(stage/'verification.json',receipt)
        _write(stage/'manifest.json',dict(format='market-trader.ap8c-verification-manifest.v1',status='complete',
            artifacts={'verification.json':_digest(_raw(stage/'verification.json',8*_MIB))}))
        _publish(holder,output)
    return receipt
