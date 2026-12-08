"""AP8C orchestration: generated fixtures only; never train or open reserved inputs."""
import json
from pathlib import Path

import pytest


def test_approval_is_required_before_source_open(tmp_path, monkeypatch):
    from market_trader import final_pipeline as p
    source = tmp_path / 'MUST-NOT-OPEN.csv'
    snapshot = tmp_path / 'references.json'
    snapshot.write_text('{}')
    opened = []
    monkeypatch.setattr(p, '_import_source', lambda *a, **k: opened.append(a))
    with pytest.raises((ValueError, FileNotFoundError)):
        p.evaluate_final_study(source, snapshot, tmp_path, tmp_path / 'out')
    assert opened == []
    assert not (tmp_path / 'out').exists()


def put(path, value):
    from market_trader._dataset_codec import json_bytes, encode
    path.write_bytes(json_bytes(value, default=encode))


def hexhash(path):
    from hashlib import sha256
    return sha256(path.read_bytes()).hexdigest()


def synthetic_contract(tmp_path):
    """Existing old-format sealed JSON, no fit or historical inference calls."""
    from tests.test_robustness_pipeline import synthetic_references
    from market_trader.robustness_pipeline import reference_pair
    from market_trader.image_neural import _seal
    from market_trader.experiment_registry import _selected_summary
    from statistics import fmean, pstdev
    from tests.test_final_data import synthetic_dataset
    refs = synthetic_references(tmp_path)
    pair = reference_pair(*refs['cnn'], *refs['mlp'])
    snapshot = json.loads((Path(__file__).parents[1]/'AP8C_REFERENCE_MODELS.json').read_bytes())
    models = []
    proof_models = {}
    for spec in snapshot['models']:
        kind = spec['model_kind']
        root, run_id = refs[kind]
        art = root/run_id/'artifacts'
        modelpath = art/(kind+'-model.json')
        body = json.loads(modelpath.read_bytes())
        targets = tuple(float(r.target_return) for r in pair.cohort.training.train)
        body['model'].update(target_mean=fmean(targets), target_scale=pstdev(targets) or 1.)
        if kind == 'cnn':
            # Untrained synthetic envelope must obey the approved reference's
            # six-epoch early stop / checkpoint-1 history contract.
            body['training'].update(
                epoch_history=[dict(epoch=e, training_mse=1.0, validation_mse=0.5 if e == 1 else 0.6)
                               for e in range(1, 7)],
                best_epoch=1, stopping_reason='early_stopping')
        if kind == 'mlp':
            cols = tuple(zip(*(tuple(map(float,r.features)) for r in pair.cohort.training.train), strict=True))
            body['model'].update(means=[fmean(c) for c in cols], scales=[pstdev(c) or 1. for c in cols])
        body.pop('report_id')
        body = _seal(body)
        put(modelpath,body)
        ledgerpath = art/(kind+'-backtest.json')
        ledger = json.loads(ledgerpath.read_bytes()); ledger['strategy']['model_report_id'] = body['report_id']; put(ledgerpath,ledger)
        summary = json.loads((art/'summary.json').read_bytes())
        summary.update(model_report_id=body['report_id'], training=body['training']); put(art/'summary.json',summary)
        manifest = json.loads((art/'manifest.json').read_bytes())
        manifest['artifacts'] = {name:'sha256:'+hexhash(art/name) for name in manifest['artifacts']}
        put(art/'manifest.json',manifest)
        record = json.loads((root/run_id/'run.json').read_bytes())
        record.update(manifest_sha256='sha256:'+hexhash(art/'manifest.json'),summary=_selected_summary(summary)); put(root/run_id/'run.json',record)
        spec.update(run_id=run_id,registry_relative_to_runtime_base=root.name,report_id=body['report_id'],
            file_sha256=hexhash(modelpath),manifest_sha256=hexhash(art/'manifest.json'),
            training_rows=body['training']['row_count'],actual_epochs=len(body['training']['epoch_history']),
            selected_checkpoint=body['training']['best_epoch'])
        models.append(spec)
        proof_models[kind] = dict(run_id=run_id,file_sha256=hexhash(modelpath),report_id=body['report_id'],
            train_only_scalers_verified=True,training_rows=body['training']['row_count'],
            selection_rows=body['validation']['row_count'],model_file=str(modelpath))
    rawdir = tmp_path/'raw'; rawdir.mkdir(mode=0o700)
    source = rawdir/'synthetic.csv'
    data = synthetic_dataset(('2025-01-02','2025-07-02'))
    source.write_text('timestamp,open,high,low,close,volume\n'+''.join(
        ','.join(map(str,(c.open_time.isoformat(),c.open,c.high,c.low,c.close,c.volume)))+'\n' for c in data.candles))
    put(rawdir/'manifest.json',dict(filename=source.name,bytes=source.stat().st_size,sha256=hexhash(source)))
    snapshot['models'] = models
    snapshot['source_declaration'].update(manifest_relative_to_runtime_base='raw/manifest.json',
        manifest_sha256=hexhash(rawdir/'manifest.json'),filename=source.name,declared_bytes=source.stat().st_size,declared_sha256=hexhash(source))
    snapshot_path = tmp_path/'AP8C_REFERENCE_MODELS.json'; put(snapshot_path,snapshot)
    protocol = tmp_path/'AP8C_FINAL_PROTOCOL.md'; protocol.write_bytes(b'Synthetic protocol contract only; no real source.')
    proofroot = tmp_path/'acceptance/ap8c-20261204-v1'; proofroot.mkdir(parents=True,mode=0o700)
    bound = {p.name:hexhash(p) for p in (snapshot_path,protocol)}
    put(proofroot/'approval.json',dict(approved_message='1578295280422490193',protocol_files=bound,real_fits=0,
        evaluation_invocations=1,verification_invocations=1,no_automatic_retry=True,publication_commit_push=False))
    put(proofroot/'development-preflight.json',dict(passed=True,reference_pair_id=pair.identity,models=proof_models,
        execution=snapshot['execution'],protocol_files=bound,raw_reserved_source_opened=False,real_fits=0))
    from tests.test_final_context import make_synthetic_development_context
    make_synthetic_development_context(tmp_path)
    return source,snapshot_path


def test_evaluate_verify_real_synthetic_inference_and_nine_ledgers(tmp_path, monkeypatch):
    from market_trader import final_pipeline as p
    source,snapshot = synthetic_contract(tmp_path)
    from market_trader import final_analysis
    calls = []
    original = final_analysis.predict_final_models
    def counted(*a, **k):
        calls.append('inference')
        return original(*a, **k)
    monkeypatch.setattr(final_analysis,'predict_final_models',counted)
    engine_calls = []
    engine = final_analysis.run_backtest
    def counted_engine(*a, **k):
        engine_calls.append('ledger')
        return engine(*a, **k)
    monkeypatch.setattr(final_analysis,'run_backtest',counted_engine)
    import builtins
    original_import = builtins.__import__
    def no_framework(name,*a,**k):
        if name.split('.')[0] in ('torch','numpy'):
            raise AssertionError('framework import during final inference/replay')
        return original_import(name,*a,**k)
    monkeypatch.setattr(builtins,'__import__',no_framework)
    out = tmp_path/'study'
    study = p.evaluate_final_study(source,snapshot,tmp_path,out)
    assert study['real_fit_count'] == 0
    from market_trader.final_disclosures import forecast_disclosures, ledger_disclosures
    from market_trader.final_context import load_development_context
    context = load_development_context(tmp_path)
    assert study['development_context'] == context['context'] == study['source_inputs']['development_context']
    for name, original_path in context['originals'].items():
        assert (out/name).read_bytes() == original_path.read_bytes()
    assert set(study['trading_disclosures']) == {'cnn', 'mlp', 'sma'}
    for policy in ('cnn', 'mlp', 'sma'):
        for scenario in ('half', 'baseline', 'double'):
            report = json.loads((out/f'{policy}-{scenario}-backtest.json').read_bytes())
            assert study['trading_disclosures'][policy][scenario] == ledger_disclosures(report)
    for kind in ('cnn', 'mlp'):
        points = json.loads((out/f'{kind}-predictions.json').read_bytes())
        assert study['forecast_breakdowns'][kind] == forecast_disclosures(points)
    assert study['period'] == dict(train='2021-2023',selection='2024',test='2025')
    assert study['cohort']['row_count'] == 48
    assert len(list(out.glob('*-backtest.json'))) == 9
    assert not list(out.glob('*.csv'))
    assert (out.stat().st_mode & 0o777) == 0o700
    assert json.loads((out/'study.json').read_bytes()) == study
    before = {f.name:f.read_bytes() for f in out.iterdir()}
    receipt = p.verify_final_study(out,source,snapshot,tmp_path,tmp_path/'verification')
    assert receipt['same_code_full_replay'] is True
    assert receipt['independent_arithmetic_audit'] is True
    assert receipt['audited_ledgers'] == 9
    assert calls == ['inference', 'inference']
    assert engine_calls == ['ledger'] * 18
    assert before == {f.name:f.read_bytes() for f in out.iterdir()}
    with pytest.raises(FileExistsError):
        p.evaluate_final_study(source,snapshot,tmp_path,out)


@pytest.mark.parametrize('case', ['protocol','snapshot','source-manifest','model','model-manifest',
    'preflight-model','preflight-protocol','preflight-scalers','preflight-count','source-path','profile'])
def test_invalid_frozen_bindings_fail_before_csv_import(tmp_path, monkeypatch, case):
    from market_trader import final_pipeline as p
    source,snapshot = synthetic_contract(tmp_path)
    contract = json.loads(snapshot.read_bytes())
    proofpath = tmp_path/'acceptance/ap8c-20261204-v1/development-preflight.json'
    proof = json.loads(proofpath.read_bytes())
    spec = contract['models'][0]
    art = tmp_path/spec['registry_relative_to_runtime_base']/spec['run_id']/'artifacts'
    if case == 'protocol':
        (tmp_path/'AP8C_FINAL_PROTOCOL.md').write_bytes(b'changed')
    elif case == 'snapshot':
        contract['quantity'] = '2'; put(snapshot,contract)
    elif case == 'source-manifest':
        (tmp_path/'raw/manifest.json').write_bytes(b'{}')
    elif case == 'model':
        path = art/spec['artifact']; body = json.loads(path.read_bytes()); body['model']['target_mean'] += 1
        from market_trader.image_neural import _seal
        body.pop('report_id'); put(path,_seal(body))
    elif case == 'model-manifest':
        (art/'manifest.json').write_bytes(b'{}')
    elif case.startswith('preflight-'):
        if case == 'preflight-model': proof['models']['cnn']['report_id'] = 'sha256:'+'1'*64
        elif case == 'preflight-protocol': proof['protocol_files']['AP8C_FINAL_PROTOCOL.md'] = '1'*64
        elif case == 'preflight-scalers': proof['models']['cnn']['train_only_scalers_verified'] = 1
        elif case == 'preflight-count': proof['models']['cnn']['training_rows'] = True
        put(proofpath,proof)
    elif case == 'source-path':
        source = tmp_path/'not-declared.csv'
    elif case == 'profile':
        contract['execution']['allow_short'] = True; put(snapshot,contract)
        # Even reapproved snapshot cannot change the fixed execution policy.
        approvalpath = proofpath.parent/'approval.json'; approval = json.loads(approvalpath.read_bytes())
        for document in (proof,approval): document['protocol_files']['AP8C_REFERENCE_MODELS.json'] = hexhash(snapshot)
        put(proofpath,proof); put(approvalpath,approval)
    opened=[]
    monkeypatch.setattr(p,'_import_source',lambda *a,**k: opened.append(a))
    with pytest.raises((ValueError,FileNotFoundError)):
        p.evaluate_final_study(source,snapshot,tmp_path,tmp_path/'must-not-publish')
    assert opened == []
    assert not (tmp_path/'must-not-publish').exists()


def test_output_cannot_be_published_inside_original_registry(tmp_path, monkeypatch):
    from market_trader import final_pipeline as p
    source,snapshot = synthetic_contract(tmp_path)
    contract = json.loads(snapshot.read_bytes())
    root = tmp_path/contract['models'][0]['registry_relative_to_runtime_base']
    opened=[]
    monkeypatch.setattr(p,'_import_source',lambda *a,**k: opened.append(a))
    with pytest.raises(ValueError,match='output'):
        p.evaluate_final_study(source,snapshot,tmp_path,root/'study')
    assert opened==[]


def reseal(bundle):
    manifest = json.loads((bundle/'manifest.json').read_bytes())
    manifest['artifacts'] = {name:'sha256:'+hexhash(bundle/name) for name in manifest['artifacts']}
    put(bundle/'manifest.json',manifest)


@pytest.mark.parametrize('case', ['prediction','metrics','ledger','model','history','dataset','cohort','audit','report','source-binding'])
def test_resealed_semantic_mutations_are_rejected(tmp_path, case):
    from market_trader import final_pipeline as p
    source,snapshot = synthetic_contract(tmp_path)
    out = tmp_path/'study'; p.evaluate_final_study(source,snapshot,tmp_path,out)
    if case == 'report':
        (out/'report.html').write_bytes(b'<html>forged report</html>')
    else:
        name = {'prediction':'cnn-predictions.json','metrics':'study.json','ledger':'sma-double-backtest.json',
            'model':'cnn-model.json','history':'cnn-training-history.json','dataset':'final-dataset.json',
            'cohort':'cohort.json','audit':'import-audit.json','source-binding':'source-inputs.json'}[case]
        body = json.loads((out/name).read_bytes())
        if case == 'prediction': body[0]['predicted'] += 0.001
        elif case == 'metrics': body['forecast']['cnn']['mae'] += 0.001
        elif case == 'ledger': body['strategy']['quantity'] = '2'
        elif case == 'model':
            from market_trader.image_neural import _seal
            body.pop('report_id'); body['model']['target_mean'] += 0.001; body=_seal(body)
        elif case == 'history': body['epoch_history'][0]['training_mse'] += 1
        elif case == 'cohort': body['row_count'] -= 1
        elif case == 'source-binding': body['source']['bytes'] -= 1
        else: body['forged'] = True
        put(out/name,body)
    reseal(out)
    with pytest.raises(ValueError):
        p.verify_final_study(out,source,snapshot,tmp_path,tmp_path/'verification')
    assert not (tmp_path/'verification').exists()


@pytest.mark.parametrize('which', ['forecast','ledger'])
def test_independent_arithmetic_disagreement_blocks_verification(tmp_path, monkeypatch, which):
    from market_trader import final_pipeline as p, final_audit
    source,snapshot = synthetic_contract(tmp_path)
    out=tmp_path/'study'; p.evaluate_final_study(source,snapshot,tmp_path,out)
    if which=='forecast':
        original=final_audit.audit_forecasts
        def wrong(*a,**k):
            value=original(*a,**k); value['mae']+=0.001; return value
        monkeypatch.setattr(final_audit,'audit_forecasts',wrong)
    else:
        original=final_audit.audit_ledger
        def wrong(*a,**k):
            value=original(*a,**k); value['net_points']='999999'; return value
        monkeypatch.setattr(final_audit,'audit_ledger',wrong)
    with pytest.raises(ValueError,match='independent'):
        p.verify_final_study(out,source,snapshot,tmp_path,tmp_path/'verification')
    assert not (tmp_path/'verification').exists()


def test_raw_source_changed_during_inference_cannot_publish(tmp_path, monkeypatch):
    from market_trader import final_pipeline as p, final_analysis
    source,snapshot = synthetic_contract(tmp_path)
    original=final_analysis.predict_final_models
    def mutate(*a,**k):
        result=original(*a,**k)
        source.write_bytes(source.read_bytes()+b'\n')
        return result
    monkeypatch.setattr(final_analysis,'predict_final_models',mutate)
    with pytest.raises(ValueError,match='raw source changed'):
        p.evaluate_final_study(source,snapshot,tmp_path,tmp_path/'study')
    assert not (tmp_path/'study').exists()


def test_code_identity_changed_during_inference_cannot_publish(tmp_path, monkeypatch):
    from market_trader import final_pipeline as p, reference_pipeline, final_analysis
    source,snapshot = synthetic_contract(tmp_path)
    original=final_analysis.predict_final_models
    def mutate(*a,**k):
        result=original(*a,**k)
        monkeypatch.setattr(reference_pipeline,'_source_id',lambda:'sha256:'+'1'*64)
        return result
    monkeypatch.setattr(final_analysis,'predict_final_models',mutate)
    with pytest.raises(ValueError,match='implementation changed'):
        p.evaluate_final_study(source,snapshot,tmp_path,tmp_path/'study')
    assert not (tmp_path/'study').exists()


@pytest.mark.parametrize('case', ['extra','missing','symlink','hardlink','fifo','oversize'])
def test_artifact_inventory_is_checked_before_generic_model_load(tmp_path, monkeypatch, case):
    import os
    from market_trader import final_pipeline as p
    bundle=tmp_path/'bundle'; bundle.mkdir(mode=0o700)
    for name in p._LIMITS:
        (bundle/name).write_bytes(b'{}')
    target=bundle/'cnn-model.json'
    if case=='extra': (bundle/'extra.json').write_bytes(b'{}')
    elif case=='missing': target.unlink()
    elif case=='symlink': target.unlink(); target.symlink_to(bundle/'mlp-model.json')
    elif case=='hardlink': target.unlink(); os.link(bundle/'mlp-model.json',target)
    elif case=='fifo': target.unlink(); os.mkfifo(target)
    elif case=='oversize':
        with target.open('wb') as stream: stream.truncate(p._LIMITS[target.name]+1)
    opened=[]
    monkeypatch.setattr(p,'_bindings',lambda *a,**k: opened.append(a))
    with pytest.raises(ValueError):
        p.verify_final_study(bundle,tmp_path/'NO.csv',tmp_path/'NO.json',tmp_path,tmp_path/'verification')
    assert opened==[]

@pytest.fixture(scope='module')
def disclosure_bundle(tmp_path_factory):
    from market_trader import final_pipeline as p
    root = tmp_path_factory.mktemp('synthetic-disclosure-binding')
    source, snapshot = synthetic_contract(root)
    bundle = root/'study'
    p.evaluate_final_study(source, snapshot, root, bundle)
    return root, source, snapshot, bundle


@pytest.mark.parametrize('policy', ['cnn', 'mlp', 'sma'])
@pytest.mark.parametrize('scenario', ['half', 'baseline', 'double'])
@pytest.mark.parametrize('mutation', ['curve-value', 'curve-clock', 'quarter'])
def test_coherent_resealed_trading_disclosures_reject_exact_source_drift(
        tmp_path, disclosure_bundle, policy, scenario, mutation):
    import shutil
    from datetime import datetime, timedelta
    from decimal import Decimal
    from market_trader import final_pipeline as p
    from market_trader.final_reporting import render_final_report
    root, source, snapshot, original = disclosure_bundle
    bundle = tmp_path/'study'; shutil.copytree(original, bundle)
    study = json.loads((bundle/'study.json').read_bytes())
    disclosure = study['trading_disclosures'][policy][scenario]
    if mutation == 'curve-value':
        # Equal numerically and valid for rendering, but no longer source-exact.
        point = disclosure['curve']['points'][1]
        point['equity'] = format(Decimal(point['equity']), '.30f')
    elif mutation == 'curve-clock':
        point = disclosure['curve']['points'][1]
        point['at'] = (datetime.fromisoformat(point['at'])+timedelta(seconds=1)).isoformat()
    else:
        quarter = disclosure['quarters'][0]
        quarter['net_points'] = format(Decimal(quarter['net_points']), '.30f')
    put(bundle/'study.json', study)
    (bundle/'report.html').write_bytes(render_final_report(study))
    reseal(bundle)
    with pytest.raises(ValueError, match='study metrics/history/source projection mismatch'):
        p.verify_final_study(bundle, source, snapshot, root, tmp_path/'verification')
    assert not (tmp_path/'verification').exists()


@pytest.mark.parametrize('kind', ['cnn', 'mlp'])
@pytest.mark.parametrize('period', ['months', 'quarters'])
def test_coherent_resealed_forecast_slice_drift_is_not_tolerance_accepted(
        tmp_path, disclosure_bundle, kind, period):
    import math
    import shutil
    from market_trader import final_pipeline as p
    from market_trader.final_reporting import render_final_report
    root, source, snapshot, original = disclosure_bundle
    bundle = tmp_path/'study'; shutil.copytree(original, bundle)
    study = json.loads((bundle/'study.json').read_bytes())
    value = study['forecast_breakdowns'][kind][period][0]['mae']
    study['forecast_breakdowns'][kind][period][0]['mae'] = math.nextafter(value, math.inf)
    put(bundle/'study.json', study)
    (bundle/'report.html').write_bytes(render_final_report(study))
    reseal(bundle)
    with pytest.raises(ValueError, match='study metrics/history/source projection mismatch'):
        p.verify_final_study(bundle, source, snapshot, root, tmp_path/'verification')
    assert not (tmp_path/'verification').exists()


@pytest.mark.parametrize('mutation', ['study-role', 'source-role', 'copied-original'])
def test_development_context_is_bound_even_after_coherent_reseal(tmp_path, disclosure_bundle, mutation):
    import shutil
    from market_trader import final_pipeline as p
    from market_trader.final_reporting import render_final_report
    root, source, snapshot, original = disclosure_bundle
    bundle = tmp_path/'study'; shutil.copytree(original, bundle)
    if mutation == 'copied-original':
        (bundle/'ap8a-development-report.html').write_text('<html>forged development evidence</html>')
    else:
        study = json.loads((bundle/'study.json').read_bytes())
        study['development_context']['entries'][0]['role'] += ' revised'
        if mutation == 'source-role':
            study['source_inputs']['development_context'] = study['development_context']
            put(bundle/'source-inputs.json', study['source_inputs'])
        put(bundle/'study.json', study)
        (bundle/'report.html').write_bytes(render_final_report(study))
    reseal(bundle)
    with pytest.raises(ValueError):
        p.verify_final_study(bundle, source, snapshot, root, tmp_path/'verification')
    assert not (tmp_path/'verification').exists()


@pytest.mark.parametrize('mutation', ['missing', 'changed-study', 'changed-report', 'changed-baseline'])
def test_development_context_failures_precede_csv_import(tmp_path, monkeypatch, mutation):
    from market_trader import final_pipeline as p
    source, snapshot = synthetic_contract(tmp_path)
    if mutation == 'missing':
        (tmp_path/'acceptance/ap8c-20261204-v1/before.json').unlink()
    elif mutation == 'changed-baseline':
        put(tmp_path/'acceptance/ap8c-20261204-v1/before.json', dict(files={}))
    else:
        name = 'study.json' if mutation == 'changed-study' else 'report.html'
        (tmp_path/'studies/ap8a-development-20261122-v1'/name).write_text('{}')
    opened = []
    monkeypatch.setattr(p, '_import_source', lambda *a, **k: opened.append(a))
    with pytest.raises((ValueError, FileNotFoundError)):
        p.evaluate_final_study(source, snapshot, tmp_path, tmp_path/'study')
    assert opened == []
    assert not (tmp_path/'study').exists()


@pytest.mark.parametrize('base', [0., 1., 1e6])
def test_independent_float_audit_edges_match_disclosed_tolerances(base):
    import math
    from market_trader import final_pipeline as p
    # Independently locate adjacent representable values at the fixed threshold.
    def within(value):
        return abs(base-value) <= max(p.AUDIT_ABS_TOL, p.AUDIT_REL_TOL*max(abs(base), abs(value)))
    edge = p.AUDIT_ABS_TOL if not base else base/(1-p.AUDIT_REL_TOL)
    while not within(edge):
        edge = math.nextafter(edge, base)
    beyond = math.nextafter(edge, math.inf)
    while within(beyond):
        edge, beyond = beyond, math.nextafter(beyond, math.inf)
    produced = dict(row_count=1, mae=base, rmse=base, zero_mae=base, zero_rmse=base)
    p._audit_metrics(produced, dict(produced, mae=edge))
    with pytest.raises(ValueError, match='arithmetic'):
        p._audit_metrics(produced, dict(produced, mae=beyond))


@pytest.mark.parametrize('count', [True, 1., 2])
def test_independent_audit_counts_are_exact(count):
    from market_trader import final_pipeline as p
    with pytest.raises(ValueError, match='count'):
        p._audit_metrics(dict(row_count=1, mae=0.), dict(row_count=count, mae=0.))


def test_decimal_summary_strings_do_not_use_float_tolerances(tmp_path, disclosure_bundle, monkeypatch):
    from decimal import Decimal
    from market_trader import final_pipeline as p, final_audit
    root, source, snapshot, bundle = disclosure_bundle
    original = final_audit.audit_ledger
    def differently_formatted(*a, **k):
        summary = original(*a, **k)
        summary['net_points'] = format(Decimal(summary['net_points']), '.30f')
        return summary
    monkeypatch.setattr(final_audit, 'audit_ledger', differently_formatted)
    with pytest.raises(ValueError, match='independent Decimal ledger summary mismatch'):
        p.verify_final_study(bundle, source, snapshot, root, tmp_path/'verification')
    assert not (tmp_path/'verification').exists()
