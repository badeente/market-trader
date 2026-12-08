"""Synthetic historical-study metadata only; never raw market inputs."""
from pathlib import Path
from hashlib import sha256
import json
import pytest

PATHS={
 'AP8A':('studies/ap8a-development-20261122-v1','market-trader.ap8-study.v1','ap8a-development-robustness-v1',6),
 'AP8B':('studies/ap8b-rolling-development-20261129-v1','market-trader.ap8b-study.v1','ap8b-rolling-development-v1',4),
}

def make_synthetic_development_context(root):
    root=Path(root);files={}
    for stage,(relative,fmt,protocol,n) in PATHS.items():
        p=root/relative;p.mkdir(mode=0o700,parents=True,exist_ok=True)
        study=dict(format=fmt,protocol=protocol,status='complete',reserved_test_accessed=False,new_fit_count=4,
                   runs=[dict(run_id='run-'+format(i+(0 if stage=='AP8A' else 16),'032x')) for i in range(n)])
        if stage=='AP8A':study.update(test_metrics_computed=False,period=dict(train='2021-2023',validation='2024',reserved='2025'),reference_reuse_count=2)
        else:study.update(independent_final_test=False)
        (p/'study.json').write_text(json.dumps(study));(p/'report.html').write_text('<html><body>Synthetic '+stage+' development only</body></html>')
        for f in (p/'study.json',p/'report.html'):files[str(f.relative_to(root))]=sha256(f.read_bytes()).hexdigest()
    proof=root/'acceptance/ap8c-20261204-v1';proof.mkdir(parents=True,mode=0o700,exist_ok=True)
    (proof/'before.json').write_text(json.dumps(dict(files=files)))
    return files

def api():
    from market_trader.final_context import load_development_context
    return load_development_context


def test_complete_context_binds_all_old_studies_reports_and_roles(tmp_path):
    before=make_synthetic_development_context(tmp_path)
    result=api()(tmp_path)
    assert result['context']['format']=='market-trader.ap8c-development-context.v1'
    assert [x['stage'] for x in result['context']['entries']]==['AP8A','AP8B']
    assert [x['run_count'] for x in result['context']['entries']]==[6,4]
    assert all(x['period']=='2024' and x['new_fit_count']==4 for x in result['context']['entries'])
    assert result['context']['final_stage']==dict(stage='AP8C',period='2025',role='frozen final evaluation; no outcome-driven tuning')
    assert set(result['originals'])=={'ap8a-development-study.json','ap8a-development-report.html','ap8b-development-study.json','ap8b-development-report.html','development-preservation-baseline.json'}
    for row in result['context']['entries']:
        prefix=PATHS[row['stage']][0]
        assert row['study_sha256']==before[prefix+'/study.json']
        assert row['report_sha256']==before[prefix+'/report.html']


def test_changed_old_study_rejected_without_opening_any_csv(tmp_path,monkeypatch):
    make_synthetic_development_context(tmp_path)
    p=tmp_path/PATHS['AP8A'][0]/'study.json';p.write_text('{}')
    original=Path.open
    def no_csv(path,*a,**k):
        assert path.suffix!='.csv','reserved source was opened'
        return original(path,*a,**k)
    monkeypatch.setattr(Path,'open',no_csv)
    with pytest.raises(ValueError,match='preservation'):api()(tmp_path)


@pytest.mark.parametrize('case',['reserved','pending','format','protocol','fit-count','boolean-fit','duplicate-run','year'])
def test_coherently_rehashed_invalid_development_metadata_rejected(tmp_path,case):
    make_synthetic_development_context(tmp_path)
    p=tmp_path/PATHS['AP8A'][0]/'study.json';s=json.loads(p.read_text())
    if case=='reserved':s['reserved_test_accessed']=True
    elif case=='pending':s['status']='pending'
    elif case=='format':s['format']='market-trader.ap8c-study.v1'
    elif case=='protocol':s['protocol']='other'
    elif case=='fit-count':s['new_fit_count']=5
    elif case=='boolean-fit':s['new_fit_count']=True
    elif case=='duplicate-run':s['runs'][1]['run_id']=s['runs'][0]['run_id']
    else:s['period']['validation']='2025'
    p.write_text(json.dumps(s));b=tmp_path/'acceptance/ap8c-20261204-v1/before.json';v=json.loads(b.read_text());v['files'][str(p.relative_to(tmp_path))]=sha256(p.read_bytes()).hexdigest();b.write_text(json.dumps(v))
    with pytest.raises(ValueError):api()(tmp_path)


def test_symlink_and_oversized_historical_input_rejected(tmp_path):
    make_synthetic_development_context(tmp_path)
    p=tmp_path/PATHS['AP8B'][0]/'study.json';p.unlink();p.symlink_to(tmp_path/PATHS['AP8A'][0]/'study.json')
    with pytest.raises((ValueError,OSError)):api()(tmp_path)
    p.unlink()
    with p.open('wb') as f:f.truncate(16*1024*1024+1)
    with pytest.raises(ValueError):api()(tmp_path)
