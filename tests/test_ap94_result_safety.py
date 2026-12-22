"""AP9.4 bounded captured-artifact regressions, synthetic registries only."""
import json
import os
from pathlib import Path
import pytest
from market_trader import experiment_jobs as jobs
from market_trader import experiment_registry as registry
from market_trader import control_results as results
from market_trader.control_drafts import DraftError
from market_trader.workbench_data import WorkbenchData
from tests.test_ap94_result_projection import _settled
from tests.ap94_fixtures import encode,digest


def _artifact(control,job_id,name):
    record=jobs.read_job_metadata(control.queue,job_id)
    return control.runs/record['run_id']/'artifacts'/name


def _rewrite_summary(root,run_id):
    directory=root/run_id
    summary=json.loads((directory/'artifacts/summary.json').read_text())
    summary['trading']['mlp']['net_points']='99.9'
    data=encode(summary)
    (directory/'artifacts/summary.json').write_bytes(data)
    manifest=json.loads((directory/'artifacts/manifest.json').read_text())
    manifest['artifacts']['summary.json']=digest(data)
    raw=encode(manifest)
    (directory/'artifacts/manifest.json').write_bytes(raw)
    record=json.loads((directory/'run.json').read_text())
    record['manifest_sha256']=digest(raw)
    record['summary']=registry._selected_summary(summary)
    (directory/'run.json').write_bytes(encode(record))


def test_result_never_uses_legacy_filesystem_verifiers(tmp_path,monkeypatch):
    control,_,job_id=_settled(tmp_path)
    calls=[]
    def forbidden(*args,**kwargs):
        calls.append(True)
        raise AssertionError('unbounded legacy filesystem reader invoked')
    for name in ('read_run','compare_runs','_verified_record','_read_bytes'):
        monkeypatch.setattr(registry,name,forbidden)
    payload=results.project_result(control,job_id)
    assert payload['runs']['variant']['metrics']['net_points']=='12.5'
    assert payload['comparison']['compatible'] is True and calls==[]


@pytest.mark.parametrize('name,limit',[
    ('config.json',64*1024),('run.json',256*1024),
    ('artifacts/manifest.json',256*1024),('artifacts/summary.json',8*1024*1024),
    ('artifacts/model.json',32*1024*1024),
])
def test_oversize_refused_before_any_legacy_artifact_read(tmp_path,monkeypatch,name,limit):
    control,_,job_id=_settled(tmp_path)
    record=jobs.read_job_metadata(control.queue,job_id)
    target=control.runs/record['run_id']/name
    with target.open('r+b') as out:out.truncate(limit+1)  # sparse, not an allocation
    def forbidden(*args,**kwargs):raise AssertionError('legacy read reached before size refusal')
    monkeypatch.setattr(registry,'_read_bytes',forbidden)
    with pytest.raises(DraftError) as caught:results.project_result(control,job_id)
    assert caught.value.status==409 and caught.value.message==results.MESSAGE_UNVERIFIABLE


@pytest.mark.parametrize('kind',['symlink','fifo','hardlink'])
def test_unsafe_artifacts_are_refused_without_following_them(tmp_path,kind):
    control,_,job_id=_settled(tmp_path)
    target=_artifact(control,job_id,'model.json')
    outside=tmp_path/'outside.json'; original=target.read_bytes();outside.write_bytes(original)
    if kind=='symlink':
        target.unlink();target.symlink_to(outside)
    elif kind=='fifo':
        target.unlink();os.mkfifo(target,0o600)
    else:os.link(target,tmp_path/'second-link')
    with pytest.raises(DraftError) as caught:results.project_result(control,job_id)
    assert caught.value.status==409 and caught.value.message==results.MESSAGE_UNVERIFIABLE
    assert outside.read_bytes()==original


def test_copied_parent_still_matches_approved_catalog_pin(tmp_path):
    control,entry,job_id=_settled(tmp_path)
    _rewrite_summary(control.runs,entry['run_id'])
    # The rewrite is internally checksum-consistent but no longer the approved parent.
    assert registry.read_run(control.runs,entry['run_id'])['summary']['trading']['mlp']['net_points']=='99.9'
    with pytest.raises(DraftError) as caught:results.project_result(control,job_id)
    assert caught.value.message==results.MESSAGE_UNVERIFIABLE


def test_between_side_coherent_rewrite_cannot_mix_snapshot_generations(tmp_path,monkeypatch):
    control,entry,job_id=_settled(tmp_path)
    original=WorkbenchData._verified_projection
    calls=[]
    def project(self,*args,**kwargs):
        if not calls:
            _rewrite_summary(control.runs,entry['run_id'])
        calls.append(True)
        return original(self,*args,**kwargs)
    monkeypatch.setattr(WorkbenchData,'_verified_projection',project)
    with pytest.raises(DraftError) as caught:results.project_result(control,job_id)
    assert caught.value.message==results.MESSAGE_UNVERIFIABLE
    assert calls,'test must reach captured projection before controlled mutation'


def test_examples_sort_by_actual_instants_not_lexical_timezone_offsets(tmp_path):
    points=[{'at':'2024-01-01T00:00:00+00:00','predicted':'0.01','actual':'0.02'},
            {'at':'2024-01-01T01:00:00+02:00','predicted':'0.03','actual':'0.04'}]
    control,_,job_id=_settled(tmp_path,points=points)
    actual=results.project_result(control,job_id)['runs']['variant']['examples']['points']
    assert [p['at'] for p in actual]==[points[1]['at'],points[0]['at']]


def test_timezone_naive_examples_are_not_silently_assumed_utc(tmp_path):
    control,_,job_id=_settled(tmp_path,points=[{'at':'2024-01-01T00:00:00','predicted':'0.01','actual':'0.02'}])
    with pytest.raises(DraftError) as caught:results.project_result(control,job_id)
    assert caught.value.message==results.MESSAGE_UNVERIFIABLE
