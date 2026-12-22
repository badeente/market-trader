"""AP9.4 aggregate/inventory bounds and failure-path descriptor ownership."""
import errno
import os
import pytest
from market_trader import experiment_jobs as jobs
from market_trader import control_results as results
from market_trader.control_drafts import DraftError
from tests.test_ap94_result_projection import _settled


@pytest.fixture
def reader_owners(monkeypatch):
    # Keep real append-only ownership lists after close() replaces reader.fds.
    # This observes actual opens without mocking any open/close operation.
    owners=[]
    original=results._SnapshotReader.__init__
    def initialize(reader):
        original(reader)
        owners.append(reader.fds)
    monkeypatch.setattr(results._SnapshotReader,'__init__',initialize)
    return owners


def assert_owned_descriptors_closed(owners):
    assert owners and all(owners), 'reader observation must capture actual opens'
    for descriptors in owners:
        for fd in descriptors:
            try:os.fstat(fd)
            except OSError as exc:assert exc.errno==errno.EBADF
            else:raise AssertionError(f'owned descriptor still open: {fd}')


@pytest.mark.parametrize('bound',['aggregate','entries','depth'])
def test_stat_preflight_rejects_before_artifact_body_hashing_and_closes_fds(tmp_path,monkeypatch,bound,reader_owners):
    control,_,job_id=_settled(tmp_path)
    record=jobs.read_job_metadata(control.queue,job_id)
    run=control.runs/record['run_id']
    if bound=='aggregate':
        size=sum((run/name).stat().st_size for name in ['config.json','run.json'])
        size+=sum(p.stat().st_size for p in (run/'artifacts').rglob('*') if p.is_file())
        monkeypatch.setattr(results,'_TOTAL_LIMIT',size-1)
    elif bound=='entries':monkeypatch.setattr(results,'_ENTRY_LIMIT',1)
    else:monkeypatch.setattr(results,'_DEPTH_LIMIT',0)
    original=results._SnapshotReader.read
    body_reads=[]
    def read(self,parent,name,*args,**kwargs):
        if name not in {'config.json','run.json','manifest.json'}:body_reads.append(name)
        return original(self,parent,name,*args,**kwargs)
    monkeypatch.setattr(results._SnapshotReader,'read',read)
    for _ in range(3):
        reader_owners.clear()
        with pytest.raises(DraftError) as caught:results.project_result(control,job_id)
        assert caught.value.status==409 and caught.value.message==results.MESSAGE_UNVERIFIABLE
        assert_owned_descriptors_closed(reader_owners)
    assert body_reads==[], 'budget must fail before reading/hash-retaining artifact bodies'


def test_month_limit_rejects_instead_of_silently_truncating(tmp_path,monkeypatch):
    control,_,job_id=_settled(tmp_path)
    monkeypatch.setattr(results,'_MONTHLY_LIMIT',1)
    with pytest.raises(DraftError) as caught:results.project_result(control,job_id)
    assert caught.value.message==results.MESSAGE_UNVERIFIABLE


@pytest.mark.parametrize('close_unrelated',[False,True])
def test_captured_projection_closes_all_descriptors_after_success(tmp_path,monkeypatch,close_unrelated,reader_owners):
    import tempfile
    control,_,job_id=_settled(tmp_path)
    unrelated=[tempfile.TemporaryFile() for _ in range(3)] if close_unrelated else []
    original=results._SnapshotReader.revalidate
    def revalidate(reader):
        for stream in unrelated:stream.close()
        return original(reader)
    monkeypatch.setattr(results._SnapshotReader,'revalidate',revalidate)
    try:
        for _ in range(3):
            reader_owners.clear()
            result=results.project_result(control,job_id)
            assert result['status']=='completed'
            assert len(reader_owners)==2
            assert_owned_descriptors_closed(reader_owners)
    finally:
        for stream in unrelated:stream.close()


def test_descriptor_assertion_rejects_a_real_open_handle(tmp_path):
    # Negative control: an observer that accepts everything must not pass.
    with (tmp_path/'owned-control').open('wb') as stream:
        fd=stream.fileno()
        with pytest.raises(AssertionError,match='owned descriptor still open'):
            assert_owned_descriptors_closed([[fd]])
    assert_owned_descriptors_closed([[fd]])
