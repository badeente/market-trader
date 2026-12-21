"""Real fixed worker lifecycle with both inherited leases, synthetic FIFO only."""
import json
from pathlib import Path
import sys
import pytest
from tests.test_experiment_jobs import _run_bounded_owner

SCRIPT = r'''
import errno, json, os, sys, time, resource
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from market_trader import experiment_jobs as jobs
from market_trader.experiment_config import ExperimentConfig, experiment_config_payload
root=Path(sys.argv[1]); queue=root/'queue'; runs=root/'runs'
host=jobs._root(root/'test-host-lease',create=True)
source=root/'input.fifo'; os.mkfifo(source)
payload=experiment_config_payload(ExperimentConfig(1,'synthetic FIFO','never fits',0,source,'sha256:'+'0'*64))
job=jobs.submit_job(queue,runs,payload,budget={'wall_seconds':6,'cpu_seconds':2,'memory_mib':512})
launch=jobs.subprocess.Popen; children=[]
def observe(command,**kwargs):
    assert command[:3]==[sys.executable,'-m','market_trader.experiment_job_worker']
    assert kwargs['pass_fds']==(int(kwargs['env']['MARKET_TRADER_WORKER_FD']),int(kwargs['env']['MARKET_TRADER_HOST_FD']))
    child=launch(command,**kwargs); children.append(child); return child
jobs.subprocess.Popen=observe
writer=None
try:
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(jobs.work_jobs,queue,total_seconds=9,host_lease_root=host)
        deadline=time.monotonic()+4
        while time.monotonic()<deadline:
            try:
                writer=os.open(source,os.O_WRONLY|os.O_NONBLOCK); break
            except OSError as error:
                if error.errno!=errno.ENXIO: raise
            assert not future.done(), 'fixed worker exited before FIFO reader'
            time.sleep(.01)
        assert writer is not None, 'reader not ready'
        record=jobs.read_job(queue,job['job_id']); assert record['run_id'] and record['status']=='running'
        limits=resource.prlimit(children[0].pid,resource.RLIMIT_AS)
        assert limits==(512*1024**2,512*1024**2)
        try:
            with jobs._lock(host,'.training.lock',nonblocking=True):
                raise AssertionError('live child lost global exclusion')
        except ValueError as exclusion:
            assert 'active' in str(exclusion)
        requested=jobs.cancel_job(queue,job['job_id']); assert requested['status']=='running' and requested['cancel_requested']
        result=future.result(timeout=9)
        final=jobs.read_job(queue,job['job_id'])
        assert final['status']=='cancelled' and final['run_id']==record['run_id']
        assert jobs.registry_api.read_run(runs,final['run_id'])['status']=='failed'
        assert children[0].returncode is not None and children[0].child_rusage is not None
        assert final['termination']['cpu_limit_exhausted'] is False
        try: os.waitpid(children[0].pid,os.WNOHANG)
        except ChildProcessError: pass
        else: raise AssertionError('controller did not exclusively reap')
        with jobs._lock(host,'.training.lock',nonblocking=True): pass
        print(json.dumps({'status':final['status'],'linked':True,'leases':2,'memory_bytes':limits[0]}))
finally:
    if writer is not None: os.close(writer)
'''


def test_native_fifo_cancel_retains_global_lease_caps_linkage_and_owned_reap(tmp_path):
    # Independently killable outer owner bounds even a hung controller thread.
    result = _run_bounded_owner([sys.executable, '-c', SCRIPT, str(tmp_path)], timeout=20)
    assert result.returncode == 0, (result.stdout + result.stderr).decode()
    assert json.loads(result.stdout) == dict(status='cancelled', linked=True, leases=2, memory_bytes=536870912)
