"""AP9.4 producer-to-DOM contracts using real served scripts and HTTP JSON."""
import json
from pathlib import Path
import subprocess
import pytest
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
from tests.test_control_web import get
from tests.ap94_fixtures import BASE_SIGNATURE,INCOMPATIBLE_SIGNATURE,settle_job_naturally,rich_executor


def capture_consumer(tmp_path):
    # Deferred import avoids a module cycle with the existing HTTP smoke test.
    from tests.test_ap94_result_http import rich_parent,setup_stage,submit_job,JOBS
    parent,_=rich_parent(tmp_path)
    app,values=setup_stage(tmp_path,'AP9.4',parent)
    client=app.test_client();queue=values['CONTROL_WORK_ROOT']/'queue';runs=values['CONTROL_WORK_ROOT']/'runs'
    responses={}
    for key,signature,multiplier in [('compatible',BASE_SIGNATURE,2),('incompatible',INCOMPATIBLE_SIGNATURE,3),
                                     ('missing',{**BASE_SIGNATURE,'new_condition':None},1)]:
        job_id=submit_job(client,parent)
        settle_job_naturally(queue,runs,job_id,rich_executor(signature,equity_multiplier=multiplier))
        response=get(client,JOBS+'/'+job_id+'/result')
        assert response.status_code==200,response.text
        responses[key]=response.json['data']
    script=get(client,'/control/static/results.js');jobs_script=get(client,'/control/static/jobs.js')
    assert script.status_code==jobs_script.status_code==200
    return {'responses':responses,'script':script.text,'jobs_script':jobs_script.text}


@pytest.fixture(scope='module')
def producer(tmp_path_factory):
    return capture_consumer(tmp_path_factory.mktemp('ap94-producer'))


@pytest.mark.parametrize('case',['controls','summary','combined','direct','paging','race','missing'])
def test_actual_http_payload_to_result_dom(producer,case):
    completed=subprocess.run(['node',str(Path(__file__).with_name('ap94_result_contract_harness.cjs'))],
        input=json.dumps({'case':case,'script':producer['script'],'responses':producer['responses']}),
        text=True,capture_output=True,timeout=10)
    assert completed.returncode==0,completed.stdout+completed.stderr
    assert json.loads(completed.stdout)=={'case':case,'passed':True}


@pytest.mark.parametrize('case',['completed','ap93','queued','hostile'])
def test_served_job_script_result_links_are_phase_and_path_bound(producer,case):
    completed=subprocess.run(['node',str(Path(__file__).with_name('ap94_job_link_harness.cjs'))],
        input=json.dumps({'case':case,'script':producer['jobs_script']}),
        text=True,capture_output=True,timeout=10)
    assert completed.returncode==0,completed.stdout+completed.stderr
    assert json.loads(completed.stdout)=={'case':case,'passed':True}
