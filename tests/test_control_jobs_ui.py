"""AP9.3 served UI controls and actual JS lost-response/reload execution."""
import json
from pathlib import Path
import subprocess
import pytest
pytest.importorskip('flask')
pytest.importorskip('flask_wtf')
from tests.test_control_web import approved_parent, get
from tests.test_control_jobs import setup_app, submission


def test_preview_has_ack_and_jobs_recovery_page(tmp_path, approved_parent):
    app, _ = setup_app(tmp_path, approved_parent)
    client = app.test_client()
    body = submission(client)
    preview = get(client, '/control/drafts/' + body['draft_id'])
    assert preview.status_code == 200
    assert 'id="job-ack"' in preview.text and 'id="job-submit"' in preview.text
    assert '/control/static/jobs.js' in preview.text
    assert '<meta name="csrf-token"' in preview.text
    page = get(client, '/control/jobs')
    assert page.status_code == 200 and 'id="job-retry"' in page.text
    assert 'id="jobs-list"' in page.text


def test_actual_script_retains_exact_key_on_loss_and_reload(tmp_path, approved_parent):
    app, _ = setup_app(tmp_path, approved_parent)
    script = get(app.test_client(), '/control/static/jobs.js')
    assert script.status_code == 200
    harness = Path(__file__).with_name('control_jobs_js_harness.cjs')
    result = subprocess.run(['node', str(harness)], input=json.dumps({'script': script.text}),
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {'posts': 2, 'same_key': True, 'polls': 3, 'tabs': True,
                                     'conflict': True, 'rejected_cleared': True, 'stale_ignored': True,
                                     'csrf_message': True, 'visibility_resume': True}


def _css_rules(*names):
    """Merge declarations of all rules whose selector list contains an exact selector."""
    import re
    text = ''
    for name in names:
        text += (Path(__file__).resolve().parents[1] / 'src/market_trader/control_static' / name).read_text()
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.S)
    rules = {}
    for selectors, body in re.findall(r'(?m)^([^{}@]+)\{([^{}]*)\}', text):
        for selector in (s.strip() for s in selectors.split(',')):
            rules.setdefault(selector, '')
            rules[selector] += body.replace('\n', ' ') + ';'
    return rules


def test_ap93_ui_overflow_css_contract_wraps_job_text_and_buttons():
    """AP93-UI-OVERFLOW: unbreakable job ids must wrap at 320 px, not widen the page."""
    rules = _css_rules('control.css', 'drafts.css')
    flat = lambda selector: ''.join(rules.get(selector, '').split())
    for selector in ('#jobs-list', '#jobs-list li'):
        assert 'min-width:0' in flat(selector), selector
        assert 'max-width:100%' in flat(selector), selector
    assert 'overflow-wrap:anywhere' in flat('#jobs-list li')
    assert 'padding-left' in flat('#jobs-list') or 'padding:' in flat('#jobs-list')
    assert 'overflow-wrap:anywhere' in flat('#job-status')
    for selector in ('#jobs-list li button', 'button'):
        assert 'max-width:100%' in flat(selector), selector
        assert 'white-space:normal' in flat(selector), selector
    assert 'overflow-wrap:anywhere' in flat('button')
    assert 'flex-wrap:wrap' in flat('#jobs-list li')


def test_ap93_ui_overflow_css_wraps_unbroken_headings():
    """A 100-character unbroken draft name in the preview heading must not widen the page."""
    rules = _css_rules('control.css', 'drafts.css')
    for selector in ('h1', 'h2', 'h3'):
        assert 'overflow-wrap:anywhere' in ''.join(rules.get(selector, '').split()), selector
