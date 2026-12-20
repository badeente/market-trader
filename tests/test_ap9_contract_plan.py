"""AP9.0 specification gates; these do not prove an HTTP service exists."""
from pathlib import Path
import json
import pytest

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "specs" / "ap9_control_acceptance.json"


def test_ap90_has_a_machine_readable_contract():
    assert PLAN.is_file(), "AP9.0 machine-readable contract has not been supplied"
    contract = json.loads(PLAN.read_text())
    assert contract["format"] == "market-trader.ap9-control-contract.v1"
    assert contract["phase"] == "AP9.0"
    assert contract["implementation_delivered"] is False


def contract():
    return json.loads(PLAN.read_text())


def test_contract_keeps_current_safety_and_research_scope():
    c = contract()
    p = c["production"]
    assert p["allowed_networks"] == ["10.6.0.0/24", "10.10.1.0/24"]
    assert p["legacy_rollback_allowed_networks"] == ["10.6.0.0/24"]
    assert p["trust_forwarded_headers"] is False
    assert p["additional_web_login"] is False
    assert p["same_uid_is_a_sandbox"] is False
    assert p["training_enabled"] is p["worker_enabled"] is False
    assert p["new_control_port"] != p["old_viewer_port"]
    assert c["approved_read_parent"]["new_fit_authorized"] is False
    assert c["automatic_retry"] is False
    assert c["changed_scientific_fields"] == 1
    assert c["max_active_jobs"] == 1
    assert c["max_queued_jobs"] == 2
    assert c["job_budget"] == dict(wall_seconds=300, cpu_seconds=180, memory_mib=4096)


def test_case_ids_and_routes_are_unique_and_phase_bound():
    c = contract()
    cases = c["future_http_cases"] + c["later_acceptance_cases"]
    assert len({item["id"] for item in cases}) == len(cases)
    routes = c["routes"]
    assert len({(r["method"], r["path"]) for r in routes}) == len(routes)
    assert all(r["path"].startswith("/control/") for r in routes)
    assert all(r["phase"] != "AP9.0" for r in routes)
    assert all(r["method"] in ("GET", "POST") for r in routes)
    assert any(x["requires"] == "manual_vpn" for x in c["later_acceptance_cases"])
    assert any(x["requires"] == "separate_fit_approval" for x in c["later_acceptance_cases"])
    assert any(x["requires"] == "separate_deployment_approval" for x in c["later_acceptance_cases"])


@pytest.fixture
def synthetic_parent(tmp_path):
    """Use the existing synthetic executor; never read CSV or fit a model."""
    from market_trader.experiment_config import ExperimentConfig, experiment_config_payload
    from market_trader.experiment_registry import register_run
    from tests.test_experiment_registry import synthetic_executor
    payload = experiment_config_payload(ExperimentConfig(
        2, "synthetic AP9 parent", "not market evidence", 0,
        tmp_path / "must-not-read.csv", "sha256:" + "0" * 64, model_kind="mlp"))
    payload["version"] = 3
    payload["model"]["max_epochs"] = 20
    root = tmp_path / "parents"
    record = register_run(root, payload, executor=synthetic_executor)
    assert not Path(payload["source_csv"]).exists()
    return root, record, payload


@pytest.mark.parametrize("field,value", [
    ("model.learning_rate", "0.002"), ("model.weight_decay", "0.001"),
    ("model.max_epochs", 10), ("model.batch_size", 64),
    ("model.layers", [4, 8, 4, 1]),
])
def test_browser_parameter_choices_are_supported_by_existing_derivation(synthetic_parent, field, value):
    from market_trader.experiment_variants import derive_variant
    root, record, _ = synthetic_parent
    before = {str(f): f.read_bytes() for f in root.rglob("*") if f.is_file()}
    result = derive_variant(root, record["run_id"], {field: value},
                            name="synthetic variant", hypothesis="one field only")
    assert [x["field"] for x in result["changes"]] == [field]
    assert result["config"]["version"] == 3
    assert result["parent_config_sha256"] == record["config_sha256"]
    assert before == {str(f): f.read_bytes() for f in root.rglob("*") if f.is_file()}


def test_existing_queue_metadata_does_not_provide_idempotency(synthetic_parent, tmp_path):
    """Demonstrate the gap; this is NOT a passing AP9 idempotency acceptance."""
    from market_trader.experiment_jobs import submit_job
    root, record, payload = synthetic_parent
    queue = tmp_path / "synthetic-queue"
    registry = root  # AP5 requires parent_id inside the TARGET registry.
    run_dirs_before = {p.name for p in registry.glob("run-*")}
    metadata = {"submission_id": "same synthetic browser intent"}
    first = submit_job(queue, registry, payload, parent_id=record["run_id"], metadata=metadata)
    second = submit_job(queue, registry, payload, parent_id=record["run_id"], metadata=metadata)
    assert first["job_id"] != second["job_id"]
    assert {p.name for p in registry.glob("run-*")} == run_dirs_before
    assert all(job["status"] == "queued" for job in (first, second))


def test_queue_allows_more_than_browser_quota_without_adapter(synthetic_parent, tmp_path):
    from market_trader.experiment_jobs import submit_jobs
    _, _, payload = synthetic_parent
    queued = submit_jobs(tmp_path / "queue", tmp_path / "runs", [{"payload": payload}] * 3)
    assert len(queued) == 3
    assert contract()["max_queued_jobs"] == 2
    assert not (tmp_path / "runs").exists()


def test_queued_cancel_is_safe_without_starting_a_worker(synthetic_parent, tmp_path):
    from market_trader.experiment_jobs import submit_job, cancel_job
    _, _, payload = synthetic_parent
    queue, runs = tmp_path / "queue", tmp_path / "runs"
    queued = submit_job(queue, runs, payload, budget=contract()["job_budget"])
    cancelled = cancel_job(queue, queued["job_id"])
    assert cancelled["status"] == "cancelled"
    assert cancelled["run_id"] is None
    assert cancel_job(queue, queued["job_id"]) == cancelled
    assert not runs.exists()


def test_queue_rejects_symlink_location(synthetic_parent, tmp_path):
    from market_trader.experiment_jobs import submit_job
    _, _, payload = synthetic_parent
    target = tmp_path / "real-queue"
    target.mkdir(mode=0o700)
    link = tmp_path / "queue-link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError):
        submit_job(link, tmp_path / "runs", payload)


def test_parent_must_exist_in_target_registry_before_submission(synthetic_parent, tmp_path):
    from market_trader.experiment_jobs import submit_job
    _, record, payload = synthetic_parent
    queue = tmp_path / "never-created-queue"
    with pytest.raises(FileNotFoundError):
        submit_job(queue, tmp_path / "other-registry", payload, parent_id=record["run_id"])
    assert not queue.exists()


def test_cli_decimal_alias_requires_browser_semantic_noop_guard(synthetic_parent):
    """Existing CLI accepts lexical difference; AP9.2 must reject numeric no-op."""
    from decimal import Decimal
    from market_trader.experiment_variants import derive_variant
    root, record, _ = synthetic_parent
    result = derive_variant(root, record["run_id"], {"model.weight_decay": "0.00010"},
                            name="synthetic lexical alias", hypothesis="not a real variant")
    diff = result["changes"][0]
    assert diff["left"] != diff["right"]
    assert Decimal(diff["left"]) == Decimal(diff["right"])


@pytest.fixture
def future_control_client(tmp_path, request):
    """Executable AP9.1 HTTP contract, intentionally skipped until implemented.

    This is an in-process WSGI simulation, not a real VPN/socket acceptance.
    Every request uses synthetic empty state and both execution switches off.
    """
    import importlib.util
    import os
    if importlib.util.find_spec("market_trader.control_web") is None:
        pytest.skip("AP9.1 control service not implemented; HTTP behavior NOT verified")
    if any(importlib.util.find_spec(package) is None for package in ("flask", "flask_wtf")):
        pytest.skip("Optional AP9 control dependencies absent; dedicated control suite is required")
    from market_trader.control_web import create_app
    app = create_app({
        "TESTING": True,
        "SECRET_KEY": os.urandom(32),
        "CONTROL_STAGE": "AP9.1",
        "CONTROL_ORIGIN": "http://control.test:8087",
        "CONTROL_ALLOWED_NETWORKS": request.node.callspec.params["case"].get(
            "allowed_networks", contract()["production"]["allowed_networks"]),
        "CONTROL_STATE_ROOT": tmp_path / "private-test-control",
        "CONTROL_PARENT_CATALOG": [],
        "CONTROL_TRAINING_ENABLED": False,
        "CONTROL_WORKER_ENABLED": False,
        "WTF_CSRF_ENABLED": True,
    })
    assert app.config["CONTROL_TRAINING_ENABLED"] is False
    assert app.config["CONTROL_WORKER_ENABLED"] is False
    with app.test_client() as client:
        yield client
    assert not list(tmp_path.rglob("job-*"))
    assert not list(tmp_path.rglob("run-*"))


@pytest.mark.parametrize("case", contract()["future_http_cases"], ids=lambda c: c["id"])
def test_future_readonly_http_contract(future_control_client, case):
    response = future_control_client.open(
        case["path"], method=case["method"],
        base_url="http://" + case.get("host", "control.test:8087"),
        headers=case.get("headers", {}),
        environ_overrides={"REMOTE_ADDR": case["peer"]},
    )
    assert response.status_code == case["status"]
    assert "Access-Control-Allow-Origin" not in response.headers
    if response.status_code == 200:
        assert "no-store" in response.headers.get("Cache-Control", "")


def test_network_policy_amendment_retains_historic_evidence_and_scopes_new_access():
    c = contract()
    assert c['network_policy_amendment'] == dict(
        date='2026-12-19', authorization_message='1583901908647809155',
        scope='AP9.1/AP9.2 source policy only; no deployment or training approval')
    cases = {case['id']: case for case in c['future_http_cases']}
    for historic_id in ['HTTP-04', 'HTTP-07', 'HTTP-08']:
        assert cases[historic_id]['allowed_networks'] == ['10.6.0.0/24']
        assert cases[historic_id]['status'] == 403
    assert cases['HTTP-LAN-01']['peer'] == '10.10.1.20'
    assert cases['HTTP-LAN-01']['status'] == 200
    assert cases['HTTP-LAN-02']['peer'] == '10.10.2.20'
    assert cases['HTTP-LAN-02']['status'] == 403
    assert cases['HTTP-LAN-03']['peer'] == '127.42.0.8'
    assert cases['HTTP-LAN-03']['status'] == 403
    for case in c['future_http_cases']:
        assert case.get('allowed_networks', c['production']['allowed_networks']) in (
            ['10.6.0.0/24'], ['10.6.0.0/24', '10.10.1.0/24'])
    security = {case['id']: case for case in c['later_acceptance_cases']}
    assert 'historical_check_vpn_only' in security['SEC-01']
    assert 'historical_check_vpn_only' in security['SEC-02']
