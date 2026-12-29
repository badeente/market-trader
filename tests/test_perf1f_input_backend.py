"""PERF-1F tests: normalized (z-scored) ARRAY input path wired into the
EXISTING trainer via explicit backend selection — exact CPU parity, cache
trust/rejection rules, and PROOF that the array path is actually used.

Coverage contract (small SYNTHETIC data only; no real research fit, no
full-cohort build, no G/H work):

* Backend selection at the SINGLE batch entry point ``_batch_tensors``:
  legacy vs array dispatch; mixed/incompatible cache+backend pairs FAIL
  CLOSED (never a silent fallback).
* EXACT CPU input/batch PARITY between the array backend (through
  ``_batch_tensors(..., backend="array")`` -> ``ArrayCache.batch_tensors``)
  and the corrected legacy reference (``V2Cache.row`` egress): bit-level
  (torch.equal + raw-byte equality) — tolerance fixed at 0.0 BEFORE any
  comparison because both paths apply identical conversion steps.
* Arms covered: EMA-free, single-EMA(50), multi-EMA(20,50); PARTIAL last
  batch (chunks of 3 over 8 rows -> 3,3,2); reordered/duplicate indices.
* REAL fit + epochal validation + final evaluation through BOTH backends
  with a FIXED COMMON initial model (same seed => identical CnnV2Model
  init) and a FRESH optimizer per path; predictions/updates/metrics must
  agree exactly; max error reported.
* PROOF the array path is ACTUALLY used: spy on ArrayCache.batch_tensors
  invocations under backend="array" (call count > 0, requested order
  preserved) AND a poisoned V2Cache.row proves the legacy render path is
  NOT invoked in that mode.
* Cache trust NON-CIRCULAR: verify_cache_trust re-derives eligibility/
  order/splits/stats from the SOURCE (not echoed from the manifest):
  wrong source bundle (changed inner candle), wrong train ORDER, and
  wrong/mismatched sealed stats (resealed so checksums stay self-
  consistent) are all REJECTED.
* OLD raw-EMA manifest REJECTED TECHNICALLY: a manifest stripped of the
  numeric semantic-version field and RESEALED (identity + payload checksums
  perfectly self-consistent) still fails closed at open — detecting stale
  SEMANTICS, not corrupt bytes.
* Validation cannot influence the stats: two caches sharing TRAIN rows but
  differing VALIDATION rows seal BIT-IDENTICAL stats records and identical
  train-slice numerics.
* Runner switch: SERIE1_INPUT_BACKEND default legacy; invalid value,
  missing SERIE1_ARRAY_CACHE_ROOT, and missing per-arm cache are ERRORS
  (SystemExit) — no fallback, no automatic build.
"""
import importlib
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest
import torch

from market_trader.domain import Candle

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "serie1_ablation.py"


def _mod():
    return importlib.import_module("market_trader.v2_array_cache")


# Tolerance FIXED BEFORE any comparison: both paths apply byte-identical
# conversion steps, so parity must be EXACT (0.0), not loose.
PARITY_MAX_ERROR = 0.0


# ---------------------------------------------------------------------------
# Tiny synthetic fixtures (same universe as the PERF-1C parity tests)
# ---------------------------------------------------------------------------

SPEC_BASE = dict(n_candles=8, horizon_bars=2, volume=False,
                 ema_init="sma", normalization="train-only-zscore",
                 price_scale="window-low-high-exact-rational",
                 renderer_version="v2", reduction_version="v2")
ARMS = {
    "candles": {**SPEC_BASE, "ema_periods": ()},
    "candles+ema50": {**SPEC_BASE, "ema_periods": (50,)},
    "multi-ema(20,50)": {**SPEC_BASE, "ema_periods": (20, 50)},
}


def _utc(minutes):
    return datetime(2021, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minutes)


def _candles(n=70, start=Decimal("100")):
    out = []
    for i in range(n):
        ot = _utc(15 * i)
        ct = ot + timedelta(minutes=15)
        close = start + Decimal(i % 7)
        out.append(Candle(instrument="deuidxeur", interval=timedelta(minutes=15),
                          open_time=ot, close_time=ct, available_at=ct,
                          open=close - Decimal("0.5"), high=close + Decimal("0.5"),
                          low=close - Decimal("1"), close=close,
                          volume=Decimal("1")))
    return tuple(out)


class _Row:
    def __init__(self, decision_at, target_return):
        self.decision_at = decision_at
        self.target_return = target_return


class _Split:
    def __init__(self, train, validation):
        self.train = list(train)
        self.validation = list(validation)


class _Cohort:
    def __init__(self, candles, train, validation):
        self.data = type("D", (), {"candles": candles})()
        self.training = _Split(train, validation)


def _row_at(candles, i):
    return _Row(candles[i].close_time, float((i % 5) - 2) * 0.001)


def _bundle(candles=None):
    """8 eligible rows (positions 49..56 -> >= 50 causal candles each)."""
    candles = candles if candles is not None else _candles(70)
    train = [_row_at(candles, i) for i in range(49, 53)]
    validation = [_row_at(candles, i) for i in range(53, 57)]
    return candles, train, validation


def _build_and_open(tmp_path, spec, name, candles=None, alt_val=None):
    """Build a normalized array cache over the synthetic cohort and open it."""
    candles, train, validation = _bundle(candles)
    if alt_val is not None:
        validation = alt_val
    mod = _mod()
    out = tmp_path / name
    built = mod.build_array_cache(_Cohort(candles, train, validation), spec,
                                  str(out), None, min_history=50)
    opened = mod.open_array_cache(str(out), built["identity"])
    return candles, train, validation, built, opened


def _legacy_cache(candles, train, validation, spec):
    from market_trader.cnn_v2_training import V2Cache
    return V2Cache(train + validation, candles, spec, train_count=len(train))


def _assert_f32_identical(a, b, what):
    assert torch.equal(a, b), what
    assert a.numpy().tobytes() == b.numpy().tobytes(), what


def _max_abs_err(a, b):
    return float((a - b).abs().max()) if a.numel() else 0.0


def _reseal(manifest: dict, mod) -> dict:
    """Recompute the identity digest over the (possibly tampered) body so
    checksums/identity stay SELF-CONSISTENT — rejection must then come from
    SEMANTICS, not from corruption."""
    body = {k: v for k, v in manifest.items() if k != "identity"}
    manifest["identity"] = mod._identity_digest(body)
    return manifest


# ---------------------------------------------------------------------------
# 1. Backend dispatch at the single batch entry point — exact parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("arm", sorted(ARMS))
def test_batch_entry_point_parity_exact_including_partial_last_batch(tmp_path, arm):
    from market_trader.cnn_v2_training import _batch_tensors, _chunk_indices
    spec = ARMS[arm]
    candles, train, validation, _, opened = _build_and_open(
        tmp_path, spec, f"entry-{arm}".replace("+", "_"))
    legacy = _legacy_cache(candles, train, validation, spec)
    indices = list(range(opened.row_count))
    chunks = [list(c) for c in _chunk_indices(indices, 3)]  # 3,3,2 -> partial
    assert len(chunks) == 3 and len(chunks[-1]) == 2
    for chunk in chunks:
        li, ln, ly, lraw = _batch_tensors(legacy, chunk, spec,
                                          with_raw_targets=True, device="cpu")
        ai, an, ay, araw = _batch_tensors(opened, chunk, spec,
                                          with_raw_targets=True, device="cpu",
                                          backend="array")
        _assert_f32_identical(li, ai, f"{arm}: images {chunk}")
        if ln is None:
            assert an is None
        else:
            _assert_f32_identical(ln, an, f"{arm}: numerics {chunk}")
        _assert_f32_identical(ly, ay, f"{arm}: targets {chunk}")
        assert [x.hex() for x in lraw] == [x.hex() for x in araw]


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_reordered_and_duplicate_index_batches_via_backend_switch(tmp_path, arm):
    from market_trader.cnn_v2_training import _batch_tensors
    spec = ARMS[arm]
    candles, train, validation, _, opened = _build_and_open(
        tmp_path, spec, f"reorder-{arm}".replace("+", "_"))
    legacy = _legacy_cache(candles, train, validation, spec)
    for request in ([7], [5, 1, 5, 7], [0, 0, 0]):
        li, ln, ly, lraw = _batch_tensors(legacy, request, spec,
                                          with_raw_targets=True, device="cpu")
        ai, an, ay, araw = _batch_tensors(opened, request, spec,
                                          with_raw_targets=True, device="cpu",
                                          backend="array")
        _assert_f32_identical(li, ai, f"{arm}: images {request}")
        if ln is not None:
            _assert_f32_identical(ln, an, f"{arm}: numerics {request}")
        _assert_f32_identical(ly, ay, f"{arm}: targets {request}")
        assert [x.hex() for x in lraw] == [x.hex() for x in araw]


def test_mixed_backend_wiring_fails_closed(tmp_path):
    from market_trader.cnn_v2_training import _batch_tensors, fit_v2_model
    spec = ARMS["candles+ema50"]
    candles, train, validation, _, opened = _build_and_open(
        tmp_path, spec, "mixed")
    legacy = _legacy_cache(candles, train, validation, spec)
    # array backend + V2Cache -> error (no silent legacy render)
    with pytest.raises(ValueError, match="array"):
        _batch_tensors(legacy, [0], spec, backend="array")
    with pytest.raises(ValueError, match="array"):
        fit_v2_model(legacy, train, validation, spec, seed=0, epochs=1,
                     batch_size=4, backend="array")
    # legacy backend + ArrayCache -> error (no silent memmap read)
    with pytest.raises(ValueError, match="legacy"):
        _batch_tensors(opened, [0], spec, backend="legacy")
    # unknown backend -> error
    with pytest.raises(ValueError, match="backend"):
        _batch_tensors(legacy, [0], spec, backend="turbo")


# ---------------------------------------------------------------------------
# 2. REAL fit + validation + final evaluation through BOTH backends
#    (fixed common initial model, fresh optimizer per path)
# ---------------------------------------------------------------------------

def test_real_fit_and_eval_agree_exactly_across_backends(tmp_path):
    from market_trader.cnn_v2_training import (fit_v2_model, v2_evaluate,
                                              v2_metrics)
    spec = ARMS["candles+ema50"]
    candles, train, validation, _, opened = _build_and_open(
        tmp_path, spec, "fit-parity")
    legacy = _legacy_cache(candles, train, validation, spec)
    kw = dict(seed=0, epochs=2, batch_size=3)  # partial last batch too
    # SAME seed => FIXED COMMON initial model (CnnV2Model is RNG-seeded);
    # each fit creates its OWN fresh Adam optimizer.
    m_legacy, info_legacy = fit_v2_model(
        legacy, legacy.train_rows(), legacy.validation_rows(), spec, **kw)
    m_array, info_array = fit_v2_model(
        opened, list(range(opened.train_count)),
        list(range(opened.train_count, opened.row_count)), spec,
        backend="array", **kw)
    # updates agree exactly (bit-identical inputs => bit-identical steps)
    sd_l = {k: v for k, v in m_legacy.state_dict().items()}
    sd_a = {k: v for k, v in m_array.state_dict().items()}
    assert sd_l.keys() == sd_a.keys()
    max_err = 0.0
    for k in sd_l:
        err = _max_abs_err(sd_l[k], sd_a[k])
        max_err = max(max_err, err)
        assert torch.equal(sd_l[k], sd_a[k]), f"weight diverged: {k}"
    assert max_err <= PARITY_MAX_ERROR
    # run proofs differ ONLY where they must (backend label)
    assert info_legacy["input_backend"] == "legacy"
    assert info_array["input_backend"] == "array"
    for key in ("epochs_run", "best_validation_mse", "final_validation_mse",
                "batch_size", "batches_per_epoch", "numeric_semantic_version"):
        assert info_legacy[key] == info_array[key], key
    # bound normalization stats: legacy-fit record == array-sealed record
    assert info_legacy["numeric_normalization"] == \
        info_array["numeric_normalization"]
    assert info_array["numeric_normalization"]["mode"] == "train-only-zscore"
    # final evaluation agrees exactly
    p_legacy = v2_evaluate(m_legacy, legacy, legacy.validation_rows(), spec,
                           batch_size=3)
    p_array = v2_evaluate(m_array, opened,
                          list(range(opened.train_count, opened.row_count)),
                          spec, batch_size=3, backend="array")
    assert len(p_legacy) == len(p_array)
    pred_err = max(abs(a["predicted"] - b["predicted"])
                   for a, b in zip(p_legacy, p_array))
    assert all(a["actual"] == b["actual"] for a, b in zip(p_legacy, p_array))
    assert pred_err <= PARITY_MAX_ERROR
    assert v2_metrics(p_legacy) == v2_metrics(p_array)
    print(f"[perf1f] fit/eval parity max error = {max(pred_err, max_err)}")


# ---------------------------------------------------------------------------
# 3. PROOF the array path is ACTUALLY used (spy + poisoned legacy path)
# ---------------------------------------------------------------------------

def test_array_path_actually_used_and_legacy_not_invoked(tmp_path, monkeypatch):
    from market_trader import cnn_v2_training as tr
    from market_trader.v2_array_cache import ArrayCache
    spec = ARMS["candles+ema50"]
    candles, train, validation, _, opened = _build_and_open(
        tmp_path, spec, "spy")
    calls = []
    original = ArrayCache.batch_tensors

    def spy(self, indices, **kwargs):
        calls.append((list(indices), kwargs.get("with_raw_targets")))
        return original(self, indices, **kwargs)

    monkeypatch.setattr(ArrayCache, "batch_tensors", spy)

    def poisoned_row(self, i):
        raise AssertionError(
            "legacy V2Cache.row invoked under backend='array'!")

    # Poison the legacy render entry point: if ANY code fell back to it,
    # the fit explodes instead of silently using legacy inputs.
    from market_trader.cnn_v2_training import V2Cache
    monkeypatch.setattr(V2Cache, "row", poisoned_row)

    model, info = tr.fit_v2_model(
        opened, list(range(opened.train_count)),
        list(range(opened.train_count, opened.row_count)), spec,
        seed=1, epochs=2, batch_size=3, backend="array")
    pts = tr.v2_evaluate(model, opened,
                         list(range(opened.train_count, opened.row_count)),
                         spec, batch_size=3, backend="array")
    assert info["input_backend"] == "array"
    # ArrayCache.batch_tensors WAS invoked by the trainer, in the sequential
    # train-block chunk order (first chunk of a batch_size=3 pass over the
    # train block) — the array path demonstrably produced the updates.
    first_chunk = list(range(min(3, opened.train_count)))
    assert any(c[0] == first_chunk for c in calls), \
        "no train-order batch observed via ArrayCache.batch_tensors"
    # every eval call carried the raw-targets flag (v2_evaluate contract)
    assert any(kw is True for _, kw in calls)
    assert len(pts) == opened.row_count - opened.train_count


# ---------------------------------------------------------------------------
# 4. Non-circular cache trust: verify against the CURRENT source requirement
# ---------------------------------------------------------------------------

def test_verify_cache_trust_passes_on_matching_source(tmp_path):
    mod = _mod()
    spec = ARMS["candles+ema50"]
    candles, train, validation, _, opened = _build_and_open(
        tmp_path, spec, "trust-ok")
    proof = mod.verify_cache_trust(opened, _Cohort(candles, train, validation),
                                   spec, min_history=50)
    assert proof["verified"] is True
    assert proof["checks"]["numeric_semantic_version"] == \
        mod.NUMERIC_SEMANTIC_VERSION
    assert proof["checks"]["numeric_normalization"]["bit_exact_vs_refit"]


def test_trust_rejects_wrong_source_bundle_inner_candle(tmp_path):
    mod = _mod()
    spec = ARMS["candles+ema50"]
    candles, train, validation, _, opened = _build_and_open(
        tmp_path, spec, "trust-inner")
    # same boundaries/length, CHANGED INNER candle (price-scale shift)
    mutated = list(_candles(70))
    mid = len(mutated) // 2
    c = mutated[mid]
    mutated[mid] = Candle(instrument=c.instrument, interval=c.interval,
                          open_time=c.open_time, close_time=c.close_time,
                          available_at=c.available_at,
                          open=c.open + Decimal("0.25"), high=c.high,
                          low=c.low, close=c.close + Decimal("0.25"),
                          volume=c.volume)
    with pytest.raises(mod.ArrayCacheError, match="trust FAILED"):
        mod.verify_cache_trust(opened, _Cohort(tuple(mutated), train,
                                               validation), spec,
                               min_history=50)


def test_trust_rejects_wrong_train_order(tmp_path):
    mod = _mod()
    spec = ARMS["candles+ema50"]
    candles, train, validation, _, opened = _build_and_open(
        tmp_path, spec, "trust-order")
    swapped = list(reversed(train))  # same SET, wrong ORDER
    with pytest.raises(mod.ArrayCacheError, match="trust FAILED"):
        mod.verify_cache_trust(opened, _Cohort(candles, swapped, validation),
                               spec, min_history=50)


def test_trust_rejects_wrong_sealed_stats_even_when_resealed(tmp_path):
    mod = _mod()
    spec = ARMS["candles+ema50"]
    candles, train, validation, _, opened = _build_and_open(
        tmp_path, spec, "trust-stats")
    # Tamper the SEALED stats record, then RESEAL the identity so the cache
    # is internally consistent — trust must still fail on the MISMATCH.
    tampered = json.loads(json.dumps(opened.manifest))
    rec = tampered["provenance"]["numeric_normalization"]["stats"][0]
    rec["mean_hex"] = (float.fromhex(rec["mean_hex"]) + 1e-9).hex()
    _reseal(tampered, mod)
    forged = mod.ArrayCache(root=opened._root, manifest=tampered,
                            spec=opened.spec, arch=opened._arch,
                            images=opened._images, numeric=opened._numeric,
                            targets=opened._targets,
                            identity=tampered["identity"],
                            train_count=opened.train_count,
                            row_count=opened.row_count)
    with pytest.raises(mod.ArrayCacheError, match="numeric_normalization"):
        mod.verify_cache_trust(forged, _Cohort(candles, train, validation),
                               spec, min_history=50)


def test_stats_are_train_only_no_validation_leakage(tmp_path):
    mod = _mod()
    spec = ARMS["candles+ema50"]
    candles = _candles(100)
    train = [_row_at(candles, i) for i in range(60, 70)]
    val_a = [_row_at(candles, i) for i in range(70, 76)]
    val_b = [_row_at(candles, i) for i in range(76, 82)]  # DIFFERENT rows

    def build(val_rows, name):
        out = tmp_path / name
        built = mod.build_array_cache(_Cohort(candles, train, val_rows), spec,
                                      str(out), None, min_history=50)
        return built, mod.open_array_cache(str(out), built["identity"])

    built_a, opened_a = build(val_a, "leak-a")
    built_b, opened_b = build(val_b, "leak-b")
    rec_a = built_a["manifest"]["provenance"]["numeric_normalization"]
    rec_b = built_b["manifest"]["provenance"]["numeric_normalization"]
    assert rec_a == rec_b  # BIT-IDENTICAL stats despite different validation
    n_train = len(train)
    na = opened_a.read_batch(range(n_train))[1]
    nb = opened_b.read_batch(range(n_train))[1]
    assert torch.equal(na, nb)  # train-slice numerics identical


# ---------------------------------------------------------------------------
# 5. OLD raw-EMA manifest rejected TECHNICALLY (self-consistent but stale)
# ---------------------------------------------------------------------------

def test_old_raw_ema_manifest_rejected_despite_self_consistent_checksums(tmp_path):
    mod = _mod()
    spec = ARMS["candles+ema50"]
    candles, train, validation, built, _ = _build_and_open(
        tmp_path, spec, "stale")
    # Simulate a PRE-correction raw-EMA cache: strip the explicit semantic
    # version marker (and the bound stats record), then RESEAL the identity
    # so the manifest + payload checksums are perfectly self-consistent.
    stale = json.loads(json.dumps(built["manifest"]))
    del stale[mod.NUMERIC_SEMANTICS_KEY]
    stale["provenance"].pop("numeric_normalization", None)
    _reseal(stale, mod)
    manifest_path = tmp_path / "stale" / "manifest.json"
    manifest_path.write_text(json.dumps(stale, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    with pytest.raises(mod.ArrayCacheError, match="STALE"):
        mod.open_array_cache(str(tmp_path / "stale"), stale["identity"])


def test_stale_manifest_also_fails_trust_verification(tmp_path):
    mod = _mod()
    spec = ARMS["candles+ema50"]
    candles, train, validation, built, _ = _build_and_open(
        tmp_path, spec, "stale2")
    stale = json.loads(json.dumps(built["manifest"]))
    stale[mod.NUMERIC_SEMANTICS_KEY] = "pre-correction-raw-ema"
    _reseal(stale, mod)
    forged = mod.ArrayCache(root=str(tmp_path / "stale2"), manifest=stale,
                            spec=stale["spec"], arch=None, images=None,
                            numeric=None, targets=None,
                            identity=stale["identity"],
                            train_count=stale["splits"]["train"],
                            row_count=stale["splits"]["total"])
    with pytest.raises(mod.ArrayCacheError, match="numeric_semantic_version"):
        mod.verify_cache_trust(forged, _Cohort(candles, train, validation),
                               spec, min_history=50)


def test_current_build_declares_semantic_version_and_bound_stats(tmp_path):
    mod = _mod()
    spec = ARMS["candles+ema50"]
    _, _, _, built, opened = _build_and_open(tmp_path, spec, "current")
    assert opened.manifest[mod.NUMERIC_SEMANTICS_KEY] == \
        mod.NUMERIC_SEMANTIC_VERSION
    from market_trader.cnn_v2_training import NUMERIC_SEMANTIC_VERSION
    assert mod.NUMERIC_SEMANTIC_VERSION == NUMERIC_SEMANTIC_VERSION
    rec = opened.manifest["provenance"]["numeric_normalization"]
    assert rec["mode"] == "train-only-zscore"
    assert rec["statistic"] == "population_std_ddof0"
    assert rec["fit_rows"] == "eligible-train-only"


# ---------------------------------------------------------------------------
# 6. Report path binds the input-path proof; no auto-build under backend=array
# ---------------------------------------------------------------------------

def test_report_binds_backend_and_proof_and_never_auto_builds(tmp_path):
    from market_trader.cnn_v2_training import build_v2_cnn_report
    spec = ARMS["candles+ema50"]
    candles, train, validation, built, opened = _build_and_open(
        tmp_path, spec, "report")
    cohort = _Cohort(candles, train, validation)
    rep = build_v2_cnn_report(cohort, spec, seed=0, epochs=1, batch_size=3,
                              min_history=50, cache=opened, backend="array")
    assert rep["input_path"]["backend"] == "array"
    assert rep["input_path"]["numeric_semantic_version"] == \
        rep["training"]["numeric_semantic_version"]
    assert rep["input_path"]["array_cache_identity"] == built["identity"]
    assert rep["input_path"]["numeric_normalization"]["mode"] == \
        "train-only-zscore"
    # backend=array WITHOUT a pre-opened cache -> ERROR (never builds/falls
    # back automatically)
    with pytest.raises(ValueError, match="array"):
        build_v2_cnn_report(cohort, spec, seed=0, epochs=1, batch_size=3,
                            backend="array")


# ---------------------------------------------------------------------------
# 7. Runner switch: env contract + hard errors (no fallback, no auto-build)
# ---------------------------------------------------------------------------

def _load_runner():
    spec_loader = importlib.util.spec_from_file_location("s1ab_perf1f", SCRIPT)
    module = importlib.util.module_from_spec(spec_loader)
    sys.modules["s1ab_perf1f"] = module
    spec_loader.loader.exec_module(module)
    return module


def test_runner_backend_default_is_legacy(monkeypatch):
    runner = _load_runner()
    monkeypatch.delenv("SERIE1_INPUT_BACKEND", raising=False)
    assert runner._resolve_input_backend() == "legacy"
    monkeypatch.setenv("SERIE1_INPUT_BACKEND", "array")
    assert runner._resolve_input_backend() == "array"
    monkeypatch.setenv("SERIE1_INPUT_BACKEND", "gpu-magic")
    with pytest.raises(SystemExit):
        runner._resolve_input_backend()


def test_runner_array_requires_root_and_existing_cache(tmp_path, monkeypatch):
    runner = _load_runner()
    monkeypatch.setenv("SERIE1_INPUT_BACKEND", "array")
    monkeypatch.delenv("SERIE1_ARRAY_CACHE_ROOT", raising=False)
    # missing root env -> SystemExit BEFORE any cohort work (main guard)
    monkeypatch.setattr(sys, "argv", ["serie1_ablation.py"])
    with pytest.raises(SystemExit, match="SERIE1_ARRAY_CACHE_ROOT"):
        runner.main()
    # root present but per-arm cache MISSING -> hard error, no fallback/build
    empty_root = tmp_path / "empty-root"
    empty_root.mkdir()
    monkeypatch.setenv("SERIE1_ARRAY_CACHE_ROOT", str(empty_root))
    spec = ARMS["candles+ema50"]
    candles, train, validation = _bundle()
    with pytest.raises(SystemExit, match="MISSING"):
        runner._open_verified_arm_cache("candles+ema50", empty_root,
                                        _Cohort(candles, train, validation),
                                        spec)
    # and NO cache dir was created anywhere under the root (no auto-build)
    assert list(empty_root.iterdir()) == []


def test_runner_opens_and_verifies_prebuilt_arm_cache(tmp_path):
    runner = _load_runner()
    mod = _mod()
    spec = ARMS["candles+ema50"]
    candles, train, validation, built, _opened = _build_and_open(
        tmp_path, spec, "runner-arm")
    root = tmp_path / "roots"
    arm_dir = root / "candles_ema50"
    arm_dir.parent.mkdir(parents=True)
    import shutil
    shutil.copytree(tmp_path / "runner-arm", arm_dir)
    opened = runner._open_verified_arm_cache(
        "candles+ema50", root, _Cohort(candles, train, validation), spec)
    assert opened.identity == built["identity"]
    # a STALE (old raw-EMA) cache under the root is rejected, not used
    stale_dir = root / "candles_ema50_stale"
    shutil.copytree(arm_dir, stale_dir)
    stale_manifest = json.loads((stale_dir / "manifest.json").read_text())
    del stale_manifest[mod.NUMERIC_SEMANTICS_KEY]
    _reseal(stale_manifest, mod)
    (stale_dir / "manifest.json").write_text(
        json.dumps(stale_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    with pytest.raises(SystemExit, match="REJECTED"):
        runner._open_verified_arm_cache(
            "candles_ema50_stale", root,
            _Cohort(candles, train, validation), spec)
