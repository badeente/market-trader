"""Phase-1 v2 training recipe (contract F2/F5/F8, B8 metric).

Composes the existing v2 building blocks into one bounded, deterministic
training recipe so a Serie-1 ablation run can be produced:

* inputs      -- ``chart_images_v2.render_candles`` + ``image_pixels_v2.
  tensor_values`` (candle-only RGB CHW) fused with the SEPARATE numeric EMA
  dense input from ``numeric_input.ema_features`` (contract F5/B5);
* architecture-- frozen per spec via ``cnn_v2.derive_architecture``;
* fit         -- bounded, deterministic MSE fit of ``cnn_v2_model.CnnV2Model``
  with early stopping on validation MSE;
* selection   -- validation-MSE is the PRIMARY metric (B8); the zero-return
  baseline is reported as a SEPARATE diagnostic and never folded in.

Purely additive module: the frozen v1 path (``image_neural``,
``image_neural_seeded``, ``image_training_data``, ``baseline``) is untouched.
"""
import hashlib
import json

import torch

from market_trader.chart_images_v2 import render_candles
from market_trader.cnn_v2 import derive_architecture
from market_trader.cnn_v2_model import CnnV2Model
from market_trader.image_pixels_v2 import tensor_values
from market_trader.image_spec import input_signature, validate_spec
from market_trader.numeric_input import ema_features

_FORMAT = "market-trader.cnn-v2-validation.v1"

# Resource bound mirroring the v1 recipe: refuse unbounded caches/runs.
MAX_V2_ROWS = 50_000

# Fit defaults (deterministic; recorded in the report's training info).
_LEARNING_RATE = 1e-2


def _require_bounded(count: int, what: str) -> int:
    if not isinstance(count, int) or count < 1 or count > MAX_V2_ROWS:
        raise ValueError(f"{what}: row count must be within 1..{MAX_V2_ROWS}")
    return count


def _causal_history_count(candles, decision_at) -> int:
    """Number of candles completed (close_time <= decision_at) — the causal
    history available at the decision moment."""
    return sum(1 for c in candles if c.close_time <= decision_at)


def _ema_vector(candles, periods, decision_at) -> tuple[float, ...]:
    """Numeric EMA vector: the EMA value at the decision candle per period.

    Uses ``numeric_input.ema_features`` STRICTLY and takes the LAST non-None
    entry (the value at the most recent usable candle). ``ema_features``
    refuses to fabricate values when the causal history is shorter than an
    EMA's warm-up, so this stays fail-closed: there is NO degraded fallback.
    Row eligibility (Andreas decision A) guarantees every cached row has at
    least ``max(ema_periods)`` causal candles, so the strict call never trips
    for an eligible row; an ineligible row that slips through raises instead
    of silently producing a wrong-length/warm-up EMA. Empty ``periods`` ->
    the empty tuple ('EMA off' arm of Serie 1).
    """
    periods = tuple(periods)
    if not periods:
        return ()
    out = []
    for period in periods:
        series = ema_features(candles, (period,), decision_at)[period]
        last = next((v for v in reversed(series) if v is not None), None)
        if last is None:
            raise ValueError(f"EMA period {period} produced no values")
        out.append(float(last))
    return tuple(out)


def v2_row_input(row, candles, spec: dict):
    """Build one v2 training input: (image_flat, numeric, target).

    image_flat is the flattened CHW tensor of the causally rendered candle
    chart; numeric is the separate EMA dense vector (contract F5); target is
    the forward-return label. Deterministic in (row, candles, spec).
    """
    spec = validate_spec(spec)
    decision_at = row.decision_at
    png = render_candles(candles, spec=spec, decision_at=decision_at)
    image_flat = tensor_values(png, spec=spec)
    numeric = _ema_vector(candles, spec.get("ema_periods", ()), decision_at)
    return image_flat, numeric, float(row.target_return)


class V2Cache:
    """In-memory cache of v2 row inputs, train-first then validation."""

    def __init__(self, rows, train_count: int, excluded_count: int = 0):
        self._rows = list(rows)
        self.row_count = len(self._rows)
        self.train_count = train_count
        self.excluded_count = excluded_count  # rows dropped by eligibility (A)

    def row(self, i: int):
        if not 0 <= i < self.row_count:
            raise IndexError(f"v2 cache row {i} out of range")
        return self._rows[i]


def build_v2_cache(cohort, spec: dict, *, min_history=None, cache_dir=None) -> V2Cache:
    """Render+tensor+EMA every ELIGIBLE cohort row once.

    Eligibility (Andreas decision A): a row is usable only if it has at least
    ``min_history`` causal candles (close_time <= decision_at). For a fair
    comparison pass the SHARED threshold — ``max(ema_periods)`` across the arms
    being compared — so BOTH arms consume the exact same eligible rows and no
    arm sees a degraded/warm-up EMA. When ``min_history`` is None it defaults
    to the spec's own ``max(ema_periods)`` (0 for the EMA-free arm). Ineligible
    rows are dropped and counted in ``excluded_count``; cache_dir is accepted
    for forward compatibility but correctness never depends on persistence.
    """
    del cache_dir  # persistence is optional; in-memory correctness suffices
    spec = validate_spec(spec)
    if min_history is None:
        min_history = max((int(p) for p in spec.get("ema_periods", ())), default=0)
    min_history = int(min_history)
    candles = cohort.data.candles
    train_rows = list(cohort.training.train)
    validation_rows = list(cohort.training.validation)

    def eligible(row):
        return _causal_history_count(candles, row.decision_at) >= min_history

    train_ok = [r for r in train_rows if eligible(r)]
    validation_ok = [r for r in validation_rows if eligible(r)]
    excluded = (len(train_rows) - len(train_ok)) + (len(validation_rows) - len(validation_ok))
    total = _require_bounded(len(train_ok) + len(validation_ok), "v2 cohort")
    rows = []
    for row in train_ok + validation_ok:
        image_flat, numeric, target = v2_row_input(row, candles, spec)
        rows.append((image_flat, numeric, target))
    if len(rows) != total:
        raise ValueError("v2 cache construction lost rows")
    return V2Cache(rows, train_count=len(train_ok), excluded_count=excluded)


def _assemble(cache: V2Cache, indices, spec: dict):
    """Tensors for the given cache row indices; images scaled to [0,1]."""
    arch = derive_architecture(spec)
    channels, height, width = arch["input_shape"]
    numeric_dim = arch["numeric_input_dim"]
    images = torch.empty((len(indices), channels, height, width),
                         dtype=torch.float32)
    numerics = (torch.empty((len(indices), numeric_dim), dtype=torch.float32)
                if numeric_dim else None)
    targets = torch.empty(len(indices), dtype=torch.float32)
    for k, i in enumerate(indices):
        image_flat, numeric, target = cache.row(i)
        images[k] = torch.tensor(image_flat, dtype=torch.float32).div_(255.0) \
            .reshape(channels, height, width)
        if numeric_dim and numerics is not None:
            if len(numeric) != numeric_dim:
                raise ValueError("numeric EMA dimension disagrees with spec")
            numerics[k] = torch.tensor(numeric, dtype=torch.float32)
        elif numeric:
            raise ValueError("unexpected numeric input for an EMA-free spec")
        targets[k] = torch.tensor(target, dtype=torch.float32)
    return images, numerics, targets


@torch.no_grad()
def _mse(model, images, numerics, targets) -> float:
    return float(torch.nn.functional.mse_loss(
        model(images, numerics), targets).item())


def fit_v2_model(cache: V2Cache, train, validation, spec: dict, *,
                 seed: int, epochs: int, patience=None):
    """Deterministic bounded MSE fit; returns (model, info).

    Full-batch Adam with NO shuffling, so the update sequence is a pure
    function of (cache, spec, seed, epochs). Model construction is itself
    RNG-seeded from ``seed`` (see CnnV2Model). Early stopping tracks the
    best validation MSE and restores the best weights; ``info`` reports the
    actually consumed epochs (F6), never just the budget.
    """
    validate_spec(spec)
    train = list(train)
    validation = list(validation)
    if not train:
        raise ValueError("train split must not be empty")
    if not validation:
        raise ValueError("validation split must not be empty")
    _require_bounded(len(train), "train split")
    _require_bounded(len(validation), "validation split")
    if len(train) != cache.train_count:
        raise ValueError("train split disagrees with the cache split counts")
    if cache.row_count - cache.train_count != len(validation):
        raise ValueError("validation split disagrees with the cache split counts")
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs: expected a positive int")
    if patience is not None and (not isinstance(patience, int) or patience < 1):
        raise ValueError("patience: expected a positive int or None")

    x_train, n_train, y_train = _assemble(cache, range(cache.train_count), spec)
    x_val, n_val, y_val = _assemble(
        cache, range(cache.train_count, cache.row_count), spec)

    model = CnnV2Model(spec, seed=int(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=_LEARNING_RATE)
    loss_fn = torch.nn.MSELoss()

    best_mse = float("inf")
    best_state = None
    stale = 0
    epochs_run = 0
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x_train, n_train), y_train)
        loss.backward()
        optimizer.step()
        epochs_run += 1
        val_mse = _mse(model, x_val, n_val, y_val)
        if val_mse < best_mse - 1e-12:
            best_mse = val_mse
            best_state = {k: v.detach().clone() for k, v in
                          model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if patience is not None and stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    info = {
        "epochs_run": epochs_run,
        "max_epochs": epochs,
        "best_validation_mse": float(best_mse),
        "final_validation_mse": float(_mse(model, x_val, n_val, y_val)),
        "learning_rate": _LEARNING_RATE,
        "optimizer": "adam",
        "loss": "mse_forward_return",
        "batch_size": len(train),
        "shuffled": False,
        "patience": patience,
        "early_stopped": bool(stale and patience is not None
                              and stale >= patience and epochs_run < epochs),
    }
    return model, info


def v2_metrics(points) -> dict:
    """Selection metrics (B8): validation-MSE is PRIMARY; the zero-return
    baseline is a separate diagnostic, never folded into the primary."""
    points = list(points)
    if not points:
        raise ValueError("metrics require at least one scored point")
    _require_bounded(len(points), "evaluation")
    sq_err = sum((p["predicted"] - p["actual"]) ** 2 for p in points)
    sq_base = sum(p["actual"] ** 2 for p in points)
    n = len(points)
    return {
        "row_count": n,
        "validation_mse": sq_err / n,
        "zero_return_mse": sq_base / n,
    }


def v2_evaluate(model, cache: V2Cache, validation, spec: dict) -> list:
    """Score each validation row (index train_count + j) with the fitted model."""
    validate_spec(spec)
    validation = list(validation)
    if not validation:
        raise ValueError("validation split must not be empty")
    start = cache.train_count
    if cache.row_count - start != len(validation):
        raise ValueError("validation split disagrees with the cache split counts")
    points = []
    for j, row in enumerate(validation):
        image_flat, numeric, target = cache.row(start + j)
        arch = derive_architecture(spec)
        channels, height, width = arch["input_shape"]
        image = torch.tensor(image_flat, dtype=torch.float32) \
            .div_(255.0).reshape(1, channels, height, width)
        num = None
        if arch["numeric_input_dim"]:
            num = torch.tensor(numeric, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            pred = float(model(image, num).item())
        points.append({"predicted": pred, "actual": float(target)})
    return points


def build_v2_cnn_report(cohort, spec: dict, *, seed: int, epochs: int,
                        cache_dir=None) -> dict:
    """Full in-memory v2 flow -> sealed validation report binding the spec."""
    spec = validate_spec(spec)
    cache = build_v2_cache(cohort, spec, cache_dir=cache_dir)
    model, info = fit_v2_model(cache, cohort.training.train,
                               cohort.training.validation, spec,
                               seed=seed, epochs=epochs)
    points = v2_evaluate(model, cache, cohort.training.validation, spec)
    validation = v2_metrics(points)
    report = {
        "format": _FORMAT,
        "spec_signature": input_signature(spec),
        "spec": spec,
        "model": {
            "architecture": derive_architecture(spec),
            "seed": int(seed),
        },
        "training": info,
        "validation": validation,
    }
    canonical = json.dumps(
        {"spec_signature": report["spec_signature"], "training": info,
         "validation": validation}, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")
    report["report_id"] = "sha256:" + hashlib.sha256(canonical).hexdigest()
    return report
