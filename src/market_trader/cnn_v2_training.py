"""Phase-1 v2 training recipe (contract F2/F5/F8, B8 metric) — MEMORY-BOUNDED.

Composes the existing v2 building blocks into one bounded, deterministic
training recipe so a Serie-1 ablation run can be produced:

* inputs      -- ``chart_images_v2.render_candles`` + ``image_pixels_v2.
  tensor_values`` (candle-only RGB CHW) fused with the SEPARATE numeric EMA
  dense input from ``numeric_input.ema_features`` (contract F5/B5);
* numeric norm-- the v2 spec has always declared ``normalization=
  "train-only-zscore"`` (part of every arm's input_signature), and the
  numeric dense input ACTUALLY honors it since the 2026-12 semantic
  correction: per EMA period, mean/population-std are fitted on the
  ELIGIBLE TRAIN rows ONLY (``fit_numeric_zscore``) and applied to every
  row's numeric (train AND validation) at packaging time
  (``V2Cache.row`` / the array-cache rebuild). The raw producers
  (``numeric_input.ema_features``, ``_ema_vector``, ``v2_row_input``) stay
  RAW by contract; a degenerate constant feature (train std == 0) fails
  closed instead of dividing by zero;
* architecture-- frozen per spec via ``cnn_v2.derive_architecture``;
* fit         -- bounded, deterministic MSE fit of ``cnn_v2_model.CnnV2Model``
  with early stopping on validation MSE;
* selection   -- validation-MSE is the PRIMARY metric (B8); the zero-return
  baseline is reported as a SEPARATE diagnostic and never folded in.

Memory bounding (3.8GB-laptop contract):

* ``build_v2_cache`` computes ONLY the eligible-row list + counts (cheap
  eligibility filtering on ``decision_at``); it NEVER pre-renders the cohort.
* ``V2Cache.row(i)`` renders row i's input ON DEMAND (PNG -> pixels -> EMA ->
  ``(image_flat, numeric, target)``) and retains nothing but that one row, so
  the in-memory footprint is bounded by one active mini-batch — never by the
  cohort size.
* ``fit_v2_model`` trains in sequential (deterministic, non-shuffled)
  mini-batches of at most ``batch_size`` rows; ``v2_evaluate`` scores
  validation rows in mini-batches too. Peak memory is therefore a function of
  ``batch_size``, not of the cohort.
* An OPTIONAL on-disk render cache (``cache_dir`` on ``build_v2_cache``) keyed
  by a stable per-row id lets repeated epochs/seeds skip re-rendering;
  correctness NEVER depends on it (missing/corrupt entries silently fall
  back to a fresh render).

Purely additive module: the frozen v1 path (``image_neural``,
``image_neural_seeded``, ``image_training_data``, ``baseline``) is untouched.
"""
import hashlib
import json
import math
import os
import pickle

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

# Memory-bounded default mini-batch size (peak RAM scales with this, not the
# cohort). Must be overridden downward on small-RAM machines if needed.
DEFAULT_BATCH_SIZE = 256


def _require_bounded(count: int, what: str) -> int:
    if not isinstance(count, int) or count < 1 or count > MAX_V2_ROWS:
        raise ValueError(f"{what}: row count must be within 1..{MAX_V2_ROWS}")
    return count


def _require_batch_size(batch_size) -> int:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) \
            or batch_size < 1:
        raise ValueError("batch_size: expected a positive int")
    return int(batch_size)


def _resolve_device(device) -> torch.device:
    """Resolve an OPTIONAL training device: 'cpu' (default) or a CUDA/ROCm
    device. Anything else, and any cuda request while torch.cuda is
    unavailable, raises ValueError."""
    try:
        dev = torch.device(device)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"device: unsupported value {device!r}") from exc
    if dev.type not in ("cpu", "cuda"):
        raise ValueError(f"device: expected 'cpu' or a cuda device, got {device!r}")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("device: cuda requested but torch.cuda.is_available() is False")
    return dev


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


# --- train-only z-score of the numeric EMA dense input (semantic correction,
# --- 2026-12: the spec field normalization="train-only-zscore" was declared
# --- in every v2 arm spec (and hashed into input_signature) but NEVER
# --- APPLIED — the numeric input fed the model raw price-scale EMA values.
# --- This implements the declared behavior; the RAW producers above stay
# --- untouched by contract, normalization happens at packaging time.) ---

_NORMALIZATION_MODE = "train-only-zscore"

# Explicit SEMANTIC VERSION of the corrected numeric input path. The declared
# spec ``input_signature`` is UNCHANGED between the raw-EMA era and the
# corrected z-score era (the spec always declared normalization=
# "train-only-zscore"), so it alone can NEVER distinguish a raw-EMA cache
# from a z-scored one. Caches/reports/runs therefore bind THIS version plus
# the fitted TRAIN stats (NumericZScoreStats.to_manifest) explicitly.
NUMERIC_SEMANTIC_VERSION = "v2-numeric-train-zscore-2026-12"

# Input backends for the EXISTING trainer. "legacy" renders through the lazy
# V2Cache (corrected egress: train-only z-score applied at V2Cache.row);
# "array" reads the compact ArrayCache via its OWN batch_tensors path. Both
# backends share the SAME corrected semantics — there is no raw-vs-z-score
# comparison; an incompatible backend/cache combination FAILS CLOSED.
INPUT_BACKEND_LEGACY = "legacy"
INPUT_BACKEND_ARRAY = "array"
INPUT_BACKENDS = (INPUT_BACKEND_LEGACY, INPUT_BACKEND_ARRAY)


def _require_backend(backend) -> str:
    if not isinstance(backend, str) or backend not in INPUT_BACKENDS:
        raise ValueError(
            f"backend: expected one of {INPUT_BACKENDS}, got {backend!r}")
    return backend


def _is_array_cache(cache) -> bool:
    """Duck-typed ArrayCache detection (no import cycle: v2_array_cache
    imports THIS module, so this module must not import it back)."""
    return hasattr(cache, "batch_tensors") and not hasattr(cache, "row")


def _is_legacy_cache(cache) -> bool:
    return hasattr(cache, "row") and not hasattr(cache, "batch_tensors")


class NumericZScoreStats:
    """Per-EMA-period (mean, population std) fitted on TRAIN rows ONLY.

    Frozen value object: ``periods`` aligned 1:1 with ``means``/``stds``
    (plain float64). ``apply`` transforms one RAW numeric vector with the
    TRAIN stats — the SAME stats for every row, so validation rows can
    never influence them (no leakage by construction). Pure function of
    its inputs: identical inputs => bit-identical results.
    """

    __slots__ = ("periods", "means", "stds")

    def __init__(self, periods, means, stds):
        self.periods = tuple(periods)
        self.means = tuple(means)
        self.stds = tuple(stds)

    def apply(self, numeric):
        """z = (raw - mean_train) / std_train per period (float64)."""
        numeric = tuple(numeric)
        if len(numeric) != len(self.periods):
            raise ValueError(
                f"numeric vector length {len(numeric)} disagrees with the "
                f"{len(self.periods)} fitted EMA period(s)")
        return tuple((float(v) - m) / s
                     for v, m, s in zip(numeric, self.means, self.stds))

    def to_manifest(self) -> dict:
        """Canonical, bit-exact provenance record (hex floats)."""
        return {
            "mode": _NORMALIZATION_MODE,
            "statistic": "population_std_ddof0",
            "fit_rows": "eligible-train-only",
            "stats": [
                {"period": int(p), "mean_hex": m.hex(), "std_hex": s.hex()}
                for p, m, s in zip(self.periods, self.means, self.stds)
            ],
        }


def fit_numeric_zscore(candles, train_rows, periods, *, spec=None):
    """Fit the train-only z-score stats for the numeric EMA input.

    Per EMA period, collects the RAW decision-candle EMA value (exactly
    what :func:`_ema_vector` returns) over the given — ELIGIBLE TRAIN —
    rows and computes the mean and POPULATION standard deviation (ddof=0)
    in float64. Returns ``None`` when ``periods`` is empty (EMA-free arm:
    nothing to fit, nothing to normalize, never an error). Fails closed:
    an empty train row set or a degenerate constant feature (train
    std == 0) raises ValueError instead of dividing by zero or silently
    passing raw values through. When ``spec`` is given, its declared
    ``normalization`` mode MUST be ``"train-only-zscore"`` — any other
    declared mode is rejected rather than ignored.
    """
    periods = tuple(int(p) for p in periods)
    if not periods:
        return None
    if spec is not None:
        mode = spec.get("normalization")
        if mode != _NORMALIZATION_MODE:
            raise ValueError(
                f"spec normalization {mode!r}: the v2 numeric EMA input "
                f"only implements {_NORMALIZATION_MODE!r} (declared-but-"
                f"unknown modes are refused, never silently ignored)")
    rows = list(train_rows)
    if not rows:
        raise ValueError(
            "numeric z-score: the eligible TRAIN row set must not be "
            "empty — refusing to fit stats on nothing")
    vectors = [_ema_vector(candles, periods, row.decision_at) for row in rows]
    n = len(vectors)
    means: list[float] = []
    stds: list[float] = []
    for j, period in enumerate(periods):
        column = [float(v[j]) for v in vectors]
        mean = math.fsum(column) / n
        variance = math.fsum((x - mean) ** 2 for x in column) / n
        std = math.sqrt(variance)
        if std == 0.0:
            raise ValueError(
                f"numeric z-score: degenerate EMA period {period} — the "
                f"train std is exactly 0 (constant feature); refusing to "
                f"divide by zero or fabricate values")
        means.append(mean)
        stds.append(std)
    return NumericZScoreStats(periods, means, stds)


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


def _cohort_fingerprint(candles) -> str:
    """Cheap, stable digest of the candle series used to namespace the
    OPTIONAL on-disk render cache. Never affects correctness — only the
    disk-cache keys."""
    candles = list(candles)
    head = candles[0] if candles else None
    tail = candles[-1] if candles else None
    parts = [str(len(candles))]
    if head is not None:
        parts += [head.open_time.isoformat(), head.close_time.isoformat(),
                  str(head.close)]
    if tail is not None:
        parts += [tail.open_time.isoformat(), tail.close_time.isoformat(),
                  str(tail.close)]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


class V2Cache:
    """LAZY streaming view over the ELIGIBLE cohort rows (train-first, then
    validation).

    Construction stores only the row objects (references, not tensors) plus
    the counts, so ``row_count``/``train_count``/``excluded_count`` are known
    WITHOUT rendering anything. ``row(i)`` renders row i's input ON DEMAND and
    keeps nothing but that one triple in memory — the in-memory footprint is
    bounded by one active mini-batch, never by the cohort size.

    ``cache_dir`` enables an OPTIONAL on-disk render cache keyed by a stable
    per-row id (position + decision time + target + spec signature + cohort
    fingerprint). Entries are written atomically and validated on read; any
    miss/corruption falls back to a fresh render, so correctness never
    depends on persistence. The on-disk entries hold the RAW ``(image,
    numeric, target)`` triple; the train-only z-score of the numeric EMA
    input (spec ``normalization="train-only-zscore"``, 2026-12 semantic
    correction) is fitted LAZILY on the first ``row()`` access — over the
    ELIGIBLE TRAIN rows ONLY — and applied at egress to EVERY row (train AND
    validation) with those same TRAIN stats. Pre-correction caches therefore
    stay readable: their raw entries are normalized on read, deterministically.

    ``numeric_zscore_stats()`` exposes the fitted stats (``None`` for the
    EMA-free arm); a degenerate constant feature (train std == 0) or an
    unsupported declared normalization mode raises instead of passing raw
    values through.
    """

    def __init__(self, rows, candles, spec: dict, *, train_count: int,
                 excluded_count: int = 0, cache_dir=None, cache_key: str = ""):
        self._rows = list(rows)          # row OBJECTS — never materialized tensors
        self._candles = candles
        self._spec = validate_spec(spec)
        self.row_count = len(self._rows)
        self.train_count = train_count
        self.excluded_count = excluded_count  # rows dropped by eligibility (A)
        self._disk_dir = str(cache_dir) if cache_dir else None
        self._cache_key = cache_key
        # Train-only z-score of the numeric EMA input: fitted lazily on first
        # use (keeps construction cheap/bounded), then reused verbatim.
        self._zscore = None
        self._zscore_fitted = False

    # -- train-only z-score of the numeric dense input ----------------------

    def numeric_zscore_stats(self):
        """The fitted :class:`NumericZScoreStats` (``None`` for the EMA-free
        arm). Fitted on the ELIGIBLE TRAIN rows ONLY — validation rows never
        contribute — and applied to every row's numeric at egress."""
        if self._zscore_fitted:
            return self._zscore
        periods = tuple(int(p) for p in self._spec.get("ema_periods", ()))
        if periods:
            # May raise (fail-closed): empty train rows / std == 0 / unknown
            # declared mode. On raise NOTHING is memoized, so every access
            # keeps failing closed instead of silently passing raw values.
            self._zscore = fit_numeric_zscore(
                self._candles, self._rows[:self.train_count], periods,
                spec=self._spec)
        self._zscore_fitted = True
        return self._zscore

    # -- optional on-disk render cache (correctness never depends on it) --

    def _disk_path(self, i: int) -> str:
        assert self._disk_dir is not None  # callers guard on this
        row = self._rows[i]
        key = f"{self._cache_key}|{i}|{row.decision_at.isoformat()}|" \
              f"{float(row.target_return)!r}|{input_signature(self._spec)}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return os.path.join(self._disk_dir, digest + ".pkl")

    def _load_disk(self, i: int):
        if self._disk_dir is None:
            return None
        path = self._disk_path(i)
        try:
            with open(path, "rb") as fh:
                data = pickle.load(fh)
            image_flat, numeric, target = data["input"]
            arch = derive_architecture(self._spec)
            channels, height, width = arch["input_shape"]
            if len(image_flat) != channels * height * width:
                return None
            if len(numeric) != arch["numeric_input_dim"]:
                return None
            return tuple(image_flat), tuple(numeric), float(target)
        except Exception:
            return None  # miss/corrupt -> fresh render; never fatal

    def _store_disk(self, i: int, value) -> None:
        if self._disk_dir is None:
            return
        path = self._disk_path(i)
        tmp = f"{path}.{os.getpid()}.tmp"
        try:
            os.makedirs(self._disk_dir, exist_ok=True)
            with open(tmp, "wb") as fh:
                pickle.dump({"input": value}, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)  # atomic: readers never see partial writes
        except OSError:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    # -- public row access: render-on-demand, bounded by ONE row --

    def row(self, i: int):
        """One row's MODEL-FACING input: ``(image_flat, numeric, target)``
        with the numeric EMA vector TRAIN-ONLY Z-SCORED per spec
        (``normalization="train-only-zscore"``). The raw producer triple
        (render + EMA) stays untouched underneath; the fitted TRAIN stats
        are applied here at egress to EVERY row. Deterministic in the cache
        contents; fails closed on degenerate features."""
        if not 0 <= i < self.row_count:
            raise IndexError(f"v2 cache row {i} out of range")
        cached = self._load_disk(i)
        if cached is not None:
            value = cached
        else:
            value = v2_row_input(self._rows[i], self._candles, self._spec)
            self._store_disk(i, value)
        zscore = self.numeric_zscore_stats()
        if zscore is not None and value[1]:
            image_flat, numeric, target = value
            return image_flat, zscore.apply(numeric), target
        return value

    def train_rows(self):
        """The ELIGIBLE train row objects (cache order: train first)."""
        return self._rows[:self.train_count]

    def validation_rows(self):
        """The ELIGIBLE validation row objects (after the train block)."""
        return self._rows[self.train_count:self.row_count]


def build_v2_cache(cohort, spec: dict, *, min_history=None, cache_dir=None) -> V2Cache:
    """Build the LAZY eligible-row cache: counts WITHOUT rendering anything.

    Eligibility (Andreas decision A): a row is usable only if it has at least
    ``min_history`` causal candles (close_time <= decision_at). For a fair
    comparison pass the SHARED threshold — ``max(ema_periods)`` across the arms
    being compared — so BOTH arms consume the exact same eligible rows and no
    arm sees a degraded/warm-up EMA. When ``min_history`` is None it defaults
    to the spec's own ``max(ema_periods)`` (0 for the EMA-free arm). Ineligible
    rows are dropped and counted in ``excluded_count``.

    No row is rendered here: the returned cache holds row REFERENCES only and
    materializes each row's input on demand via :meth:`V2Cache.row`, keeping
    peak memory bounded by a mini-batch rather than the cohort. ``cache_dir``
    enables the OPTIONAL on-disk render cache described on :class:`V2Cache`;
    correctness never depends on it.
    """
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
    if len(train_ok) + len(validation_ok) != total:
        raise ValueError("v2 cache construction lost rows")
    return V2Cache(train_ok + validation_ok, candles, spec,
                   train_count=len(train_ok), excluded_count=excluded,
                   cache_dir=cache_dir, cache_key=_cohort_fingerprint(candles))


def _chunk_indices(indices, size: int):
    """Yield consecutive slices of ``indices`` of at most ``size`` (in order,
    no shuffling — determinism requires a pure function of the arguments)."""
    indices = list(indices)
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def _batch_tensors(cache, indices, spec: dict, *, with_raw_targets=False,
                   device="cpu", backend=INPUT_BACKEND_LEGACY):
    """Materialize ONE mini-batch; images scaled to [0,1]. THE batch entry
    point of the existing trainer — explicit BACKEND SELECTION happens HERE.

    * ``backend="legacy"`` (default): renders only the rows of THIS batch via
      the lazy :class:`V2Cache` (corrected egress: train-only z-score applied
      at ``V2Cache.row``) into a single ``[B, C, H, W]`` image tensor +
      numeric + targets (+ optional list of the rows' original Python-float
      labels). Peak memory scales with ``len(indices)`` (<= batch_size), never
      with the cohort. Rendering stays CPU work; only the batch tensors live
      on ``device``.
    * ``backend="array"``: materializes the batch through the compact
      :class:`~market_trader.v2_array_cache.ArrayCache` OWN
      ``ArrayCache.batch_tensors`` path — bit-identical conversion steps
      (uint8 -> float32 -> /255.0; float64 raw numerics/targets -> float32),
      the SAME corrected z-scored semantics baked into the cache payloads,
      and the SAME 4-tuple return contract (including optional raw targets).

    Both backends consume the SAME full TRAIN stats, images/target values,
    order, dtypes — an incompatible cache/backend pair FAILS CLOSED (never a
    silent fallback to the other path). Callers that must report exact label
    values rather than tensor-rounded ones pass ``with_raw_targets=True`` and
    read the 4th element.
    """
    backend = _require_backend(backend)
    device = _resolve_device(device)
    if backend == INPUT_BACKEND_ARRAY:
        if not _is_array_cache(cache):
            raise ValueError(
                "backend='array' requires an opened ArrayCache "
                "(market_trader.v2_array_cache); refusing a silent legacy "
                "fallback")
        return cache.batch_tensors(indices, device=str(device),
                                   with_raw_targets=with_raw_targets)
    if not _is_legacy_cache(cache):
        raise ValueError(
            "backend='legacy' requires a V2Cache; an ArrayCache was passed "
            "with backend='legacy' (refusing mixed/incorrect wiring)")
    arch = derive_architecture(spec)
    channels, height, width = arch["input_shape"]
    numeric_dim = arch["numeric_input_dim"]
    indices = list(indices)
    images = torch.empty((len(indices), channels, height, width),
                         dtype=torch.float32, device=device)
    numerics = (torch.empty((len(indices), numeric_dim), dtype=torch.float32,
                            device=device)
                if numeric_dim else None)
    targets = torch.empty(len(indices), dtype=torch.float32, device=device)
    raw_targets = [] if with_raw_targets else None
    for k, i in enumerate(indices):
        image_flat, numeric, target = cache.row(i)
        images[k] = torch.tensor(image_flat, dtype=torch.float32,
                                 device=device).div_(255.0) \
            .reshape(channels, height, width)
        if numeric_dim and numerics is not None:
            if len(numeric) != numeric_dim:
                raise ValueError("numeric EMA dimension disagrees with spec")
            numerics[k] = torch.tensor(numeric, dtype=torch.float32,
                                       device=device)
        elif numeric:
            raise ValueError("unexpected numeric input for an EMA-free spec")
        targets[k] = torch.tensor(target, dtype=torch.float32, device=device)
        if with_raw_targets:
            raw_targets.append(float(target))
    return images, numerics, targets, raw_targets


@torch.no_grad()
def _mse_over(model, cache, start: int, end: int, spec: dict,
              batch_size: int, device="cpu", backend=INPUT_BACKEND_LEGACY) -> float:
    """Mean squared error over cache rows [start, end), evaluated in
    mini-batches (no full-cohort tensor). Sum-of-squares accumulated in a
    FIXED batch order, so the value is deterministic."""
    count = end - start
    if count <= 0:
        return 0.0
    squared_sum = 0.0
    for idxs in _chunk_indices(range(start, end), batch_size):
        x, n, y, _ = _batch_tensors(cache, idxs, spec, device=device,
                                    backend=backend)
        squared_sum += float(((model(x, n) - y) ** 2).sum())
    return squared_sum / count


def fit_v2_model(cache, train, validation, spec: dict, *,
                 seed: int, epochs: int, batch_size: int = DEFAULT_BATCH_SIZE,
                 patience=None, device="cpu", backend=INPUT_BACKEND_LEGACY,
                 phase_observer=None, learning_observer=None):
    """Deterministic memory-bounded MSE fit; returns (model, info).

    Sequential MINI-BATCH Adam: each epoch walks the train rows in fixed
    order in consecutive chunks of at most ``batch_size`` rows, rendering only
    that chunk via the lazy cache, so peak memory is bounded by the batch —
    never by the cohort. There is NO shuffling, so the update sequence is a
    pure function of (cache, spec, seed, epochs, batch_size). Model
    construction is itself RNG-seeded from ``seed`` (see CnnV2Model). Early
    stopping tracks the best validation MSE (evaluated in mini-batches too)
    and restores the best weights; ``info`` reports the actually consumed
    epochs (F6), never just the budget.

    ``backend`` selects the INPUT path at the single batch entry point
    (:func:`_batch_tensors`): ``"legacy"`` (default, lazy V2Cache render with
    the corrected train-only z-score egress) or ``"array"`` (the compact
    ArrayCache's own ``batch_tensors`` path). The cache object MUST match the
    backend — mismatches fail closed, there is no silent fallback. Both
    backends share the SAME corrected semantics: identical full TRAIN stats,
    images/target values, order, dtypes, loss, optimizer and checkpoint rules;
    validation rows can NEVER influence the fitted stats. ``info`` records the
    backend, the numeric SEMANTIC VERSION and the bound normalization-stats
    provenance as part of the run proof.

    ``phase_observer`` (PERF-1H §2, OPTIONAL, keyword-only) is a MEASURING-
    ONLY callback ``observer(phase, event, epoch_index)`` with events
    ``"start"|"end"`` and phases ``"train_epoch"``, ``"validation_epoch"``,
    ``"checkpoint_restore"``, ``"final_validation"``. Non-epochal phases
    receive ``epoch_index=None``; epoch indices are 0-based. The observer
    NEVER changes weights, RNG, order or any business check — it is invoked
    at phase boundaries only; an observer exception ABORTS the fit (it is
    never swallowed). With ``phase_observer=None`` (the default) the
    historical code path is behaviourally UNCHANGED: no observer call is
    ever made and every returned value is identical.

    ``learning_observer`` (LEARN-1 trainer extension, OPTIONAL,
    keyword-only, DEFAULT ``None``) is a MEASURING-ONLY callback
    ``observer(model, epoch_index, validation_mse)`` for interpretable
    learning curves. It is invoked EXACTLY ONCE before the first update with
    ``epoch_index=-1`` and ``validation_mse=None`` — so the observer can
    measure initial TRAIN/validation MSE on the ACTUAL model (never a
    rebuilt state) — and once AFTER each epochal validation and BEFORE the
    next update, carrying that epoch's validation MSE. The observer must not
    trigger updates or consume RNG, must not permanently change model state
    or mode, and any exception it raises PROPAGATES (aborts the fit, never
    swallowed). With ``learning_observer=None`` (the default) NO extra
    evaluation happens and every update and returned value is IDENTICAL to
    the historical path — the existing ``phase_observer`` alone does NOT pass
    a model and is insufficient for curves. Restored-best-state evaluation
    on the returned model is the WRAPPER's job (see
    ``market_trader.learning_readiness.run_curves_machinery``), not this
    function's.
    """
    validate_spec(spec)
    backend = _require_backend(backend)
    batch_size = _require_batch_size(batch_size)
    train = list(train)
    validation = list(validation)
    if not train:
        raise ValueError("train split must not be empty")
    if not validation:
        raise ValueError("validation split must not be empty")
    _require_bounded(len(train), "train split")
    _require_bounded(len(validation), "validation split")
    if backend == INPUT_BACKEND_ARRAY:
        if not _is_array_cache(cache):
            raise ValueError(
                "backend='array' requires an opened ArrayCache; refusing a "
                "silent legacy fallback")
        if input_signature(cache.spec) != input_signature(spec):
            raise ValueError("array cache spec disagrees with the fit spec "
                             "(wrong recipe)")
    elif not _is_legacy_cache(cache):
        raise ValueError(
            "backend='legacy' requires a V2Cache; got an incompatible input "
            "object (refusing mixed/incorrect wiring)")
    if len(train) != cache.train_count:
        raise ValueError("train split disagrees with the cache split counts")
    if cache.row_count - cache.train_count != len(validation):
        raise ValueError("validation split disagrees with the cache split counts")
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs: expected a positive int")
    if patience is not None and (not isinstance(patience, int) or patience < 1):
        raise ValueError("patience: expected a positive int or None")
    device = _resolve_device(device)

    val_start, val_end = cache.train_count, cache.row_count
    model = CnnV2Model(spec, seed=int(seed)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=_LEARNING_RATE)
    loss_fn = torch.nn.MSELoss()

    # PERF-1H §2 phase observer: MEASURING-ONLY callback at phase boundaries.
    # With phase_observer=None NO call is ever made and this path is
    # behaviourally identical to the historical code; an observer exception
    # propagates (aborts the fit) and is never swallowed. The observer must
    # not change weights/RNG/order/logic — only boundary timestamps.
    def _notify(phase: str, event: str, epoch_index):
        if phase_observer is not None:
            phase_observer(phase, event, epoch_index)

    # LEARN-1 learning-curve observer: ONE measuring-only call BEFORE the
    # first update (epoch_index=-1, validation_mse=None) so the observer can
    # measure initial TRAIN/validation MSE on the ACTUAL model. Errors
    # propagate; with None NO call is ever made and nothing below changes.
    if learning_observer is not None:
        learning_observer(model, -1, None)

    best_mse = float("inf")
    best_state = None
    stale = 0
    epochs_run = 0
    batches_per_epoch = math.ceil(len(train) / batch_size)
    for epoch_index in range(epochs):
        _notify("train_epoch", "start", epoch_index)
        for idxs in _chunk_indices(range(cache.train_count), batch_size):
            x, n, y, _ = _batch_tensors(cache, idxs, spec, device=device,
                                        backend=backend)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, n), y)
            loss.backward()
            optimizer.step()
        _notify("train_epoch", "end", epoch_index)
        epochs_run += 1
        _notify("validation_epoch", "start", epoch_index)
        val_mse = _mse_over(model, cache, val_start, val_end, spec, batch_size,
                            device=device, backend=backend)
        _notify("validation_epoch", "end", epoch_index)
        # AFTER epochal validation and BEFORE the next update: hand the live
        # model to the learning observer with this epoch's validation MSE.
        if learning_observer is not None:
            learning_observer(model, epoch_index, val_mse)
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
        _notify("checkpoint_restore", "start", None)
        model.load_state_dict(best_state)
        _notify("checkpoint_restore", "end", None)
    _notify("final_validation", "start", None)
    final_val_mse = float(
        _mse_over(model, cache, val_start, val_end, spec, batch_size,
                  device=device, backend=backend))
    _notify("final_validation", "end", None)
    info = {
        "epochs_run": epochs_run,
        "max_epochs": epochs,
        "best_validation_mse": float(best_mse),
        "final_validation_mse": final_val_mse,
        "learning_rate": _LEARNING_RATE,
        "optimizer": "adam",
        "loss": "mse_forward_return",
        "batch_size": batch_size,
        "batches_per_epoch": batches_per_epoch,
        "shuffled": False,
        "patience": patience,
        "early_stopped": bool(stale and patience is not None
                              and stale >= patience and epochs_run < epochs),
        # --- input-path proof (PERF-1F): WHICH backend produced these
        # updates, under WHICH numeric semantics, with WHICH bound stats ---
        "input_backend": backend,
        "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
        "numeric_normalization": _cache_normalization_proof(cache, backend),
    }
    return model, info


def _cache_normalization_proof(cache, backend):
    """The numeric-normalization provenance record bound into the RUN proof.

    Legacy: the stats fitted lazily on the ELIGIBLE TRAIN rows of this cache.
    Array: the stats record sealed into the cache manifest at build time
    (already verified against the source by the cache-trust check). ``None``
    for the EMA-free arm (nothing to normalize)."""
    if backend == INPUT_BACKEND_ARRAY:
        prov = (getattr(cache, "manifest", None) or {}).get("provenance") or {}
        return prov.get("numeric_normalization")
    stats = cache.numeric_zscore_stats()
    return stats.to_manifest() if stats is not None else None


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


def v2_evaluate(model, cache, validation, spec: dict, *,
                batch_size: int = DEFAULT_BATCH_SIZE, device="cpu",
                backend=INPUT_BACKEND_LEGACY) -> list:
    """Score each validation row (index train_count + j) with the fitted model,
    in mini-batches of at most ``batch_size`` rows (no full-cohort tensor).

    Returns the same per-row points list in validation order. Per-row values
    are moved back to Python floats; the input path follows ``backend``
    (legacy render / array memmap read) with the SAME corrected semantics.
    The lazy cache renders on CPU while the batch tensors live on ``device``.
    """
    validate_spec(spec)
    backend = _require_backend(backend)
    batch_size = _require_batch_size(batch_size)
    device = _resolve_device(device)
    validation = list(validation)
    if not validation:
        raise ValueError("validation split must not be empty")
    if backend == INPUT_BACKEND_ARRAY:
        if not _is_array_cache(cache):
            raise ValueError(
                "backend='array' requires an opened ArrayCache; refusing a "
                "silent legacy fallback")
    elif not _is_legacy_cache(cache):
        raise ValueError(
            "backend='legacy' requires a V2Cache; got an incompatible input "
            "object (refusing mixed/incorrect wiring)")
    start = cache.train_count
    if cache.row_count - start != len(validation):
        raise ValueError("validation split disagrees with the cache split counts")
    points = []
    for idxs in _chunk_indices(range(start, start + len(validation)), batch_size):
        x, n, y, raw_targets = _batch_tensors(cache, idxs, spec,
                                              with_raw_targets=True,
                                              device=device, backend=backend)
        with torch.no_grad():
            preds = model(x, n)
        for k in range(len(idxs)):
            # actual comes from the ROW's own label (the exact value the
            # caller passed in), not the float32 tensor rounding
            points.append({"predicted": float(preds[k]),
                           "actual": raw_targets[k]})
    return points


def build_v2_cnn_report(cohort, spec: dict, *, seed: int, epochs: int,
                        min_history=None, batch_size: int = DEFAULT_BATCH_SIZE,
                        cache=None, cache_dir=None, device="cpu",
                        backend=INPUT_BACKEND_LEGACY) -> dict:
    """Memory-bounded v2 flow -> sealed validation report binding the spec.

    ``min_history`` is forwarded to :func:`build_v2_cache` so a multi-arm
    comparison can pin the SHARED eligibility threshold (Andreas decision A):
    pass the same value (``max(ema_periods)`` across arms) for every arm so all
    arms consume the identical eligible rows. ``None`` defaults to the spec's
    own ``max(ema_periods)``.

    ``cache`` lets a caller build the lazy cache ONCE per arm and reuse it
    across seeds/reports (avoids rebuilding eligibility); ``batch_size``
    bounds both the training mini-batches and the evaluation batches. When
    ``cache`` is None the cache is built here (``cache_dir`` then enables the
    optional on-disk render cache).

    ``backend`` selects the input path threaded through fit + epochal
    validation + final evaluation + this report: ``"legacy"`` (default)
    consumes a V2Cache (built here when needed), ``"array"`` consumes an
    ALREADY-OPENED ArrayCache passed via ``cache`` — the report NEVER builds
    or falls back automatically; a missing/incompatible array cache is an
    error. The report binds the backend, the numeric semantic version and the
    normalization-stats provenance as part of the run proof.
    """
    spec = validate_spec(spec)
    backend = _require_backend(backend)
    batch_size = _require_batch_size(batch_size)
    if backend == INPUT_BACKEND_ARRAY:
        if cache is None or not _is_array_cache(cache):
            raise ValueError(
                "backend='array' requires a pre-opened ArrayCache passed as "
                "'cache' (SERIE1_ARRAY_CACHE_ROOT); the report never builds "
                "or falls back automatically")
        if input_signature(cache.spec) != input_signature(spec):
            raise ValueError("array cache spec disagrees with the report spec "
                             "(wrong recipe)")
    elif cache is None:
        cache = build_v2_cache(cohort, spec, min_history=min_history,
                               cache_dir=cache_dir)
    elif not _is_legacy_cache(cache):
        raise ValueError(
            "backend='legacy' requires a V2Cache; got an incompatible input "
            "object (refusing mixed/incorrect wiring)")
    # Fit/evaluate on the ELIGIBLE rows the cache actually holds. Passing the
    # full cohort.training.train here would mismatch the cache's eligibility-
    # filtered counts (decision A drops ineligible rows), so the cache's own
    # eligible row lists are authoritative.
    if _is_array_cache(cache):
        train_rows = list(range(cache.train_count))     # positional identity
        val_rows = list(range(cache.train_count, cache.row_count))
    else:
        train_rows = cache.train_rows()
        val_rows = cache.validation_rows()
    model, info = fit_v2_model(cache, train_rows, val_rows, spec,
                               seed=seed, epochs=epochs, batch_size=batch_size,
                               device=device, backend=backend)
    points = v2_evaluate(model, cache, val_rows, spec,
                         batch_size=batch_size, device=device, backend=backend)
    validation = v2_metrics(points)
    report = {
        "format": _FORMAT,
        "spec_signature": input_signature(spec),
        "spec": spec,
        "cohort": {"train": cache.train_count,
                   "validation": cache.row_count - cache.train_count,
                   "excluded": getattr(cache, "excluded_count", 0),
                   "min_history": (min_history if min_history is not None
                                   else max((int(p) for p in
                                             spec.get("ema_periods", ())),
                                            default=0))},
        "model": {
            "architecture": derive_architecture(spec),
            "seed": int(seed),
        },
        "training": info,
        "validation": validation,
        # --- PERF-1F input-path proof -------------------------------------
        "input_path": {
            "backend": backend,
            "numeric_semantic_version": NUMERIC_SEMANTIC_VERSION,
            "numeric_normalization": _cache_normalization_proof(cache, backend),
            "array_cache_identity": (getattr(cache, "identity", None)
                                     if _is_array_cache(cache) else None),
        },
    }
    canonical = json.dumps(
        {"spec_signature": report["spec_signature"], "training": info,
         "validation": validation}, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")
    report["report_id"] = "sha256:" + hashlib.sha256(canonical).hexdigest()
    return report
