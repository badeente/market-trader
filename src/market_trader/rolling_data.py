"""Explicit AP8B causal rolling partitions of the sealed development cohort."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from datetime import datetime, timedelta
from decimal import Decimal

from market_trader.image_training_data import ImageCohort, MAX_SAMPLES, MAX_CANDLES
from market_trader.training_data import TrainingExample, FEATURE_NAMES, build_open_training_data
from market_trader.image_dataset import START, VALIDATION, END, STEP, _session
from market_trader._dataset_codec import encode, json_bytes

PROTOCOL = 'ap8b-rolling-development-v1'


def window_spec(name):
    if type(name) is not str or name not in ('A', 'B'):
        raise ValueError('window must be exactly A or B')
    dates = (('2021-01-01', '2023-01-01', '2024-01-01', '2024-07-01') if name == 'A'
             else ('2021-01-01', '2024-01-01', '2024-07-01', '2025-01-01'))
    return {'name': name, **dict(zip(('train_start', 'selection_start', 'score_start', 'score_end'),
                                   (d+'T00:00:00+00:00' for d in dates)))}


@dataclass(frozen=True, slots=True)
class RollingCohort:
    source: ImageCohort
    spec: dict
    train: tuple
    selection: tuple
    score: tuple
    excluded_boundary_rows: int
    identity: str

    def image_cohort(self, split) -> ImageCohort:
        """Adapt cache inputs only; preserve original source TrainingConfig metadata."""
        if type(split) is not str or split not in ('fit', 'score'):
            raise ValueError('image cohort split must be exactly fit or score')
        training = replace(self.source.training,
                           train=self.train if split == 'fit' else (),
                           validation=self.selection if split == 'fit' else self.score,
                           test=())
        return replace(self.source, training=training)

    def snapshot(self) -> dict:
        """Fresh JSON-safe seal; row digests include every timestamp, feature and label.

        Source config remains source metadata, NOT the rolling training policy.
        Partition stamps use datetime.isoformat(), matching saved fit diagnostics.
        """
        parts = {}
        for name in ('train', 'selection', 'score'):
            rows = getattr(self, name)
            parts[name] = {
                'row_count': len(rows),
                'row_digest': _digest(json_bytes([asdict(r) for r in rows], default=encode)),
                'first_decision_at': rows[0].decision_at.isoformat(),
                'last_decision_at': rows[-1].decision_at.isoformat(),
                'last_target_available_at': max(r.target_available_at for r in rows).isoformat(),
            }
        body = {'protocol': PROTOCOL, 'window': self.spec['name'], 'spec': dict(self.spec),
                'dataset_id': self.source.data.dataset_id,
                'dataset_artifact_id': self.source.dataset_artifact_id,
                'training_data_id': self.source.training_data_id,
                'source_config': encode(self.source.training.config),
                'partitions': parts, 'excluded_boundary_rows': self.excluded_boundary_rows}
        return {**body, 'identity': _digest(json_bytes(body))}


def _digest(payload):
    return 'sha256:' + sha256(payload).hexdigest()


def _validate_source(source):
    from market_trader.calendars import SessionCalendar
    from market_trader.storage import _validate_dataset, _hash

    if not isinstance(source, ImageCohort):
        raise ValueError('source must be a verified ImageCohort')
    data, training = source.data, source.training
    splits = (training.train, training.validation, training.test)
    if (any(type(rows) is not tuple for rows in splits)
            or not 0 < sum(map(len, splits)) <= MAX_SAMPLES):
        raise ValueError('source requires bounded tuples, maximum50000 rows')
    if type(data.candles) is not tuple or not 0 < len(data.candles) <= MAX_CANDLES:
        raise ValueError('source candle resource bound exceeded')
    cfg = training.config
    if (cfg.lookback_bars != 8 or cfg.horizon_bars != 2
            or cfg.validation_start != VALIDATION or cfg.test_start != END
            or training.feature_names != FEATURE_NAMES or training.test
            or data.instrument != 'deuidxeur' or data.interval != STEP
            or not isinstance(data.config.calendar, SessionCalendar)):
        raise ValueError('source fixed development metadata mismatch')
    _hash(source.training_data_id)
    _hash(source.dataset_artifact_id)
    for candle in data.candles:
        times = (candle.open_time, candle.close_time, candle.available_at)
        if any(not isinstance(t, datetime) or t.utcoffset() != timedelta(0) for t in times):
            raise ValueError('source candle timestamps must be UTC')
        if not START <= candle.open_time < candle.close_time < END or candle.available_at >= END:
            raise ValueError('source candles must be development-only; no 2025')
    previous = None
    for row in (*training.train, *training.validation):
        if not isinstance(row, TrainingExample):
            raise ValueError('source requires TrainingExample rows')
        times = (row.decision_at, row.entry_at, row.exit_at, row.target_available_at)
        if any(not isinstance(t, datetime) or t.utcoffset() != timedelta(0) for t in times):
            raise ValueError('row timestamps must be UTC')
        if (not START <= row.decision_at == row.entry_at < row.exit_at < row.target_available_at < END
                or row.exit_at-row.entry_at != 2*STEP
                or previous is not None and row.decision_at <= previous):
            raise ValueError('source row chronology, duplicates or target availability mismatch')
        previous = row.decision_at
        if (type(row.features) is not tuple or len(row.features) != 4
                or any(type(v) is not Decimal or not v.is_finite()
                       for v in (*row.features, row.target_return))):
            raise ValueError('rows require four finite Decimal features and finite Decimal target')
    _validate_dataset(data)
    rebuilt = build_open_training_data(data, cfg, include_test=False)
    if training != rebuilt:
        raise ValueError('source rows do not exactly reconcile with source candles')
    by_open = {c.open_time: c for c in data.candles}
    for row in (*training.train, *training.validation):
        history = source.window(row)
        future = tuple(by_open[row.decision_at+i*STEP] for i in range(3))
        session = data.config.calendar.session_at(history[0].open_time)
        _session(history, future, encode(session))


def prepare_rolling_cohort(dataset_path, training_path, window):
    """Read the existing bounded, checksum-verified full development source first."""
    from market_trader.image_training_data import prepare_image_cohort

    window_spec(window)
    return partition_cohort(prepare_image_cohort(dataset_path, training_path), window)


def partition_cohort(source_cohort, window):
    spec = window_spec(window)
    _validate_source(source_cohort)
    cuts = [datetime.fromisoformat(spec[k]) for k in
            ('train_start', 'selection_start', 'score_start', 'score_end')]
    training = source_cohort.training
    rows = (*training.train, *training.validation, *training.test)
    partitions = []
    excluded = 0
    for low, high in zip(cuts, cuts[1:]):
        partitions.append(tuple(r for r in rows
                                if low <= r.decision_at < high and r.target_available_at < high))
        excluded += sum(low <= r.decision_at < high and r.target_available_at >= high for r in rows)
    if not all(partitions):
        raise ValueError('rolling train, selection and score must all be nonempty')
    cohort = RollingCohort(source_cohort, spec, partitions[0], partitions[1], partitions[2], excluded, '')
    return replace(cohort, identity=cohort.snapshot()['identity'])
