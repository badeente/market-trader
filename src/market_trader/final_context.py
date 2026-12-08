"""Bind previously accepted development artifacts without touching market sources.

This is descriptive provenance, never a new score or a cross-period ranking.
"""
from hashlib import sha256
import json
import re
from pathlib import Path
from market_trader.rolling_pipeline import _raw

_MIB = 1024 * 1024
_SPECS = (
    ('AP8A', 'studies/ap8a-development-20261122-v1',
     'market-trader.ap8-study.v1', 'ap8a-development-robustness-v1', 6,
     '2024 development: seed and modeled-cost sensitivity; not independent final evidence'),
    ('AP8B', 'studies/ap8b-rolling-development-20261129-v1',
     'market-trader.ap8b-study.v1', 'ap8b-rolling-development-v1', 4,
     '2024 retrospective development: two flat-start rolling windows; not continuous portfolio'),
)


def load_development_context(runtime_base):
    """Return historical identity/role metadata and originals for bundle binding."""
    root = Path(runtime_base)
    if root != root.resolve():
        raise ValueError('canonical historical runtime root required')
    preservation = root / 'acceptance/ap8c-20261204-v1/before.json'
    baseline = json.loads(_raw(preservation, 2 * _MIB))
    if type(baseline) is not dict or type(baseline.get('files')) is not dict:
        raise ValueError('invalid development preservation baseline')
    originals = {'development-preservation-baseline.json': preservation}
    entries = []
    for stage, relative, fmt, protocol, count, role in _SPECS:
        study_path, report_path = root / relative / 'study.json', root / relative / 'report.html'
        study_bytes = _raw(study_path, 16 * _MIB)
        report_bytes = _raw(report_path, 8 * _MIB)
        for path, body in ((study_path, study_bytes), (report_path, report_bytes)):
            if baseline['files'].get(str(path.relative_to(root))) != sha256(body).hexdigest():
                raise ValueError('historical artifact differs from development preservation baseline')
        study = json.loads(study_bytes)
        if (type(study) is not dict or study.get('format') != fmt
                or study.get('protocol') != protocol or study.get('status') != 'complete'
                or study.get('reserved_test_accessed') is not False
                or type(study.get('new_fit_count')) is not int or study['new_fit_count'] != 4
                or type(study.get('runs')) is not list or len(study['runs']) != count):
            raise ValueError('invalid accepted development metadata')
        run_ids = [r.get('run_id') if type(r) is dict else None for r in study['runs']]
        if (any(type(r) is not str or re.fullmatch(r'run-[0-9a-f]{32}', r) is None for r in run_ids)
                or len(set(run_ids)) != count):
            raise ValueError('invalid or duplicate development run identity')
        if stage == 'AP8A':
            if (study.get('test_metrics_computed') is not False
                    or study.get('period') != {'train': '2021-2023', 'validation': '2024', 'reserved': '2025'}
                    or type(study.get('reference_reuse_count')) is not int
                    or study['reference_reuse_count'] != 2):
                raise ValueError('AP8A is not the fixed retrospective development study')
        elif study.get('independent_final_test') is not False:
            raise ValueError('AP8B must not be relabeled as independent final evidence')
        entries.append(dict(stage=stage, period='2024', role=role,
                            study_sha256=sha256(study_bytes).hexdigest(),
                            report_sha256=sha256(report_bytes).hexdigest(),
                            run_count=len(study['runs']), new_fit_count=study['new_fit_count']))
        originals[stage.lower() + '-development-study.json'] = study_path
        originals[stage.lower() + '-development-report.html'] = report_path
    return {'context': {'format': 'market-trader.ap8c-development-context.v1', 'entries': entries,
                        'final_stage': {'stage': 'AP8C', 'period': '2025',
                                        'role': 'frozen final evaluation; no outcome-driven tuning'}},
            'originals': originals}
