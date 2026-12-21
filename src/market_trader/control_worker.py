"""Explicit finite AP9 controller. Never imported/started by HTTP.

Invoke only from the fixed installed training interpreter with a private approval
configuration. No service is installed. Same UID is not an OS sandbox.
"""
import argparse
import json
import os
from pathlib import Path
import pwd
import sys

TRAINING_PYTHON = '/home/hermes/workspace/.venvs/market-trader-ap3/bin/python'


def scrubbed_environment():
    # HOME is the account database home (same canonical source as the shared
    # host lease in experiment_jobs.host_lease_root), never the caller HOME.
    return {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8',
            'HOME': pwd.getpwuid(os.getuid()).pw_dir, 'TMPDIR': '/home/hermes/.hermes/cache/scratch',
            'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
            'NUMEXPR_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': ''}


def run_once(config):
    if type(config) is not dict or config.get('approved') is not True:
        raise ValueError('explicit separate worker approval required')
    if sys.executable != TRAINING_PYTHON or sys.flags.optimize:
        raise ValueError('fixed nonoptimized training interpreter required')
    if set(config) != {'approved', 'work_root', 'state_root', 'parent_catalog'}:
        raise ValueError('exact worker configuration required')
    from .control_drafts import DraftStore
    from .control_jobs import JobControl
    from . import experiment_jobs as jobs
    catalog = config['parent_catalog']
    if type(catalog) is not list or not 1 <= len(catalog) <= 20:
        raise ValueError('approved worker parents required')
    normalized = []
    for entry in catalog:
        if type(entry) is not dict or set(entry) != {'public_id', 'registry', 'run_id', 'config_sha256', 'manifest_sha256'}:
            raise ValueError('invalid worker parent')
        normalized.append({**entry, 'registry': Path(entry['registry'])})
    control = JobControl(DraftStore(config['state_root']), config['work_root'], normalized, {})
    def reconcile():
        records, bad = control.reconcile_locked()
        if bad:
            raise ValueError('unresolved managed queue; execution blocked')
        if sum(r['status'] == 'running' for r in records.values()) > 1:
            raise ValueError('active job quota')
        control.verify_confirmations_locked(records)
    # AP5 copies its controller environment; scrub before that handoff, never
    # inherit gateway/provider credentials, CSRF secrets or caller PYTHONPATH.
    environment = scrubbed_environment()
    os.environ.clear()
    os.environ.update(environment)
    return jobs.work_jobs(control.queue, max_jobs=1, total_seconds=330, before_execution=reconcile)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approval-config', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        # Imports that can fail ordinarily live inside the guarded scope, so an
        # ImportError is sanitized like any other failure rather than crashing.
        from . import experiment_jobs as jobs
        configuration = jobs._read(args.approval_config)
        result = run_once(configuration)
        # Bounded controller metadata only. Never emit raw records/paths.
        print(json.dumps({'processed': result['processed'], 'recovered': len(result['recovered'])}))
        return 0
    except Exception:
        # Sanitize every ordinary Exception subclass (DraftError, SQLite,
        # import, runtime and attribute errors) to the fixed one-line failure.
        # KeyboardInterrupt, SystemExit and other BaseExceptions are deliberately
        # never caught, so process-control semantics survive.
        print('Worker not started or unresolved; explicit review required.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
