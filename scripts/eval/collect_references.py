#!/usr/bin/env python3
"""Collect same-protocol cell artifacts from registered runs, once per cell."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

from reference import CONFIG, PROTOCOL


def gh(*args):
    for delay in (0, 3, 12):
        if delay:
            time.sleep(delay)
        try:
            # GitHub redirects artifact downloads to a temporary signed URL.
            # Never surface that URL in public job logs.
            return subprocess.check_output(['gh', *args], stderr=subprocess.PIPE, timeout=100)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            pass
    raise RuntimeError('GitHub run metadata or artifact request failed after three attempts')


def expected_cells():
    return {f'{ref}-{task}': (ref, task) for ref, pin in CONFIG['references'].items()
            for task in CONFIG[pin['suite']+'_suite']}


def read_cell(archive, ref, task):
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        files = [m for m in z.infolist() if not m.is_dir()]
        if (len(files) != 1 or tuple(Path(files[0].filename).parts[-2:]) != (ref, f'{task}.json') or
                files[0].file_size > 20_000_000):
            raise ValueError(f'unexpected payload in {ref}/{task} artifact')
        row = json.loads(z.read(files[0]))
    if (row['reference'] != ref or row['task'] != task or row['checkpoint'] != CONFIG['references'][ref] or
            row['protocol'] != PROTOCOL['id'] or row['diagnostic_only'] is not False):
        raise ValueError(f'unexpected reference checkpoint or protocol in {ref}/{task} artifact')
    return row


def collect(root, run_ids):
    repo = os.environ['GITHUB_REPOSITORY']
    names = expected_cells()
    end = time.monotonic() + 4 * 3600
    previously_missing = None
    available = {}
    while True:
        status = []
        for run in run_ids:
            if not run.isdecimal():
                raise ValueError('Invalid run ID')
            listing = json.loads(gh('api', f'repos/{repo}/actions/runs/{run}/artifacts?per_page=100'))
            for a in listing['artifacts']:
                if a['name'] in names and not a['expired']:
                    available.setdefault(a['name'], a['id'])
            status.append(json.loads(gh('run', 'view', run, '--json', 'status'))['status'])
        missing = sorted(set(names) - set(available))
        if missing != previously_missing:
            print(f'Found {len(names)-len(missing)}/{len(names)} artifact names', flush=True)
            previously_missing = missing
        if not missing:
            break
        if all(s == 'completed' for s in status) or time.monotonic() >= end:
            raise SystemExit('Incomplete scorecard: ' + ', '.join(missing))
        time.sleep(90)
    for name, (ref, task) in sorted(names.items()):
        artifact_id = available[name]
        archive = gh('api', f'repos/{repo}/actions/artifacts/{artifact_id}/zip')
        row = read_cell(archive, ref, task)
        path = root / ref / f'{task}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row)+'\n')


if __name__ == '__main__':
    collect(Path(sys.argv[1]), sys.argv[2:])
