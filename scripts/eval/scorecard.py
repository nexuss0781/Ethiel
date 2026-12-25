#!/usr/bin/env python3
"""Reject missing, mismatched or diagnostic scores rather than filling with published rows."""
import json
import math
from pathlib import Path
import sys
from reference import CONFIG, PROTOCOL


def main(root):
    missing = []
    for ref, pin in CONFIG['references'].items():
        print(f'\n### {ref}\n\n| Task | Score |\n|---|---:|')
        for task in CONFIG[pin['suite']+'_suite']:
            file = root / ref / f'{task}.json'
            if not file.is_file():
                missing.append(f'{ref}/{task}')
                print(f'| {task} | MISSING |')
                continue
            row = json.loads(file.read_text())
            assert row['reference'] == ref and row['checkpoint'] == pin and row['task'] == task
            assert row['protocol'] == PROTOCOL['id'] and row['diagnostic_only'] is False
            score = row['result']['score']
            assert math.isfinite(score)
            if task == 'mt_bench':
                assert row['result']['n'] == 160 and 1 <= score <= 10
            else:
                assert set(row['result']['configs']) == set(CONFIG['tasks'][task]['configs'])
                assert all(c['n'] > 0 for c in row['result']['configs'].values()) and 0 <= score <= 100
            print(f'| {task} | {score:.3f} |')
    if missing:
        print(f'\n**Incomplete reference scorecard:** {len(missing)} missing cells.')
        raise SystemExit(1)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
