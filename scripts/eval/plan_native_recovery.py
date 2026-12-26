#!/usr/bin/env python3
"""Plan only incomplete shards from an immutable qualification run."""
import argparse
import json
from pathlib import Path

from native_pilot import SHARDS, check

# Long generation windows are partitioned without changing frozen row IDs.
SUBDIVISIONS = {'gsm8k': 8, 'arc': 8, 'hellaswag': 4, 'triviaqa': 4}
EARLY = {('winogrande', 0), ('openbookqa', 0)}


def plan(artifacts, early):
    names = {a['name'] for a in artifacts if not a['expired']}
    result = []
    for task, count in SHARDS.items():
        for index in range(count):
            if ((task, index) in EARLY) != early or f'pilot-{task}-{index}' in names:
                continue
            n = SUBDIVISIONS.get(task, 1)
            result.extend(dict(task=task, index=index, sub=i, count=n) for i in range(n)
                          if n == 1 or f'repair-{task}-{index}-{i}' not in names)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('artifact_list', type=Path)
    p.add_argument('--repaired-list', type=Path)
    p.add_argument('--early', action='store_true')
    args = p.parse_args()
    data = json.loads(args.artifact_list.read_text())
    check(data['total_count'] == len(data['artifacts']), 'incomplete original artifact inventory')
    if not args.early:
        check(any(a['name']=='pilot-prose' and not a['expired'] for a in data['artifacts']), 'original prose artifact missing')
    artifacts = data['artifacts']
    if args.repaired_list:
        extra = json.loads(args.repaired_list.read_text())
        check(extra['total_count'] == len(extra['artifacts']), 'incomplete prior recovery inventory')
        artifacts += extra['artifacts']
    matrix = plan(artifacts, args.early)
    print('needed=' + ('true' if matrix else 'false'))
    print('matrix=' + json.dumps({'include': matrix}, separators=(',', ':')))


if __name__ == '__main__':
    main()
