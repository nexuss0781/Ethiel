#!/usr/bin/env python3
"""Reconstruct only the missing first BBH partition, using two completed partitions unchanged."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import shard_reference as worker
from reference import CONFIG, PROTOCOL

REF, TASK = 'smollm-instruct', 'bbh'
CANONICAL_PLAN = worker.plan


def tail_plan(task, i):
    if task != TASK or not 0 <= i < worker.N_SHARDS:
        raise ValueError('Invalid missing-part BBH shard')
    configs, _ = CANONICAL_PLAN(task, 0)
    return configs[i::worker.N_SHARDS], None


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--micro', type=int)
    arg.add_argument('--recipe-root', type=Path)
    arg.add_argument('--micro-parts', type=Path)
    arg.add_argument('--original-parts', type=Path)
    arg.add_argument('--out', type=Path, required=True)
    a = arg.parse_args()
    pin = {'protocol': PROTOCOL['id'], 'reference': REF, 'task': TASK,
           'checkpoint': CONFIG['references'][REF]}
    worker.plan = tail_plan
    if a.micro is not None and a.recipe_root and not a.micro_parts and not a.original_parts:
        worker.shard(SimpleNamespace(task=TASK, shard=a.micro, recipe_root=a.recipe_root, out=a.out), pin)
        return
    if a.micro is not None or a.recipe_root or not a.micro_parts or not a.original_parts:
        arg.error('Use --micro with --recipe-root, or --micro-parts with --original-parts')
    part0 = a.original_parts / f'{REF}-{TASK}-part-0' / 'part.json'
    # Each nested join validates its own configs and demonstration counts. The
    # intermediate packet is never published as a complete benchmark result.
    full_configs = CONFIG['tasks'][TASK]['configs']
    subset, _ = CANONICAL_PLAN(TASK, 0)
    try:
        CONFIG['tasks'][TASK]['configs'] = subset
        # tail_plan is based on the full frozen list captured above.
        worker.plan = lambda task, i: (subset[i::worker.N_SHARDS], None)
        worker.join(SimpleNamespace(task=TASK, reference=REF, parts=a.micro_parts, out=part0), dict(pin))
    finally:
        CONFIG['tasks'][TASK]['configs'] = full_configs
    temp = json.loads(part0.read_text())
    temp.update(diagnostic_only=True, shard=0, row_span=None)
    worker.dump(part0, temp)
    worker.plan = CANONICAL_PLAN
    worker.join(SimpleNamespace(task=TASK, reference=REF, parts=a.original_parts, out=a.out), pin)


if __name__ == '__main__':
    main()
