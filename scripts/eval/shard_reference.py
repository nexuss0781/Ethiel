#!/usr/bin/env python3
"""Run or join fixed evaluation shards without changing row order, prompts, or caps."""
import argparse
import copy
import json
from pathlib import Path
from statistics import mean
import sys

import reference as r

N_GSM8K = 1319
N_SHARDS = 3


def plan(task, i):
    if not 0 <= i < N_SHARDS:
        raise ValueError('Invalid shard index')
    spec = r.CONFIG['tasks'][task]
    if task == 'bbh':
        return spec['configs'][i::N_SHARDS], None
    if task == 'gsm8k':
        # Align both breaks to the canonical generation batch of 12 rows.
        edges = (0, 444, 888, N_GSM8K)
        return spec['configs'], (edges[i], edges[i+1])
    raise ValueError('Task does not have an approved shard plan')


def dump(file, payload):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(payload, indent=2)+'\n')


def shard(args, payload):
    configs, span = plan(args.task, args.shard)
    sys.path.insert(0, str(args.recipe_root / 'text/evaluation'))
    pin = payload['checkpoint']
    spec = copy.deepcopy(r.CONFIG['tasks'][args.task])
    spec['configs'] = configs
    if span:
        original = r.rows_for
        def rows(task, conf, spec, split):
            data = original(task, conf, spec, split)
            if split == spec['split']:
                if len(data) != N_GSM8K or spec['demonstration_split'] == split:
                    raise ValueError('Unexpected GSM8K row count or demonstration split')
                return data.select(range(*span))
            return data
        r.rows_for = rows
    report = r.public_cell(r.Model(pin), args.task, spec, None)
    payload.update(shard=args.shard, diagnostic_only=True, row_span=span, result=report)
    dump(args.out, payload)


def join(args, payload):
    configs, details = {}, {}
    for i in range(N_SHARDS):
        path = args.parts / f'{args.reference}-{args.task}-part-{i}' / 'part.json'
        part = json.loads(path.read_text())
        expected_configs, span = plan(args.task, i)
        if (any(part[k] != v for k,v in payload.items()) or part['diagnostic_only'] is not True or
                part['shard'] != i or part['row_span'] != (list(span) if span else None) or
                set(part['result']['configs']) != set(expected_configs) or
                set(part['result']['details']) != set(expected_configs)):
            raise ValueError(f'Mismatched shard {i}')
        for k in expected_configs:
            outcome = part['result']['details'][k]['outcomes']
            shots = part['result']['details'][k]['demonstration_ids']
            if not outcome or part['result']['configs'][k]['n'] != len(outcome):
                raise ValueError('Incomplete dataset shard')
            if len(shots) != len(outcome) or any(len(v) != r.CONFIG['tasks'][args.task]['shots'] for v in shots.values()):
                raise ValueError('Missing demonstration records')
            d = details.setdefault(k, {'outcomes': [], 'demonstration_ids': {}})
            offset = span[0] if span else 0
            if len(d['outcomes']) != offset or (span and len(outcome) != span[1]-span[0]):
                raise ValueError('Shards must cover each row exactly once, in order')
            d['outcomes'].extend(outcome)
            d['demonstration_ids'].update({str(int(j)+offset):v for j,v in shots.items()})
    for k,d in details.items():
        configs[k] = {'n':len(d['outcomes']), 'score':100*mean(d['outcomes'])}
    if set(configs) != set(r.CONFIG['tasks'][args.task]['configs']):
        raise ValueError('Not every config was covered')
    payload.update(diagnostic_only=False, result={'score':mean(v['score'] for v in configs.values()),
                                                'configs':configs, 'details':details})
    dump(args.out, payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', choices=('smollm-instruct','smollm2-instruct'), required=True)
    p.add_argument('--task', choices=('gsm8k','bbh'), required=True)
    p.add_argument('--shard', type=int)
    p.add_argument('--recipe-root', type=Path)
    p.add_argument('--parts', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    payload = {'protocol': r.PROTOCOL['id'], 'reference': args.reference,
               'task': args.task, 'checkpoint': r.CONFIG['references'][args.reference]}
    if args.shard is not None and args.recipe_root and not args.parts:
        shard(args, payload)
    elif args.shard is None and args.parts and not args.recipe_root:
        join(args, payload)
    else:
        p.error('Use --shard with --recipe-root, or --parts to join')


if __name__ == '__main__':
    main()
