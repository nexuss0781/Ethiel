#!/usr/bin/env python3
"""Final CPU partitions for MMLU and BBH, with parity-checked likelihood projection."""
import sys

import reference as r
import shard_reference as worker
from reference_fast import RecoveryModel

N_MMLU = 14042
canonical_plan = worker.plan
canonical_shard = worker.shard


def plan(task, i):
    if task == 'mmlu_cloze':
        if not 0 <= i < worker.N_SHARDS:
            raise ValueError('Invalid MMLU shard index')
        edges = (0, 4680, 9360, N_MMLU)
        return ['all'], (edges[i], edges[i+1])
    return canonical_plan(task, i)


def shard(args, payload):
    if args.task != 'mmlu_cloze':
        return canonical_shard(args, payload)
    configs, span = plan(args.task, args.shard)
    sys.path.insert(0, str(args.recipe_root / 'text/evaluation'))
    spec = r.CONFIG['tasks'][args.task]
    if spec['shots'] or spec['configs'] != configs:
        raise ValueError('MMLU plan is only for the frozen zero-shot all/test split')
    source = r.rows_for
    def rows(task, conf, spec, split):
        data = source(task, conf, spec, split)
        if split != 'test' or len(data) != N_MMLU:
            raise ValueError('Unexpected MMLU split or row count')
        return data.select(range(*span))
    r.rows_for = rows
    report = r.public_cell(RecoveryModel(payload['checkpoint']), args.task, spec, None)
    payload.update(shard=args.shard, diagnostic_only=True, row_span=span, result=report)
    worker.dump(args.out, payload)


def join(args, payload):
    if args.task != 'mmlu_cloze':
        return worker.join(args, payload)
    from statistics import mean
    outcomes = []
    for i in range(worker.N_SHARDS):
        from json import loads
        path = args.parts / f'{args.reference}-{args.task}-part-{i}' / 'part.json'
        doc = loads(path.read_text())
        configs, (first, last) = plan(args.task, i)
        if (len(outcomes) != first or any(doc[k] != v for k,v in payload.items()) or
                doc['shard'] != i or doc['diagnostic_only'] is not True or doc['row_span'] != [first,last] or
                set(doc['result']['configs']) != set(configs)):
            raise ValueError('Invalid MMLU shard metadata')
        config = doc['result']['configs']['all']
        detail = doc['result']['details']['all']
        if (config['n'] != last-first or len(detail['outcomes']) != last-first or
                set(detail['outcomes']) - {0,1} or detail['demonstration_ids']):
            raise ValueError('Incomplete or invalid zero-shot MMLU results')
        outcomes.extend(detail['outcomes'])
    if len(outcomes) != N_MMLU:
        raise ValueError('MMLU assembly does not cover every test row')
    score = 100*mean(outcomes)
    payload.update(diagnostic_only=False,result={'score':score,'configs':{'all':{'score':score,'n':N_MMLU}},
                                                'details':{'all':{'outcomes':outcomes,'demonstration_ids':{}}}})
    worker.dump(args.out,payload)


def main():
    import argparse
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',choices=('smollm2-base','smollm2-instruct'),required=True)
    p.add_argument('--task',choices=('mmlu_cloze','bbh'),required=True)
    p.add_argument('--shard',type=int)
    p.add_argument('--recipe-root',type=Path)
    p.add_argument('--parts',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    pin=r.CONFIG['references'][args.reference]
    if args.task not in r.CONFIG[pin['suite']+'_suite']:
        p.error('Reference does not have this benchmark in its suite')
    payload={'protocol':r.PROTOCOL['id'],'reference':args.reference,'task':args.task,'checkpoint':pin}
    if args.shard is not None and args.recipe_root and not args.parts:
        shard(args,payload)
    elif args.shard is None and args.parts and not args.recipe_root:
        join(args,payload)
    else:
        p.error('Use --shard with --recipe-root, or --parts to join')


if __name__=='__main__':
    main()
