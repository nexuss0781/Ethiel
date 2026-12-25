#!/usr/bin/env python3
"""Recover three remaining BBH configs using row ranges and the untouched few-shot pool."""
import argparse
import json
from pathlib import Path
from statistics import mean
import sys
from types import SimpleNamespace

import reference as r
import shard_bbh_tail as tail

REF, TASK = tail.REF, tail.TASK
RANGES = 4
CONFIGS = tail.tail_plan(TASK, 0)[0]


def span(n, i):
    if not 0 <= i < RANGES or n < RANGES*12:
        raise ValueError('Invalid BBH range')
    groups = (n+11)//12
    return 12*(groups*i//RANGES), min(n, 12*(groups*(i+1)//RANGES))


def score(a, pin):
    sys.path.insert(0, str(a.recipe_root / 'text/evaluation'))
    from smollm2.tasks import TASKS_TABLE
    spec = r.CONFIG['tasks'][TASK]
    model = r.Model(pin['checkpoint'])
    report = {}
    for conf in CONFIGS:
        ds = r.rows_for(TASK, conf, spec, spec['split'])
        first, last = span(len(ds), a.i)
        print(f'{conf} rows {first}:{last} of {len(ds)}', flush=True)
        prompt = next(t.prompt_function for t in TASKS_TABLE if t.name == f'bbh:{conf}')
        outcomes, demos = [], {}
        for group in r.batches(range(first, last), 12):
            docs = [prompt(dict(ds[i])) for i in group]
            rendered = []
            for i, d in zip(group, docs):
                ids = r.demonstrations(TASK, conf, spec['split'], len(ds), spec['shots'], i)
                demos[i] = ids
                fewshot = [prompt(dict(ds[j])) for j in ids]
                prefix = ''.join(x.query + str(x.choices[x.gold_index]) + '\n\n' for x in fewshot)
                rendered.append(model.render(prefix + d.query))
            for d, answer in zip(docs, model.predict(rendered, r.GEN[TASK], r.PROTOCOL['question_stops'])):
                outcomes.append(int(answer.strip() == d.choices[0].strip()))
        report[conf] = {'total':len(ds),'span':[first,last],'outcomes':outcomes,'demonstration_ids':demos}
    tail.worker.dump(a.out, dict(pin, index=a.i, diagnostic_only=True, configs=report))


def join(a,pin):
    details, sizes = {conf:{'outcomes':[],'demonstration_ids':{}} for conf in CONFIGS}, {}
    spec = r.CONFIG['tasks'][TASK]
    for i in range(RANGES):
        p = Path(a.parts) / f'bbh-row-range-{i}' / 'range.json'
        doc = json.loads(p.read_text())
        if doc['index'] != i or doc['diagnostic_only'] is not True or set(doc['configs']) != set(CONFIGS) or any(doc[k] != v for k,v in pin.items()):
            raise ValueError('Mismatched BBH row shard')
        for conf,row in doc['configs'].items():
            n = sizes.setdefault(conf,row['total'])
            start,end=span(n,i)
            dest=details[conf]
            if (row['total'] != n or row['span'] != [start,end] or start != len(dest['outcomes']) or
                    len(row['outcomes']) != end-start or set(row['outcomes'])-{0,1} or
                    set(row['demonstration_ids']) != {str(k) for k in range(start,end)}):
                raise ValueError('BBH shard has missing or overlapping scored rows')
            for k, ids in row['demonstration_ids'].items():
                if ids != r.demonstrations(TASK, conf, spec['split'], n, spec['shots'], int(k)):
                    raise ValueError('BBH demonstration IDs do not match the frozen full pool')
            dest['outcomes'].extend(row['outcomes'])
            dest['demonstration_ids'].update(row['demonstration_ids'])
    configs={k:{'n':len(v['outcomes']),'score':100*mean(v['outcomes'])} for k,v in details.items()}
    if any(configs[k]['n'] != sizes[k] for k in CONFIGS):
        raise ValueError('BBH assembly did not cover every held-out row')
    doc=dict(pin,shard=0,row_span=None,diagnostic_only=True,result={'score':mean(v['score'] for v in configs.values()),'details':details,'configs':configs})
    tail.worker.dump(a.micro_parts / f'{REF}-{TASK}-part-0' / 'part.json',doc)
    # Reuse both audited joins, including their full 27-config set checks.
    sys.argv=[sys.argv[0], '--micro-parts', str(a.micro_parts), '--original-parts', str(a.original_parts), '--out', str(a.out)]
    tail.main()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--i',type=int)
    p.add_argument('--recipe-root',type=Path)
    p.add_argument('--parts',type=Path)
    p.add_argument('--micro-parts',type=Path)
    p.add_argument('--original-parts',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    pin=dict(protocol=r.PROTOCOL['id'],reference=REF,task=TASK,checkpoint=r.CONFIG['references'][REF])
    if a.i is not None and a.recipe_root and not a.parts:
        score(a,pin)
    elif a.i is None and a.parts and a.micro_parts and a.original_parts:
        join(a,pin)
    else:
        p.error('Specify a row range and recipe, or all three join inputs')


if __name__=='__main__':
    main()
