#!/usr/bin/env python3
"""Build a digest-only exclusion index from frozen *public* benchmark datasets."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from reference import CONFIG, github_jsonl, rows_for, demonstrations

PROMPTS = {'hellaswag':('ctx','ctx_a','ctx_b'), 'arc':('question',), 'piqa':('goal',),
           'mmlu_cloze':('question',), 'commonsenseqa':('question',), 'triviaqa':('question',),
           'winogrande':('sentence',), 'openbookqa':('question_stem',), 'gsm8k':('question',),
           'ifeval':('prompt',), 'bbh':('input',)}
RESPONSES = {'hellaswag':('endings',), 'arc':('choices',), 'piqa':('sol1','sol2'),
             'mmlu_cloze':('choices',), 'commonsenseqa':('choices',),
             'openbookqa':('choices',), 'gsm8k':('answer',), 'bbh':('target',)}


def words(text):
    return re.findall('[a-z0-9]+', unicodedata.normalize('NFKC', text).lower())


def stamp(kind,text):
    return hashlib.sha256((kind+'|'+text).encode('ascii')).hexdigest()


def candidates(text, exact):
    tokens=words(text)
    if exact and len(tokens)>=3:
        yield stamp('exact',' '.join(tokens))
    for i in range(len(tokens)-7):
        phrase=' '.join(tokens[i:i+8])
        if len(phrase)>=30:
            yield stamp('gram',phrase)


def strings(value):
    if isinstance(value,str):
        yield value
    elif isinstance(value,list):
        for child in value:
            yield from strings(child)
    elif isinstance(value,dict) and 'text' in value:
        yield from strings(value['text'])


def add(hashes, task, row):
    prompts=[s for key in PROMPTS[task] for s in strings(row.get(key)) if words(s)]
    if not prompts:
        raise ValueError(f'{task} dataset schema does not expose any expected prompt')
    for text in prompts:
        hashes.update(candidates(text,True))
    for key in RESPONSES.get(task,()):
        for text in strings(row.get(key)):
            hashes.update(candidates(text,False))


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    hashes=set(); count=Counter()
    tasks=set(CONFIG['base_suite']+CONFIG['instruction_suite'])
    for task in sorted(tasks):
        spec=CONFIG['tasks'][task]
        if task=='mt_bench':
            rows=github_jsonl(spec,'questions')
            if len(rows)!=80:
                raise ValueError('MT-Bench pin changed')
            for row in rows:
                for turn in row['turns']:
                    hashes.update(candidates(turn,True)); count[task]+=1
            # Published reference answers are also evaluation-only.
            for row in github_jsonl(spec,'reference_answers'):
                for answer in row['choices'][0]['turns']:
                    hashes.update(candidates(answer,False))
            continue
        for conf in spec['configs']:
            for row in rows_for(task,conf,spec,spec['split']):
                add(hashes,task,row); count[task]+=1
            if 'demonstration_split' in spec:
                split=spec['demonstration_split']; demos=rows_for(task,conf,spec,split)
                for i in demonstrations(task,conf,split,len(demos),spec['shots']):
                    add(hashes,task,demos[i]); count[task+'-examples']+=1
        print(f'{task}: {count[task]} public prompt rows indexed',flush=True)
    if any(count[t]<=0 for t in tasks):
        raise ValueError('Incomplete public benchmark coverage')
    dest=out/'public-exclusion-sha256.txt'
    dest.write_text(''.join(h+'\n' for h in sorted(hashes)),encoding='ascii')
    meta={'schema':'ethiel.public-exclusions.v1','protocol':CONFIG['protocol']['id'],'rows_by_task':dict(count),
          'digests':len(hashes),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),
          'method':'NFKC lowercase ASCII words; exact prompts (3+ words) and shared contiguous 8-word spans (30+ chars)',
          'private_suite_accessed':False,'limitation':'Detects copied passages and long partial overlaps, not arbitrary paraphrases.'}
    (out/'public-exclusion-manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f'::notice::Public benchmark exclusions: {len(tasks)} benchmark families; {len(hashes)} unique digests; file SHA-256 {meta["sha256"]}.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); main(p.parse_args().out)
