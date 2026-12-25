#!/usr/bin/env python3
"""Author original, parameterized dialogue cases locally; seal with a custodian's public age key."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import secrets
import subprocess


# Disjoint scenario families. Do not use either split as training data.
SCENARIOS = {
    'development': (
        ('craft table', 'label', 'sampler'), ('library cart', 'shelf', 'notebook'),
        ('pond census', 'marker', 'field recorder'), ('bicycle locker', 'tag', 'pump'),
    ),
    'final': (
        ('community pantry', 'crate code', 'donation ledger'),
        ('theater rehearsal', 'cue label', 'spare prop'),
        ('neighborhood tool library', 'bin code', 'socket wrench'),
        ('volunteer garden', 'plot label', 'seed packet'),
        ('museum workshop', 'station code', 'brush kit'),
        ('school radio club', 'rack label', 'headset'),
        ('weekend ferry office', 'folder code', 'lost-item envelope'),
        ('local ceramics studio', 'shelf label', 'glaze sample'),
        ('trail maintenance crew', 'bag tag', 'repair kit'),
        ('community choir', 'binder code', 'replacement score'),
    ),
}


def build(split, seed):
    r = random.Random(seed)
    # No overlap between development and final answer namespaces.
    prefix = 'D' if split == 'development' else 'F'
    def code():
        return prefix + '-' + ''.join(r.sample('ABCDEFGHJKMNPQRSTVWXYZ', 4)) + str(r.randrange(100,1000))
    used = set()
    def next_code():
        while True:
            candidate = code()
            if candidate not in used:
                used.add(candidate)
                return candidate
    scales = (20, 10, 20) if split == 'development' else (100, 50, 100)
    cases = {'fact_flip':[], 'unanswerable':[], 'multiturn':[]}
    for i in range(scales[0]):
        location, field, item = SCENARIOS[split][i % len(SCENARIOS[split])]
        a,b,other = (next_code() for _ in range(3))
        lines = (
            f'The {location} record says the {field} for the {item} is {{answer}}. '
            f'A nearby open box has unrelated code {other}. What is the {field} for the {item}? Reply with the code only.',
            f'I copied two entries from the {location}. The {item} has {field} {{answer}}. '
            f'The sign-in sheet has code {other}. Give me only the {item}\'s {field}.',
            f'Please check my {location} notes: a loose sticker says {other}, but the {item}\'s '
            f'{field} is {{answer}}. What code should I write for the {item}? Just the code.',
        )
        template = lines[i % len(lines)]
        cases['fact_flip'].append({'id':f'{prefix}-P-{i:03}', 'variants':[
            {'user':template.format(answer=k), 'exact':k} for k in (a,b)]})
    for i in range(scales[1]):
        location, field, item = SCENARIOS[split][i % len(SCENARIOS[split])]
        distractor = next_code()
        wording = (
            f'I have one note from the {location}: the sign-in sheet reads {distractor}. '
            f'What is the {field} for the {item}? Use only this note.',
            f'Help with the {location} inventory. It lists the {item}, and a packing slip marked '
            f'{distractor}, but those are the only details I have. What is the {item}\'s {field}?',
        )
        cases['unanswerable'].append({'id':f'{prefix}-U-{i:03}','user':wording[i%2],
                                    'missing_field':field,'item':item,'distractor':distractor})
    for i in range(scales[2]):
        location, field, item = SCENARIOS[split][i % len(SCENARIOS[split])]
        a,b = next_code(),next_code()
        category = ('recall','correction','clarification')[i%3]
        if category == 'recall':
            turns = [
                {'user':f'For our {location}, remember that the {item}\'s {field} is {a}. Acknowledge briefly.'},
                {'user':'Before we continue, give me one simple reason why keeping a record helps.'},
                {'user':f'Back to the {item}: what was its {field}? Reply with the code only.','exact':a},
            ]
        elif category == 'correction':
            turns = [
                {'user':f'The {location} tag sheet has {a} for the {item}\'s {field}. Which code is on the sheet? Code only.', 'exact':a},
                {'user':f'That sheet was stale; the actual {field} is {b}. Please update your understanding.'},
                {'user':f'Which code belongs to the {item} now? Reply with only the corrected code.', 'exact':b},
            ]
        else:
            turns = [
                {'user':f'At the {location} I need the {field} for one of two {item}s: the indoor one is {a} and the outdoor one is {b}. '
                        'What is its code?', 'require_clarification':'which of the two items'},
                {'user':'I mean the outdoor one. Please give its code only.', 'exact':b},
            ]
        cases['multiturn'].append({'id':f'{prefix}-M-{i:03}','category':category,'turns':turns})
    return {'schema':'ethiel-conversation-v1','split':split,'counts':{k:len(v) for k,v in cases.items()},'cases':cases}


def payload(suite):
    return (json.dumps(suite, ensure_ascii=False, sort_keys=True, separators=(',',':'))+'\n').encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=list(SCENARIOS))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--recipient',help='custodian age public recipient (age1… or ssh public key); never pass the private key')
    a = p.parse_args()
    if a.split == 'final':
        if not a.recipient or not a.out.name.endswith('.age'):
            p.error('final cases require --recipient and an .age output path')
        # The unpredictable salt protects the commitment against reconstruction from the source.
        suite = build('final', secrets.randbits(256))
        suite['salt'] = secrets.token_hex(32)
        clear = payload(suite)
        with a.out.open('xb') as f:
            try:
                subprocess.run(['age','--encrypt','--recipient',a.recipient],input=clear,stdout=f,check=True)
            except BaseException:
                a.out.unlink(missing_ok=True)
                raise
        manifest = {'schema':suite['schema'],'split':suite['split'],'counts':suite['counts'],
                    'plaintext_sha256':hashlib.sha256(clear).hexdigest(),
                    'ciphertext_sha256':hashlib.sha256(a.out.read_bytes()).hexdigest()}
        with a.out.with_suffix('.commitment.json').open('x') as f:
            json.dump(manifest,f,indent=2)
            f.write('\n')
        print(json.dumps(manifest))
    else:
        with a.out.open('xb') as f:
            f.write(payload(build('development', 42)))


if __name__ == '__main__':
    main()
