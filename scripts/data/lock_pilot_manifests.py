#!/usr/bin/env python3
"""Freeze audit metadata from two successful pilot runs (never corpus text)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


PUBLIC_INDEX = 'fd36784be5eeaeafef7b2a96ee19d2ada525b857dc1bb4d82b71d631bc398735'
SPLITS = ('train', 'validation', 'test')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hexhash(value):
    require(isinstance(value, str) and re.fullmatch(r'[a-f0-9]{64}', value), 'invalid SHA-256')
    return value


def number(entry, key):
    value = entry[key]
    require(type(value) is int and value > 0, f'invalid {key}')
    return value


def file_lock(entry, phase=None, context=None):
    result = {'sha256': hexhash(entry['sha256']), 'bytes': number(entry, 'bytes')}
    if phase is not None:
        require(entry['phase'] == phase and entry['context'] == context, 'wrong data phase or context')
        result.update(records=number(entry, 'records'), targets=number(entry, 'targets'),
                      selectionSha256=hexhash(entry['selectionSha256']), context=context)
    return result


def read(root, phase):
    path = root / f'{phase}-pilot-manifest.json'
    require(path.stat().st_size < 500_000, 'unexpected manifest size')
    data = path.read_bytes()
    m = json.loads(data)
    schema = {'pretraining': 'ethiel.pretrain-pilot.v1', 'sft': 'ethiel.sft-pilot.v1'}[phase]
    require(m['schema'] == schema and m['status'] == 'prepared-no-optimizer', 'unexpected producer schema/status')
    require(m['exclusionsSha256'] == PUBLIC_INDEX and hexhash(m['mixtureSha256']), 'wrong input commitments')
    require(len(m['sources']) == 3, 'wrong source count')
    return m, sha256(data).hexdigest()


def build(baseline, verified, baseline_run, verified_run):
    old, _ = read(baseline, 'pretraining')
    pre, pre_digest = read(verified, 'pretraining')
    sft, sft_digest = read(verified, 'sft')
    require(pre['mixtureSha256'] == old['mixtureSha256'] == sft['mixtureSha256'], 'wrong mixture among runs')
    tok = file_lock(pre['files']['tokenizer'])
    require(pre['vocab'] == old['vocab'] == 49152 and tok == file_lock(old['files']['tokenizer']) and
            tok['sha256'] == sft['tokenizerSha256'], 'tokenizer drift between runs or phases')
    splits = {}
    for phase, source, context in [('pretrain', pre, 256), ('sft', sft, 512)]:
        splits[phase] = {split: file_lock(source['files'][split], phase, context) for split in SPLITS}
        for split in SPLITS:
            if phase == 'pretrain':
                ref = file_lock(old['files'][split], phase, context)
                require(all(ref[k] == splits[phase][split][k] for k in ('sha256', 'bytes', 'targets', 'records')),
                        f'pretraining artifact did not reproduce: {split}')
            else:
                rows = [src['splits'][split] for src in source['sources']]
                for key in ('targets', 'records'):
                    require(sum(r[key] for r in rows) == splits[phase][split][key], 'SFT source count mismatch')
                if split != 'train':
                    require(all(r['records'] >= 80 for r in rows) and rows[-1]['groups'] >= 5,
                            'insufficient SFT held-out coverage')
    val_contexts = {str(ctx): file_lock(pre['validationContexts'][str(ctx)], 'pretrain', ctx) for ctx in (512, 2048)}
    for artifact in val_contexts.values():
        require(all(artifact[key] == splits['pretrain']['validation'][key] for key in ('targets','selectionSha256')),
                'validation context changed target membership')
    pre_targets = [src['targets']['train'] for src in pre['sources']]
    sft_targets = [src['splits']['train']['targets'] for src in sft['sources']]
    require(sum(pre_targets) == splits['pretrain']['train']['targets'] and
            all(0 <= limit-n <= 10000 for n,limit in zip(pre_targets,(6000000,2500000,1500000))), 'pretraining quota drift')
    require(all(0 <= limit-n <= 256 for n,limit in zip(sft_targets,(300000,125000,75000))), 'SFT quota drift')
    return {'schema':'ethiel.pilot-lock.v1', 'baselineRun':baseline_run, 'verifiedRun':verified_run,
            'mixtureSha256':pre['mixtureSha256'], 'exclusionsSha256':PUBLIC_INDEX,
            'pretrainingManifestSha256':pre_digest, 'sftManifestSha256':sft_digest,
            'tokenizer':{**tok,'vocab':pre['vocab'],
                         'trainingMembershipSha256':hexhash(pre['tokenizerTrainingMembershipSha256'])},
            'splits':splits, 'pretrainingValidationContexts':val_contexts,
            'pretrainingSourceTargets':pre_targets, 'sftSourceTargets':sft_targets,
            'corpusStorage':'rebuild-from-pinned-sources; no public redistribution'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--verified', type=Path, required=True)
    p.add_argument('--baseline-run', type=int, required=True)
    p.add_argument('--verified-run', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args()
    lock=build(a.baseline,a.verified,a.baseline_run,a.verified_run)
    a.out.write_text(json.dumps(lock, indent=2)+'\n',encoding='utf-8')
    print('::notice::Byte-identical native tokenizer and all three 256-context pretraining files across independent runs.')
    print(f"::notice::Frozen training targets: pretraining {sum(lock['pretrainingSourceTargets']):,}; SFT {sum(lock['sftSourceTargets']):,}.")


if __name__=='__main__':
    main()
