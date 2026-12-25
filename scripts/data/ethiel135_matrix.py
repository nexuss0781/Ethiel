#!/usr/bin/env python3
"""One bounded native tensor-owner round: locked planning, worker, and assembly."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess

from ethiel135_preflight import PARAMETERS, VOCAB, fields, select, sha256
from verify_pilot_masks import expect, verify_file

COUNT = 20
STEPS = 64
CONFIG = Path('configs/smollm2-shaped-135m-cpu.conf')
LOCK = Path('configs/ethiel-135m-pilot-lock.json')


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def read(path):
    expect(path.stat().st_size <= 128 * 1024, f'oversized metadata: {path.name}')
    return json.loads(path.read_text())


def fact(path):
    return {'sha256': sha256(path), 'bytes': path.stat().st_size}


def native(tok, *argv):
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', OMP_DYNAMIC='FALSE')
    env.pop('HF_TOKEN', None)
    env.pop('GH_TOKEN', None)
    env.pop('ETHIEL_135M_TRAINING_READ_TOKEN', None)
    out = subprocess.check_output(['./build/ethiel', *map(str, argv), '--tokenizer', str(tok), '--threads', '2'],
                                  env=env, text=True)
    print(out, end='', flush=True)
    return out


def locked(root):
    lock = read(LOCK)
    expect(lock['schema'] == 'ethiel.pilot-lock.v1', 'unexpected data lock')
    expect(sha256(root / 'pretraining-pilot-manifest.json') == lock['pretrainingManifestSha256'], 'pretraining manifest drift')
    tok = root / 'tokenizer.ethtok'
    verify_file(tok, lock['tokenizer'], 1, 256)
    return tok, lock


def fresh(tok, base):
    native(tok, 'init', '--config', CONFIG, '--out', base)
    [info] = select(native(tok, 'inspect', '--checkpoint', base), 'phase=')
    expect(info['phase'] == 'pretrain' and all(int(info[k]) == v for k, v in
           {'parameters': PARAMETERS, 'vocab': VOCAB, 'context': 2048, 'optimizer': 0, 'step': 0}.items()), 'wrong fresh base')


def shard(idx):
    return f'train-{idx:02d}.ethdata'


def worker_name(idx):
    return f'owner-{idx:02d}'


def materialize_shards(root, tok, lock, dest):
    train = root / 'train.ethdata'
    verify_file(train, lock['splits']['pretrain']['train'], 1, 256)
    native(tok, 'shard-data', '--data', train, '--out', dest, '--count', COUNT)
    return train


def plan(args):
    tok, lock = locked(args.data)
    args.work.mkdir()
    shards = args.work / 'shards'
    train = materialize_shards(args.data, tok, lock, shards)
    [coverage] = select(native(tok, 'verify-shards', '--data', train, '--dir', shards, '--count', COUNT,
                               '--max-target-gap', 256), 'verified shards=')
    expect(all(int(coverage[k]) == lock['splits']['pretrain']['train'][k] for k in ('records','targets')), 'coverage differs from lock')
    base = args.work / 'initial.ethckpt'
    fresh(tok, base)
    jobs = []
    for idx in range(COUNT):
        path = shards / shard(idx)
        [info] = select(native(tok, 'dataset-info', '--data', path), 'phase=')
        jobs.append({'owner': idx, 'file': path.name, 'dataset': info['identity'], 'records': int(info['records']),
                     'targets': int(info['targets']), **fact(path)})
    expect(len({j['dataset'] for j in jobs}) == COUNT, 'duplicate data identity')
    args.out.mkdir()
    dump(args.out / 'plan.json', {'schema': 'ethiel.tensor-owner-round.v1', 'run': args.run, 'round': 1,
         'owners': COUNT, 'stepsPerOwner': STEPS, 'configSha256': sha256(CONFIG), 'lockSha256': sha256(LOCK),
         'base': fact(base), 'tokenizerSha256': sha256(tok), 'assignmentSha256': sha256(shards / 'train-shards.tsv'),
         'coverage': coverage, 'workers': jobs})
    print('::notice::Locked data assigned exactly once to 20 native tensor owners. One round only; each owner is capped at 64 local updates.')


def read_plan(args, tok):
    p = read(args.plan)
    expect(p['schema'] == 'ethiel.tensor-owner-round.v1' and p['run'] == args.run and p['round'] == 1 and
           p['owners'] == COUNT and p['stepsPerOwner'] == STEPS and len(p['workers']) == COUNT and
           p['tokenizerSha256'] == sha256(tok) and p['lockSha256'] == sha256(LOCK) and p['configSha256'] == sha256(CONFIG),
           'round plan does not match this run, code configuration, or locked dataset')
    return p


def partition_info(tok, path, entry):
    [meta] = select(native(tok, 'partition-info', '--checkpoint', path), 'phase=')
    expected = {'phase':'pretrain', 'step':str(STEPS), 'optimizer':'0', 'round':'1', 'part':str(entry['owner']),
                'parts':str(COUNT), 'dataset':entry['dataset']}
    expect(all(meta.get(k) == v for k, v in expected.items()), 'partition identity mismatch')
    return meta


def train(args):
    tok, lock = locked(args.data)
    p = read_plan(args, tok)
    expect(0 <= args.owner < COUNT, 'invalid owner')
    j = p['workers'][args.owner]
    expect(j['owner'] == args.owner and j['file'] == shard(args.owner), 'worker assignment mismatch')
    args.work.mkdir()
    shards = args.work / 'shards'
    materialize_shards(args.data, tok, lock, shards)
    data = shards / j['file']
    expect(sha256(shards / 'train-shards.tsv') == p['assignmentSha256'] and
           fact(data) == {k:j[k] for k in ('sha256','bytes')}, 'worker data differs from the plan')
    base = args.work / 'initial.ethckpt'
    fresh(tok, base)
    expect(fact(base) == p['base'], 'fresh base differs from the plan')
    part = args.work / 'result.ethpart'
    expect(re.fullmatch(r'age1[023456789acdefghjklmnpqrstuvwxyz]{58}', args.recipient) is not None, 'invalid age recipient')
    log = native(tok, 'pretrain', '--data', data, '--config', CONFIG, '--from', base, '--out', part,
                 '--parts', COUNT, '--part', args.owner, '--round', 1, '--save-every', 0)
    trace = select(log, 'train step=')
    expect([int(r['step']) for r in trace] == list(range(1, STEPS + 1)) and
           all(int(r['targets']) > 0 and all(float(r[k]) > 0 and math.isfinite(float(r[k])) for k in ('nll','grad_norm','lr'))
               for r in trace), 'worker has missing, nonfinite, or zero updates')
    meta = partition_info(tok, part, j)
    args.out.mkdir()
    encrypted = args.out / 'partition.age'
    subprocess.run(['age', '--encrypt', '--recipient', args.recipient, '--output', encrypted, part], check=True)
    dump(args.out / 'receipt.json', {'run':args.run, 'owner':args.owner, 'planSha256':sha256(args.plan),
         'partition':fact(part), 'ciphertext':fact(encrypted), 'state':meta, 'updates':len(trace),
         'targets':sum(int(r['targets']) for r in trace)})
    print(f'::notice::Owner {args.owner:02d} finished {STEPS} native CPU updates; encrypted tensor partition ready.', flush=True)


def assemble(args):
    tok, _ = locked(args.data)
    p = read_plan(args, tok)
    args.work.mkdir()
    base = args.work / 'initial.ethckpt'
    fresh(tok, base)
    expect(fact(base) == p['base'], 'assembly base differs from the plan')
    expect({v.name for v in args.results.iterdir()} == {worker_name(i) for i in range(COUNT)}, 'missing or unexpected owner artifacts')
    parts = []
    receipts = []
    for idx, entry in enumerate(p['workers']):
        folder = args.results / worker_name(idx)
        receipt = read(folder / 'receipt.json')
        cipher = folder / 'partition.age'
        expect(entry['owner'] == idx and receipt['run'] == args.run and receipt['owner'] == idx and
               receipt['planSha256'] == sha256(args.plan) and receipt['updates'] == STEPS and
               0 < receipt['targets'] <= STEPS * 256 and fact(cipher) == receipt['ciphertext'], 'invalid owner receipt')
        part = args.work / f'part-{idx:02d}.ethpart'
        subprocess.run(['age', '--decrypt', '--identity', args.identity, '--output', part, cipher], check=True)
        expect(fact(part) == receipt['partition'] and partition_info(tok, part, entry) == receipt['state'], 'decrypted partition mismatch')
        parts.append(str(part.resolve()))
        receipts.append(receipt)
    manifest = args.work / 'assembly.txt'
    manifest.write_text('\n'.join(parts) + '\n')
    checkpoint = args.work / 'candidate.ethckpt'
    native(tok, 'assemble', '--manifest', manifest, '--out', checkpoint, '--base', base,
           '--phase', 'pretrain', '--parts', COUNT, '--round', 1, '--step', STEPS)
    [meta] = select(native(tok, 'inspect', '--checkpoint', checkpoint), 'phase=')
    expect(meta['phase'] == 'pretrain' and all(int(meta[k]) == v for k,v in
           {'parameters':PARAMETERS,'step':STEPS,'optimizer':0,'vocab':VOCAB}.items()), 'bad assembled checkpoint')
    with checkpoint.open('rb') as updated, base.open('rb') as initial:
        updated.seek(-8, os.SEEK_END); initial.seek(-8, os.SEEK_END)
        expect(updated.read(8) != initial.read(8), 'assembly did not change the initial weight payload')
    args.out.mkdir(exist_ok=True)
    dump(args.out / 'assembly-audit.json', {'schema':'ethiel.matrix-assembly.v1','run':args.run,'planSha256':sha256(args.plan),
         'owners':COUNT,'updatesAcrossOwners':COUNT * STEPS,'targetsAcrossOwners':sum(r['targets'] for r in receipts),
         'tokenizerSha256':sha256(tok),'checkpoint':fact(checkpoint),'state':meta,'status':'assembled-unqualified'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'train', 'assemble'))
    for name in ('data', 'work', 'out', 'plan', 'results', 'identity'):
        parser.add_argument(f'--{name}', type=Path, required=name in ('data','work','out'))
    parser.add_argument('--run', type=int, required=True)
    parser.add_argument('--owner', type=int)
    parser.add_argument('--recipient')
    args = parser.parse_args()
    {'plan':plan,'train':train,'assemble':assemble}[args.mode](args)


if __name__ == '__main__':
    main()
