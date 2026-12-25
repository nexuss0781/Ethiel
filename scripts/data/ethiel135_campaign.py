#!/usr/bin/env python3
"""Plan and execute exactly one frozen pretraining pass across native tensor owners."""
import argparse
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

from ethiel135_matrix import COUNT, CONFIG, LOCK, PARAMETERS, VOCAB, dump, fact, locked, materialize_shards, native, read, shard, worker_name
from ethiel135_preflight import select, sha256
from verify_pilot_masks import expect, verify_file

SPEC = Path('configs/ethiel-135m-matrix-campaign.json')


def spec():
    s = read(SPEC)
    expect(s['schema'] == 'ethiel.matrix-pass.v1' and s['workers'] == COUNT and s['batch'] == 1 and
           s['completedRecordsPerOwner'] == 64 and len(s['continuationRecordsPerRound']) == 5,
           'unexpected campaign schedule')
    expect(all(type(n) is int and 0 < n <= 512 for n in s['continuationRecordsPerRound']), 'invalid round size')
    return s


def schedule(s):
    cursor = 0
    for i, count in enumerate([s['completedRecordsPerOwner'], *s['continuationRecordsPerRound']], 1):
        yield i, cursor, count
        cursor += count


def round_config(s, count):
    text = CONFIG.read_text()
    settings = {'seed':str(s['seed']), 'batch':str(s['batch']), 'warmup':str(s['warmup']), 'steps':str(count),
                'lr':s['learningRate'], 'min_lr':s['learningRate']}
    for key, value in settings.items():
        text, n = re.subn(rf'(?m)^{key}=[^\n]+$', f'{key}={value}', text)
        expect(n == 1, f'missing or duplicate config key {key}')
    return text


def window(tok, data, seed, offset, count, dataset):
    [result] = select(native(tok, 'record-window', '--data', data, '--seed', seed, '--offset', offset,
                             '--records', count), 'window dataset=')
    expect(result['dataset'] == dataset and int(result['records']) == count and int(result['offset']) == offset,
           'unexpected native data cursor')
    return int(result['targets'])


def bootstrap(args):
    s = spec()
    tok, lock = locked(args.data)
    old = read(args.first_plan)
    audit = read(args.first_audit)
    expect(old['schema'] == 'ethiel.tensor-owner-round.v1' and old['run'] == s['sourceRun'] and old['round'] == 1 and
           old['owners'] == COUNT and old['stepsPerOwner'] == s['completedRecordsPerOwner'] and
           old['lockSha256'] == sha256(LOCK) and old['configSha256'] == sha256(CONFIG) and
           old['tokenizerSha256'] == sha256(tok) and audit['run'] == s['sourceRun'] and audit['owners'] == COUNT and
           audit['planSha256'] == sha256(args.first_plan) and audit['checkpoint']['sha256'] == s['sourceCheckpointSha256'],
           'completed round is not the pinned starting checkpoint')
    args.out.mkdir()
    data_dir = args.out / 'shards'
    train = materialize_shards(args.data, tok, lock, data_dir)
    native(tok, 'verify-shards', '--data', train, '--dir', data_dir, '--count', COUNT, '--max-target-gap', 256)
    expect(sha256(data_dir / 'train-shards.tsv') == old['assignmentSha256'], 'shard assignment drift')
    workers = old['workers']
    expect([w['owner'] for w in workers] == list(range(COUNT)) and len({w['dataset'] for w in workers}) == COUNT,
           'invalid pinned worker identities')
    rounds = []
    cumulative = 0
    for rnd, offset, count in schedule(s):
        expected_targets = []
        for owner, entry in enumerate(workers):
            path = data_dir / shard(owner)
            expect(entry['file'] == path.name and fact(path) == {k:entry[k] for k in ('sha256','bytes')}, 'worker shard drift')
            expected_targets.append(window(tok, path, s['seed'], offset, count, entry['dataset']))
        targets = sum(expected_targets)
        cumulative += targets
        rounds.append({'round':rnd, 'offset':offset, 'recordsPerOwner':count, 'targetsByOwner':expected_targets,
                       'targets':targets, 'cumulativeTargets':cumulative})
    expect(rounds[0]['targets'] == audit['targetsAcrossOwners'] and audit['updatesAcrossOwners'] == COUNT * s['completedRecordsPerOwner'],
           'first-round actual counts differ from the native order')
    for owner, entry in enumerate(workers):
        expect(rounds[-1]['offset'] + rounds[-1]['recordsPerOwner'] == entry['records'] and
               sum(r['targetsByOwner'][owner] for r in rounds) == entry['targets'], 'owner schedule skips or repeats records')
    expect(cumulative == lock['splits']['pretrain']['train']['targets'], 'campaign does not equal the locked target budget')
    validation = args.data / 'validation.ethdata'
    verify_file(validation, lock['splits']['pretrain']['validation'], 1, 256)
    shutil.copyfile(tok, args.out / tok.name)
    shutil.copyfile(validation, args.out / validation.name)
    dump(args.out / 'campaign.json', {'schema':'ethiel.campaign-plan.v1','run':args.run,'specSha256':sha256(SPEC),
         'lockSha256':sha256(LOCK),'configSha256':sha256(CONFIG),'initialCheckpoint':audit['checkpoint'],
         'tokenizer':fact(tok),'validation':fact(validation),'workers':workers,'rounds':rounds,'totalTargets':cumulative})
    print(f'::notice::Planned exactly {cumulative:,} targets including the completed first round; five additional 20-owner rounds.')


def load_plan(path, run):
    m = read(path)
    s = spec()
    expect(m['schema'] == 'ethiel.campaign-plan.v1' and m['run'] == run and m['specSha256'] == sha256(SPEC) and
           m['lockSha256'] == sha256(LOCK) and m['configSha256'] == sha256(CONFIG) and
           [(r['round'],r['offset'],r['recordsPerOwner']) for r in m['rounds']] == list(schedule(s)), 'campaign plan drift')
    return m


def active(args):
    m = load_plan(args.plan, args.run)
    expect(2 <= args.round <= len(m['rounds']), 'invalid continuation round')
    r = m['rounds'][args.round-1]
    p = read(args.inputs / 'parent.json')
    expect(p['lastRound'] == args.round-1 and p['cumulativeTargets'] == m['rounds'][args.round-2]['cumulativeTargets'] and
           fact(args.inputs / 'parent.ethckpt') == p['checkpoint'] and fact(args.inputs / 'tokenizer.ethtok') == m['tokenizer'],
           'private parent or tokenizer fails continuity')
    return m, r, p


def part_info(tok, path, j, r):
    [meta] = select(native(tok, 'partition-info', '--checkpoint', path), 'phase=')
    expected = {'phase':'pretrain','part':str(j['owner']),'parts':str(COUNT),'dataset':j['dataset'],'optimizer':'0',
                'round':str(r['round']),'step':str(r['recordsPerOwner'])}
    expect(all(meta[k] == v for k,v in expected.items()), 'wrong tensor owner checkpoint')
    return meta


def train(args):
    m, r, parent = active(args)
    expect(0 <= args.owner < COUNT, 'invalid owner')
    j = m['workers'][args.owner]
    tok = args.inputs / 'tokenizer.ethtok'
    data = args.inputs / shard(args.owner)
    expect(j['owner'] == args.owner and j['file'] == data.name and fact(data) == {k:j[k] for k in ('bytes','sha256')},
           'incorrect owner input')
    expect(window(tok, data, spec()['seed'], r['offset'], r['recordsPerOwner'], j['dataset']) == r['targetsByOwner'][args.owner],
           'local window differs from campaign')
    args.out.mkdir()
    scratch = getattr(args, 'scratch', None) or args.inputs
    config = scratch / 'round.conf'
    config.write_text(round_config(spec(), r['recordsPerOwner']))
    part = scratch / 'result.ethpart'
    n = r['recordsPerOwner']
    command = ['./build/ethiel','pretrain','--tokenizer',str(tok),'--threads','2','--data',str(data),'--config',str(config),
               '--from',str(args.inputs / 'parent.ethckpt'),'--out',str(part),'--parts',str(COUNT),'--part',str(args.owner),
               '--round',str(args.round),'--record-offset',str(r['offset']),'--save-every','0']
    # The private reader ran in an earlier step. Don't forward either custody credential.
    env = {k:v for k,v in os.environ.items() if k not in {'HF_TOKEN','GH_TOKEN','ETHIEL_135M_TRAINING_READ_TOKEN'}}
    env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',OMP_DYNAMIC='FALSE')
    trace = []
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True) as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
            trace.extend(select(line,'train step='))
        expect(proc.wait() == 0, 'native worker failed; no partition accepted')
    expect([int(row['step']) for row in trace] == list(range(1,n+1)) and
           all(0 < int(row['targets']) <= 256 and all(math.isfinite(float(row[k])) and float(row[k]) > 0
                for k in ('lr','nll','grad_norm')) for row in trace), 'missing or invalid native updates')
    targets = sum(int(row['targets']) for row in trace)
    expect(targets == r['targetsByOwner'][args.owner], 'actual targets differ from this window')
    part_meta = part_info(tok,part,j,r)
    expect(re.fullmatch(r'age1[023456789acdefghjklmnpqrstuvwxyz]{58}',args.recipient), 'invalid custody recipient')
    encrypted = args.out / 'partition.age'
    subprocess.run(['age','--encrypt','--recipient',args.recipient,'--output',encrypted,part],check=True,env=env)
    dump(args.out/'receipt.json',{'run':args.run,'round':args.round,'owner':args.owner,'offset':r['offset'],'updates':n,
         'targets':targets,'campaignSha256':sha256(args.plan),'parentSha256':parent['checkpoint']['sha256'],
         'ciphertext':fact(encrypted),'partition':fact(part),'state':part_meta})
    print(f'::notice::Round {args.round} owner {args.owner:02d}: {n} updates, {targets:,} planned targets verified.')


def assemble(args):
    m,r,parent = active(args)
    tok = args.inputs / 'tokenizer.ethtok'
    expect({d.name for d in args.results.iterdir()} == {worker_name(i) for i in range(COUNT)}, 'incomplete owner matrix')
    paths = []
    targets = 0
    for i,j in enumerate(m['workers']):
        w = args.results / worker_name(i)
        rc = read(w / 'receipt.json')
        expected = {'run':args.run,'round':args.round,'owner':i,'offset':r['offset'],'updates':r['recordsPerOwner'],
                    'targets':r['targetsByOwner'][i],'campaignSha256':sha256(args.plan),'parentSha256':parent['checkpoint']['sha256']}
        expect(all(rc[k] == v for k,v in expected.items()) and fact(w/'partition.age') == rc['ciphertext'], 'wrong worker receipt')
        part = args.inputs / f'part-{i:02d}.ethpart'
        subprocess.run(['age','--decrypt','--identity',args.identity,'--output',part,w/'partition.age'],check=True)
        expect(fact(part) == rc['partition'] and part_info(tok,part,j,r) == rc['state'], 'owner checkpoint integrity failed')
        paths.append(str(part.resolve()))
        targets += rc['targets']
    expect(targets == r['targets'] and parent['cumulativeTargets'] + targets == r['cumulativeTargets'], 'target accounting mismatch')
    parts = args.inputs/'parts.txt'
    parts.write_text('\n'.join(paths)+'\n')
    args.out.mkdir()
    ckpt = args.out/'candidate.ethckpt'
    native(tok,'assemble','--manifest',parts,'--out',ckpt,'--base',args.inputs/'parent.ethckpt',
           '--phase','pretrain','--parts',COUNT,'--round',args.round,'--step',r['recordsPerOwner'])
    [meta] = select(native(tok,'inspect','--checkpoint',ckpt),'phase=')
    expect(meta['phase']=='pretrain' and int(meta['optimizer'])==0 and int(meta['parameters'])==PARAMETERS and
           int(meta['vocab'])==VOCAB and int(meta['step'])==r['recordsPerOwner'], 'invalid assembled model')
    with ckpt.open('rb') as a,(args.inputs/'parent.ethckpt').open('rb') as b:
        a.seek(-8,2); b.seek(-8,2)
        expect(a.read(8) != b.read(8), 'assembled weight payload did not change')
    dump(args.out/'state.json',{'schema':'ethiel.campaign-state.v1','run':args.run,'campaignSha256':sha256(args.plan),
         'lastRound':args.round,'resumeRecordPerOwner':r['offset']+r['recordsPerOwner'],'owners':COUNT,'windowTargets':targets,
         'cumulativeTargets':r['cumulativeTargets'],'parentSha256':parent['checkpoint']['sha256'],'checkpoint':fact(ckpt),
         'status':'pass-complete-unqualified' if args.round == len(m['rounds']) else 'continuation'})


def report(args):
    m = load_plan(args.plan,args.run)
    state = read(args.inputs/'final-state.json')
    expect(state['run']==args.run and state['campaignSha256']==sha256(args.plan) and
           state['status']=='pass-complete-unqualified' and state['cumulativeTargets']==m['totalTargets'], 'pass not complete')
    tok = args.inputs/'tokenizer.ethtok'
    val = args.inputs/'validation.ethdata'
    expect(fact(tok)==m['tokenizer'] and fact(val)==m['validation'] and
           fact(args.inputs/'initial.ethckpt')==m['initialCheckpoint'] and fact(args.inputs/'final.ethckpt')==state['checkpoint'],
           'validation inputs drifted')
    scores = []
    for name in ('initial','final'):
        [score] = select(native(tok,'eval','--data',val,'--checkpoint',args.inputs/f'{name}.ethckpt','--limit',128),'eval step=')
        expect(int(score['records'])==128 and math.isfinite(float(score['nll'])), 'invalid held-out validation metric')
        scores.append(score)
    expect(scores[0]['targets']==scores[1]['targets'],'validation target count changed')
    args.out.mkdir()
    dump(args.out/'complete.json',{'schema':'ethiel.complete-pass-report.v1','state':state,'validationBefore':scores[0],
         'validationAfter':scores[1],'qualification':'pilot only; no benchmark or production promotion'})
    print(f"::notice::Locked pass complete: {state['cumulativeTargets']:,} targets, exactly the planned budget. Held-out prose NLL {scores[0]['nll']} → {scores[1]['nll']} (128 records).")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('bootstrap','train','assemble','report'))
    p.add_argument('--run',type=int,required=True)
    p.add_argument('--owner',type=int)
    p.add_argument('--round',type=int)
    for name in ('data','first-plan','first-audit','plan','inputs','results','identity','scratch','out'):
        p.add_argument(f'--{name}',type=Path,required=name=='out')
    p.add_argument('--recipient')
    args=p.parse_args()
    {'bootstrap':bootstrap,'train':train,'assemble':assemble,'report':report}[args.mode](args)


if __name__=='__main__':
    main()
