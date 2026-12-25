#!/usr/bin/env python3
"""Scoped private transport for the Ethiel 135M pretraining campaign."""
import argparse
import os
from pathlib import Path
import re
import shutil

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from ethiel135_campaign import load_plan, spec
from ethiel135_custody import REPO, confirm_private, require
from ethiel135_matrix import COUNT, dump, fact, read, shard
from ethiel135_preflight import sha256


READ_SECRET = 'ETHIEL_135M_TRAINING_READ_TOKEN'


def validate_reader(response):
    access = response.get('auth', {}).get('accessToken', {})
    fine = access.get('fineGrained', {})
    require(access.get('role') == 'fineGrained' and fine.get('global') == [] and
            fine.get('canReadGatedRepos', False) is False, 'reader must have no global or gated access')
    scoped = fine.get('scoped', [])
    require(isinstance(scoped, list) and len(scoped) == 1, 'reader must target exactly one repository')
    grant = scoped[0]
    entity = grant.get('entity', {})
    require(entity.get('type') == 'model' and entity.get('name','').casefold() == REPO.casefold() and
            set(grant.get('permissions', [])) == {'repo.content.read'}, 'reader must be read-only on the training repository alone')


def reader():
    token = os.getenv(READ_SECRET)
    require(token, f'configure the scoped GitHub Actions secret {READ_SECRET} before launching workers')
    api = HfApi(token=token)
    validate_reader(api.whoami(token=token))
    confirm_private(api,token)
    return api,token


def writer():
    token = os.getenv('HF_TOKEN')
    require(token,'private custody credential unavailable')
    api = HfApi(token=token)
    confirm_private(api,token)
    return api,token


def revision(value):
    require(isinstance(value,str) and re.fullmatch(r'[a-f0-9]{40}',value), 'expected a pinned private revision')
    return value


def remote(path, rev, token, force=False):
    return Path(hf_hub_download(REPO,path,revision=revision(rev),token=token,force_download=force))


def download(path, rev, token, out, expected):
    retrieved = remote(path,rev,token)
    require(fact(retrieved) == expected, 'private input digest mismatch')
    shutil.copyfile(retrieved,out)


def output(key, value):
    with open(os.environ['GITHUB_OUTPUT'],'a') as out:
        out.write(f'{key}={value}\n')


def data_prefix(run):
    return f'runs/gh-{run}/campaign-inputs'


def round_prefix(run, rnd):
    return f'runs/gh-{run}/round-{rnd:02d}'


def archive(api, token, prefix, files, marker):
    anchor = f'{prefix}/{marker}'
    if api.file_exists(REPO,anchor,token=token):
        rev = revision(api.model_info(REPO,token=token).sha)
    else:
        entries = [CommitOperationAdd(path_in_repo=f'{prefix}/{name}',path_or_fileobj=path) for name,path in files]
        rev = revision(api.create_commit(REPO,entries,commit_message=f'Archive native campaign state ({prefix})').oid)
    confirm_private(api,token)
    for name,path in files:
        # At staging, read back the metadata immediately; each private data shard is
        # independently hash-verified by its training job. Checkpoint readback is full.
        if marker=='state.json' or name==marker:
            require(fact(remote(f'{prefix}/{name}',rev,token,force=True))==fact(path),'private archive readback mismatch')
    return rev


def load_parent(args, m, token, out):
    last = args.round-1
    if last==1:
        rev = revision(spec()['sourceRevision'])
        prefix = round_prefix(spec()['sourceRun'],1)
        p = {'lastRound':1,'cumulativeTargets':m['rounds'][0]['cumulativeTargets'],'checkpoint':m['initialCheckpoint']}
        require(args.parent_revision==rev,'round two must use the immutable first round')
    else:
        rev = revision(args.parent_revision)
        prefix = round_prefix(args.run,last)
        p = read(remote(f'{prefix}/state.json',rev,token))
        planned = m['rounds'][last-1]
        require(p['schema']=='ethiel.campaign-state.v1' and p['run']==args.run and p['campaignSha256']==sha256(args.plan) and
                p['lastRound']==last and p['status']=='continuation' and p['owners']==COUNT and
                p['resumeRecordPerOwner']==planned['offset']+planned['recordsPerOwner'] and
                p['cumulativeTargets']==planned['cumulativeTargets'], 'parent is not the previous completed round')
    download(f'{prefix}/candidate.ethckpt',rev,token,out/'parent.ethckpt',p['checkpoint'])
    dump(out/'parent.json',p)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('probe','publish-inputs','inputs','publish-round','final-inputs'))
    p.add_argument('--run',type=int,required=True)
    p.add_argument('--round',type=int)
    p.add_argument('--owner',type=int)
    p.add_argument('--plan',type=Path)
    p.add_argument('--path',type=Path)
    p.add_argument('--dataset-revision')
    p.add_argument('--parent-revision')
    a = p.parse_args()
    require(a.run>0,'invalid campaign run')
    if a.mode=='probe':
        _,token=reader()
        initial=read(remote(f'{round_prefix(spec()["sourceRun"],1)}/assembly-audit.json',spec()['sourceRevision'],token))
        require(initial['checkpoint']['sha256']==spec()['sourceCheckpointSha256'],'pinned initial checkpoint drifted')
        if a.path is not None:
            dump(a.path,initial)
        print('::notice::Scoped read-only private training access and the pinned first round were verified.')
        return
    m = load_plan(a.plan,a.run)
    if a.mode=='publish-inputs':
        api,token=writer()
        files=[('campaign.json',a.plan),('tokenizer.ethtok',a.path/'tokenizer.ethtok'),('validation.ethdata',a.path/'validation.ethdata')]
        for i,j in enumerate(m['workers']):
            path=a.path/'shards'/shard(i)
            require(fact(path)=={k:j[k] for k in ('bytes','sha256')},'refusing wrong shard in private archive')
            files.append((path.name,path))
        require(fact(files[1][1])==m['tokenizer'] and fact(files[2][1])==m['validation'],'wrong private staged inputs')
        output('dataset_revision',archive(api,token,data_prefix(a.run),files,'campaign.json'))
    elif a.mode=='inputs':
        _,token=reader()
        require(2 <= a.round <= len(m['rounds']), 'wrong continuation round')
        a.path.mkdir()
        prefix=data_prefix(a.run)
        require(fact(remote(f'{prefix}/campaign.json',a.dataset_revision,token))==fact(a.plan),'staged private data manifest drift')
        download(f'{prefix}/tokenizer.ethtok',a.dataset_revision,token,a.path/'tokenizer.ethtok',m['tokenizer'])
        if a.owner is not None:
            require(0 <= a.owner < COUNT,'wrong owner')
            j=m['workers'][a.owner]
            download(f'{prefix}/{shard(a.owner)}',a.dataset_revision,token,a.path/shard(a.owner),{k:j[k] for k in ('sha256','bytes')})
        load_parent(a,m,token,a.path)
    elif a.mode=='publish-round':
        api,token=writer()
        require(2 <= a.round <= len(m['rounds']), 'wrong published round')
        data=read(a.path/'state.json')
        require(data['schema']=='ethiel.campaign-state.v1' and data['run']==a.run and data['campaignSha256']==sha256(a.plan) and
                data['lastRound']==a.round and data['cumulativeTargets']==m['rounds'][a.round-1]['cumulativeTargets'] and
                data['checkpoint']==fact(a.path/'candidate.ethckpt'),'assembled checkpoint is not the planned round')
        files=[(name,a.path/name) for name in ('candidate.ethckpt','state.json')]
        rev=archive(api,token,round_prefix(a.run,a.round),files,'state.json')
        output('checkpoint_revision',rev)
        print(f'::notice::Round {a.round} privately saved and read back at {rev}; {data["cumulativeTargets"]:,} / {m["totalTargets"]:,} cumulative targets.')
    else:
        _,token=reader()
        a.path.mkdir()
        final=m['rounds'][-1]
        prefix=round_prefix(a.run,final['round'])
        saved=read(remote(f'{prefix}/state.json',a.parent_revision,token))
        require(saved['schema']=='ethiel.campaign-state.v1' and saved['run']==a.run and saved['campaignSha256']==sha256(a.plan) and
                saved['lastRound']==final['round'] and saved['status']=='pass-complete-unqualified' and
                saved['cumulativeTargets']==m['totalTargets']==final['cumulativeTargets'], 'campaign not complete')
        download(f'{prefix}/candidate.ethckpt',a.parent_revision,token,a.path/'final.ethckpt',saved['checkpoint'])
        download(f'{round_prefix(spec()["sourceRun"],1)}/candidate.ethckpt',spec()['sourceRevision'],token,
                 a.path/'initial.ethckpt',m['initialCheckpoint'])
        prefix=data_prefix(a.run)
        for name,key in [('tokenizer.ethtok','tokenizer'),('validation.ethdata','validation')]:
            download(f'{prefix}/{name}',a.dataset_revision,token,a.path/name,m[key])
        dump(a.path/'final-state.json',saved)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        message=str(e) if type(e) is RuntimeError else type(e).__name__
        raise SystemExit(f'Private campaign transport failed: {message}' + (f' (HTTP {status})' if status else '')) from None
