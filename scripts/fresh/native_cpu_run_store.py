#!/usr/bin/env python3
"""GitHub Actions private custody and compare-and-swap for the native campaign."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from campaign import artifact, digest, dump, HEX, read, read_lock, require
from native_cpu import corpus_cfg
from native_cpu_bundles import owner_bytes
from native_cpu_round import CKPT, Pass, STATE, TOK, capacity, file_fact
from native_cpu_store import PREFIX, retrieve, safe_path
from ethiel135_campaign_store import CommitOperationAdd, REPO, remote, revision, writer


def emit(**values):
    with open(os.environ['GITHUB_OUTPUT'],'a') as f:
        for key,value in values.items():
            f.write(f'{key}={value}\n')


def exact(path,sha):
    require(HEX.fullmatch(sha or '') and digest(path)==sha,'pinned manifest digest mismatch')
    return read(path)


def preparation(root, a, campaign, token):
    prefix=f'{PREFIX}/preparation/gh-{a.pack_run}'
    root.mkdir()
    for name in ('corpus.lock.json','intake.json','bundle-index.json'):
        shutil.copyfile(remote(f'{prefix}/{name}',a.pack_revision,token),root/name)
    lock=exact(root/'corpus.lock.json',a.lock_sha)
    index=exact(root/'bundle-index.json',a.index_sha)
    for entry in (lock['tokenizer'],lock['validation']):
        retrieve(root,prefix,entry,a.pack_revision,token)
    read_lock(root,corpus_cfg(campaign.cfg),campaign.recipe_sha,a.lock_sha)
    require(index['schema']=='ethiel.grounded-native-bundles.v1' and index['lock_sha256']==a.lock_sha and
            len(index['rounds'])==len(campaign.p['rounds']),'invalid bundle index')
    return prefix,lock,index


def publish(api,token,prefix,head,files):
    rev=revision(api.create_commit(REPO,operations=[CommitOperationAdd(path_in_repo=f'{prefix}/{name}',path_or_fileobj=path)
                       for name,path in files.items()],parent_commit=head,commit_message='Advance verified native CPU pass').oid)
    for name,path in files.items():
        require(file_fact(remote(f'{prefix}/{name}',rev,token,force=True))==file_fact(path),'private checkpoint readback failed')
    return rev


def main(a):
    api,token=writer()
    head=revision(api.model_info(REPO,token=token).sha)
    if a.mode=='probe':
        found=api.file_exists(REPO,f'{PREFIX}/intake/intake.json',revision=head,token=token)
        report={'intake_present':found,'production_training_started':False,'approved_manifest_header':False}
        if found:
            path=remote(f'{PREFIX}/intake/intake.json',head,token)
            require(path.stat().st_size<=16*1024*1024,'intake manifest exceeds size limit')
            d=read(path)
            if d.get('recipe_sha256')==Pass().recipe_sha and d.get('status')=='approved':
                report.update(approved_manifest_header=True,intake_revision=head,intake_sha256=digest(path))
        dump(a.path,report)
        print(f'Approved intake location exists: {str(found).lower()}. Presence alone is not approval.')
        return
    c=Pass()
    require(re.fullmatch('[a-z0-9][a-z0-9-]{0,47}',a.pass_id or ''),'invalid pass ID')
    require(re.fullmatch('[0-9a-f]{40}',a.source_sha or ''),'invalid source SHA')
    prefix=f'{PREFIX}/passes/{a.pass_id}'
    key_name='identity.txt'
    if a.mode=='stage':
        require(re.fullmatch('[1-9][0-9]*',a.pack_run or ''),'invalid packing run')
        revision(a.pack_revision)
        require(not api.file_exists(REPO,f'{prefix}/{STATE}',revision=head,token=token),'pass already initialized')
        a.path.mkdir()
        with TemporaryDirectory() as td:
            corpus=Path(td)/'locked'
            prep,lock,index=preparation(corpus,a,c,token)
            # Exercise private transport of both ends without any training.
            for rnd in (1,len(c.p['rounds'])):
                item=index['rounds'][rnd-1]
                retrieve(corpus,prep,item,a.pack_revision,token)
                for owner in c.owners:
                    owner_bytes(corpus,c.p,rnd,owner,item)
            shutil.copyfile(artifact(corpus,lock['tokenizer']),a.path/TOK)
        b={'pass_id':a.pass_id,'source_sha':a.source_sha,'recipe_sha256':c.recipe_sha,'runtime_sha256':c.runtime_sha,
           'lock_sha256':a.lock_sha,'index_sha256':a.index_sha,'pack_revision':a.pack_revision,'pack_run':a.pack_run,
           'tokenizer':file_fact(a.path/TOK)}
        dump(a.path/'binding.json',b)
        return
    if a.mode=='publish-init':
        require(a.inputs is not None,'initialization binding location is required')
        b=c.identity(a.inputs)
        state=read(a.path/STATE); c.check_state(state,b,0)
        require(b['pass_id']==a.pass_id and b['source_sha']==a.source_sha and
                state['checkpoint']==file_fact(a.path/CKPT),'wrong initial checkpoint')
        require(not api.file_exists(REPO,f'{prefix}/{STATE}',revision=head,token=token),'pass already initialized')
        with TemporaryDirectory() as td:
            key=Path(td)/key_name
            with open(os.devnull,'wb') as sink:
                subprocess.run(['age-keygen','-o',key],check=True,stdout=sink,stderr=sink)
            rev=publish(api,token,prefix,head,{STATE:a.path/STATE,CKPT:a.path/CKPT,'initial.ethckpt':a.path/CKPT,
                                             'initial.json':a.path/STATE,key_name:key})
        print(f'Random initialization saved and verified at {rev}. No optimizer ran.')
        return
    # Only gate reads a moving ref; every owner pins the resulting exact parent.
    pinned=head if a.mode in ('gate','publish-round') else revision(a.parent_revision)
    parent=read(remote(f'{prefix}/{STATE}',pinned,token)); b=parent['binding']
    require(b['pass_id']==a.pass_id and b['source_sha']==a.source_sha and
            b['recipe_sha256']==c.recipe_sha and b['runtime_sha256']==c.runtime_sha,'pass binding drift')
    c.check_state(parent,b,a.round-1)
    if a.mode=='gate':
        caps=exact(remote(f'{prefix}/capacity.json',revision(a.capacity_revision),token),a.capacity_sha)
        capacity(c,b,caps)
        # Verify the currently committed parent before authorizing any owner.
        require(file_fact(remote(f'{prefix}/{CKPT}',pinned,token))==parent['checkpoint'],'private parent readback mismatch')
        with TemporaryDirectory() as td:
            key=Path(td)/key_name
            key.write_bytes(remote(f'{prefix}/{key_name}',pinned,token).read_bytes()); key.chmod(0o600)
            recipient=subprocess.check_output(['age-keygen','-y',key],text=True).strip()
        emit(parent_revision=pinned,recipient=recipient,
             matrix='{"owner":['+','.join(str(i) for i in c.owners)+']}')
        return
    if a.mode=='publish-round':
        draft=read(a.path/STATE); c.check_state(draft,b,a.round)
        require(draft['parent_sha256']==parent['checkpoint']['sha256'] and file_fact(a.path/CKPT)==draft['checkpoint'],
                'candidate is not the successor of the current parent')
        # Overwrite only the live pointer and checkpoint. Keep compact per-round
        # receipts; immutable Hub history still consumes backing storage.
        rev=publish(api,token,prefix,head,{STATE:a.path/STATE,CKPT:a.path/CKPT,f'rounds/{a.round:04}.json':a.path/STATE})
        print(f'Verified private round {a.round}; {draft["cumulative_targets"]:,} / {c.p["total_targets"]:,} targets. Revision {rev}.')
        return
    require(a.mode=='inputs','unknown transport mode')
    ckpt=remote(f'{prefix}/{CKPT}',pinned,token)
    require(file_fact(ckpt)==parent['checkpoint'],'parent bytes differ from state')
    a.path.mkdir()
    shutil.copyfile(ckpt,a.path/CKPT); dump(a.path/STATE,parent); dump(a.path/'binding.json',b)
    a.pack_revision=b['pack_revision']; a.pack_run=b['pack_run']; a.lock_sha=b['lock_sha256']; a.index_sha=b['index_sha256']
    with TemporaryDirectory() as td:
        corpus=Path(td)/'locked'
        prep,lock,index=preparation(corpus,a,c,token)
        shutil.copyfile(artifact(corpus,lock['tokenizer']),a.path/TOK)
        require(file_fact(a.path/TOK)==b['tokenizer'],'wrong private tokenizer')
        if a.owner is not None:
            entry=index['rounds'][a.round-1]; safe_path(entry['path'])
            retrieve(corpus,prep,entry,a.pack_revision,token)
            (a.path/'owner.u16').write_bytes(owner_bytes(corpus,c.p,a.round,a.owner,entry))
        else:
            require(a.key is not None,'assembly key destination is missing')
            with a.key.open('xb',opener=lambda path,flags: os.open(path,flags,0o600)) as f:
                f.write(remote(f'{prefix}/{key_name}',pinned,token).read_bytes())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('probe','stage','publish-init','gate','inputs','publish-round'))
    p.add_argument('--pass-id'); p.add_argument('--source-sha',default=os.getenv('GITHUB_SHA'))
    p.add_argument('--pack-run'); p.add_argument('--pack-revision'); p.add_argument('--lock-sha'); p.add_argument('--index-sha')
    p.add_argument('--capacity-revision'); p.add_argument('--capacity-sha'); p.add_argument('--parent-revision')
    p.add_argument('--round',type=int); p.add_argument('--owner',type=int); p.add_argument('--path',type=Path); p.add_argument('--key',type=Path); p.add_argument('--inputs',type=Path)
    try:
        main(p.parse_args())
    except Exception as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        # No external responses or signed URLs in public logs.
        msg=str(e) if type(e) in (ValueError,RuntimeError) and '://' not in str(e) else type(e).__name__
        raise SystemExit('Native custody stopped: '+msg+(f' (HTTP {status})' if status else '')) from None
