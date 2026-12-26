#!/usr/bin/env python3
"""Private transport for GitHub-only CPU packing. This module cannot start training."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from tempfile import TemporaryDirectory

from campaign import ROOT, artifact, digest, dump, fact, intake, lock_corpus, pack_bucket, read, require
from native_cpu import DEFAULT, compile_plan, corpus_cfg, native_info
from native_cpu_bundles import build_round, seal_index

sys.path.insert(0,str(ROOT/'scripts/data'))
from ethiel135_campaign_store import REPO, archive, remote, revision, writer, hf_hub_download

PREFIX='grounded-native-cpu-3b'


def safe_path(name):
    rel=PurePosixPath(name)
    require(not rel.is_absolute() and rel.as_posix()==name and name not in ('','.') and '..' not in rel.parts,
            'unsafe private artifact path')
    return name


def retrieve(root, prefix, entry, rev, token):
    path=safe_path(entry['path']); dest=root/path
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        stored=remote(f'{prefix}/{path}',rev,token)
        try:
            os.link(stored.resolve(),dest)
        except OSError:
            shutil.copyfile(stored,dest)
    artifact(root,entry)


@contextmanager
def transient_remote(root, prefix, entry, rev, token):
    path=safe_path(entry['path'])
    with TemporaryDirectory(dir=root) as td:
        local=Path(hf_hub_download(REPO,f'{prefix}/{path}',revision=revision(rev),token=token,cache_dir=td))
        require(local.stat().st_size==entry['bytes'] and digest(local)==entry['sha256'],'temporary download failed digest verification')
        yield local


def get_manifest(root, rev, expected, token):
    require(re.fullmatch('[a-f0-9]{64}',expected) is not None,'expected exact intake SHA-256')
    path=remote(f'{PREFIX}/intake/intake.json',rev,token)
    require(path.stat().st_size<=16*1024*1024 and digest(path)==expected,'approved intake manifest does not match')
    shutil.copyfile(path,root/'intake.json')
    return read(root/'intake.json')


def prepare_args(a, cfg, recipe_sha, token):
    d=get_manifest(a.root,a.intake_revision,a.intake_sha256,token)
    require(d['schema']=='ethiel.grounded-intake.v1' and d['status']=='approved' and d['recipe_sha256']==recipe_sha,
            'private intake is not approved for the native CPU recipe')
    files=[d['tokenizer'],d['validation'],*d['audits'].values()]
    for entry in files:
        retrieve(a.root,f'{PREFIX}/intake',entry,a.intake_revision,token)
    intake(a.root,corpus_cfg(cfg),recipe_sha,raw_sources=set())


def run(a):
    cfg=read(DEFAULT); p=compile_plan(cfg); sha=digest(DEFAULT); cc=corpus_cfg(cfg)
    require(re.fullmatch('[1-9][0-9]*',a.run_id or '') is not None,'invalid workflow run identity')
    revision(a.intake_revision)
    api,token=writer()
    base=f'{PREFIX}/preparation/gh-{a.run_id}'
    if a.mode in ('pack-on-demand','fetch-lock'):
        a.root.mkdir(parents=True,exist_ok=True)
        prepare_args(a,cfg,sha,token)
    if a.mode=='pack-on-demand':
        raw_rev=revision(read(a.root/'intake.json').get('source_revision',a.intake_revision))
        def take(entry):
            require(type(entry['bytes']) is int and entry['bytes']>0 and
                    shutil.disk_usage(a.root).free>3*entry['bytes']+1_000_000_000,'not enough scratch for the next approved raw shard')
            return transient_remote(a.root,f'{PREFIX}/intake',entry,raw_rev,token)
        env={'PATH':os.defpath,'LANG':'C.UTF-8'}
        pack_bucket(a.root,cc,sha,a.source,a.binary,input_window=take,native_env=env)
    if a.mode=='publish-source':
        require(a.source in p['prepare_matrix'],'unknown packing bucket')
        d=a.root/'packed'/a.source
        b=read(d/'bucket.json')
        require(b['source']==a.source and b['intake_sha256']==a.intake_sha256,'incorrect packed source identity')
        files=[(Path(x['path']).name,artifact(a.root,x)) for x in b['shards']]
        require(len({k for k,_ in files})==len(files),'packed shard path collision')
        rev=archive(api,token,f'{base}/packed/{a.source}',files+[('bucket.json',d/'bucket.json')],'bucket.json')
        dump(a.receipts/f'{a.source}.json',{'source':a.source,'revision':rev,'bucket':fact(d/'bucket.json',a.root),
                                             'intake_sha256':a.intake_sha256,'run_id':a.run_id})
    if a.mode=='fetch-lock':
        for source in p['prepare_matrix']:
            item=read(a.receipts/f'cpu-pack-{source}'/f'{source}.json')
            require(item['source']==source and item['run_id']==a.run_id and item['intake_sha256']==a.intake_sha256 and
                    item['bucket']['path']==f'packed/{source}/bucket.json','wrong packed source receipt')
            rev=revision(item['revision']); retrieve(a.root,base,item['bucket'],rev,token)
            for shard in read(a.root/item['bucket']['path'])['shards']:
                require(re.fullmatch(rf'packed/{source}/[0-9]{{6}}\.u16',shard['path']) is not None,'unexpected packed shard path')
                retrieve(a.root,base,shard,rev,token)
    if a.mode=='publish-lock':
        lock=a.root/'corpus.lock.json'; data=read(lock)
        require(data['intake_sha256']==a.intake_sha256 and data['recipe_sha256']==sha,'wrong corpus lock identity')
        bundle_root=a.root/'transport'
        entries=[]
        # Read each bounded batch back before freeing the local bundle files.
        # Existing markers make failed publication safely resumable.
        for lo in range(1,len(p['rounds'])+1,32):
            batch=[build_round(a.root,bundle_root,p,data,r) for r in range(lo,min(lo+32,len(p['rounds'])+1))]
            entries.extend(batch)
            mark=f'batch-{lo:04}.json'
            dump(bundle_root/mark,batch)
            rev=archive(api,token,base,[(x['path'],bundle_root/x['path']) for x in batch]+[(mark,bundle_root/mark)],mark)
            for item in batch:
                with transient_remote(a.root,base,item,rev,token):
                    (bundle_root/item['path']).unlink()
        index=seal_index(bundle_root,p,digest(lock),entries,verify_files=False)
        files=[('corpus.lock.json',lock),('intake.json',a.root/'intake.json'),('bundle-index.json',index)]
        for key in ('tokenizer','validation'):
            files.append((data[key]['path'],artifact(a.root,data[key])))
        rev=archive(api,token,base,files,'corpus.lock.json')
        dump(a.receipts/'corpus-lock-receipt.json',{'revision':rev,'corpus_lock_sha256':digest(lock),
            'private_prefix':base,'bundle_index_sha256':digest(index),'intake_sha256':a.intake_sha256,'training_started':False,'targets_planned':p['total_targets']})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('pack-on-demand','publish-source','fetch-lock','seal-lock','publish-lock'))
    p.add_argument('--root',type=Path,required=True); p.add_argument('--run-id',required=True)
    p.add_argument('--intake-revision',required=True); p.add_argument('--intake-sha256',required=True)
    p.add_argument('--source'); p.add_argument('--receipts',type=Path,default=Path('receipts'))
    p.add_argument('--binary',type=Path,default=ROOT/'build/ethiel')
    a=p.parse_args()
    try:
        if a.mode=='seal-lock':
            # No transport primitive is used by the isolated data lock step.
            cfg=read(DEFAULT); sha=digest(DEFAULT); cc=corpus_cfg(cfg)
            data,_=intake(a.root,cc,sha,raw_sources=set())
            require(digest(a.root/'intake.json')==a.intake_sha256,'wrong intake for lock')
            got=native_info(a.binary,artifact(a.root,data['tokenizer']),artifact(a.root,data['validation']))
            require(got['phase']=='pretrain' and all(int(got[k])==data['validation'][k] for k in ('records','targets')),'incorrect native validation split')
            lock_corpus(a.root,cc,sha,raw_sources=set())
        else:
            run(a)
    except Exception as e:
        # Transport exceptions can include signed URLs, so disclose a category only.
        message=str(e) if type(e) is ValueError and '://' not in str(e) else type(e).__name__
        raise SystemExit(f'Private data preparation stopped: {message}') from None
