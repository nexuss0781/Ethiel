#!/usr/bin/env python3
"""Compile a pinned reviewed inventory in GitHub Actions and publish the derived intake privately."""
import argparse
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from campaign import digest, read, require
from native_cpu import DEFAULT
from native_cpu_intake import compile_intake, validate
from native_cpu_run_store import emit, exact, publish
from native_cpu_store import PREFIX, REPO, remote, retrieve, revision, transient_remote, writer


def precheck(api, token, prefix, rev, entries):
    # Check the complete inventory without pulling multi-GB training shards into the compiler.
    for i in range(0,len(entries),64):
        wanted={f'{prefix}/{x["path"]}':x['bytes'] for x in entries[i:i+64]}
        actual={x.path:x.size for x in api.get_paths_info(REPO,list(wanted),revision=rev,token=token) if hasattr(x,'size')}
        require(actual==wanted,'reviewed file is missing or has the wrong size at its pinned revision')


def inventory(api, token, prefix, rev, expected=None):
    path=remote(f'{prefix}/reviewed-inputs.json',rev,token)
    require(path.stat().st_size<=16*1024*1024,'reviewed inventory exceeds metadata limit')
    cfg=read(DEFAULT); sha=digest(DEFAULT)
    inventory_sha=digest(path) if expected is None else expected
    doc=validate(cfg,sha,exact(path,inventory_sha))
    inputs=[doc['validation_raw'],*doc['audits'].values(),*(x for bucket in doc['sources'].values() for x in bucket)]
    precheck(api,token,prefix,rev,inputs)
    for key,files in doc['sources'].items():
        require(sum(x['bytes']+1 for x in files)>=doc['target_floors'][key],
                f'reviewed raw byte count cannot possibly meet the {key} target floor')
    return cfg,sha,inventory_sha,doc


def discover(api,token,prefix):
    rev=revision(api.model_info(REPO,token=token).sha)
    if not api.file_exists(REPO,f'{prefix}/reviewed-inputs.json',revision=rev,token=token):
        emit(status='absent')
        print('No reviewed inventory in private custody; no workflow was requested.')
        return
    _,_,inventory_sha,_=inventory(api,token,prefix,rev)
    pass_id=f'reviewed-{inventory_sha[:24]}'
    if api.file_exists(REPO,f'{PREFIX}/passes/{pass_id}/state.json',revision=rev,token=token):
        emit(status='already-initialized')
        print('The reviewed inventory already has an initialized private pass; not repacking.')
        return
    emit(status='reviewed',intake_revision=rev,intake_sha256=inventory_sha,pass_id=pass_id)


def main(a):
    require(re.fullmatch('[1-9][0-9]*',os.getenv('GITHUB_RUN_ID','')) is not None,'must run in GitHub Actions')
    api,token=writer()
    prefix=f'{PREFIX}/intake'
    if a.discover:
        require(not any((a.revision,a.sha256,a.binary)),'discovery takes no operator pins or binary')
        discover(api,token,prefix)
        return
    require(a.revision and a.sha256 and a.binary,'compilation requires inventory revision, digest and native binary')
    rev=revision(a.revision)
    cfg,sha,_,doc=inventory(api,token,prefix,rev,a.sha256)
    with TemporaryDirectory(dir=os.environ.get('RUNNER_TEMP')) as td:
        root=Path(td)
        for entry in doc['audits'].values():
            retrieve(root,prefix,entry,rev,token)
        def take(entry):
            require(shutil.disk_usage(root).free>3*entry['bytes']+128*1024*1024,'not enough temporary disk for the next intake file')
            return transient_remote(root,prefix,entry,rev,token)
        result=compile_intake(cfg,sha,doc,root,a.binary,take,
                              {'source_revision':rev,'reviewed_inventory_sha256':a.sha256})
        derived=['tokenizer','validation']
        files={result[key]['path']:root/result[key]['path'] for key in derived}
        # Copy the reviewed reports into derived custody, not over the original inventory.
        for entry in result['audits'].values():
            files[entry['path']]=root/entry['path']
        files['intake.json']=root/'intake.json'
        head=revision(api.model_info(REPO,token=token).sha)
        published=publish(api,token,prefix,head,files)
        emit(intake_revision=published,intake_sha256=digest(files['intake.json']))
        print('Fresh native tokenizer, isolated validation, and compiled intake verified in private custody.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--discover',action='store_true')
    p.add_argument('--revision'); p.add_argument('--sha256'); p.add_argument('--binary',type=Path)
    try:
        main(p.parse_args())
    except Exception as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        message=str(e) if type(e) in (ValueError,RuntimeError) and '://' not in str(e) else type(e).__name__
        raise SystemExit('Reviewed intake compilation stopped: '+message+(f' (HTTP {status})' if status else '')) from None
