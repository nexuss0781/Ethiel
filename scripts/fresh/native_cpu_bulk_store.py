#!/usr/bin/env python3
"""Read back each source batch in private quarantine; never publish an approved intake."""
import argparse
import os
from pathlib import Path
import re
import time

from campaign import artifact, digest, dump, read, require
from native_cpu import DEFAULT
from native_cpu_bulk_candidates import CATALOGS
from native_cpu_run_store import publish
from native_cpu_store import PREFIX, REPO, remote, revision, transient_remote, writer


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--catalog',choices=CATALOGS,default='base')
    p.add_argument('--resume-source'); a=p.parse_args()
    catalog_path=CATALOGS[a.catalog]
    run=os.environ.get('GITHUB_RUN_ID','')
    require(os.getenv('GITHUB_REPOSITORY')=='nexuss0781/Ethiel' and re.fullmatch('[1-9][0-9]*',run),'verified repository run required')
    catalog=read(catalog_path); manifest=a.root/'candidate.json'
    existing=None
    if a.resume_source:
        from huggingface_hub.errors import EntryNotFoundError
        require(a.catalog in ('routed','routed-repair') and a.resume_source in catalog['sources'],'invalid resume source')
        api,token=writer(); rev=revision(api.model_info(REPO,token=token).sha)
        prefix=f'{PREFIX}/candidate-tranches/gh-{run}/bulk/{a.resume_source}'
        try:
            existing=remote(f'{prefix}/candidate.json',rev,token)
        except EntryNotFoundError:
            return
        require(existing.stat().st_size<=16*1024*1024,'oversize checkpoint manifest')
    m=read(existing or manifest); key=m['source_id']
    require(not a.resume_source or key==a.resume_source,'wrong resume manifest identity')
    require(re.fullmatch('[a-z0-9-]+',key) and m['schema']=='ethiel.grounded-bulk-tranche.v1' and m['status']=='candidate-not-approved' and
            m['recipe_sha256']==digest(DEFAULT) and m['source_spec_sha256']==digest(catalog_path) and
            m['exclusion_sha256']==catalog['public_exclusions']['sha256'] and m['source']==catalog['sources'][key], 'wrong candidate batch')
    files={'candidate.json':manifest}; expected=f'sources/{m["source"]["bucket"]}/{key}/'
    if existing:
        a.root.mkdir(parents=True,exist_ok=True)
        names=[e['path'] for e in m['files']]
        require(len(names)==len(set(names)) and all(name.startswith(expected) for name in names),'wrong resume file identity')
        for entry in m['files']:
            with transient_remote(a.root,prefix,entry,rev,token):
                pass
        dump(manifest,m)
        print(f'Existing verified quarantine checkpoint reused for {key}.')
        return
    for entry in m['files']:
        name=entry['path']
        require(name.startswith(expected) and name not in files,'wrong candidate artifact path')
        files[name]=artifact(a.root,entry)
    api,token=writer(); prefix=f'{PREFIX}/candidate-tranches/gh-{run}/bulk/{key}'
    for attempt in range(8):
        head=revision(api.model_info(REPO,token=token).sha)
        try:
            saved=publish(api,token,prefix,head,files)
            break
        except Exception as e:
            if attempt==7 or getattr(getattr(e,'response',None),'status_code',None) not in (409,412):
                raise
            time.sleep(1+2*attempt)
    print(f'Private {key} quarantine readback verified at {saved}.')


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        raise SystemExit(f'Private bulk staging stopped: {type(e).__name__}'+(f' (HTTP {status})' if status else '')) from None
