#!/usr/bin/env python3
"""Read back each source batch in private quarantine; never publish an approved intake."""
import argparse
import os
from pathlib import Path
import re
import time

from campaign import artifact, digest, read, require
from native_cpu import DEFAULT
from native_cpu_bulk_candidates import CATALOGS
from native_cpu_run_store import publish
from native_cpu_store import PREFIX, REPO, revision, writer


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',type=Path,required=True)
    p.add_argument('--catalog',choices=CATALOGS,default='base'); a=p.parse_args()
    catalog_path=CATALOGS[a.catalog]
    run=os.environ.get('GITHUB_RUN_ID','')
    require(os.getenv('GITHUB_REPOSITORY')=='nexuss0781/Ethiel' and re.fullmatch('[1-9][0-9]*',run),'verified repository run required')
    manifest=a.root/'candidate.json'; m=read(manifest); catalog=read(catalog_path)
    key=m['source_id']
    require(re.fullmatch('[a-z0-9-]+',key) and m['schema']=='ethiel.grounded-bulk-tranche.v1' and m['status']=='candidate-not-approved' and
            m['recipe_sha256']==digest(DEFAULT) and m['source_spec_sha256']==digest(catalog_path) and
            m['exclusion_sha256']==catalog['public_exclusions']['sha256'] and m['source']==catalog['sources'][key], 'wrong candidate batch')
    files={'candidate.json':manifest}; expected=f'sources/{m["source"]["bucket"]}/{key}/'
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
