#!/usr/bin/env python3
"""Store only the quarantined source tranche in private custody, not the approved intake."""
import argparse
import os
from pathlib import Path
import re

from campaign import artifact, digest, read, require
from native_cpu import DEFAULT
from native_cpu_candidates import SPECS
from native_cpu_run_store import publish
from native_cpu_store import PREFIX, REPO, revision, writer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    run=os.environ.get('GITHUB_RUN_ID','')
    require(os.getenv('GITHUB_REPOSITORY')=='nexuss0781/Ethiel' and re.fullmatch('[1-9][0-9]*',run),'verified repository run required')
    manifest=a.root/'candidate.json'; data=read(manifest)
    require(data['schema']=='ethiel.grounded-candidate-tranche.v1' and data['status']=='candidate-not-approved' and
            data['recipe_sha256']==digest(DEFAULT) and data['source_specs_sha256']==digest(SPECS),'wrong candidate tranche')
    files={'candidate.json':manifest}
    for item in data['entries']:
        base=f'sources/{item["bucket"]}/{item["source_id"]}/'
        for entry in (item['data'],item['provenance'],*item['licenses']):
            name=entry['path']
            require(name.startswith(base) and name not in files,'wrong candidate artifact path')
            files[name]=artifact(a.root,entry)
    api,token=writer()
    head=revision(api.model_info(REPO,token=token).sha)
    saved=publish(api,token,f'{PREFIX}/candidate-tranches/gh-{run}',head,files)
    print(f'Quarantined candidate shipment verified at private revision {saved}. No approval, packing or training.')


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        raise SystemExit(f'Private candidate staging stopped: {type(e).__name__}'+(f' (HTTP {status})' if status else '')) from None
