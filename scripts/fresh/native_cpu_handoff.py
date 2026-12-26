"""Short-lived, encrypted GitHub artifact handoffs for native checkpoint custody."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from campaign import HEX, digest, require
from native_cpu_round import CKPT, STATE, file_fact

NAMES={'checkpoint.age','state.age'}
REPO='nexuss0781/Ethiel'


def ident(value):
    require(re.fullmatch('[1-9][0-9]*',str(value or '')) is not None,'invalid Actions artifact identity')
    return str(value)


def descriptor(value):
    require(type(value) is dict and set(value)=={'id','run_id','checkpoint_sha256','state_sha256'},'wrong checkpoint artifact receipt')
    require(all(type(value[k]) is str and HEX.fullmatch(value[k]) for k in ('checkpoint_sha256','state_sha256')),
            'bad handoff digests')
    ident(value['id']); ident(value['run_id'])
    return value


def check_metadata(meta, receipt):
    d=descriptor(receipt)
    require(str(meta['id'])==d['id'] and str(meta['workflow_run']['id'])==d['run_id'] and
            meta['expired'] is False and meta['name']=='checkpoint-handoff', 'checkpoint artifact unavailable or expired')


def verify_live(receipt):
    d=descriptor(receipt)
    token=os.environ.get('GH_TOKEN')
    require(token and os.getenv('GITHUB_REPOSITORY')==REPO,'Actions handoff verification credential unavailable')
    req=Request(f'https://api.github.com/repos/{REPO}/actions/artifacts/{d["id"]}',
                headers={'Authorization':f'Bearer {token}','Accept':'application/vnd.github+json'})
    with urlopen(req,timeout=30) as response:
        check_metadata(json.load(response),d)


def encrypt(src, dest, recipient):
    require(re.fullmatch(r'age1[023456789acdefghjklmnpqrstuvwxyz]{58}',recipient or ''),'wrong checkpoint recipient')
    dest.mkdir(mode=0o700)
    for name, sealed in ((CKPT,'checkpoint.age'),(STATE,'state.age')):
        subprocess.run(['age','--encrypt','--recipient',recipient,'--output',dest/sealed,src/name],check=True)


def decrypt(src, dest, key, receipt, *, state=True):
    require({x.name for x in src.iterdir()}==NAMES and all((src/x).is_file() for x in NAMES),'incomplete checkpoint handoff')
    d=descriptor(receipt)
    files=[(CKPT,'checkpoint.age','checkpoint_sha256')]
    if state:
        files.append((STATE,'state.age','state_sha256'))
    require(all(not (dest/name).exists() for name,_,_ in files),'refusing to overwrite decoded handoff')
    with TemporaryDirectory(dir=dest) as scratch:
        tmp=Path(scratch)
        for name,sealed,field in files:
            out=tmp/name
            subprocess.run(['age','--decrypt','--identity',key,'--output',out,src/sealed],check=True)
            require(digest(out)==d[field],'checkpoint handoff digest mismatch')
        for name,_,_ in files:
            (tmp/name).replace(dest/name)


def verify_checkpoint(checkpoint, expected):
    require(file_fact(checkpoint)==expected,'parent bytes differ from state')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation', choices=('encrypt','decrypt')); p.add_argument('--src',type=Path,required=True)
    p.add_argument('--dest',type=Path,required=True); p.add_argument('--recipient'); p.add_argument('--key',type=Path)
    p.add_argument('--id'); p.add_argument('--run-id'); p.add_argument('--checkpoint-sha'); p.add_argument('--state-sha')
    a=p.parse_args()
    if a.operation=='encrypt':
        encrypt(a.src,a.dest,a.recipient)
    else:
        a.dest.mkdir(mode=0o700)
        decrypt(a.src,a.dest,a.key,{'id':a.id,'run_id':a.run_id,'checkpoint_sha256':a.checkpoint_sha,'state_sha256':a.state_sha})


if __name__=='__main__':
    main()
