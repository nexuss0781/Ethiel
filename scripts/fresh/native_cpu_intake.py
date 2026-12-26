#!/usr/bin/env python3
"""Build tokenizer, held-out data and an intake manifest from a reviewed inventory."""
import argparse
from pathlib import Path, PurePosixPath
import shutil
import subprocess

from campaign import AUDITS, HEX, artifact, digest, dump, fact, intake, read, require, tokenizer_fingerprint
from native_cpu import DEFAULT, corpus_cfg, native_info

SCHEMA='ethiel.grounded-reviewed-inputs.v1'
SAMPLE_BYTES=24*1024*1024
MAX_DOCUMENT=1024*1024
REVIEW_AUDITS=AUDITS-{'tokenizer_training_split'}
NATIVE_ENV={'PATH':'/usr/bin:/bin','LANG':'C.UTF-8'}


def draft(cfg, recipe_sha):
    return {'schema':SCHEMA,'status':'draft','recipe_sha256':recipe_sha,'review_reference':None,
            'sources':{s['id']:[] for s in cfg['sources']},'tokenizer_sample_from':{s['id']:[] for s in cfg['sources']},
            'validation_raw':None,'audits':dict.fromkeys(sorted(REVIEW_AUDITS)),
            'target_floors':{s['id']:s['unique_floor'] for s in cfg['sources']}}


def validate(cfg, recipe_sha, doc):
    require(doc.get('schema')==SCHEMA and doc.get('status')=='approved' and doc.get('recipe_sha256')==recipe_sha,
            'reviewed inventory is absent, draft, or not approved for this recipe')
    require(isinstance(doc['review_reference'],str) and bool(doc['review_reference'].strip()),'missing independent review reference')
    known=draft(cfg,recipe_sha)
    require(doc['target_floors']==known['target_floors'] and set(doc['sources'])==set(known['sources']) and
            set(doc['tokenizer_sample_from'])==set(known['sources']) and set(doc['audits'])==REVIEW_AUDITS,
            'reviewed inventory must cover the exact six source floors and five external audits')
    paths=set(); hashes=set()
    def item(entry, prefix):
        require(type(entry) is dict and set(entry)=={'path','bytes','sha256'},'malformed reviewed file receipt')
        path=entry['path']; rel=PurePosixPath(path)
        require(not rel.is_absolute() and rel.as_posix()==path and '..' not in rel.parts and path.startswith(prefix) and
                '\\' not in path and not any(ord(ch)<32 for ch in path), 'unexpected reviewed file path')
        require(path not in paths and HEX.fullmatch(entry['sha256']) and entry['sha256'] not in hashes and
                type(entry['bytes']) is int and entry['bytes']>0,'duplicate, empty, or unhashed reviewed file')
        paths.add(path); hashes.add(entry['sha256'])
        return path
    for name, entries in doc['sources'].items():
        require(type(entries) is list and entries,'empty reviewed train bucket')
        approved={item(x,f'sources/{name}/') for x in entries}
        selected=doc['tokenizer_sample_from'][name]
        require(type(selected) is list and selected and all(isinstance(path,str) and path in approved for path in selected) and
                len(set(selected))==len(selected),'tokenizer sample must reference distinct reviewed train shards of its own bucket')
    item(doc['validation_raw'],'holdout/')
    for entry in doc['audits'].values():
        item(entry,'audit/')
    return doc


def quota_sample(path, out, remaining):
    """Append a deterministic UTF-8-safe prefix, counting only text bytes."""
    used=0
    with path.open('rb') as src:
        while used<remaining:
            line=src.readline(MAX_DOCUMENT+3)
            if not line:
                break
            line=line.rstrip(b'\r\n')
            require(len(line)<=MAX_DOCUMENT,'reviewed document exceeds the one-line size limit')
            require(b'\x00' not in line,'NUL in reviewed text')
            text=line.decode('utf-8')
            if not text.strip():
                continue
            fragment=line[:remaining-used].decode('utf-8','ignore').encode('utf-8')
            if fragment:
                out.write(fragment+b'\n'); used+=len(fragment)
            if len(fragment)!=len(line):
                break
    return used


def compile_intake(cfg, recipe_sha, reviewed, root, binary, take, provenance, *, sample_bytes=SAMPLE_BYTES):
    doc=validate(cfg,recipe_sha,reviewed)
    require(root.is_dir() and not (root/'intake.json').exists(),'new isolated compile directory required')
    assets=root/'derived'; assets.mkdir()
    sample=assets/'fit.txt'; traced={}; total=0
    with sample.open('xb') as out:
        for bucket in cfg['sources']:
            name=bucket['id']; quota=sample_bytes*bucket['share']//100
            require(quota>=4,'tokenizer sample quota is too small')
            selected={x['path']:x for x in doc['sources'][name]}; used=0; traced[name]=[]
            for path in doc['tokenizer_sample_from'][name]:
                entry=selected[path]
                with take(entry) as local:
                    n=quota_sample(local,out,quota-used)
                traced[name].append({**entry,'included_text_bytes':n})
                used+=n
                if quota-used<=3:
                    break
            require(quota-3<=used<=quota,f'not enough reviewed train-only tokenizer text in {name}')
            total+=used
    tok=assets/'tokenizer.ethtok'
    fingerprint=None
    try:
        subprocess.run([binary,'tokenizer','--input',sample,'--out',tok,'--vocab',str(cfg['model']['vocab']),
                        '--max-bytes',str(total)],env=NATIVE_ENV,check=True,stdout=subprocess.DEVNULL)
        fingerprint=tokenizer_fingerprint(tok,cfg['model']['vocab'])
        fit_sha=digest(sample)
    finally:
        sample.unlink(missing_ok=True)
    held=assets/'validation.ethdata'
    with take(doc['validation_raw']) as raw:
        # It is only opened after the fresh vocabulary is frozen and fit text is removed.
        with raw.open('rb') as f:
            while line:=f.readline(MAX_DOCUMENT+3):
                line=line.rstrip(b'\r\n')
                require(len(line)<=MAX_DOCUMENT and b'\x00' not in line,'invalid isolated validation document')
                line.decode('utf-8')
        subprocess.run([binary,'prepare','--phase','pretrain','--tokenizer',tok,'--input',raw,'--out',held,
                        '--context',str(cfg['training']['data_context'])],env=NATIVE_ENV,check=True,stdout=subprocess.DEVNULL)
    counts=native_info(binary,tok,held)
    require(counts['phase']=='pretrain' and int(counts['records'])>0 and int(counts['targets'])>0,'empty native validation')
    fit=assets/'tokenizer-training-split.json'
    dump(fit,{'schema':'ethiel.grounded-native-tokenizer-lineage.v1','inputs':traced,'sample_text_bytes':total,
              'sample_sha256':fit_sha,'native_fingerprint':fingerprint,'validation_read_only_after_fit':True,**provenance})
    # This inherits a pinned operator approval of inputs; only tokenizer lineage is generated here.
    evidence={}
    for key,entry in doc['audits'].items():
        src=artifact(root,entry)
        out=assets/'audit'/key
        out.parent.mkdir(exist_ok=True)
        shutil.copyfile(src,out)
        evidence[key]=fact(out,root)
    result={'schema':'ethiel.grounded-intake.v1','status':'approved','recipe_sha256':recipe_sha,
            'sources':doc['sources'],'tokenizer':fact(tok,root),
            'validation':{**fact(held,root),**{k:int(counts[k]) for k in ('records','targets')}},
            'audits':{**evidence,'tokenizer_training_split':fact(fit,root)},**provenance}
    dump(root/'intake.json',result)
    intake(root,corpus_cfg(cfg),recipe_sha,raw_sources=set())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--draft',type=Path,required=True)
    a=p.parse_args()
    dump(a.draft,draft(read(DEFAULT),digest(DEFAULT)))
