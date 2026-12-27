#!/usr/bin/env python3
"""Estimate screened candidate targets with native BPE on full audited samples; no approval or model initialization."""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import TemporaryDirectory

from campaign import digest, dump, read, require
from native_cpu import DEFAULT
from native_cpu_candidate_audit import INPUT, audit_prefix, bounded_lines, inventory, practical_plus_pins, route_selection, routed_pins
from native_cpu_intake import SAMPLE_BYTES
from native_cpu_store import PREFIX, REPO, remote, revision, transient_remote, writer

ENV={'PATH':os.defpath,'LANG':'C.UTF-8'}


def split(sample):
    return int(sample['normalized_sha256'][:8],16)%3==0


def validate(run, include_frontier=False, applied_pilot_frontier_run=None, include_practical_plus=False, recovery=False, routed_stage=None, resume_routed=False):
    require(re.fullmatch('[1-9][0-9]*',run), 'invalid audited run')
    api,token=writer(); head=revision(api.model_info(REPO,token=token).sha)
    prefix=audit_prefix(run,routed_stage)
    p=remote(f'{prefix}/audit.json',head,token)
    require(p.stat().st_size<1024*1024,'audit metadata too large')
    audit=read(p); pins=read(INPUT)
    if include_frontier:
        pins={**pins,'frontier_tranche_run':run}
    if applied_pilot_frontier_run:
        pins={**pins,'frontier_tranche_run':applied_pilot_frontier_run,'applied_tranche_run':run}
    if include_practical_plus:
        pins=practical_plus_pins(run,recovery)
    selected=None
    if routed_stage:
        pins=routed_pins(run,resume_routed)
        require(audit.get('routed_resumed',False)==resume_routed and audit['routed_stage']==routed_stage,'wrong routing checkpoint')
        pilot=set(route_selection('pilot'))
        selected=route_selection(routed_stage,[s for s in audit['routed_selected'] if s not in pilot])
        require(selected==audit['routed_selected'],'routing checkpoint selection changed')
    require(audit['schema']=='ethiel.grounded-candidate-review-queue.v1' and audit['pins']==pins and
            audit['status']=='candidate-not-approved' and audit['approved_targets']==0,'wrong candidate audit')
    rev=revision(audit['private_input_revision'])
    missing=[] if include_practical_plus or routed_stage else None
    stream=list(inventory(pins,rev,token,audit['exclusion_sha256'],{},missing,selected))
    if routed_stage:
        require(missing==audit['routed_missing'],'routed inventory changed since audit')
    if include_practical_plus:
        require(missing==audit['missing_practical_plus_lanes'],'missing source selection changed since audit')
    return token,head,prefix,audit,rev,stream


def candidates(root,stream,rev,head,prefix,audit,token):
    entries={f'{parent}/{e["path"]}':(parent,e,bucket) for parent,e,bucket,split_name,_ in stream if split_name=='train'}
    by_path=defaultdict(dict)
    with transient_remote(root,prefix,audit['review'],head,token) as sample:
        for _,_,text in bounded_lines(sample):
            row=json.loads(text); path=row['private_path']; line=row['line']
            require(path in entries and row['bucket']==entries[path][2] and type(line) is int and line>0 and
                    line not in by_path[path] and re.fullmatch('[0-9a-f]{64}',row['normalized_sha256']), 'invalid review sample identity')
            by_path[path][line]=row
    totals=defaultdict(int); results=[]
    for i,(path,(parent,entry,bucket)) in enumerate(entries.items()):
        totals[bucket]+=entry['bytes']
        wanted=by_path.get(path,{})
        if not wanted:
            continue
        calibration=root/f'fit-{i}.txt'; measurement=root/f'measure-{i}.txt'
        with calibration.open('wb') as fit, measurement.open('wb') as measure, transient_remote(root,parent,entry,rev,token) as private:
            end=max(wanted); seen=0
            for line,raw,_ in bounded_lines(private):
                item=wanted.get(line)
                if item:
                    require(sha256(raw[:-1]).hexdigest()==item['text_sha256'],'sample document digest mismatch')
                    (measure if split(item) else fit).write(raw); seen+=1
                if line>=end:
                    break
        require(seen==len(wanted),'missing sampled documents')
        if not measurement.stat().st_size:
            # The audit may have only one accepted row for a small source. Use it for measurement.
            calibration.replace(measurement); calibration.touch()
        results.append((bucket,entry['bytes'],calibration,measurement,Path(entry['path']).parent.name))
        print(f'Verified sample material for {bucket}.',flush=True)
    return results,totals


def append_sample(path,out,remaining):
    n=0
    with path.open('rb') as f:
        while remaining>n and (line:=f.readline()):
            body=line[:-1][:remaining-n].decode('utf-8','ignore').encode('utf-8')
            if body:
                out.write(body+b'\n'); n+=len(body)
    return n


def fit_native(root,binary,config,strata):
    joined=root/'calibration.txt'; used=0
    with joined.open('wb') as out:
        for source in config['sources']:
            name=source['id']; quota=SAMPLE_BYTES*source['share']//100
            files=[(raw_bytes,fit) for bucket,raw_bytes,fit,_,_ in strata if bucket==name and fit.stat().st_size]
            weights=sum(w for w,_ in files)
            for weight,path in files:
                used+=append_sample(path,out,quota*weight//weights)
    require(used>0,'no tokenizer calibration sample')
    tok=root/'provisional.ethtok'
    subprocess.run([binary,'tokenizer','--input',joined,'--out',tok,'--vocab',str(config['model']['vocab']),
                    '--max-bytes',str(used)],check=True,env=ENV,stdout=subprocess.DEVNULL)
    fingerprint=digest(tok)
    with tok.open('rb') as f:
        h=f.read(12)
    require(h[:8]==b'ETHBPE01' and len(h)==12,'bad provisional native tokenizer')
    vocab=263+struct.unpack('<I',h[8:])[0]
    return tok,used,vocab,fingerprint


def estimate(config,audit,strata,totals,native_counts):
    groups=defaultdict(list)
    pilot={s:{'audited_bytes':c.get('train_bytes',0),'estimated_candidate_targets':0}
           for s,c in (audit.get('routed_accepted') or audit.get('practical_plus_accepted') or audit.get('applied_pilot_accepted',{})).items()
           if s not in set(audit.get('missing_practical_plus_lanes',[])+audit.get('routed_missing',[]))}
    for bucket,weight,_,path,source in strata:
        nbytes=path.stat().st_size
        require(nbytes>0,'empty measurement stratum')
        n=native_counts(path)
        require(0<n<=nbytes,'native sample count exceeds byte bound')
        groups[bucket].append((weight,n,nbytes))
        if source in pilot:
            width=config['training']['targets_per_record']
            pilot[source]['estimated_candidate_targets']=(pilot[source]['audited_bytes']*n//nbytes)//width*width
    result={}
    width=config['training']['targets_per_record']
    for source in config['sources']:
        bucket=source['id']; floor=source['unique_floor']; audited=audit['buckets'][bucket]['train_bytes']
        pairs=groups[bucket]; weights=sum(w for w,_,_ in pairs)
        require(weights>0 and weights<=totals[bucket] and 0<audited<=totals[bucket],'missing estimate coverage')
        density=sum((Fraction(w*n,b) for w,n,b in pairs),Fraction())/weights
        # Use full native packed windows only; this is still an extrapolation of sampled density.
        tokens=int(audited*density)//width*width; eligible=min(tokens,floor)
        result[bucket]={'goal':floor,'estimated_candidate_targets':tokens,'estimated_usable_at_quota':eligible,
                        'estimated_remaining':floor-eligible,'audited_bytes':audited,'sample_bytes':sum(b for _,_,b in pairs),
                        'sample_targets':sum(n for _,n,_ in pairs),'sampled_source_bytes':weights,'input_source_bytes':totals[bucket]}
    return result,pilot


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--audit-run',required=True)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--include-frontier',action='store_true')
    group.add_argument('--applied-pilot-frontier-run')
    group.add_argument('--include-practical-plus',action='store_true')
    group.add_argument('--include-practical-plus-recovery',action='store_true')
    group.add_argument('--routed-stage',choices=('pilot','final'))
    p.add_argument('--resume-routed',action='store_true')
    p.add_argument('--binary',required=True,type=Path);p.add_argument('--out',required=True,type=Path); a=p.parse_args()
    config=read(DEFAULT)
    plus=a.include_practical_plus or a.include_practical_plus_recovery
    token,head,prefix,audit,rev,stream=validate(a.audit_run,a.include_frontier,a.applied_pilot_frontier_run,plus,a.include_practical_plus_recovery,a.routed_stage,a.resume_routed)
    with TemporaryDirectory(dir=os.environ.get('RUNNER_TEMP')) as tmp:
        root=Path(tmp); strata,totals=candidates(root,stream,rev,head,prefix,audit,token)
        binary=a.binary.resolve(); tok,fit_bytes,vocab,fingerprint=fit_native(root,binary,config,strata)
        def count(file):
            with file.open('rb') as f:
                out=subprocess.check_output([binary,'pretrain-lengths','--tokenizer',tok],stdin=f,env=ENV)
            return sum(map(int,out.splitlines()))
        rows,pilot=estimate(config,audit,strata,totals,count)
        usable=sum(x['estimated_usable_at_quota'] for x in rows.values())
        remaining=sum(x['estimated_remaining'] for x in rows.values())
        result={'schema':'ethiel.grounded-candidate-token-estimate.v1','audit_run':a.audit_run,
                'method':'Native BPE; disjoint full audited document samples; source-byte-weighted extrapolation.',
                'approved_targets':0,'provisional_vocab':vocab,'calibration_bytes':fit_bytes,'provisional_tokenizer_sha256':fingerprint,
                'estimated_candidate_targets':sum(x['estimated_candidate_targets'] for x in rows.values()),
                'estimated_usable_at_quota':usable,'estimated_remaining':remaining,'buckets':rows,'applied_pilot':pilot if not plus else {},
                'practical_plus':pilot if plus else {},
                'missing_practical_plus_lanes':audit.get('missing_practical_plus_lanes',[]),
                'routed_stage':a.routed_stage,'routed_resumed':a.resume_routed,'routed_estimates':pilot if a.routed_stage else {},
                'routed_missing':audit.get('routed_missing',[]),
                'routed_counts':{s:audit['upstream_counts'][s] for s in pilot} if a.routed_stage else {}}
        dump(a.out,result)
        print(f'::notice title=Candidate totals::{result["estimated_candidate_targets"]} total; {usable} within quota; {remaining} remaining, estimated.')
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as summary:
            summary.write(f'Using native BPE vocabulary {vocab:,}, estimated **{usable:,} in-quota targets**, '
                          f'**{remaining:,} remaining**. Approved targets: **0**.\n\n')
            if a.routed_stage:
                summary.write(f'Routed {a.routed_stage}: {len(pilot)} verified batches, {len(result["routed_missing"])} missing.\n\n')
            if plus:
                new=sum(x['estimated_candidate_targets'] for x in pilot.values())
                print(f'::notice title=Practical+ additional coverage::{new} screened native targets estimated from new lanes; no approval.')
                summary.write(f'New Practical+ lanes: **{new:,}** estimated screened targets. '
                              f'Unaudited lanes: {len(result["missing_practical_plus_lanes"])}.\n\n')
            for source,x in pilot.items():
                print(f'::notice title={source} pilot estimate::{x["estimated_candidate_targets"]} screened native targets, estimated; rights approval pending.')
                summary.write(f'- {source}: {x["estimated_candidate_targets"]:,} estimated candidate targets.\n')
            if pilot:
                summary.write('\n')
            summary.write('| Bucket | Estimated candidate targets | Estimated remaining |\n|---|---:|---:|\n')
            for bucket,x in rows.items():
                print(f'::notice title={bucket} estimate::{x["estimated_candidate_targets"]} candidates; {x["estimated_remaining"]} remaining.')
                summary.write(f'| {bucket} | {x["estimated_candidate_targets"]:,} | {x["estimated_remaining"]:,} |\n')


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        detail=str(e) if type(e) is ValueError and '://' not in str(e) else type(e).__name__
        raise SystemExit(f'Candidate token estimate stopped: {detail}'+(f' (HTTP {status})' if status else '')) from None
