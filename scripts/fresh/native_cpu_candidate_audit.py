#!/usr/bin/env python3
"""Independently count and sample staged candidates without approving or publishing an intake."""
import argparse
from collections import defaultdict, Counter
import heapq
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from campaign import ROOT, digest, dump, fact, read, require
from native_cpu import DEFAULT
from native_cpu_bulk_candidates import APPLIED, EXPANSION, FRONTIER, PLUS, PLUS_RECOVERY, PRACTICAL_WAVE, ROUTED, ROUTED_REPAIR, SCALE, SPEC, WIKI_WAVE, exclude_index, overlap, routed_replacements, stamp, words
from native_cpu_candidates import SPECS as GITHUB_SOURCES
from native_cpu_run_store import publish
from native_cpu_store import PREFIX, REPO, remote, revision, transient_remote, writer

INPUT=ROOT/'configs/ethiel-grounded-candidate-audit-inputs.json'


def practical_plus_pins(run, recovery=False):
    plan=read(PLUS_RECOVERY if recovery else PLUS)['planning']
    pins={**read(INPUT),'frontier_tranche_run':plan['frontier_run'],
          'applied_tranche_run':plan['applied_run'],'practical_plus_tranche_run':run}
    if recovery:
        pins.update(practical_plus_tranche_run=plan['practical_plus_run'],practical_plus_recovery_run=run)
    return pins


def routed_pins(run,resume=False):
    pins={**practical_plus_pins(read(ROUTED)['planning']['base_recovery_run'],True),'routed_tranche_run':run}
    if resume:
        pins.update(routed_tranche_run=read(ROUTED_REPAIR)['planning']['resume_routed_run'],routed_repair_run=run)
    return pins


def audit_prefix(run,stage=None):
    return f'{PREFIX}/candidate-audits/gh-{run}'+('-routed-pilot' if stage=='pilot' else '')


def route_selection(stage,raw=None):
    sources=read(ROUTED)['sources']
    pilot={k for k,s in sources.items() if s['phase']=='pilot'}
    if stage=='pilot': return sorted(pilot)
    followup=raw if isinstance(raw,list) else json.loads(raw or '[]')
    limit=read(ROUTED)['planning']['max_followup_jobs']
    require(isinstance(followup,list) and len(followup)<=limit and
            all(isinstance(k,str) and k in sources and sources[k]['phase']=='scale' for k in followup)
            and len(set(followup))==len(followup),'invalid routed follow-up selection')
    return sorted(pilot|set(followup))


def manifest(prefix,rev,token,schema):
    path=remote(f'{prefix}/candidate.json',rev,token)
    require(path.stat().st_size<=16*1024*1024,'candidate metadata over limit')
    d=read(path)
    require(d['schema']==schema and d['status']=='candidate-not-approved' and d['recipe_sha256']==digest(DEFAULT),
            'candidate manifest is not bound to the active recipe')
    return d


def inventory(pins, rev, token, public_sha, upstream_counts, missing=None, routed_selected=None):
    require(pins['schema']=='ethiel.grounded-candidate-audit-inputs.v1','bad audit pins')
    bulk_waves=(('bulk_tranche_run',SPEC),('expansion_tranche_run',EXPANSION),
                ('scale_tranche_run',SCALE),('practical_tranche_run',PRACTICAL_WAVE),('wiki_tranche_run',WIKI_WAVE))
    if 'frontier_tranche_run' in pins:
        bulk_waves+= (('frontier_tranche_run',FRONTIER),)
    if 'applied_tranche_run' in pins:
        bulk_waves+= (('applied_tranche_run',APPLIED),)
    if 'practical_plus_tranche_run' in pins:
        bulk_waves+= (('practical_plus_tranche_run',PLUS),)
    recovery_sources=set()
    if 'practical_plus_recovery_run' in pins:
        require('practical_plus_tranche_run' in pins,'recovery requires the original corpus')
        recovery_sources=set(read(PLUS_RECOVERY)['sources'])
        require(recovery_sources and recovery_sources<=read(PLUS)['sources'].keys(),'recovery must replace known lanes only')
        bulk_waves+= (('practical_plus_recovery_run',PLUS_RECOVERY),)
    if 'routed_tranche_run' in pins:
        require(routed_selected is not None and 'practical_plus_recovery_run' in pins,'route selection or recovery pin missing')
        bulk_waves+=(('routed_tranche_run',ROUTED),)
    replace=set()
    if 'routed_repair_run' in pins:
        require('routed_tranche_run' in pins,'missing original route run')
        replace=routed_replacements()
        bulk_waves+=(('routed_repair_run',ROUTED_REPAIR),)
    run_keys={'github_tranche_run','workbench_tranche_run',*(k for k,_ in bulk_waves)}
    require(set(pins)==run_keys|{'schema'} and all(re.fullmatch('[1-9][0-9]*',pins[k]) for k in run_keys),
            'bad source run pins')
    root=f'{PREFIX}/candidate-tranches'
    for batch,catalog in bulk_waves:
        base=f'{root}/gh-{pins[batch]}/bulk'
        for source,spec in read(catalog)['sources'].items():
            if (catalog==PLUS and source in recovery_sources) or (catalog in (ROUTED,ROUTED_REPAIR) and source not in routed_selected):
                continue
            if replace and catalog==ROUTED and (source in replace or spec['phase']!='pilot'):
                continue
            prefix=f'{base}/{source}'
            from huggingface_hub.errors import EntryNotFoundError
            try:
                d=manifest(prefix,rev,token,'ethiel.grounded-bulk-tranche.v1')
            except EntryNotFoundError:
                optional=(catalog==ROUTED_REPAIR if replace else catalog==ROUTED if 'routed_tranche_run' in pins
                          else catalog in (PLUS,PLUS_RECOVERY))
                if missing is None or not optional:
                    raise
                missing.append(source)
                continue
            require(d['source_id']==source and d['source']==spec and d['exclusion_sha256']==public_sha
                    and d['source_spec_sha256']==digest(catalog),'incorrect bulk source identity')
            upstream_counts[source]=d['counts']
            for key,split in (('evaluation-candidate.txt','holdout'),('documents.txt','train')):
                choice=[x for x in d['files'] if x['path']==f'sources/{spec["bucket"]}/{source}/{key}']
                require(len(choice)<=1,'duplicate source path')
                if choice:
                    yield prefix,choice[0],spec['bucket'],split,True
    small=f'{root}/gh-{pins["github_tranche_run"]}'
    d=manifest(small,rev,token,'ethiel.grounded-candidate-tranche.v1')
    require(d['source_specs_sha256']==digest(GITHUB_SOURCES),'wrong pinned GitHub source catalogue')
    for item in d['entries']:
        yield small,item['data'],item['bucket'],'train',False
    workbench=f'{root}/gh-{pins["workbench_tranche_run"]}/workbench'
    d=manifest(workbench,rev,token,'ethiel.grounded-workbench-tranche.v1')
    [text]=[e for e in d['files'] if e['path']=='workbench/documents.txt']
    yield workbench,text,'workbench','train',False


def bounded_lines(path):
    with path.open('rb') as f:
        line=0
        while raw:=f.readline(1024*1024+2):
            line+=1
            require(len(raw)<=1024*1024+1 and raw.endswith(b'\n'),'wrong candidate text framing')
            yield line,raw,raw.decode('utf-8').rstrip('\n')


class HoldoutPassages:
    """Find repeated long passages even when source chunk boundaries differ."""
    WIDTH=48
    STRIDE=16

    def __init__(self):
        self.passages=defaultdict(set)

    def add(self,words):
        # A 63-word contiguous repeat must cover one complete 48-word sample.
        for i in range(0,len(words)-self.WIDTH+1,self.STRIDE):
            prefix=(words[i],words[i+1],words[i+2])
            self.passages[prefix].add(stamp('held-passage',' '.join(words[i:i+self.WIDTH])))

    def overlaps(self,words):
        if not self.passages:
            return False
        width=self.WIDTH
        for i in range(len(words)-width+1):
            matches=self.passages.get((words[i],words[i+1],words[i+2]))
            if matches and stamp('held-passage',' '.join(words[i:i+width])) in matches:
                return True
        return False


class RouteNearDuplicates:
    """Conservative shared-passage sketch; supplemental, not complete near-dedup."""
    def __init__(self,db):
        self.db=db
        self.db.execute('CREATE TABLE anchors (anchor INTEGER, doc INTEGER, PRIMARY KEY(anchor,doc)) WITHOUT ROWID')
        self.doc=0

    def check(self,tokens,reject):
        if len(tokens)<100:
            return False
        anchors=set()
        for start,end in zip(range(4),range(1,5)):
            part=tokens[len(tokens)*start//4:len(tokens)*end//4]
            sketch=min(int.from_bytes(stamp('route-near-v1',' '.join(part[i:i+8]))[:7],'big')
                       for i in range(0,len(part)-7))
            anchors.add(sketch)
        if reject and len(anchors)>=3:
            params=','.join('?' for _ in anchors)
            if self.db.execute(f'SELECT 1 FROM anchors WHERE anchor IN ({params}) GROUP BY doc HAVING count(*)>=3 LIMIT 1',tuple(anchors)).fetchone():
                return True
        self.doc+=1
        self.db.executemany('INSERT INTO anchors VALUES (?,?)', ((x,self.doc) for x in anchors))
        return False


def scan(db,root,stream,rev,token,exclude,floors,accepted_by_source=None,route_buckets=None):
    db.execute('CREATE TABLE hashes (digest BLOB PRIMARY KEY) WITHOUT ROWID')
    counts=defaultdict(Counter); review=defaultdict(list)
    limit=200
    passages=HoldoutPassages()
    near=RouteNearDuplicates(db) if route_buckets else None
    # A duplicate holdout wins over a train occurrence, regardless of source order.
    stream=sorted(stream,key=lambda item:(item[3]!='holdout',bool(route_buckets and Path(item[1]['path']).parent.name in route_buckets)))
    for prefix,entry,bucket,split,already_screened in stream:
        require(bucket in floors,'unknown original source bucket')
        c=counts[bucket]
        source=Path(entry['path']).parent.name
        with transient_remote(root,prefix,entry,rev,token) as path:
            for line,raw,text in bounded_lines(path):
                tokens=words(text)
                if not tokens:
                    c['empty']+=1; continue
                mark=stamp('doc',' '.join(tokens))
                if not already_screened and overlap(tokens,exclude):
                    c['public_overlap']+=1; continue
                if not db.execute('INSERT OR IGNORE INTO hashes VALUES (?)',(mark,)).rowcount:
                    c['duplicates']+=1; continue
                if split=='holdout':
                    passages.add(tokens)
                elif passages.overlaps(tokens):
                    c['holdout_passage_overlap']+=1; continue
                if near and split=='train' and bucket in route_buckets.values() and near.check(tokens,source in route_buckets):
                    c['routed_near_duplicates']+=1
                    continue
                c[f'{split}_bytes']+=len(raw); c[f'{split}_records']+=1
                if accepted_by_source is not None and source in accepted_by_source:
                    accepted_by_source[source][f'{split}_bytes']+=len(raw)
                    accepted_by_source[source][f'{split}_records']+=1
                if split=='train':
                    priority=-int.from_bytes(stamp('review',mark.hex()),'big')
                    private_directory=f'{prefix}/{Path(entry["path"]).parent.as_posix()}'
                    evidence='provenance.jsonl' if already_screened else ('checks.jsonl' if source=='workbench' else 'provenance.json')
                    item=(priority,mark.hex(),{'private_path':f'{prefix}/{entry["path"]}','line':line,'bucket':bucket,
                            'normalized_sha256':mark.hex(),'text_sha256':sha256(raw[:-1]).hexdigest(),
                            'evidence_path':f'{private_directory}/{evidence}','excerpt':text[:1400]})
                    q=review[(bucket,source)]
                    if len(q)<limit:
                        heapq.heappush(q,item)
                    elif item[0]>q[0][0]:
                        heapq.heapreplace(q,item)
        db.commit()
    result={}
    for bucket,floor in floors.items():
        c=counts[bucket]
        # Each byte contributes at most one base token; trailing LF is already counted and bounds EOS.
        result[bucket]={**dict(c),'target_floor':floor,'candidate_target_upper_bound':c['train_bytes'],
                        'shortfall_at_least':max(0,floor-c['train_bytes']),'review_sample':sum(len(items) for (b,_),items in review.items() if b==bucket)}
    return result,[item[2] for key in sorted(review) for item in sorted(review[key],reverse=True)]


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--exclusions',type=Path,required=True)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--include-this-frontier-run',action='store_true')
    group.add_argument('--applied-pilot-frontier-run')
    group.add_argument('--include-this-practical-plus-run',action='store_true')
    group.add_argument('--include-this-practical-plus-recovery',action='store_true')
    group.add_argument('--routed-stage',choices=('pilot','final'))
    p.add_argument('--routed-followup'); p.add_argument('--resume-routed',action='store_true'); a=p.parse_args()
    require(not a.resume_routed or a.routed_stage,'resumed audit requires a routed stage')
    run=os.getenv('GITHUB_RUN_ID','')
    require(os.getenv('GITHUB_REPOSITORY')=='nexuss0781/Ethiel' and re.fullmatch('[1-9][0-9]*',run),'verified audit run required')
    plan=read(DEFAULT); floors={s['id']:s['unique_floor'] for s in plan['sources']}; pins=read(INPUT)
    if a.include_this_frontier_run:
        pins={**pins,'frontier_tranche_run':run}
    if a.applied_pilot_frontier_run:
        pins={**pins,'frontier_tranche_run':a.applied_pilot_frontier_run,'applied_tranche_run':run}
    plus=a.include_this_practical_plus_run or a.include_this_practical_plus_recovery
    if plus:
        pins=practical_plus_pins(run,a.include_this_practical_plus_recovery)
    selected=route_selection(a.routed_stage,a.routed_followup) if a.routed_stage else None
    if selected is not None:
        pins=routed_pins(run,a.resume_routed)
    index_sha=read(SPEC)['public_exclusions']['sha256']; exclude=exclude_index(a.exclusions,index_sha)
    api,token=writer(); head=revision(api.model_info(REPO,token=token).sha)
    upstream_counts={}
    accepted_by_source={s:Counter() for s in read(APPLIED)['sources']} if a.applied_pilot_frontier_run else {}
    if plus:
        accepted_by_source={s:Counter() for s in read(PLUS)['sources']}
    if selected is not None:
        accepted_by_source={s:Counter() for s in selected}
    missing=[] if plus or selected is not None else None
    stream=list(inventory(pins,head,token,index_sha,upstream_counts,missing,selected))
    require(selected is not None or not missing or len(missing)<len(accepted_by_source),'no new Practical+ lanes were verified')
    with TemporaryDirectory(dir=os.environ.get('RUNNER_TEMP')) as tmp:
        root=Path(tmp)
        with sqlite3.connect(root/'index.sqlite3') as db:
            route_sources=read(ROUTED)['sources'] if selected is not None else {}
            route_buckets={s:route_sources[s]['bucket'] for s in selected} if selected is not None else None
            counts,review=scan(db,root,stream,head,token,exclude,floors,accepted_by_source,route_buckets)
        review_path=root/'review-queue.jsonl'
        with review_path.open('w') as out:
            for item in review:
                out.write(json.dumps(item,ensure_ascii=False)+'\n')
        stats=root/'audit.json'
        dump(stats,{'schema':'ethiel.grounded-candidate-review-queue.v1','status':'candidate-not-approved',
                    'pins':pins,'private_input_revision':head,'exclusion_sha256':index_sha,'buckets':counts,'upstream_counts':upstream_counts,
                    'applied_pilot_accepted':accepted_by_source if a.applied_pilot_frontier_run else {},
                    'practical_plus_accepted':accepted_by_source if plus else {},
                    'missing_practical_plus_lanes':(missing or []) if plus else [],
                    'routed_selected':selected,'routed_stage':a.routed_stage,'routed_resumed':a.resume_routed,
                    'routed_accepted':accepted_by_source if selected is not None else {},
                    'routed_missing':missing if selected is not None else [],
                    'review':fact(review_path,root),'near_duplicate_review_complete':False,'human_review_complete':False,
                    'rights_review_complete':False,'approved_targets':0,
                    'holdout_screen':{'normalized_english_words':True,'passage_words':HoldoutPassages.WIDTH,
                                      'holdout_stride':HoldoutPassages.STRIDE,'complete_near_duplicate_screen':False}})
        latest=revision(api.model_info(REPO,token=token).sha)
        saved=publish(api,token,audit_prefix(run,a.routed_stage),latest,{'audit.json':stats,'review-queue.jsonl':review_path})
        records=sum(v.get('train_records',0) for v in counts.values())
        optimistic=sum(min(v['target_floor'],v['candidate_target_upper_bound']) for v in counts.values())
        short=sum(v['shortfall_at_least'] for v in counts.values())
        print(f'::notice title=Overall candidate coverage::{records} screened records; '
              f'at most {optimistic} quota-matched candidate targets; at least {short} targets short.')
        for k,v in counts.items():
            print(f'::notice title={k} candidate audit::{v.get("train_records",0)} unique candidate records, '
                  f'{v["candidate_target_upper_bound"]} train bytes, at least {v["shortfall_at_least"]} targets short.')
        for source,counts_by_source in upstream_counts.items():
            print(f'::notice title={source} retention::{counts_by_source.get("input_rows",0)} parsed; '
                  f'{counts_by_source.get("train",0)} train candidates, {counts_by_source.get("holdout",0)} holdout candidates.')
        for source,c in accepted_by_source.items():
            print(f'::notice title={source} consolidated::{c.get("train_records",0)} candidate train records; '
                  f'{c.get("train_bytes",0)} candidate train bytes after combined screening.')
        print(f'Private candidate audit and sample verified at {saved}; no corpus approved.')
        with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as out:
            out.write(f'Candidate-only audit: {records:,} unique records; at most {optimistic:,} quota-matched targets; '
                      f'at least {short:,} targets short. No approved targets.\n\n')
            if plus or selected is not None:
                out.write(f'New verified lanes: {len(accepted_by_source)-len(missing)}/{len(accepted_by_source)}. '
                          f'Missing lanes: {", ".join(missing) or "none"}.\n\n')
            for k,v in counts.items():
                out.write(f'- **{k}:** {v.get("train_records",0):,} candidate records; '
                          f'{v["candidate_target_upper_bound"]:,} candidate train bytes; '
                          f'at least {v["shortfall_at_least"]:,} targets short of the floor.\n')


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        message=str(e) if type(e) is ValueError and '://' not in str(e) else type(e).__name__
        raise SystemExit(f'Candidate audit stopped: {message}'+(f' (HTTP {status})' if status else '')) from None
