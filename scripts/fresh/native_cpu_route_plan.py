#!/usr/bin/env python3
"""Bounded follow-up scheduler. Decisions use verified screened pilot yield, never raw counts alone."""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
import os
from pathlib import Path
import re

from campaign import read, require
from native_cpu import DEFAULT
from native_cpu_bulk_candidates import ROUTED, routed_replacements


def config():
    plan=read(ROUTED); sources=plan['sources']; limits=plan['planning']
    quotas={x['id'] for x in read(DEFAULT)['sources']}
    require(0<len(sources)<=120 and 0<limits['max_followup_jobs']<=48 and
            0<limits['max_followup_per_family']<=18,'invalid route limits')
    for k,s in sources.items():
        require(re.fullmatch(r'[a-z0-9-]+',k) and s['bucket'] in quotas and s['phase'] in ('pilot','scale')
                and 1<=s['max_text_mib']<=256 and 1<=s['files']<=8,'invalid routed batch')
    require(all(any(x['phase']=='pilot' and (x['bucket'],x['family'])==(s['bucket'],s['family']) for x in sources.values())
                for s in sources.values() if s['phase']=='scale'),'follow-up route without a matching pilot')
    return sources,limits


def followup(sources,limits,estimate,run):
    require(estimate['schema']=='ethiel.grounded-candidate-token-estimate.v1' and estimate['approved_targets']==0
            and estimate['routed_stage']=='pilot' and estimate['audit_run']==run,'unbound pilot audit estimate')
    gaps={k:v['estimated_remaining'] for k,v in estimate['buckets'].items()}
    signals=defaultdict(lambda:[0,0,0,0]); work=defaultdict(list)
    for key,s in sources.items():
        family=(s['bucket'],s['family'])
        if s['phase']=='scale': work[family].append(key); continue
        if key not in estimate['routed_estimates']: continue
        metrics=estimate['routed_counts'][key]
        a=signals[family]
        a[0]+=estimate['routed_estimates'][key]['estimated_candidate_targets']
        a[1]+=metrics.get('input_bytes',0)
        a[2]+=metrics.get('filter_seconds',0)
        a[3]+=1
    eligible={}
    for f,lanes in work.items():
        tokens,nbytes,seconds,batches=signals[f]
        gap=gaps.get(f[0],0)
        if gap<=0 or tokens<limits['minimum_family_targets'] or nbytes<=0 or seconds<=0: continue
        # Score screened targets per second with a conservative bandwidth cost.
        score=Fraction(tokens,seconds+max(1,nbytes//(4*1024*1024)))
        slots=min(len(lanes),limits['max_followup_per_family'],max(1,(gap*batches+tokens-1)//tokens+1))
        eligible[f]=(score,sorted(lanes)[:slots])
    chosen=[]
    # Preserve progress on smaller quota gaps before assigning the rest by yield.
    order=sorted(eligible,key=lambda k:(-eligible[k][0],k))
    for bucket in sorted({f[0] for f in order},key=lambda b:(b!='practical',b)):
        f=next(x for x in order if x[0]==bucket)
        chosen.append(eligible[f][1].pop(0))
    for f in order:
        chosen.extend(eligible[f][1])
    return chosen[:limits['max_followup_jobs']]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--estimate',type=Path)
    p.add_argument('--resume',action='store_true'); a=p.parse_args()
    sources,limits=config()
    if a.estimate:
        estimate=read(a.estimate)
        require(estimate.get('routed_resumed',False)==a.resume,'wrong routed estimate resume flag')
        keys=followup(sources,limits,estimate,os.environ['GITHUB_RUN_ID'])
        print(f'::notice title=Routed follow-up decision::{len(keys)} jobs; estimated quota shortfall {estimate["estimated_remaining"]:,} targets.')
    elif a.resume:
        keys=sorted(routed_replacements())
    else:
        keys=sorted(k for k,s in sources.items() if s['phase']=='pilot')
    # An empty matrix is skipped by the caller, with an empty JSON list for the final audit.
    with open(os.environ['GITHUB_OUTPUT'],'a') as f:
        f.write(f'count={len(keys)}\nsources={json.dumps(keys,separators=(",",":"))}\n')
    with open(os.environ['GITHUB_STEP_SUMMARY'],'a') as f:
        stage='Follow-up' if a.estimate else 'Pilot'
        f.write(f'{stage}: **{len(keys)}** queued candidate batches. No quotas changed.\n\n')
        for key in keys:
            f.write(f'- `{key}`\n')


if __name__=='__main__':
    main()
