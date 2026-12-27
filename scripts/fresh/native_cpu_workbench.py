#!/usr/bin/env python3
"""Original checked scenarios for Workbench candidate review, not training approval."""
import argparse
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import random
import re

from campaign import artifact, digest, dump, fact, read, require
from native_cpu import DEFAULT

VERSION='grounded-workbench-candidates-v1'
PER_FAMILY=256


def stock(r):
    box=r.randint(4,28); singles=r.randint(2,30); count=r.randint(4,46)
    groups, rem=divmod(box+singles,count)
    independent=[sum(1 for i in range(box+singles) if i%count==j) for j in range(count)]
    require(groups==min(independent) and sum(v>groups for v in independent)==rem,'distribution check failed')
    ending=(f'After giving every station {groups}, the {rem} remaining markers stay in the reserve drawer.'
            if rem else 'The even allocation uses every marker, so the reserve drawer stays empty.')
    return ({'opening_box':box,'new_box':singles,'stations':count,'per_station':groups,'leftover':rem},
            f'The exhibit crew wants identical kits at its {count} activity stations. It finds {box} markers in the first box '
            f'and {singles} more in a new box. The markers do not need to stay in their original boxes, so the crew pools all '
            f'{box+singles} before distributing anything. Giving a marker to each station takes {count} markers from the pool. '
            f'{ending} Filling one station with extras would break the requirement that the kits match.')


def window(r):
    opened=r.randint(11,77); closed=opened+r.randint(13,82); arrival=r.randint(0,145); length=r.randint(4,46)
    start=max(opened,arrival); finish=start+length; works=finish<=closed
    independent=[minute for minute in range(arrival,closed) if all(opened<=t<closed for t in range(minute,minute+length))]
    require(works==bool(independent) and (not works or min(independent)==start),'time interval check failed')
    reason=(f'That start leaves the room clear at minute {finish}, before or exactly at closing.' if works
            else f'That start would occupy the room until minute {finish}, so the reservation cannot fit in this window.')
    return ({'opening':opened,'closing':closed,'arrival':arrival,'duration':length,'starts':start,'finishes':finish,'fits':works},
            f'A crew can use a rehearsal room from minute {opened} until minute {closed} on an event clock. '
            f'The crew reaches the building at minute {arrival} and needs {length} consecutive minutes in the room. '
            f'The earliest possible start is minute {start}, because starting requires both an open room and the crew present. '
            f'{reason} The closing minute is a deadline for leaving, not a minute that can be used for rehearsal.')


def transfer(r):
    supply=r.randint(7,54); initial=r.randint(0,29); capacity=initial+r.randint(2,42); request=r.randint(3,52)
    sent=min(supply,capacity-initial,request); left=supply-sent; received=initial+sent
    a,b,n=supply,initial,0
    while a>0 and b<capacity and n<request:
        a-=1; b+=1; n+=1
    require((left,received,sent)==(a,b,n),'stock simulator mismatch')
    reason=(', '.join(k for k, v in [('the request limit',request),('available stock',supply),
                                     ('free space',capacity-initial)] if v==sent))
    return ({'supply':supply,'initial':initial,'capacity':capacity,'request':request,'sent':sent,'left':left,'received':received},
            f'A supply shelf holds {supply} blank notebooks. A cart can hold {capacity} in total and already carries '
            f'{initial}. The coordinator asks to move at most {request} notebooks. The cart therefore has room for '
            f'{capacity-initial} more, and the transfer is limited by {reason}. The crew moves {sent}; '
            f'{left} stay on the shelf and {received} ride on the cart, including those already there. '
            'The transfer moves inventory between locations without changing the combined stock.')


def choice(r):
    costs=[r.randint(3,64) for _ in range(3)]; budget=r.randint(6,116)
    ordered=sorted(costs); total=0; bought=0
    for c in ordered:
        if total+c>budget:
            break
        total+=c; bought+=1
    feasible=[(sum(mask),sum(c for c,b in zip(costs,mask) if b)) for mask in product((0,1),repeat=3)
              if sum(c for c,b in zip(costs,mask) if b)<=budget]
    count=max(n for n,_ in feasible); lowest=min(price for n,price in feasible if n==count)
    require((bought,total)==(count,lowest),'subset enumeration mismatch')
    return ({'costs':costs,'budget':budget,'bought':bought,'spent':total},
            f'The caretakers have a budget of {budget} credits for three optional spare parts priced at '
            f'{costs[0]}, {costs[1]}, and {costs[2]} credits. They value each part equally and want as many distinct parts '
            'as they can afford, spending as little as possible among choices with that many parts. '
            f'The lowest prices in ascending order are {ordered[0]}, {ordered[1]}, and {ordered[2]}. '
            f'The least expensive selection of the largest affordable size contains {bought} parts and costs {total} credits. '
            f'It leaves {budget-total} credits. No part can be bought twice.')


FAMILIES={'equal-distribution':stock,'consecutive-time-window':window,'limited-inventory-transfer':transfer,'affordable-subset':choice}


def generate(root):
    folder=root/'workbench'; folder.mkdir(parents=True)
    dest=folder/'documents.txt'; audit=folder/'checks.jsonl'; seen=set(); counts=Counter()
    with dest.open('w') as text, audit.open('w') as checked:
        for family, make in FAMILIES.items():
            r=random.Random(f'{VERSION}:{family}')
            for _ in range(PER_FAMILY*20):
                state,prose=make(r)
                if prose in seen:
                    continue
                seen.add(prose); counts[family]+=1
                text.write(prose+'\n'); checked.write(json.dumps({'family':family,'state':state},sort_keys=True)+'\n')
                if counts[family]==PER_FAMILY:
                    break
            require(counts[family]==PER_FAMILY,'not enough independently checked unique surface forms')
    dump(root/'candidate.json',{'schema':'ethiel.grounded-workbench-tranche.v1','status':'candidate-not-approved',
        'recipe_sha256':digest(DEFAULT),'generator_sha256':digest(Path(__file__)),
        'generator':VERSION,'families':dict(counts),'files':[fact(dest,root),fact(audit,root)],
        'limit':'Four structural families only; numerical variants do not satisfy the diversity cap or 30M target floor.'})
    print(f'Generated {len(seen)} checked candidate scenarios from {len(FAMILIES)} structural families.')


def save(root):
    from native_cpu_run_store import publish
    from native_cpu_store import PREFIX, REPO, revision, writer
    run=os.environ.get('GITHUB_RUN_ID','')
    require(os.getenv('GITHUB_REPOSITORY')=='nexuss0781/Ethiel' and re.fullmatch('[1-9][0-9]*',run),'verified repository run required')
    path=root/'candidate.json'; d=read(path)
    require(d['schema']=='ethiel.grounded-workbench-tranche.v1' and d['status']=='candidate-not-approved' and
            d['recipe_sha256']==digest(DEFAULT) and d['generator_sha256']==digest(Path(__file__)) and
            d['families']==dict.fromkeys(FAMILIES,PER_FAMILY),'wrong Workbench tranche')
    files={e['path']:artifact(root,e) for e in d['files']}
    require(set(files)=={'workbench/documents.txt','workbench/checks.jsonl'},'wrong Workbench artifacts')
    api,token=writer(); head=revision(api.model_info(REPO,token=token).sha)
    rev=publish(api,token,f'{PREFIX}/candidate-tranches/gh-{run}/workbench',head,{**files,'candidate.json':path})
    print(f'Private Workbench quarantine readback verified at {rev}.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=('generate','publish')); p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    try:
        (generate if a.mode=='generate' else save)(a.root)
    except Exception as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        raise SystemExit(f'Workbench stopped: {type(e).__name__}'+(f' (HTTP {status})' if status else '')) from None
