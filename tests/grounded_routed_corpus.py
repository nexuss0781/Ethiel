#!/usr/bin/env python3
"""Offline envelope, provenance, and routing checks."""
from collections import Counter
import gzip
from hashlib import sha256
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/fresh'))
from native_cpu_bulk_candidates import CATALOGS, routed_replacements, select
from native_cpu_practical_route import agency_url, archive_identity, eot_window, Fetch, row
from native_cpu_route_plan import config, followup
from campaign import read


def main():
    assert agency_url('http://consumer.ftc.gov/articles/credit')=='https://consumer.ftc.gov/articles/credit'
    assert not agency_url('https://consumer.ftc.gov.bad.test/articles/credit')
    assert not agency_url('https://consumer.ftc.gov/users/private')
    assert not agency_url('https://consumer.ftc.gov/articles/../bad')
    assert not agency_url('https://a@consumer.ftc.gov/articles/credit')
    f=Fetch(None,Counter(),[],{'download_mib':1})
    from native_cpu_frontier_rules import parsed
    assert f.hosts(parsed('https://ia600603.us.archive.org/0/items/example'),{'archive-mirror'})
    assert not f.hosts(parsed('https://ia600603.us.archive.org.bad.test'),{'archive-mirror'})
    item={'metadata':{'identifier':'test1','collection':['fedlink'],'mediatype':'texts','language':'eng',
          'creator':'United States. Bureau of Labor Statistics','rights':'Public domain'}}
    assert archive_identity(item,'test1','fedlink')
    for k,v in [('creator','Private publisher'),('rights','All rights reserved'),('access-restricted-item','true'),('language','fre')]:
        modified=deepcopy(item); modified['metadata'][k]=v
        assert archive_identity(modified,'test1','fedlink') is None
    assert archive_identity(item,'test1','different') is None
    text=('Before you start budgeting, write down the amount you have available for the week. You can compare the cost of each item. '
          'If you need to change the plan, choose a lower cost option and note the difference. A useful way to review the plan is to compare the expected and actual expense. ')*6
    doc=row('test1',text,'https://archive.org/details/test1','Budget guide','Public domain claim','https://archive.org/metadata/test1','US BLS')
    assert select('route-practical',doc)
    assert not select('route-practical',{**doc,'text':text+'All rights reserved.'})
    assert not select('route-practical',{**doc,'text':text+'HellaSwag.'})
    paths=[f'crawl-data/EOT-2024/segments/IA-000/wet/file-{i}.warc.wet.gz' for i in range(20)]
    encoded=gzip.compress(('\n'.join('https://eotarchive.s3.amazonaws.com/'+p for p in reversed(paths))+'\n').encode())
    assert eot_window(encoded,8,3)==sorted(paths,key=lambda p:sha256(p.encode()).digest())[8:11]
    try:
        eot_window(encoded,0,2,max_expanded=48)
    except ValueError as failure:
        assert 'envelope' in str(failure)
    else:
        raise AssertionError('oversized expanded manifest was accepted')
    assert routed_replacements()=={'manuals-upstream-kubernetes','practical-publisher-devolved',*(f'practical-eot-0{i}' for i in range(1,5))}
    sources,limits=config()
    prior=read(CATALOGS['applied'])['sources'].values()
    used={s['offset'] for s in prior if s.get('rule')=='applied-github'}
    queued={s['offset'] for s in sources.values() if s.get('rule')=='applied-github'}
    assert len(queued)==15 and not used&queued
    estimates={};counts={}
    for key,s in sources.items():
        if s['phase']!='pilot': continue
        estimates[key]={'estimated_candidate_targets':500000 if s['family'] in ('repository-issues','eot','archive-03') else 0}
        counts[key]={'input_bytes':100_000_000,'filter_seconds':50}
    example={'routed_stage':'pilot','approved_targets':0,'audit_run':'123',
             'schema':'ethiel.grounded-candidate-token-estimate.v1','routed_estimates':estimates,'routed_counts':counts,
             'buckets':{'practical':{'estimated_remaining':900_000_000},'manuals':{'estimated_remaining':0}}}
    keys=followup(sources,limits,example,'123'); assert keys and len(keys)==len(set(keys))<=limits['max_followup_jobs']
    assert all(sources[k]['family'] in ('repository-issues','eot') and sources[k]['phase']=='scale' for k in keys)
    example['buckets']['practical']['estimated_remaining']=0
    assert followup(sources,limits,example,'123')==[]
    print('Routed proof: publisher scope, item rights, unused GitHub shards, positive yield, and quota stop passed.')


if __name__=='__main__': main()
