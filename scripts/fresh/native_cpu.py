#!/usr/bin/env python3
"""Prepare exact native ETHDATA1 round shards for the 3B CPU-only corpus. Never trains."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from campaign import ROOT, artifact, digest, dump, fact, intake, lock_corpus, pack_bucket, read, read_lock, require

DEFAULT = ROOT/'configs/ethiel-grounded-135m-native-cpu.json'
FIXTURES = 'ethiel.grounded-native-cpu.fixture.v1'


def compile_plan(cfg, fixture=False):
    t=cfg['training']; sources=cfg['sources']; owners=t['owners']; width=t['targets_per_record']; cap=t['records_per_owner_round']
    require(cfg['schema']==(FIXTURES if fixture else 'ethiel.grounded-native-cpu.v1') and
            cfg['comparator']['training_use'] is False and t['initialization']=='random' and
            t['backend']=='native-cpp-tensor-owner', 'not a fresh native CPU recipe')
    if not fixture:
        require((t['target_tokens'],owners,width,cap,t['data_context'],t['threads_per_owner'])==(3_000_000_000,20,250,512,256,2) and
                cfg['model']['parameters']==134515008 and cfg['model']['vocab']==49152, 'production CPU recipe drift')
    require(2<=owners<=20 and 0<width<=t['data_context']<=256 and 0<cap<=512 and
            t['target_tokens']>0 and t['target_tokens']%(100*width)==0 and
            t['target_tokens']%(owners*width)==0, 'invalid exact-pass geometry')
    shares={s['id']:s['share'] for s in sources}
    require(len(shares)==len(sources) and sum(shares.values())==100 and all(type(x) is int and x>0 for x in shares.values()) and
            all(s['max_exposures']==1 and s['unique_floor']==t['target_tokens']*s['share']//100 for s in sources), 'invalid no-replay source shares')
    cycle=[]
    used=Counter()
    for i in range(100):
        k=max(shares,key=lambda k:((i+1)*shares[k]-100*used[k],k))
        cycle.append(k); used[k]+=1
    require(used==Counter(shares),'source cycle drift')
    per_owner=t['target_tokens']//(owners*width)
    rounds=[]
    for off in range(0,per_owner,cap):
        n=min(cap,per_owner-off); i=len(rounds)+1
        rounds.append({'round':i,'parent_round':i-1,'owner_records':n,'start_row':off*owners,'targets':n*owners*width,
                       'cumulative_targets':(off+n)*owners*width})
    return {'schema':'ethiel.grounded-native-plan.v1','prepare_matrix':list(shares),'owner_matrix':list(range(owners)),
            'width':width,'context':t['data_context'],'seed':t['seed'],'cycle':cycle,'shares':shares,
            'rounds':rounds,'total_targets':t['target_tokens'],'owner_jobs':len(rounds)*owners}


def start_count(p, source, ordinal):
    return (ordinal//100)*p['shares'][source]+p['cycle'][:ordinal%100].count(source)


def rows_for(p, rnd, owner):
    require(1<=rnd<=len(p['rounds']) and owner in p['owner_matrix'],'invalid round/owner')
    w=p['rounds'][rnd-1]
    lo=w['start_row']+owner*w['owner_records']
    hi=lo+w['owner_records']
    return {s:(start_count(p,s,lo),start_count(p,s,hi)) for s in p['shares']},lo,hi


def corpus_cfg(cfg):
    # Shared intake/packer only: no accelerator trainer is imported or invoked.
    return {**cfg,'training':{'targets':cfg['training']['target_tokens'],'targets_per_row':cfg['training']['targets_per_record']}}


class Bucket:
    def __init__(self,root,entry,stride):
        self.root,self.shards,self.stride=root,entry['shards'],stride
        self.starts=[]
        off=0
        for shard in self.shards:
            self.starts.append(off); off+=shard['rows']
        self.limit=entry['consumed_rows']
        require(off>=self.limit,'short source bucket')

    def extract(self,start,end):
        require(0<=start<=end<=self.limit,'source cursor exceeded the no-replay quota')
        data=bytearray()
        while start<end:
            i=bisect_right(self.starts,start)-1
            ent=self.shards[i]; local=start-self.starts[i]
            n=min(end-start,ent['rows']-local)
            with artifact(self.root,ent,False).open('rb') as f:
                f.seek(local*self.stride)
                fragment=f.read(n*self.stride)
            require(len(fragment)==n*self.stride,'short packed shard read')
            data.extend(fragment); start+=n
        return data


def native_info(binary,tok,file):
    return dict(x.split('=',1) for x in subprocess.check_output([binary,'dataset-info','--tokenizer',tok,'--data',file],text=True).split())


def materialize(root,out,p,lock,lock_sha,binary,first,last,owners):
    require(not out.resolve().is_relative_to(root.resolve()),'round output must be separate from the immutable corpus')
    stride=2*(p['width']+1)
    tok=artifact(root,lock['tokenizer'])
    sources={k:Bucket(root,v,stride) for k,v in lock['sources'].items()}
    for rnd in range(first,last+1):
        for owner in owners:
            windows,lo,hi=rows_for(p,rnd,owner)
            d=out/f'round-{rnd:04}'
            d.mkdir(parents=True,exist_ok=True)
            data=d/f'train-{owner:02}.ethdata'; rec=d/f'owner-{owner:02}.json'
            expected={'round':rnd,'owner':owner,'rows':hi-lo,'targets':(hi-lo)*p['width'],
                      'sources':{s:list(x) for s,x in windows.items()},'lock_sha256':lock_sha}
            if rec.exists():
                old=read(rec)
                require(all(old.get(k)==v for k,v in expected.items()) and artifact(out,old['data'])==data.resolve(),
                        'stale or corrupt owner data receipt')
                continue
            chunks={s:sources[s].extract(*window) for s,window in windows.items()}
            cursor=Counter()
            with TemporaryDirectory(dir=d) as tmp:
                raw=Path(tmp)/'records.u16'
                with raw.open('wb') as f:
                    for row in range(lo,hi):
                        s=p['cycle'][row%100]; i=cursor[s]*stride
                        f.write(chunks[s][i:i+stride]); cursor[s]+=1
                require(all(cursor[s]==b-a for s,(a,b) in windows.items()),'source window drift')
                subprocess.run([binary,'import-packed','--tokenizer',tok,'--input',raw,'--out',data,
                                '--targets-per-row',str(p['width']),'--context',str(p['context'])],check=True)
            got=native_info(binary,tok,data)
            require(got['phase']=='pretrain' and (int(got['records']),int(got['targets']))==(hi-lo,expected['targets']), 'native round data readback failed')
            dump(rec,{**expected,'dataset':got['identity'],'data':fact(data,out)})


def verify(out,p,lock_sha):
    counts=Counter(); cumulative=0; receipts=set()
    for w in p['rounds']:
        rnd=w['round']; d=out/f'round-{rnd:04}'
        for owner in p['owner_matrix']:
            r=read(d/f'owner-{owner:02}.json')
            windows,lo,hi=rows_for(p,rnd,owner)
            require(r['lock_sha256']==lock_sha and r['round']==rnd and r['owner']==owner and r['rows']==hi-lo and
                    r['targets']==(hi-lo)*p['width'] and r['sources']=={s:list(x) for s,x in windows.items()},'incorrect or incomplete owner receipt')
            f=artifact(out,r['data'])
            require(f==(d/f'train-{owner:02}.ethdata').resolve() and f not in receipts, 'wrong or repeated owner data artifact')
            receipts.add(f)
            for s,(start,stop) in windows.items():
                require(counts[s]==start,'overlapping or skipped approved source records')
                counts[s]=stop
            cumulative+=r['targets']
        require(cumulative==w['cumulative_targets'],'round target total drift')
    require(cumulative==p['total_targets'] and all(counts[k]*p['width']==p['total_targets']*share//100
            for k,share in p['shares'].items()),'campaign totals differ from exact source quotas')
    return {'schema':'ethiel.grounded-native-data-ready.v1','corpus_lock_sha256':lock_sha,'rounds':len(p['rounds']),
            'owners':len(p['owner_matrix']),'files':len(receipts),'targets':cumulative,
            'source_targets':{s:n*p['width'] for s,n in counts.items()},'training_started':False}


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('plan','pack-source','lock-intake','materialize','verify'))
    a.add_argument('--recipe',type=Path,default=DEFAULT); a.add_argument('--root',type=Path); a.add_argument('--out',type=Path)
    a.add_argument('--source'); a.add_argument('--lock-sha256'); a.add_argument('--binary',type=Path,default=ROOT/'build/ethiel')
    a.add_argument('--first',type=int); a.add_argument('--last',type=int); a.add_argument('--owner',type=int)
    a=a.parse_args()
    try:
        cfg=read(a.recipe); p=compile_plan(cfg); sha=digest(a.recipe)
        if a.mode=='plan':
            result={**p,'recipe_sha256':sha,'corpus_status':'approved intake not asserted','training_started':False}
            if a.out: dump(a.out,result)
            else: print(json.dumps(result))
            return
        require(a.root is not None and a.root.is_dir(),'approved corpus directory is missing')
        root=a.root.resolve(); cc=corpus_cfg(cfg)
        if a.mode=='pack-source':
            pack_bucket(root,cc,sha,a.source,a.binary)
        elif a.mode=='lock-intake':
            data,_=intake(root,cc,sha)
            got=native_info(a.binary,artifact(root,data['tokenizer']),artifact(root,data['validation']))
            require(got['phase']=='pretrain' and all(int(got[k])==data['validation'][k] for k in ('records','targets')), 'held-out prose native readback failed')
            lock_corpus(root,cc,sha)
            print(digest(root/'corpus.lock.json'))
        else:
            require(a.out is not None and a.lock_sha256 is not None,'an output directory and exact corpus-lock hash are required')
            lock=read_lock(root,cc,sha,a.lock_sha256,verify=True)
            if a.mode=='materialize':
                require(a.first is not None and a.last is not None and 1<=a.first<=a.last<=len(p['rounds']), 'explicit nonempty round range required')
                materialize(root,a.out,p,lock,a.lock_sha256,a.binary,a.first,a.last,p['owner_matrix'] if a.owner is None else [a.owner])
            else:
                dump(a.out/'data-ready.json',verify(a.out,p,a.lock_sha256))
    except (ValueError,KeyError,TypeError,OSError,subprocess.CalledProcessError) as e:
        raise SystemExit(f'CPU corpus preparation blocked: {e}') from None


if __name__=='__main__':
    main()
