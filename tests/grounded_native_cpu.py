#!/usr/bin/env python3
"""Native 3B plan and data-only preparation: quota balance, no replay, byte readback."""
from collections import Counter
import copy
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/fresh'))
from campaign import AUDITS,digest,dump,fact,lock_corpus,pack_bucket,read,read_lock
from native_cpu import DEFAULT,FIXTURES,compile_plan,corpus_cfg,materialize,native_info,rows_for,verify


def test_plan(cfg):
    p=compile_plan(cfg)
    assert len(p['rounds'])==1172 and p['owner_jobs']==23440 and len(p['prepare_matrix'])==6
    assert p['rounds'][-1]['owner_records']==448 and p['rounds'][-1]['targets']==2_240_000
    counts=Counter(); jobs=0
    for w in p['rounds']:
        assert w['parent_round']==w['round']-1
        for owner in p['owner_matrix']:
            windows,lo,hi=rows_for(p,w['round'],owner)
            assert hi-lo==w['owner_records'] and sum(b-a for a,b in windows.values())==hi-lo
            for k,(a,b) in windows.items():
                assert a==counts[k] and b>a # all six sources in every production owner window
                counts[k]=b
            jobs+=1
    assert jobs==23440 and sum(counts.values())*p['width']==3_000_000_000
    for k,share in p['shares'].items():
        assert counts[k]*p['width']==p['total_targets']*share//100


def test_materialize(cfg,tmp):
    binary=ROOT/'build/ethiel'; data=tmp/'approved'; data.mkdir(); out=tmp/'prepared'
    c=copy.deepcopy(cfg); c['schema']=FIXTURES; c['model']['vocab']=263
    c['training'].update(target_tokens=800,targets_per_record=4,owners=2,records_per_owner_round=40)
    for s in c['sources']:
        s['unique_floor']=800*s['share']//100
    p=compile_plan(c,fixture=True); assert len(p['rounds'])==3
    native=corpus_cfg(c); recipe=tmp/'recipe.json'; dump(recipe,c); recipe_sha=digest(recipe)
    seed=data/'fit.txt'; seed.write_text('data-only synthetic fixture\n'); tok=data/'tokenizer.ethtok'
    subprocess.run([binary,'tokenizer','--input',seed,'--out',tok,'--vocab','263'],check=True)
    held=data/'held.txt'; held.write_text('independent heldout fixture\n'); v=data/'held.ethdata'
    subprocess.run([binary,'prepare','--phase','pretrain','--input',held,'--out',v,'--tokenizer',tok,'--context','4'],check=True)
    info=native_info(binary,tok,v)
    audits={}
    for label in AUDITS:
        f=data/f'{label}.txt'; f.write_text(f'software fixture only {label}\n'); audits[label]=fact(f,data)
    sources={}
    for i,s in enumerate(c['sources']):
        f=data/f'{s["id"]}.txt'; f.write_text(chr(97+i)*(s['unique_floor']-1)+'\n'); sources[s['id']]=[fact(f,data)]
    dump(data/'intake.json',{'schema':'ethiel.grounded-intake.v1','status':'approved','recipe_sha256':recipe_sha,
        'tokenizer':fact(tok,data),'validation':{**fact(v,data),'records':int(info['records']),'targets':int(info['targets'])},
        'audits':audits,'sources':sources})
    for s in sources:
        pack_bucket(data,native,recipe_sha,s,binary)
    lock=lock_corpus(data,native,recipe_sha); sha=digest(data/'corpus.lock.json')
    assert read_lock(data,native,recipe_sha,sha,True)==lock
    materialize(data,out,p,lock,sha,binary,2,2,[1]) # out-of-order preparation is safe
    materialize(data,out,p,lock,sha,binary,1,3,[0,1])
    assert verify(out,p,sha)['targets']==800
    damaged=out/'round-0002'/'train-01.ethdata'
    damaged.write_bytes(damaged.read_bytes()[:-1]+b'x')
    try:
        verify(out,p,sha)
        raise AssertionError('same-size corruption accepted')
    except ValueError as e:
        assert 'digest drift' in str(e)
    truncated=tmp/'truncated.u16'; truncated.write_bytes(b'\x01\x00\x07')
    bad=tmp/'bad.ethdata'
    got=subprocess.run([binary,'import-packed','--tokenizer',tok,'--input',truncated,'--out',bad,'--targets-per-row','4'],capture_output=True)
    assert got.returncode!=0 and b'truncated packed record' in got.stderr and not bad.exists()


if __name__=='__main__':
    cfg=read(DEFAULT); test_plan(cfg)
    with tempfile.TemporaryDirectory() as d:
        test_materialize(cfg,Path(d))
    print('Verified all 1,172 rounds and native data-only packing, balance and tamper checks.')
