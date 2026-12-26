#!/usr/bin/env python3
"""Exercise exact planning, native packing, full digest locks and optional CPU DDP."""
import argparse
from collections import Counter
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/fresh'))
from campaign import AUDITS, DEFAULT, digest, dump, fact, locate, lock_corpus, pack_bucket, plan, read, read_lock


def verify_plan():
    cfg=read(DEFAULT); p=plan(cfg); cycle=p['cycle']; t=cfg['training']
    assert p['total_steps']==1_250_000 and p['total_rows']==500_000_000
    assert len(p['rounds'])==100 and len(p['rank_matrix'])==8
    assert all(x['rows_per_update']==50 for x in p['rank_matrix'])
    shares={s['id']:s['share'] for s in cfg['sources']}
    assert Counter(s for s,_ in cycle)==Counter(shares)
    assert sum(w['targets'] for w in p['rounds'])==10**12
    for i,w in enumerate(p['rounds']):
        assert w['round']==i+1 and w['requires_round']==i and w['end_row']-w['start_row']==5_000_000
        if i:
            prev=p['rounds'][i-1]
            assert prev['end_row']==w['start_row'] and prev['end_step']==w['start_step']
            assert all(prev['sources'][k]['end']==w['sources'][k]['start'] for k in shares)
    starts={k:[0,2] for k in shares}; totals={k:3 for k in shares}
    for row in range(200):
        name,i,local=locate(cycle,shares,starts,totals,row)
        assert starts[name][i]+local==(row//100*shares[name]+cycle[row%100][1])%3


def fixture(tmp, with_ddp):
    exe=ROOT/'build/ethiel'
    data=tmp/'data'; data.mkdir(); run=tmp/'run'; run.mkdir()
    source=data/'train-tokenizer.txt'; source.write_text('training-only fixture\n')
    tok=data/'tokenizer.ethtok'
    subprocess.run([exe,'tokenizer','--input',source,'--out',tok,'--vocab','263'],check=True)
    holdout=data/'validation.txt'; holdout.write_text('held out one\nheld out two\n')
    val=data/'validation.ethdata'
    subprocess.run([exe,'prepare','--phase','pretrain','--input',holdout,'--out',val,'--tokenizer',tok,'--context','4'],check=True)
    info=dict(v.split('=',1) for v in subprocess.check_output([exe,'dataset-info','--data',val,'--tokenizer',tok],text=True).split())
    cfg=read(DEFAULT)
    cfg['model'].update(vocab=263, layers=1,dim=8,heads=2,kv_heads=1,hidden=16,parameters=263*8+8+16+2*8*(8+4)+3*8*16)
    cfg['training'].update(targets=800,targets_per_row=4,rounds=2,rows_per_step=10,ranks=2,micro_rows=1,save_every_steps=3,warmup_steps=2)
    items={}
    for i,s in enumerate(cfg['sources']):
        n=s['share']*2
        s['unique_floor']=n*4
        f=data/f'{s["id"]}.txt'
        f.write_text(chr(97+i)*(n*4-1)+'\n')
        items[s['id']]=[fact(f,data)]
    recipe=tmp/'recipe.json'; dump(recipe,cfg)
    audit={}
    for key in AUDITS:
        f=data/f'{key}.txt'; f.write_text(f'synthetic software fixture: {key}\n'); audit[key]=fact(f,data)
    dump(data/'intake.json',{'schema':'ethiel.grounded-intake.v1','status':'approved','recipe_sha256':digest(recipe),
        'tokenizer':fact(tok,data),'validation':{**fact(val,data),'records':int(info['records']),'targets':int(info['targets'])},
        'audits':audit,'sources':items})
    for ident in items:
        pack_bucket(data,cfg,digest(recipe),ident,exe)
        pack_bucket(data,cfg,digest(recipe),ident,exe)  # verify rather than rewrite a completed shard
        packed=(data/'packed'/ident/'000000.u16').read_bytes()
        values=struct.unpack('<'+'H'*(len(packed)//2),packed)
        assert values[0]==1 and values[-1]==2
        assert all(values[i-1]==values[i] for i in range(5,len(values),5))
    frozen=lock_corpus(data,cfg,digest(recipe))
    lock_sha=digest(data/'corpus.lock.json')
    assert read_lock(data,cfg,digest(recipe),lock_sha,True)==frozen
    bad=data/'packed'/'practical'/'000000.u16'; original=bad.read_bytes()
    bad.write_bytes(original[:-1]+bytes([original[-1]^1]))
    try:
        read_lock(data,cfg,digest(recipe),lock_sha,True)
        raise AssertionError('same-length corruption accepted')
    except ValueError as e:
        assert 'digest drift' in str(e)
    finally:
        bad.write_bytes(original)
    if not with_ddp:
        return
    dump(run/'launch.json',{'recipe_sha256':digest(recipe),'lock_sha256':lock_sha,'code_revision':'synthetic-fixture'})
    env={**os.environ,'OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
    job=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc-per-node=2','--',str(ROOT/'scripts/fresh/train.py'),
         '--device','cpu','--root',str(data),'--run',str(run),'--recipe',str(recipe),'--lock-sha256',lock_sha]
    for r in (1,1,2):
        subprocess.run([*job,'--round',str(r)],check=True,env=env,timeout=150)
    subprocess.run([sys.executable,ROOT/'scripts/fresh/submit.py','finalize','--recipe',recipe,'--root',data,'--run',run,
                    '--lock-sha256',lock_sha,'--binary',exe,'--threads','1'],check=True,env=env)
    assert read(run/'complete.json')['targets']==800
    import torch
    from safetensors.torch import load_file
    from train import Ethiel
    model=Ethiel(cfg['model']); model.load_state_dict(load_file(run/'model.safetensors'))
    full=[7+b for b in b'abc def']
    with torch.no_grad():
        logits=model(torch.tensor([full[:-1]]))[0]
        expected=-torch.nn.functional.cross_entropy(logits[2:],torch.tensor(full[3:]),reduction='sum').item()
    result=subprocess.check_output([exe,'base-bench','--tokenizer',tok,'--checkpoint',run/'model.safetensors','--threads','1'],
        input='S\t616263\t61626320646566\n',text=True).splitlines()
    assert result[1].startswith('score ') and abs(float(result[1].split()[1])-expected)<1e-4, (result,expected)


if __name__=='__main__':
    opts=argparse.ArgumentParser(); opts.add_argument('--ddp',action='store_true')
    verify_plan()
    with tempfile.TemporaryDirectory() as d:
        fixture(Path(d),opts.parse_args().ddp)
    print('Grounded campaign tests passed.')
