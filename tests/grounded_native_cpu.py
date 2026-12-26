#!/usr/bin/env python3
"""Native 3B plan and data-only preparation: quota balance, no replay, byte readback."""
from collections import Counter
from contextlib import contextmanager
import copy
from types import SimpleNamespace
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/fresh'))
from campaign import AUDITS,digest,dump,fact,lock_corpus,pack_bucket,read,read_lock
from native_cpu_bundles import build_round, owner_bytes, seal_index
from native_cpu_intake import REVIEW_AUDITS, compile_intake, draft, validate as validate_review
from native_cpu_handoff import check_metadata, decrypt, encrypt
from native_cpu_round import CKPT, STATE, TOK, Pass, capacity, file_fact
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


def test_materialize(cfg,tmp, runtime=False):
    binary=ROOT/'build/ethiel'; data=tmp/'approved'; data.mkdir(); out=tmp/'prepared'
    c=copy.deepcopy(cfg); c['schema']=FIXTURES; c['model']['vocab']=263
    c['model'].update(context=16,dim=16,layers=1,heads=2,kv_heads=1,hidden=32,parameters=6560)
    c['training']['data_context']=16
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
    active=set(); downloaded=[]
    @contextmanager
    def get_one(entry):
        assert not active
        path=tmp/'ephemeral.raw'; active.add(path)
        path.write_bytes((data/entry['path']).read_bytes()); downloaded.append(entry['path'])
        try:
            yield path
        finally:
            active.remove(path); path.unlink()
    for s in sources:
        pack_bucket(data,native,recipe_sha,s,binary,input_window=get_one,native_env={'PATH':'/usr/bin:/bin'})
    assert len(downloaded)==6 and not active and not (tmp/'ephemeral.raw').exists()
    lock=lock_corpus(data,native,recipe_sha); sha=digest(data/'corpus.lock.json')
    assert read_lock(data,native,recipe_sha,sha,True)==lock
    materialize(data,out,p,lock,sha,binary,2,2,[1]) # out-of-order preparation is safe
    materialize(data,out,p,lock,sha,binary,1,3,[0,1])
    assert verify(out,p,sha)['targets']==800
    transport=tmp/'transport'
    entries=[build_round(data,transport,p,lock,r) for r in range(1,4)]
    assert len(read(seal_index(transport,p,sha,entries))['rounds'])==3
    for rnd,entry in enumerate(entries,1):
        for owner in p['owner_matrix']:
            raw=tmp/'slice.u16'; raw.write_bytes(owner_bytes(transport,p,rnd,owner,entry))
            dest=tmp/'slice.ethdata'; dest.unlink(missing_ok=True)
            subprocess.run([binary,'import-packed','--tokenizer',tok,'--input',raw,'--out',dest,
                            '--targets-per-row','4','--context','16'],check=True,stdout=subprocess.DEVNULL)
            assert digest(dest)==digest(out/f'round-{rnd:04}'/f'train-{owner:02}.ethdata')
    if runtime:
        test_runtime(recipe, tmp, transport, tok, entries, binary)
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


def rejects(fn, message):
    try:
        fn()
    except ValueError as e:
        assert message in str(e), str(e)
    else:
        raise AssertionError('invalid state accepted')


def test_intake(cfg,tmp):
    c=copy.deepcopy(cfg); c['model']['vocab']=280; c['training']['data_context']=16
    recipe=tmp/'recipe.json'; dump(recipe,c); sha=digest(recipe)
    checked=Path(__file__).resolve().parents[1]/'examples/grounded-native-3b-reviewed-inputs.draft.json'
    assert read(checked)==draft(cfg,digest(DEFAULT))
    d=draft(c,sha)
    rejects(lambda:validate_review(c,sha,d),'absent, draft, or not approved')
    d.update(status='approved',review_reference='synthetic software fixture only')
    def save(path, text):
        f=tmp/path; f.parent.mkdir(parents=True,exist_ok=True); f.write_text(text)
        return fact(f,tmp)
    for s in c['sources']:
        name=s['id']; shard=save(f'sources/{name}/sample.txt',f'{name} café training words and facts\n'*90)
        d['sources'][name]=[shard]; d['tokenizer_sample_from'][name]=[shard['path']]
    d['validation_raw']=save('holdout/prose.txt','Isolated fixture prose outside tokenizer fitting.\n')
    d['audits']={key:save(f'audit/{key}.txt',f'{key} synthetic fixture receipt\n') for key in REVIEW_AUDITS}
    bad=copy.deepcopy(d); bad['tokenizer_sample_from']['practical']=[d['validation_raw']['path']]
    rejects(lambda:validate_review(c,sha,bad),'train shards of its own bucket')
    bad=copy.deepcopy(d); bad['validation_raw']['sha256']=d['sources']['practical'][0]['sha256']
    rejects(lambda:validate_review(c,sha,bad),'duplicate, empty, or unhashed')
    seen=[]
    @contextmanager
    def take(entry):
        path=entry['path']; seen.append(path)
        if path.startswith('holdout/'):
            assert (tmp/'derived/tokenizer.ethtok').exists() and not (tmp/'derived/fit.txt').exists()
        yield tmp/path
    result=compile_intake(c,sha,d,tmp,ROOT/'build/ethiel',take,{'source_revision':'f'*40},sample_bytes=2048)
    assert seen==[d['sources'][s['id']][0]['path'] for s in c['sources']]+[d['validation_raw']['path']]
    assert result['sources']==d['sources'] and result['validation']['targets']>0
    assert read(tmp/result['audits']['tokenizer_training_split']['path'])['validation_read_only_after_fit']


def test_runtime(recipe,tmp,transport,tok,entries,binary):
    c=Pass(recipe)
    inputs=tmp/'inputs'; inputs.mkdir(); (inputs/TOK).write_bytes(tok.read_bytes())
    b={'recipe_sha256':c.recipe_sha,'runtime_sha256':c.runtime_sha,'tokenizer':file_fact(tok)}
    dump(inputs/'binding.json',b)
    caps={'schema':'ethiel.grounded-native-capacity.v1','status':'approved','repository':'nexuss0781/Ethiel',
          'runner':'ubuntu-24.04','binding':b,'github_usage_confirmed':True,'approval_reference':'software test only',
          **{key:c.runtime['minimum_'+key] for key in ('runner_hours','private_storage_bytes','actions_artifact_storage_bytes','round_queue_slots')}}
    rejects(lambda:capacity(c,b,{**caps,'round_queue_slots':19}),'insufficient approved')
    rejects(lambda:capacity(c,b,{**caps,'binding':{}}),'does not apply')
    capacity(c,b,caps)
    a=SimpleNamespace(inputs=inputs,out=tmp/'init',binary=binary)
    a.out.mkdir(); c.init(a)
    key=tmp/'age.key'; subprocess.run(['age-keygen','-o',key],check=True)
    a.recipient=subprocess.check_output(['age-keygen','-y',key],text=True).strip()
    a.key=key; a.run_id='test'
    sealed=tmp/'sealed'; opened=tmp/'opened'; opened.mkdir()
    encrypt(a.out,sealed,a.recipient)
    handoff={'id':'3','run_id':'9','checkpoint_sha256':digest(a.out/CKPT),'state_sha256':digest(a.out/STATE)}
    meta={'id':3,'workflow_run':{'id':9},'expired':False,'name':'checkpoint-handoff'}
    check_metadata(meta,handoff)
    rejects(lambda:check_metadata({**meta,'expired':True},handoff),'unavailable or expired')
    rejects(lambda:check_metadata({**meta,'workflow_run':{'id':10}},handoff),'unavailable or expired')
    rejects(lambda:decrypt(sealed,opened,key,{**handoff,'checkpoint_sha256':'0'*64}),'digest mismatch')
    rejects(lambda:decrypt(sealed,opened,key,{**handoff,'state_sha256':'0'*64}),'digest mismatch')
    assert not any(opened.iterdir())
    decrypt(sealed,opened,key,handoff)
    assert file_fact(opened/CKPT)==file_fact(a.out/CKPT) and file_fact(opened/STATE)==file_fact(a.out/STATE)
    parent=a.out
    for rnd,entry in enumerate(entries,1):
        a.round=rnd
        for name in (CKPT,STATE):
            (inputs/name).write_bytes((parent/name).read_bytes())
        rejects(lambda:c.check_state(read(inputs/STATE),b,rnd),'stale parent')
        a.results=tmp/f'results-{rnd}'; a.results.mkdir()
        for owner in c.owners:
            a.owner=owner; a.out=a.results/f'owner-{owner:02}'; a.out.mkdir()
            (inputs/'owner.u16').write_bytes(owner_bytes(transport,c.p,rnd,owner,entry))
            c.train(a)
        rc=a.out/'receipt.json'; original=read(rc)
        dump(rc,{**original,'targets':original['targets']-1})
        a.out=tmp/f'assemble-{rnd}'; a.out.mkdir()
        rejects(lambda:c.assemble(a),'bad owner receipt')
        dump(rc,original); c.assemble(a)
        c.check_state(read(a.out/STATE),b,rnd)
        parent=a.out
    assert read(parent/STATE)['status']=='complete-unqualified' and read(parent/STATE)['cumulative_targets']==800


if __name__=='__main__':
    cfg=read(DEFAULT); test_plan(cfg)
    with tempfile.TemporaryDirectory() as d:
        test_materialize(cfg,Path(d),runtime='--runtime' in sys.argv)
    with tempfile.TemporaryDirectory() as d:
        test_intake(cfg,Path(d))
    print('Verified all 1,172 rounds and reviewed-intake compilation, packing, balance and tamper checks.')
