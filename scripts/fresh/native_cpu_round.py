#!/usr/bin/env python3
"""Offline initialization, native training, and verified assembly for an exact pass."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from campaign import ROOT, digest, dump, read, require
from native_cpu import DEFAULT, FIXTURES, compile_plan, native_info

RUNTIME=ROOT/'configs/ethiel-grounded-135m-native-runtime.json'
CKPT='checkpoint.ethckpt'
TOK='tokenizer.ethtok'
STATE='state.json'


def file_fact(path):
    return {'bytes':path.stat().st_size,'sha256':digest(path)}


def tokens(line, prefix):
    return dict(x.split('=',1) for x in line.strip().split() if '=' in x) if line.startswith(prefix) else None


def capacity(c, b, d):
    require(d['schema']=='ethiel.grounded-native-capacity.v1' and d['status']=='approved' and
            d['repository']=='nexuss0781/Ethiel' and d['runner']=='ubuntu-24.04' and
            d['binding']==b and d['github_usage_confirmed'] is True and isinstance(d['approval_reference'],str) and
            bool(d['approval_reference'].strip()),'capacity approval is missing or does not apply to this pass')
    for key in ('runner_hours','private_storage_bytes','actions_artifact_storage_bytes','round_queue_slots'):
        require(type(d[key]) is int and d[key]>=c.runtime['minimum_'+key],f'insufficient approved {key}')


class Pass:
    def __init__(self, recipe=DEFAULT):
        self.cfg=read(recipe)
        self.p=compile_plan(self.cfg, fixture=self.cfg['schema']==FIXTURES)
        self.recipe_sha=digest(recipe)
        self.runtime=read(RUNTIME)
        self.runtime_sha=digest(RUNTIME)
        self.model=self.cfg['model']
        self.owners=self.p['owner_matrix']

    def config(self,n):
        settings={k:self.model[k] for k in ('context','dim','layers','heads','kv_heads','hidden','theta','eps','init_std')}
        settings.update(steps=max(1,n),seed=self.p['seed'],batch=self.runtime['batch'],warmup=self.runtime['warmup_per_round'],
                        lr=self.runtime['learning_rate'],min_lr=self.runtime['learning_rate'])
        return ''.join(f'{k}={v}\n' for k,v in settings.items())

    def counts(self,rnd):
        require(type(rnd) is int and 0<=rnd<=len(self.p['rounds']),'invalid checkpoint round')
        if rnd==0:
            return (0,0,0)
        w=self.p['rounds'][rnd-1]
        return w['owner_records'],w['targets'],w['cumulative_targets']

    def check_state(self, state, binding,rnd):
        n,t,total=self.counts(rnd)
        status='random-init' if not rnd else ('complete-unqualified' if rnd==len(self.p['rounds']) else 'continuation')
        require(state['schema']=='ethiel.grounded-native-state.v1' and state['binding']==binding and
                state['round']==rnd and state['targets']==t and state['cumulative_targets']==total and state['status']==status and
                state['updates']==n*len(self.owners) and
                (state['parent_sha256'] is None if not rnd else re.fullmatch('[a-f0-9]{64}',state['parent_sha256'])), 'invalid pass state or stale parent')

    def state(self,rnd,binding,ckpt,parent):
        n,t,total=self.counts(rnd)
        return {'schema':'ethiel.grounded-native-state.v1','binding':binding,'round':rnd,'targets':t,'cumulative_targets':total,
                'status':'random-init' if not rnd else ('complete-unqualified' if rnd==len(self.p['rounds']) else 'continuation'),
                'updates':n*len(self.owners),'parent_sha256':parent,'checkpoint':file_fact(ckpt)}

    def identity(self, inputs):
        b=read(inputs/'binding.json')
        require(b['recipe_sha256']==self.recipe_sha and b['runtime_sha256']==self.runtime_sha and
                b['tokenizer']==file_fact(inputs/TOK),'wrong local pass binding')
        return b

    def check_model(self,a,path,step):
        m=self.native(a,'inspect','--checkpoint',path,prefix='phase=')
        require(m['phase']=='pretrain' and int(m['step'])==step and int(m['optimizer'])==0 and int(m['experts'])==1 and
                all(int(m[k])==self.model[k] for k in ('parameters','context','vocab','dim','hidden','layers','heads','kv_heads')) and
                all(math.isclose(float(m[k]),self.model[k],rel_tol=1e-5) for k in ('theta','eps','init_std')), 'wrong model geometry or checkpoint step')

    def command(self,a,cmd,*rest):
        return [str(a.binary),cmd,'--tokenizer',str(a.inputs/TOK),'--threads',str(self.cfg['training']['threads_per_owner']),*map(str,rest)]

    def native(self,a,cmd,*rest,prefix=None):
        out=subprocess.check_output(self.command(a,cmd,*rest),text=True)
        if prefix:
            [meta]=[item for line in out.splitlines() if (item:=tokens(line,prefix))]
            return meta

    def init(self,a):
        binding=self.identity(a.inputs)
        cfg=a.out/'init.conf'; cfg.write_text(self.config(1))
        ckpt=a.out/CKPT
        self.native(a,'init','--config',cfg,'--out',ckpt)
        self.check_model(a,ckpt,0)
        dump(a.out/STATE,self.state(0,binding,ckpt,None))

    def parent(self,a):
        binding=self.identity(a.inputs)
        require(1<=a.round<=len(self.p['rounds']),'invalid active round')
        state=read(a.inputs/STATE)
        self.check_state(state,binding,a.round-1)
        require(file_fact(a.inputs/CKPT)==state['checkpoint'],'wrong parent checkpoint bytes')
        return binding,state['checkpoint']['sha256']

    def partition(self,a,part,owner,identity,n):
        meta=self.native(a,'partition-info','--checkpoint',part,prefix='phase=')
        expected={'phase':'pretrain','part':str(owner),'parts':str(len(self.owners)),'dataset':identity,'optimizer':'0',
                  'round':str(a.round),'step':str(n)}
        require(all(meta[k]==v for k,v in expected.items()),'invalid native partition')
        return meta

    def train(self,a):
        b,parent=self.parent(a)
        require(a.owner in self.owners and re.fullmatch(r'age1[023456789acdefghjklmnpqrstuvwxyz]{58}',a.recipient),'invalid owner or custody recipient')
        n,_,_=self.counts(a.round)
        raw=a.inputs/'owner.u16'
        require(raw.stat().st_size==2*(self.p['width']+1)*n,'wrong packed owner size')
        with TemporaryDirectory(dir=a.out) as scratch:
            tmp=Path(scratch); data=tmp/'train.ethdata'; part=tmp/'result.ethpart'
            self.native(a,'import-packed','--input',raw,'--out',data,'--targets-per-row',self.p['width'],'--context',self.p['context'])
            info=native_info(a.binary,a.inputs/TOK,data)
            require(info['phase']=='pretrain' and int(info['records'])==n and int(info['targets'])==n*self.p['width'],'wrong owner targets')
            cfg=tmp/'round.conf'; cfg.write_text(self.config(n))
            trace=[]
            with subprocess.Popen(self.command(a,'pretrain','--data',data,'--config',cfg,'--out',part,'--from',a.inputs/CKPT,
                    '--parts',len(self.owners),'--part',a.owner,'--round',a.round,'--save-every',0), stdout=subprocess.PIPE,text=True) as proc:
                for line in proc.stdout:
                    row=tokens(line,'train step=')
                    if row:
                        trace.append(row)
                require(proc.wait()==0,'native optimizer failed')
            require(len(trace)==n and all(int(x['step'])==i and int(x['targets'])==self.p['width'] and
                    all(math.isfinite(float(x[k])) and float(x[k])>0 for k in ('lr','nll','grad_norm'))
                    for i,x in enumerate(trace,1)), 'wrong native update accounting')
            meta=self.partition(a,part,a.owner,info['identity'],n)
            encrypted=a.out/'partition.age'
            subprocess.run(['age','--encrypt','--recipient',a.recipient,'--output',encrypted,part],check=True)
            dump(a.out/'receipt.json',{'binding':b,'run_id':a.run_id,'round':a.round,'owner':a.owner,'updates':n,
                 'targets':n*self.p['width'],'parent_sha256':parent,'dataset':info['identity'],
                 'ciphertext':file_fact(encrypted),'partition':file_fact(part),'native':meta})

    def assemble(self,a):
        b,parent=self.parent(a)
        require({x.name for x in a.results.iterdir()}=={f'owner-{i:02}' for i in self.owners},'incomplete owner wave')
        n,t,_=self.counts(a.round)
        with TemporaryDirectory(dir=a.out) as scratch:
            tmp=Path(scratch); parts=[]; total=0
            for i in self.owners:
                path=a.results/f'owner-{i:02}'; encrypted=path/'partition.age'; rc=read(path/'receipt.json')
                expected={'binding':b,'run_id':a.run_id,'round':a.round,'owner':i,'updates':n,
                          'targets':n*self.p['width'],'parent_sha256':parent}
                require(all(rc[k]==v for k,v in expected.items()) and rc['ciphertext']==file_fact(encrypted),'bad owner receipt')
                part=tmp/f'{i:02}.ethpart'
                subprocess.run(['age','--decrypt','--identity',a.key,'--output',part,encrypted],check=True)
                require(file_fact(part)==rc['partition'] and self.partition(a,part,i,rc['dataset'],n)==rc['native'],'bad owner partition')
                parts.append(str(part.resolve())); total+=rc['targets']
            require(len(parts)==len(self.owners) and total==t,'incomplete verified targets')
            manifest=tmp/'partitions.txt'; manifest.write_text('\n'.join(parts)+'\n')
            ckpt=a.out/CKPT
            self.native(a,'assemble','--manifest',manifest,'--out',ckpt,'--base',a.inputs/CKPT,'--phase','pretrain',
                        '--parts',len(self.owners),'--round',a.round,'--step',n)
            self.check_model(a,ckpt,n)
            with ckpt.open('rb') as cur,(a.inputs/CKPT).open('rb') as base:
                cur.seek(-8,2); base.seek(-8,2)
                require(cur.read(8)!=base.read(8),'assembled weight payload did not change')
            dump(a.out/STATE,self.state(a.round,b,ckpt,parent))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('init','train','assemble')); p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--binary',type=Path,default=ROOT/'build/ethiel')
    p.add_argument('--round',type=int); p.add_argument('--owner',type=int); p.add_argument('--run-id'); p.add_argument('--recipient')
    p.add_argument('--results',type=Path); p.add_argument('--key',type=Path)
    a=p.parse_args()
    require(not any(os.getenv(k) for k in ('HF_TOKEN','GH_TOKEN','GITHUB_TOKEN')),'custody token not allowed in native runtime')
    a.out.mkdir()
    getattr(Pass(),a.mode)(a)


if __name__=='__main__':
    main()
