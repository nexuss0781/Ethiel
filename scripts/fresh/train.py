#!/usr/bin/env python3
"""Full-model synchronized DDP trainer for immutable Grounded English rounds."""
from argparse import ArgumentParser
import contextlib
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from campaign import DEFAULT, artifact, digest, dump, locate, plan, read, read_lock, require


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.qh, self.kh = c['heads'], c['kv_heads']
        self.d = c['dim']//self.qh
        self.q = nn.Linear(c['dim'], self.qh*self.d, bias=False)
        self.k = nn.Linear(c['dim'], self.kh*self.d, bias=False)
        self.v = nn.Linear(c['dim'], self.kh*self.d, bias=False)
        self.out = nn.Linear(c['dim'], c['dim'], bias=False)

    def forward(self, x, cos, sin):
        b, n, _ = x.shape
        def rope(x, h):
            x = x.reshape(b,n,h,self.d//2,2).transpose(1,2)
            u,v = x.unbind(-1)
            c,s = cos.to(u.dtype),sin.to(u.dtype)
            return torch.stack((u*c-v*s,u*s+v*c), dim=-1).flatten(-2)
        q,k = rope(self.q(x),self.qh),rope(self.k(x),self.kh)
        v = self.v(x).reshape(b,n,self.kh,self.d).transpose(1,2)
        if self.qh != self.kh:
            k = k.repeat_interleave(self.qh//self.kh,dim=1)
            v = v.repeat_interleave(self.qh//self.kh,dim=1)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return self.out(y.transpose(1,2).reshape(b,n,self.qh*self.d))


class FFN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate = nn.Linear(c['dim'],c['hidden'],bias=False)
        self.up = nn.Linear(c['dim'],c['hidden'],bias=False)
        self.down = nn.Linear(c['hidden'],c['dim'],bias=False)

    def forward(self,x):
        return self.down(F.silu(self.gate(x))*self.up(x))


class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.attention_norm = nn.RMSNorm(c['dim'],eps=c['eps'])
        self.attention = Attention(c)
        self.ffn_norm = nn.RMSNorm(c['dim'],eps=c['eps'])
        self.ffn = FFN(c)

    def forward(self,x,cos,sin):
        x = x + self.attention(self.attention_norm(x),cos,sin)
        return x + self.ffn(self.ffn_norm(x))


class Ethiel(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.token_embedding = nn.Embedding(c['vocab'],c['dim'])
        self.blocks = nn.ModuleList(Block(c) for _ in range(c['layers']))
        self.output_norm = nn.RMSNorm(c['dim'],eps=c['eps'])
        half = c['dim']//c['heads']//2
        theta = c['theta']**(-torch.arange(half,dtype=torch.float64)/half)
        angles = torch.outer(torch.arange(c['context'],dtype=torch.float64),theta)
        self.register_buffer('cos',angles.cos().float(),persistent=False)
        self.register_buffer('sin',angles.sin().float(),persistent=False)
        with torch.no_grad():
            for p in self.parameters():
                if p.ndim==2:
                    p.normal_(std=c['init_std'])
            for b in self.blocks:
                b.attention.out.weight.mul_(1/math.sqrt(2*c['layers']))
                b.ffn.down.weight.mul_(1/math.sqrt(2*c['layers']))
        require(sum(p.numel() for p in self.parameters())==c['parameters'],'model geometry drift')

    def forward(self,x):
        n=x.shape[1]
        h=self.token_embedding(x)
        for b in self.blocks:
            h=b(h,self.cos[:n],self.sin[:n])
        return F.linear(self.output_norm(h),self.token_embedding.weight)


class Packed:
    def __init__(self,root,lock,p,cfg):
        self.root,self.lock,self.cycle=root,lock,p['cycle']
        self.width=cfg['training']['targets_per_row']+1
        self.shares={s['id']:s['share'] for s in cfg['sources']}
        self.starts,self.totals,self.maps={}, {}, {}
        for name,bucket in lock['sources'].items():
            pos=0
            self.starts[name]=[]
            for shard in bucket['shards']:
                self.starts[name].append(pos)
                pos+=shard['rows']
            self.totals[name]=pos

    def batch(self,start,n,device):
        # Each rank takes a disjoint contiguous range of the global step's row ordinals.
        rows=np.empty((n,self.width),dtype=np.int64)
        for i in range(n):
            k,j,offset=locate(self.cycle,self.shares,self.starts,self.totals,start+i)
            if (k,j) not in self.maps:
                shard=self.lock['sources'][k]['shards'][j]
                f=artifact(self.root,shard,False)
                if len(self.maps)>=24:
                    self.maps.pop(next(iter(self.maps)))
                self.maps[k,j]=np.memmap(f,dtype='<u2',mode='r',shape=(shard['rows'],self.width))
            rows[i]=self.maps[k,j][offset]
        return torch.from_numpy(rows).to(device)


def learning_rate(t, step, total):
    if step < t['warmup_steps']:
        return t['lr']*(step+1)/max(1,t['warmup_steps'])
    u=(step-t['warmup_steps'])/max(1,total-t['warmup_steps']-1)
    return t['min_lr']+(t['lr']-t['min_lr'])*(1+math.cos(math.pi*u))/2


def save_checkpoint(path,data):
    tmp=path.with_name('.checkpoint.tmp')
    with tmp.open('wb') as f:
        torch.save(data,f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def export_native(path, model, cfg, lock, step):
    from safetensors.torch import save_file
    keys=('context','vocab','dim','layers','heads','kv_heads','hidden','theta','eps','init_std')
    meta={k:str(cfg['model'][k]) for k in keys}
    meta.update(ethiel_format='1',rope_layout='interleaved',tied_embeddings='true',
                tokenizer_fingerprint=lock['tokenizer_fingerprint'],phase='pretrain',step=str(step))
    tensors={k:v.detach().cpu().float().contiguous() for k,v in model.state_dict().items()}
    require(all(torch.isfinite(x).all().item() for x in tensors.values()),'nonfinite export weights')
    tmp=path.with_name('.model.safetensors.tmp')
    save_file(tensors,str(tmp),metadata=meta)
    with tmp.open('rb') as f:
        os.fsync(f.fileno())
    tmp.replace(path)


def train(a):
    cfg=read(a.recipe); p=plan(cfg); t=cfg['training']
    require(1<=a.round<=len(p['rounds']),'round outside campaign')
    window=p['rounds'][a.round-1]
    rank=int(os.environ['RANK']); world=int(os.environ['WORLD_SIZE']); local=int(os.environ['LOCAL_RANK'])
    require(world==t['ranks'] and 0<=rank<world,'DDP allocation differs from locked rank matrix')
    if a.device=='cuda':
        torch.cuda.set_device(local)
        require(torch.cuda.is_bf16_supported(),'GPU lacks bfloat16 support')
        device=torch.device('cuda',local)
    else:
        device=torch.device('cpu')
    dist.init_process_group('nccl' if a.device=='cuda' else 'gloo')
    try:
        launch=read(a.run/'launch.json')
        recipe_sha=digest(a.recipe)
        identity={'recipe_sha256':recipe_sha,'lock_sha256':a.lock_sha256,'code_revision':launch['code_revision']}
        require(all(launch.get(k)==v for k,v in identity.items()),'launch identity drift')
        lock=read_lock(a.root,cfg,recipe_sha,a.lock_sha256)
        receipt=a.run/f'round-{a.round:03}.json'
        if receipt.exists():
            previous=read(receipt)
            require(previous['identity']==identity and previous['round']==a.round and
                    previous['end_step']==window['end_step'] and previous['targets']==window['cumulative_targets'], 'completed round receipt mismatch')
            if a.round==len(p['rounds']):
                require(previous['export_sha256']==digest(a.run/'model.safetensors'),'completed final export drift')
            return
        ds=Packed(a.root,lock,p,cfg)
        torch.manual_seed(t['seed'])
        model=Ethiel(cfg['model']).to(device)
        has_decay=[x for x in model.parameters() if x.ndim==2]
        no_decay=[x for x in model.parameters() if x.ndim!=2]
        optimizer=torch.optim.AdamW([{'params':has_decay,'weight_decay':t['weight_decay']},
            {'params':no_decay,'weight_decay':0.0}],lr=t['lr'],betas=(0.9,0.95),fused=a.device=='cuda')
        ckpt=a.run/'latest.pt'
        step=0
        if ckpt.exists():
            state=torch.load(ckpt,map_location='cpu',weights_only=True)
            require(state['identity']==identity,'checkpoint identity mismatch')
            model.load_state_dict(state['model'],strict=True)
            optimizer.load_state_dict(state['optimizer'])
            step=state['step']
            del state
        require(window['start_step']<=step<=window['end_step'],'resume cursor not in scheduled round')
        if a.round>1:
            prev=read(a.run/f'round-{a.round-1:03}.json')
            require(prev['identity']==identity and prev['end_step']==window['start_step'] and prev['round']==a.round-1,
                    'missing verified preceding-round receipt')
        ddp=nn.parallel.DistributedDataParallel(model,device_ids=[local] if a.device=='cuda' else None, broadcast_buffers=False)
        rank_rows=t['rows_per_step']//world
        for step0 in range(step,window['end_step']):
            start=step0*t['rows_per_step']+rank*rank_rows
            for group in optimizer.param_groups:
                group['lr']=learning_rate(t,step0,p['total_steps'])
            optimizer.zero_grad(set_to_none=True)
            for off in range(0,rank_rows,t['micro_rows']):
                data=ds.batch(start+off,t['micro_rows'],device)
                sync=off+t['micro_rows']==rank_rows
                with contextlib.nullcontext() if sync else ddp.no_sync():
                    with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=a.device=='cuda'):
                        logits=ddp(data[:,:-1])
                        loss=F.cross_entropy(logits.flatten(0,1),data[:,1:].reshape(-1))
                    (loss*t['micro_rows']/rank_rows).backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),t['clip_norm'],error_if_nonfinite=True)
            optimizer.step()
            step=step0+1
            if step%t['save_every_steps']==0 or step==window['end_step']:
                if rank==0:
                    save_checkpoint(ckpt,{'identity':identity,'model':model.state_dict(),
                                          'optimizer':optimizer.state_dict(),'step':step})
                    print(f'round={a.round} step={step} targets={step*t["rows_per_step"]*t["targets_per_row"]} grad_norm={norm.item():.6g}',flush=True)
                dist.barrier()
        if rank==0:
            result={'identity':identity,'round':a.round,'end_step':step,'targets':window['cumulative_targets']}
            if a.round==len(p['rounds']):
                export=a.run/'model.safetensors'
                export_native(export,model,cfg,lock,step)
                result['export_sha256']=digest(export)
            dump(receipt,result)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('--recipe',type=Path,default=DEFAULT)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--lock-sha256',required=True)
    ap.add_argument('--round',type=int,required=True)
    ap.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    args=ap.parse_args()
    require(args.device!='cpu' or read(args.recipe)['model']['parameters']<1_000_000,'CPU mode is for the synthetic integration fixture only')
    train(args)
