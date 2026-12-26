#!/usr/bin/env python3
"""Submit source preparation or a complete dependent Slurm campaign explicitly."""
import argparse
import json
import math
from pathlib import Path
import re
import shlex
import subprocess

from campaign import DEFAULT, ROOT, digest, dump, intake, plan, read, read_lock, require

SCHEDULER_ID=re.compile(r'[A-Za-z0-9_.-]{1,80}\Z')
JOB_ID=re.compile(r'[1-9][0-9]*\Z')


def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()


def submit_job(cmd, options):
    out=subprocess.check_output(['sbatch','--parsable','--export=NONE',*options,'--wrap',shlex.join(map(str,cmd))],text=True)
    job=out.strip().split(';')[0]
    require(JOB_ID.fullmatch(job),'unexpected Slurm submission response')
    return job


def capacity(site, round_targets):
    for key in ('gpu_partition','cpu_partition','account','gpu_type'):
        require(SCHEDULER_ID.fullmatch(site[key]),f'invalid site setting {key}')
    for key in ('gpu_minutes','cpu_minutes','cpu_per_gpu','aggregate_targets_per_second'):
        require(type(site[key]) is int and site[key]>0,f'invalid site setting {key}')
    require(site['gpu_minutes']*60 >= math.ceil(1.25*round_targets/site['aggregate_targets_per_second']),
            'insufficient site-approved wall time for a round plus 25% headroom')
    for key in ('python','native_binary'):
        f=Path(site[key]); require(f.is_absolute() and f.is_file(),f'{key} must be an absolute installed executable')


def finalize(a):
    cfg=read(a.recipe); p=plan(cfg)
    lock=read_lock(a.root,cfg,digest(a.recipe),a.lock_sha256)
    launch=read(a.run/'launch.json')
    identity={k:launch[k] for k in ('recipe_sha256','lock_sha256','code_revision')}
    require(identity['lock_sha256']==a.lock_sha256 and identity['recipe_sha256']==digest(a.recipe),'launch changed')
    for w in p['rounds']:
        rec=read(a.run/f'round-{w["round"]:03}.json')
        require(rec['identity']==identity and rec['round']==w['round'] and rec['end_step']==w['end_step'] and
                rec['targets']==w['cumulative_targets'],'round receipt missing or inconsistent')
    model=a.run/'model.safetensors'
    require(rec['export_sha256']==digest(model),'native weight digest mismatch')
    tok=str(a.root/lock['tokenizer']['path']); binary=str(a.binary)
    common=['--tokenizer',tok,'--checkpoint',str(model),'--threads',str(a.threads)]
    meta=dict(x.split('=',1) for x in subprocess.check_output([binary,'inspect',*common],text=True).split())
    require(meta['phase']=='pretrain' and int(meta['step'])==p['total_steps'] and
            int(meta['parameters'])==cfg['model']['parameters'],'native model readback failed')
    text=subprocess.check_output([binary,'eval',*common,'--data',str(a.root/lock['validation']['path'])],text=True)
    scores=dict(x.split('=',1) for x in text.split()[1:])
    for key in ('records','targets'):
        require(int(scores[key])==lock['validation'][key],'native validation coverage differs from approved receipt')
    require(math.isfinite(float(scores['nll'])),'invalid native validation score')
    dump(a.run/'complete.json',{'campaign':identity,'targets':p['total_targets'],'rounds':len(p['rounds']),
         'weights_sha256':rec['export_sha256'],'native_readback':meta,'validation':scores,
         'qualification':'base benchmarks have not been run; no promotion'})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','train','finalize'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--recipe',type=Path,default=DEFAULT)
    parser.add_argument('--site',type=Path)
    parser.add_argument('--approval',type=Path)
    parser.add_argument('--lock-sha256')
    parser.add_argument('--binary',type=Path)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--submit',action='store_true')
    a=parser.parse_args(); a.root=a.root.resolve(); a.recipe=a.recipe.resolve()
    if a.mode=='finalize':
        return finalize(a)
    cfg=read(a.recipe); p=plan(cfg); recipe_sha=digest(a.recipe); site=read(a.site)
    capacity(site,p['rounds'][0]['targets'])
    exe=site['python']; native=site['native_binary']
    pack=[exe,ROOT/'scripts/fresh/campaign.py','pack','--recipe',a.recipe,'--root',a.root,'--binary',native]
    lock_cmd=[exe,ROOT/'scripts/fresh/campaign.py','lock','--recipe',a.recipe,'--root',a.root]
    cpu=[f'--account={site["account"]}',f'--partition={site["cpu_partition"]}',f'--time={site["cpu_minutes"]}',
         f'--cpus-per-task={site["cpu_per_gpu"]}']
    gpu=[f'--account={site["account"]}',f'--partition={site["gpu_partition"]}',f'--time={site["gpu_minutes"]}',
         '--nodes=1','--ntasks=1','--requeue',f'--gres=gpu:{site["gpu_type"]}:{cfg["training"]["ranks"]}',
         f'--cpus-per-task={site["cpu_per_gpu"]*cfg["training"]["ranks"]}']
    if a.mode=='prepare':
        intake(a.root,cfg,recipe_sha)
        print(json.dumps({'intent':'prepare only','sources':p['prepare_matrix'],'lock_dependency':'all six successful packing jobs'},indent=2))
    else:
        require(a.run is not None and a.lock_sha256 and a.approval is not None,'training requires a run directory, lock digest and explicit approval')
        a.run=a.run.resolve()
        read_lock(a.root,cfg,recipe_sha,a.lock_sha256,verify=not a.submit)
        rev=git('rev-parse','HEAD')
        approval=read(a.approval)
        require(approval=={'schema':'ethiel.grounded-launch-approval.v1','approve_full_training':True,'recipe_sha256':recipe_sha,
             'lock_sha256':a.lock_sha256,'code_revision':rev,'site_sha256':digest(a.site)},'approval does not bind this exact campaign')
        print(json.dumps({'intent':'full training','rounds':len(p['rounds']),'targets':p['total_targets'],
            'ranks_per_round':cfg['training']['ranks'],'qualification':'not authorized'},indent=2))
    if not a.submit:
        print('Dry run only: nothing submitted.')
        return
    require(not git('status','--porcelain'),'commit the campaign files and submit from a clean immutable checkout')
    if a.mode=='train':
        # Recheck all bytes once before queuing; the shared corpus must then be mounted read-only to workers.
        read_lock(a.root,cfg,recipe_sha,a.lock_sha256,True)
        require(not a.run.is_relative_to(a.root) and not a.run.is_relative_to(ROOT),'run output must be outside corpus and checkout')
        a.run.mkdir(parents=True,exist_ok=False)
        logdir=a.run/'logs'; logdir.mkdir()
        dump(a.run/'launch.json',{'recipe_sha256':recipe_sha,'lock_sha256':a.lock_sha256,'code_revision':rev,
                                  'site_sha256':digest(a.site)})
        dump(a.run/'plan.json',p)
    else:
        logdir=a.root/'prepare-logs'
        logdir.mkdir(exist_ok=False)
    logs=[f'--output={logdir}/%j.log',f'--error={logdir}/%j.log']
    jobs=[]
    held=[]
    try:
        if a.mode=='prepare':
            for s in p['prepare_matrix']:
                j=submit_job([*pack,'--source',s['source']],[*cpu,*logs,'--hold',f'--job-name=ethiel-pack-{s["source"]}'])
                jobs.append(j); held.append(j)
            dep='--dependency=afterok:'+':'.join(jobs)
            jobs.append(submit_job(lock_cmd,[*cpu,*logs,dep,'--job-name=ethiel-corpus-lock']))
        else:
            frozen=a.run/'code'
            frozen.mkdir()
            archive=subprocess.check_output(['git','-C',str(ROOT),'archive',rev])
            subprocess.run(['tar','-x','-C',str(frozen)],input=archive,check=True)
            frozen_recipe=frozen/a.recipe.relative_to(ROOT)
            base=[exe,'-m','torch.distributed.run','--standalone','--max-restarts=3',
                  f'--nproc-per-node={cfg["training"]["ranks"]}','--',str(frozen/'scripts/fresh/train.py'),
                  '--recipe',frozen_recipe,'--root',a.root,'--run',a.run,'--lock-sha256',a.lock_sha256]
            for w in p['rounds']:
                link=[f'--dependency=afterok:{jobs[-1]}'] if jobs else ['--hold']
                j=submit_job([*base,'--round',w['round']],[*gpu,*logs,*link,f'--job-name=ethiel-r{w["round"]:03}'])
                if not jobs: held.append(j)
                jobs.append(j)
            finish=[exe,frozen/'scripts/fresh/submit.py','finalize','--recipe',frozen_recipe,'--root',a.root,
                    '--run',a.run,'--lock-sha256',a.lock_sha256,'--binary',native,'--threads',site['cpu_per_gpu']]
            jobs.append(submit_job(finish,[*cpu,*logs,f'--dependency=afterok:{jobs[-1]}','--job-name=ethiel-final-readback']))
        dump(logdir/'submitted.json',{'mode':a.mode,'jobs':jobs})
        subprocess.run(['scontrol','release',','.join(held)],check=True)
    except BaseException:
        if jobs:
            subprocess.run(['scancel',*jobs],check=False)
        raise
    print(f'Submitted {len(jobs)} jobs; final job {jobs[-1]}.')


if __name__=='__main__':
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f'Campaign not ready: {exc}') from None
