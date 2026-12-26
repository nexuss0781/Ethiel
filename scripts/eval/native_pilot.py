#!/usr/bin/env python3
"""Frozen native-base evaluation; model IO is isolated from public dataset access."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from statistics import mean
import sys

import reference as r

ROOT = r.ROOT
RUN = 51844825596
REV = 'ac240a9014f344e18715fb25aa471e19931edc28'
TARGETS = 9_999_914
# Heavy tasks first. Splitting always uses absolute pinned row indices.
SHARDS = dict(gsm8k=12, triviaqa=7, mmlu_cloze=8, hellaswag=6, arc=1, piqa=1, commonsenseqa=1, winogrande=1, openbookqa=1)
GATE = ('hellaswag', 'arc', 'piqa')
PREFIX = f'runs/gh-{RUN}'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(Path(path).read_text())


def fact(path):
    with open(path, 'rb') as f:
        return {'bytes': Path(path).stat().st_size, 'sha256': hashlib.file_digest(f, 'sha256').hexdigest()}


def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2)+'\n')


def identity(state):
    return {'repo_revision': REV, 'training_run': RUN, 'training_targets': TARGETS,
            'checkpoint': state['checkpoint']}


def fetch(out, prose):
    # This command runs only in the custody step; the benchmark process is never
    # given the Hub credential or its cache.
    sys.path.insert(0, str(ROOT/'scripts/data'))
    from ethiel135_campaign_store import writer, remote, download
    _, token = writer()
    state = read(remote(f'{PREFIX}/round-06/state.json', REV, token))
    plan = remote(f'{PREFIX}/campaign-inputs/campaign.json', REV, token)
    manifest = read(plan)
    lock_path = ROOT/'configs/ethiel-135m-pilot-lock.json'
    lock = read(lock_path)
    check(state['schema']=='ethiel.campaign-state.v1' and state['run']==RUN and state['lastRound']==6 and
          state['cumulativeTargets']==TARGETS and state['status']=='pass-complete-unqualified' and
          state['campaignSha256']==fact(plan)['sha256'] and manifest['lockSha256']==fact(lock_path)['sha256'] and
          manifest['totalTargets']==TARGETS, 'private matrix checkpoint did not match the completed pilot')
    check(manifest['tokenizer']=={k:lock['tokenizer'][k] for k in ('sha256','bytes')} and
          manifest['validation']=={k:lock['splits']['pretrain']['validation'][k] for k in ('sha256','bytes')}, 'lock drift')
    out.mkdir()
    download(f'{PREFIX}/round-06/candidate.ethckpt', REV, token, out/'model.ethckpt', state['checkpoint'])
    download(f'{PREFIX}/campaign-inputs/tokenizer.ethtok', REV, token, out/'tokenizer.ethtok', manifest['tokenizer'])
    if prose:
        source = read(ROOT/'configs/ethiel-135m-matrix-campaign.json')
        check(manifest['initialCheckpoint']['sha256']==source['sourceCheckpointSha256'], 'Round 1 anchor drift')
        download(f'runs/gh-{source["sourceRun"]}/round-01/candidate.ethckpt', source['sourceRevision'], token,
                 out/'round1.ethckpt', manifest['initialCheckpoint'])
        download(f'{PREFIX}/campaign-inputs/validation.ethdata', REV, token, out/'validation.ethdata', manifest['validation'])
    dump(out/'identity.json', identity(state))
    print(f'::notice::Verified private model revision {REV}, SHA-256 {state["checkpoint"]["sha256"]}, and locked tokenizer.')


class Native:
    def __init__(self, argv):
        env = {k:v for k,v in os.environ.items() if k not in {'HF_TOKEN','GH_TOKEN','GITHUB_TOKEN','HUGGING_FACE_HUB_TOKEN'}}
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='ascii', env=env)
        check(self.p.stdout.readline().rstrip('\n') == 'ready ethiel-raw-v1', 'native checkpoint did not start')

    def close(self, failed=False):
        self.p.stdin.close()
        if failed:
            self.p.terminate()
        code = self.p.wait()
        self.p.stdout.close()
        if not failed:
            check(code==0, 'native checkpoint exited unexpectedly')

    @staticmethod
    def render(text):
        return text

    def ask(self, kind, fields, expected):
        self.p.stdin.write('\t'.join([kind,*fields])+'\n')
        self.p.stdin.flush()
        head,sep,tail = self.p.stdout.readline().rstrip('\n').partition(' ')
        check(head==expected and sep, 'bad native benchmark response')
        return tail

    @staticmethod
    def hx(text):
        return text.encode('utf-8').hex()

    def score(self, items):
        for query, choice in items:
            # Trailing prompt whitespace belongs to the continuation, as in reference.Model.score.
            cut = query.rstrip()
            width = len(choice.removeprefix(' '))
            check(width>0, 'empty choice')
            v = float(self.ask('S',[self.hx(cut), self.hx(query+choice)],'score'))/width
            check(math.isfinite(v),'nonfinite continuation score')
            yield v

    def predict(self, prompts, cap, stops):
        for text in prompts:
            output = self.ask('G',[str(cap),self.hx(text),*[self.hx(s) for s in stops]],'text')
            yield bytes.fromhex(output).decode('utf-8',errors='replace')


def cell(a):
    task = a.task
    check(task in r.CONFIG['base_suite'] and 0 <= a.index < SHARDS[task], 'invalid benchmark slice')
    pin = read(a.inputs/'identity.json')
    check(pin['repo_revision']==REV and pin['training_targets']==TARGETS, 'wrong checkpoint identity')
    sys.path.insert(0, str(a.recipe/'text/evaluation'))
    coverage = {}

    def window(conf, n):
        total = SHARDS[task]
        start,end = n*a.index//total, n*(a.index+1)//total
        coverage[conf] = {'start':start,'end':end,'total':n}
        return start,end

    native = Native(['bash',str(ROOT/'scripts/ci/ethiel-native-eval-container.sh'),'wire',str(a.inputs.resolve())])
    failed = True
    try:
        report = r.public_cell(native,task,r.CONFIG['tasks'][task],None,row_window=window)
        failed = False
    finally:
        native.close(failed)
    payload = {'protocol':r.PROTOCOL['id'],'checkpoint':pin,'task':task,'index':a.index,'coverage':coverage,'result':report}
    dump(a.out,payload)
    print(f'::notice::{task} shard {a.index}: {sum(c["end"]-c["start"] for c in coverage.values())} frozen rows completed.')


def prose(a):
    lock=read(ROOT/'configs/ethiel-135m-pilot-lock.json')['splits']['pretrain']['validation']
    cmds=['bash',str(ROOT/'scripts/ci/ethiel-native-eval-container.sh'),'prose',str(a.inputs.resolve())]
    values={}
    for phase,name in [('round1','round1.ethckpt'),('final','model.ethckpt')]:
        line=subprocess.check_output([*cmds,name],text=True).strip()
        d=dict(entry.split('=',1) for entry in line.split() if '=' in entry)
        check(line.startswith('eval ') and int(d['records'])==lock['records'] and int(d['targets'])==lock['targets'] and
              math.isfinite(float(d['nll'])), 'incomplete frozen validation set')
        values[phase]=d
    dump(a.out,{'checkpoint':read(a.inputs/'identity.json'),'scores':values})
    print(f'::notice::Full held-out dataset: {lock["records"]} records, {lock["targets"]:,} targets. Round 1 NLL {values["round1"]["nll"]}; final NLL {values["final"]["nll"]}.')


def join(root,out):
    prose_result=read(root/'pilot-prose'/'part.json')
    pin=prose_result['checkpoint']
    check(pin['training_run']==RUN and pin['repo_revision']==REV and pin['training_targets']==TARGETS,'wrong combined checkpoint')
    text=(ROOT/'docs/ethiel-cpu-reference-scorecard.md').read_text().split('### smollm2-base',1)[1].split('###',1)[0]
    comparator={}
    for line in text.splitlines():
        p=line.strip('|').split('|')
        if len(p)==2 and p[0].strip() in SHARDS:
            comparator[p[0].strip()]=float(p[1])
    rows={}
    for task in r.CONFIG['base_suite']:
        spec=r.CONFIG['tasks'][task]
        counts={c:0 for c in spec['configs']}
        totals={c:0 for c in spec['configs']}
        for idx in range(SHARDS[task]):
            p=read(root/f'pilot-{task}-{idx}'/'part.json')
            check(p['checkpoint']==pin and p['task']==task and p['index']==idx and p['protocol']==r.PROTOCOL['id'] and
                  set(p['coverage'])==set(spec['configs']) and set(p['result']['details'])==set(spec['configs']), 'wrong benchmark shard')
            for c in spec['configs']:
                a=p['coverage'][c]; n=a['total']; k=SHARDS[task]
                d=p['result']['details'][c]; results=d['outcomes']; shots=d['demonstration_ids']
                check(n>0 and (idx==0 or n==totals[c]) and a['start']==n*idx//k and a['end']==n*(idx+1)//k and
                      len(results)==a['end']-a['start'] and all(type(x) is int and 0<=x<=1 for x in results), 'wrong row coverage')
                if spec['shots']:
                    check(set(shots)=={str(i) for i in range(a['start'],a['end'])} and
                          all(len(ids)==spec['shots'] and len(set(ids))==len(ids) for ids in shots.values()), 'wrong few-shot coverage')
                else: check(not shots,'unexpected demonstrations')
                totals[c]=n
                counts[c]+=sum(results)
        scores={c:{'n':totals[c],'score':100*counts[c]/totals[c]} for c in spec['configs']}
        rows[task]={'configs':scores,'score':mean(v['score'] for v in scores.values()),'reference':comparator[task]}
    a=mean(rows[k]['score'] for k in GATE); b=mean(comparator[k] for k in GATE); gap=a-b
    eligible=gap>=-2
    dump(out/'result.json',{'checkpoint':pin,'protocol':r.PROTOCOL['id'],'prose':prose_result['scores'],'benchmarks':rows,
                            'promotion_gate':{'tasks':GATE,'native_mean':a,'reference_mean':b,'delta_pp':gap,'eligible':eligible}})
    md=['# Ethiel 135M — 10M base qualification','',f'Private checkpoint revision `{REV}`; `{TARGETS:,}` training targets. Frozen CPU protocol `{r.PROTOCOL["id"]}`.','',
        '| Benchmark | Ethiel 135M | SmolLM2-135M base | Rows |','|---|---:|---:|---:|']
    for task,v in rows.items():
        md.append(f'| {task} | {v["score"]:.3f}% | {v["reference"]:.3f}% | {sum(c["n"] for c in v["configs"].values()):,} |')
    p=prose_result['scores'];md.extend(['',f'Fixed held-out prose NLL: **{p["round1"]["nll"]} → {p["final"]["nll"]}** (Round 1 to 10M, {p["final"]["records"]} records / {int(p["final"]["targets"]):,} targets).','',
         f'**Base promotion gate:** mean {a:.3f}% vs {b:.3f}% ({gap:+.3f} pp), **{"pass" if eligible else "not met"}**. The required gap is at most 2 pp. No additional training or SFT was run.','',
         'ARC is the arithmetic mean of ARC-Easy and ARC-Challenge; the JSON report contains both sub-scores. The sealed final suite was not accessed.'])
    (out/'scorecard.md').write_text('\n'.join(md)+'\n')
    print('\n'.join(md))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('matrix','fetch','cell','prose','join'))
    for k in ('inputs','recipe','out','parts'): p.add_argument(f'--{k}',type=Path)
    p.add_argument('--task');p.add_argument('--index',type=int);p.add_argument('--with-prose',action='store_true')
    a=p.parse_args()
    if a.mode=='matrix': print(json.dumps({'include':[{'task':t,'index':i} for t,n in SHARDS.items() for i in range(n)]}))
    elif a.mode=='fetch':
        try: fetch(a.inputs,a.with_prose)
        except Exception as e:
            # Exception messages from HTTP clients can contain signed URLs.
            if isinstance(e, ValueError) and type(e) is ValueError and not str(e).startswith('http'):
                raise SystemExit(f'Private checkpoint custody failed: {e}') from None
            raise SystemExit(f'Private checkpoint custody failed ({type(e).__name__}).') from None
    elif a.mode=='cell': cell(a)
    elif a.mode=='prose': prose(a)
    else: join(a.parts,a.out)


if __name__=='__main__':
    main()
