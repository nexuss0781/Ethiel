#!/usr/bin/env python3
"""Frozen native-base evaluation; model IO is isolated from public dataset access."""
import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
from statistics import mean
import sys
import time

import reference as r

ROOT = r.ROOT
RUN = 51844825596
REV = 'ac240a9014f344e18715fb25aa471e19931edc28'
TARGETS = 9_999_914
CHECKPOINT_SHA = "7a192720ec08048052aeb939971637eab90b6823d6a2f5ec44d8d9e6605ac44c"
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


def bind_replay(run, rev):
    """Use only a completed checkpoint emitted in the calling training workflow."""
    global RUN, REV, PREFIX, CHECKPOINT_SHA
    check(re.fullmatch(r'[1-9][0-9]*',run or '') and re.fullmatch(r'[a-f0-9]{40}',rev or ''),
          'invalid locked pilot replay pins')
    RUN, REV = int(run), rev
    PREFIX = f'runs/gh-{RUN}'
    CHECKPOINT_SHA = None  # The immutable run-bound state provides the new checkpoint digest.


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
    saved=state['checkpoint']['sha256']
    check(re.fullmatch(r'[a-f0-9]{64}',saved) and (CHECKPOINT_SHA is None or saved==CHECKPOINT_SHA),
          'final checkpoint digest drift')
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
        self.split_boundaries = 0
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
        if expected=='score' and head=='score-split':
            self.split_boundaries += 1
            head = 'score'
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


def bounds(n, index, total, sub=0, pieces=1):
    lo,hi = n*index//total, n*(index+1)//total
    return lo+(hi-lo)*sub//pieces, lo+(hi-lo)*(sub+1)//pieces


def cell(a):
    task = a.task
    check(task in r.CONFIG['base_suite'] and 0 <= a.index < SHARDS[task], 'invalid benchmark slice')
    check(0 <= a.sub_index < a.sub_count <= 16, 'invalid recovery subdivision')
    pin = read(a.inputs/'identity.json')
    check(pin['repo_revision']==REV and pin['training_run']==RUN and pin['training_targets']==TARGETS, 'wrong checkpoint identity')
    sys.path.insert(0, str(a.recipe/'text/evaluation'))
    coverage = {}

    def window(conf, n):
        total = SHARDS[task]
        start,end = bounds(n,a.index,total,a.sub_index,a.sub_count)
        coverage[conf] = {'start':start,'end':end,'total':n}
        return start,end

    # Retry only public dataset acquisition, before any scoring outputs are made.
    if a.retry_datasets:
        original = r.rows_for

        def load(task, conf, spec, split):
            for delay in (0, 10, 30):
                if delay:
                    time.sleep(delay)
                try:
                    return original(task, conf, spec, split)
                except (OSError, RuntimeError) as e:
                    if delay == 30:
                        raise
                    print(f'::warning::Public dataset retrieval failed ({type(e).__name__}); retrying the pinned split.', flush=True)

        r.rows_for = load
    native = Native(['bash',str(ROOT/'scripts/ci/ethiel-native-eval-container.sh'),'wire',str(a.inputs.resolve())])
    failed = True
    try:
        report = r.public_cell(native,task,r.CONFIG['tasks'][task],None,row_window=window)
        failed = False
    finally:
        native.close(failed)
    payload = {'protocol':r.PROTOCOL['id'],'checkpoint':pin,'task':task,'index':a.index,'coverage':coverage,'result':report,
               'boundary_splits':native.split_boundaries}
    if a.sub_count > 1:
        payload['subdivision'] = {'index':a.sub_index,'count':a.sub_count}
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


def recovered(root, task, idx, pin):
    direct = root/f'pilot-{task}-{idx}'/'part.json'
    if direct.exists():
        return read(direct)
    paths = list(root.glob(f'repair-{task}-{idx}-*/part.json'))
    check(paths, f'missing {task} shard {idx}')
    parts = sorted((read(p) for p in paths), key=lambda p:p['subdivision']['index'])
    first = parts[0]
    expected = first['subdivision']['count']
    check(expected==len(parts) and 1<expected<=16, 'incomplete recovered shard')
    configs = set(r.CONFIG['tasks'][task]['configs'])
    restored = {c:{'outcomes':[],'demonstration_ids':{}} for c in configs}
    coverage = {}
    for i,p in enumerate(parts):
        check(p['subdivision']=={'index':i,'count':expected} and p['checkpoint']==pin and
              p['task']==task and p['index']==idx and p['protocol']==r.PROTOCOL['id'] and
              set(p['coverage'])==configs and set(p['result']['details'])==configs, 'wrong recovered shard')
        for c in configs:
            a = p['coverage'][c]
            n = first['coverage'][c]['total']
            lo,hi = bounds(n,idx,SHARDS[task],i,expected)
            d = p['result']['details'][c]
            check(a=={'start':lo,'end':hi,'total':n} and len(d['outcomes'])==hi-lo and
                  not (restored[c]['demonstration_ids'].keys() & d['demonstration_ids'].keys()), 'wrong recovered row coverage')
            restored[c]['outcomes'].extend(d['outcomes'])
            restored[c]['demonstration_ids'].update(d['demonstration_ids'])
            start,end = bounds(n,idx,SHARDS[task])
            coverage[c] = {'start':start,'end':end,'total':n}
    return {**first,'coverage':coverage,'result':{'details':restored},
            'boundary_splits':sum(p.get('boundary_splits',0) for p in parts)}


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
        splits=0
        totals={c:0 for c in spec['configs']}
        for idx in range(SHARDS[task]):
            p=recovered(root,task,idx,pin)
            splits+=p.get('boundary_splits',0)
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
        rows[task]={'configs':scores,'score':mean(v['score'] for v in scores.values()),'reference':comparator[task],'boundary_splits':splits}
    a=mean(rows[k]['score'] for k in GATE); b=mean(comparator[k] for k in GATE); gap=a-b
    eligible=gap>=-2
    dump(out/'result.json',{'checkpoint':pin,'protocol':r.PROTOCOL['id'],'prose':prose_result['scores'],'benchmarks':rows,
                            'promotion_gate':{'tasks':GATE,'native_mean':a,'reference_mean':b,'delta_pp':gap,'eligible':eligible}})
    md=['# Ethiel 135M — 10M base qualification','',f'Private checkpoint revision `{REV}`; `{TARGETS:,}` training targets. Frozen CPU protocol `{r.PROTOCOL["id"]}`.','',
        '| Benchmark | Ethiel 135M | SmolLM2-135M base | Rows |','|---|---:|---:|---:|']
    for task,v in rows.items():
        md.append(f'| {task} | {v["score"]:.3f}% | {v["reference"]:.3f}% | {sum(c["n"] for c in v["configs"].values()):,} |')
    for cfg, row in rows['arc']['configs'].items():
        md.append(f'| ↳ {cfg} | {row["score"]:.3f}% | — | {row["n"]:,} |')
    n_splits=sum(v['boundary_splits'] for v in rows.values())
    if n_splits:
        md.extend(['',f'Native byte-BPE needed boundary-constrained tokenization for **{n_splits}** continuation scores: the joint encoding left no scoreable prefix or suffix. The original text, character normalization, and raw (no BOS) inference were preserved.'])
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
    p.add_argument('--sub-index',type=int,default=0);p.add_argument('--sub-count',type=int,default=1)
    p.add_argument('--retry-datasets',action='store_true')
    a=p.parse_args()
    if replay_revision := os.getenv('ETHIEL_LOCKED_REPLAY_REVISION'):
        bind_replay(os.getenv('GITHUB_RUN_ID'),replay_revision)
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
