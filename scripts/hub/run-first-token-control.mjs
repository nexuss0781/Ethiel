// Final bounded Step 2 experiment. CPU-only, dense-only, and no Hub writes.
import {execFileSync} from 'node:child_process';
import {mkdir,readFile,rename,rm,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {Hub} from './transport.mjs';
import {check,datasetInfo,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';
import {data,escape,norm} from './fitting-fixture.mjs';
const [out,localTok]=process.argv.slice(2);
const config='configs/stage-one-b-fitting-dense-control.conf', bin='./build/ethiel';
const revision='284e1a77adb63b736c96967647930e9e45ea9a12', repo='Nexuss0781/ethiel';
const tokenizerPath='Ethiel-7B-351/tokenizer.ethtok';
const expectedDataSha='568f8f616df5494bb31c2bfbf0f8c0c4884895b93b6e5b309a8795444e81b23b';
const groups=[...new Set(data.map(x=>x.group))];
const lines=data.map(r=>`user:${escape(r.prompt)}\tassistant:${escape(r.reference)}`);
const rows=lines.map((l,i)=>`${data[i].id}\t${l}`).join('\n')+'\n';
const run=(b,a,input,timeout=180000)=>execFileSync(b,a,{input,encoding:'utf8',stdio:[input===undefined?'ignore':'pipe','pipe','inherit'],timeout});
const fields=s=>Object.fromEntries(s.trim().split(/\s+/).filter(x=>x.includes('=')).map(x=>x.split('=')));
const notice=(title,obj)=>console.log(`::notice title=${title}::${JSON.stringify(obj).replace(/%/g,'%25')}`);
let phase='setup';
try {
  check(out,'Usage: run-first-token-control.mjs OUTPUT_DIR [LOCAL_TOKENIZER]');
  await mkdir(out,{recursive:true});
  const tok=localTok??join(out,'tokenizer.ethtok'), args=['--tokenizer',tok];
  const dataset=join(out,'fixture.ethdata'), init=join(out,'initial.ethckpt'), dest=join(out,'comparison.json');
  if(!localTok) {
    const pinned=new Hub('model',repo,revision), archive=await pinned.json('Ethiel-7B-351/archive.json');
    await pinned.download(tokenizerPath,tok);
    await verifyLocalFile(tok,{...archive.files['tokenizer.ethtok'],file:tokenizerPath});
  }
  const tsv=lines.join('\n')+'\n';
  check(run(bin,['filter-sft',...args,'--context','192'],tsv)===tsv,'Fixture truncation');
  run(bin,['prepare',...args,'--phase','sft','--context','192','--input','-','--out',dataset],tsv);
  const prepared={...datasetInfo(bin,tok,dataset),...await fileFacts(dataset)};
  check(prepared.records===32&&(localTok||(prepared.sha256===expectedDataSha&&prepared.targets===131)),'Wrong native fixture');
  run(bin,['init',...args,'--config',config,'--out',init]);
  const initial=fields(run(bin,['inspect',...args,'--checkpoint',init]));
  check(initial.experts==='1'&&initial.step==='0','Expected a fresh dense model');
  const summary={schema:'ethiel.first-token-control.v1',fixture:data,prepared,tokenizer:await fileFacts(tok),initial:await fileFacts(init),
    parameters:+initial.parameters,config:await readFile(config,'utf8'),gate:{exactWithEot:30,completePairs:8,consecutive:2},arms:[]};
  const save=async()=>{await writeFile(`${dest}.new`,JSON.stringify(summary,null,2)+'\n');await rename(`${dest}.new`,dest);};
  function evaluate(step,path) {
    const evalFields=fields(run(bin,['eval',...args,'--checkpoint',path,'--data',dataset]));
    check(+evalFields.step===step&&+evalFields.records===32&&+evalFields.targets===prepared.targets&&Number.isFinite(+evalFields.nll),
      'Bad eval coverage');
    const preds=new Map(data.map(x=>[x.id,{id:x.id,reference:x.reference,group:x.group}]));
    for(const line of run('./build/diagnose-sft',[tok,path,'16','1'],rows).trimEnd().split('\n')) {
      const [kind,id,a,b,c,d]=line.split('\t');
      if(kind==='model') continue;
      const p=preds.get(id); check(p,'Unknown probe ID');
      if(kind==='probe') {
        check(+b>=0&&+b<.001&&+c>=1,'Greedy cache parity failed'); p.firstRank=+c;
      } else {
        check(kind==='answer'&&a==='0'&&['eot','cap'].includes(c),'Invalid prediction');
        Object.assign(p,{answer:Buffer.from(d??'','hex').toString('utf8'),stop:c});
        p.correct=c==='eot'&&norm(p.answer)===norm(p.reference);
      }
    }
    let targetCount=0;
    for(const line of run('./build/audit-sft',[tok,path,dataset],rows).trimEnd().split('\n')) {
      const [kind,id,_target,count,first,tail,eot]=line.split('\t');
      const p=preds.get(id); check(kind==='row'&&p&&[count,first,tail,eot].every(x=>Number.isFinite(+x))&&+count>=1,'Invalid label audit');
      targetCount+=+count+1;
      Object.assign(p,{firstNll:+first,tailNll:+tail,eotNll:+eot});
    }
    const predictions=[...preds.values()];
    check(targetCount===prepared.targets&&predictions.every(x=>x.firstRank&&typeof x.correct==='boolean'&&Number.isFinite(x.eotNll)),
      'Missing metrics');
    const pairs=Array.from({length:8},(_,i)=>predictions[2*i].correct&&predictions[2*i+1].correct);
    const mean=key=>predictions.reduce((s,p)=>s+p[key],0)/32;
    return {step,exact:predictions.filter(x=>x.correct).length,eot:predictions.filter(x=>x.stop==='eot').length,
      completePairs:pairs.filter(Boolean).length,nll:+evalFields.nll,firstNll:mean('firstNll'),eotNll:mean('eotNll'),
      byGroup:Object.fromEntries(groups.map(g=>[g,predictions.filter(x=>x.group===g&&x.correct).length])),predictions};
  }
  summary.baseline=evaluate(0,init);
  await save();
  for(const weight of [1,4]) {
    phase=`train first weight ${weight}`;
    const scratch=join(out,`weight-${weight}`);
    await mkdir(scratch);
    const log=run('./build/fit-first-token-control',[tok,init,dataset,scratch,String(weight)],undefined,360000);
    check(log.trimEnd().split('\n').length===32,'Incomplete training checks');
    phase=`evaluate first weight ${weight}`;
    const result={weight,checks:[]};
    summary.arms.push(result);
    let streak=0;
    for(let step=32;step<=1024;step+=32) {
      const path=join(scratch,`${step}.ethckpt`), metrics=evaluate(step,path);
      result.checks.push(metrics);
      streak=metrics.exact>=30&&metrics.completePairs===8?streak+1:0;
      if(streak===2) result.firstGateStep??=step;
      await save();
      await rm(path);
    }
    const last=result.checks.at(-1);
    const {exact,eot,completePairs,nll,firstNll,eotNll,byGroup}=last;
    notice('Matched dense first-token control',{weight,parameters:summary.parameters,firstGateStep:result.firstGateStep??null,
      final:{exact,eot,completePairs,nll,firstNll,eotNll,byGroup},
      checks:result.checks.map(c=>[c.step,c.exact,c.completePairs])});
  }
  if(!localTok) {
    // Identical seed, Order, loss normalization, optimizer and CPU kernel as the prior dense run.
    const last=summary.arms[0].checks.at(-1);
    check(last.exact===29&&Math.abs(last.nll-.168663343)<.0001,'Unweighted arm failed to reproduce the earlier dense control');
  }
  summary.completed=true;
  await save();
} catch(e) {
  console.error(`::error title=First-token control failed::${phase}: ${e.message.split('\n')[0].replace(/https?:\/\/\S+/g,'[url]')}`);
  process.exitCode=1;
}
