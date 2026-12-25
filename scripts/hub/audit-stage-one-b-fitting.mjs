// Read-only pinned model audit and scratch dense control. No checkpoint is uploaded.
import {execFileSync} from 'node:child_process';
import {appendFile,mkdir,readFile,rename,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {Hub} from './transport.mjs';
import {check,datasetInfo,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';
import {data,escape,norm} from './fitting-fixture.mjs';

const [out,localTok]=process.argv.slice(2);
const b='./build/ethiel', config='configs/stage-one-b-fitting-dense-control.conf';
const repo='Nexuss0781/ethiel', baseRev='4c752474e7c864ab504fbb9d48f7a2a7e4d68cbd';
const basePrefix='runs/wikipedia-en-moe-stage01b-coherence/pretrain/round-0024';
const baseSha='ea5ba75e1e8d17779a23b43e86aa82faab7582daa2333df59664b3f8815311f1';
const tokRev='284e1a77adb63b736c96967647930e9e45ea9a12';
const lines=data.map(r=>`user:${escape(r.prompt)}\tassistant:${escape(r.reference)}`);
const rows=lines.map((l,i)=>`${data[i].id}\t${l}`).join('\n')+'\n';
const groups=[...new Set(data.map(r=>r.group))];
const cmd=(bin,args,input)=>execFileSync(bin,args,{encoding:'utf8',input,stdio:[input===undefined?'ignore':'pipe','pipe','inherit'],timeout:240000});
const fields=s=>Object.fromEntries(s.trim().split(/\s+/).filter(t=>t.includes('=')).map(t=>t.split('=')));
const notice=(title,result)=>console.log(`::notice title=${title}::${JSON.stringify(result).replace(/%/g,'%25')}`);
let phase='setup';
try {
  check(out,'Usage: audit-stage-one-b-fitting.mjs OUTPUT_DIRECTORY [LOCAL_TOKENIZER_FOR_DENSE_ONLY]');
  await mkdir(out,{recursive:true});
  const tok=localTok??join(out,'tokenizer.ethtok'), args=['--tokenizer',tok];
  const train=join(out,'fixture.ethdata'), dense=join(out,'dense-init.ethckpt'), fit=join(out,'dense-fit.conf');
  const reportPath=join(out,'audit.json'), summary={schema:'ethiel.fitting-audit.v1',fixture:data,base:null,dense:{checks:[]}};
  const save=async()=>{await writeFile(`${reportPath}.new`,JSON.stringify(summary,null,2)+'\n');await rename(`${reportPath}.new`,reportPath);};
  let base;
  if (!localTok) {
    phase='verify Stage 1B and tokenizer';
    const hub=new Hub('model',repo,baseRev), tokenizer=new Hub('model',repo,tokRev);
    const result=await hub.json(`${basePrefix}/result.json`), archive=await tokenizer.json('Ethiel-7B-351/archive.json');
    check(result.exactFirstPass&&result.round===24&&result.checkpoint?.sha256===baseSha&&archive.parameters===351085056,'Wrong Stage 1B lineage');
    const receive=async(h,path,dest,expected)=>{await h.download(path,dest);await verifyLocalFile(dest,{...expected,file:path});};
    await receive(tokenizer,'Ethiel-7B-351/tokenizer.ethtok',tok,archive.files['tokenizer.ethtok']);
    base=join(out,'base.ethckpt');
    await receive(hub,`${basePrefix}/global.ethckpt`,base,result.checkpoint);
    summary.source={baseRev,baseSha,tokRev};
  }
  phase='verify fixture preparation';
  summary.tokenizer=await fileFacts(tok);
  const raw=lines.join('\n')+'\n';
  check(cmd(b,['filter-sft',...args,'--context','192'],raw)===raw,'Fixture truncation');
  cmd(b,['prepare',...args,'--phase','sft','--context','192','--input','-','--out',train],raw);
  summary.dataset={...datasetInfo(b,tok,train),...await fileFacts(train)};
  check(summary.dataset.records===32 && (localTok||summary.dataset.targets===131),'Wrong fixture coverage');
  await save();
  if(process.env.ETHIEL_STEP2_REPORT) {
    phase='cross-check original Step 2 report and optimizer trace';
    const dir=process.env.ETHIEL_STEP2_REPORT;
    const original=JSON.parse(await readFile(join(dir,'report.json'),'utf8'));
    check(original.protocol==='ethiel.step2.fitting-probe.v1'&&original.baseSha===baseSha&&original.stopReason==='update-cap'&&
      original.completedUpdates===256&&original.prepared.sha256===summary.dataset.sha256&&
      JSON.stringify(original.fixture)===JSON.stringify(data),'Prior Step 2 fixture or lineage differs');
    const trace=(await readFile(join(dir,'updates.log'),'utf8')).split('\n').filter(l=>l.startsWith('train step=')).map(fields);
    check(trace.length===256&&trace.every((r,i)=>+r.step===i+1&&Number.isFinite(+r.nll)&&Number.isFinite(+r.grad_norm)&&+r.grad_norm>0)&&
      trace.reduce((n,r)=>n+Number(r.targets),0)===8*summary.dataset.targets,'Prior optimizer trace does not account for all updates and labels');
    const final=original.checks.find(c=>c.step===256);
    check(final?.answers?.length===32&&final.exactWithEot===16&&final.eot===32,'Unexpected original terminal results');
    const missesByGroup=Object.fromEntries(groups.map(g=>[g,{firstRankNot1:0,firstRank1:0}]));
    const outcomes=final.answers.map((r,i)=>{
      const item=data[i];
      check(r.id===item.id&&r.group===item.group&&r.reference===item.reference&&r.prompt===item.prompt&&
        r.stop==='eot'&&r.exact===(norm(r.answer)===norm(item.reference))&&Number.isInteger(r.firstAnswerRank)&&r.firstAnswerRank>0,
        'Prior row disagrees with reference or scoring');
      if(!r.exact) missesByGroup[r.group][r.firstAnswerRank===1?'firstRank1':'firstRankNot1']++;
      return {id:r.id,answer:r.answer,exact:r.exact,firstRank:r.firstAnswerRank};
    });
    check(outcomes.filter(x=>x.exact).length===16,'Original answer counts disagree');
    const pairsBothCorrect=Array.from({length:8},(_,i)=>outcomes[i*2].exact&&outcomes[i*2+1].exact).filter(Boolean).length;
    summary.priorStep2={missesByGroup,pairsBothCorrect,outcomes};
    await save();
    notice('Step 2 artifact cross-check',{updates:trace.length,missesByGroup,pairsBothCorrect});
  }
  function audit(checkpoint,lr) {
    const text=cmd('./build/audit-sft',[tok,checkpoint,train,...(lr?[lr]:[])],rows);
    const audits={labels:[],gradient:{},weights:{}};
    for(const line of text.trimEnd().split('\n')) {
      const [kind,key,...values]=line.split('\t');
      const nums=values.map(Number);
      check(nums.every(Number.isFinite),'Invalid audit output');
      if(kind==='row') {
        const [token,answerTokens,firstNll,tailNll,eotNll]=nums;
        const fixture=data[audits.labels.length];
        check(nums.length===5&&key===fixture?.id&&answerTokens>=1,'Incorrect label audit coverage');
        audits.labels.push({id:key,group:fixture.group,token,answerTokens,firstNll,tailNll,eotNll});
      } else if(kind==='gradient') audits.gradient[key]=nums;
      else if(kind==='weight') audits.weights[key]=nums;
      else if(kind==='update') audits.isolatedUpdate={firstNllBefore:Number(key),firstNllAfter:nums[0],gradientNorm:nums[1]};
      else check(false,'Unknown audit record');
    }
    check(audits.labels.length===32&&audits.labels.reduce((n,r)=>n+r.answerTokens+1,0)===summary.dataset.targets,
      'Incomplete audited target count');
    if(lr) check(Object.keys(audits.gradient).length===2&&Object.keys(audits.weights).length===2&&audits.isolatedUpdate?.gradientNorm>0,
      'Incomplete isolated AdamW update audit');
    audits.meanByGroup=Object.fromEntries(groups.map(g=>{
      const r=audits.labels.filter(x=>x.group===g);
      return [g,[r.reduce((s,x)=>s+x.firstNll,0)/r.length,r.reduce((s,x)=>s+x.eotNll,0)/r.length]];
    }));
    return audits;
  }
  if(base) {
    phase='Stage 1B label, gradient and in-memory AdamW audit';
    const state=fields(cmd(b,['inspect',...args,'--checkpoint',base]));
    check(state.phase==='pretrain'&&state.optimizer==='0'&&state.parameters==='351085056','Wrong audit checkpoint');
    summary.base=audit(base,'0.0000125'); // Step 2 LR at update 1 (2e-4 / 16).
    await save();
    const {meanByGroup,gradient,weights,isolatedUpdate}=summary.base;
    notice('Stage 1B first-token audit',{targets:summary.dataset.targets,datasetSha:summary.dataset.sha256,meanByGroup,gradient,weights,isolatedUpdate});
  }
  phase='initialize dense positive control';
  const setting=await readFile(config,'utf8');
  const optim=setting.split('\n').filter(l=>/^(steps|batch|warmup|lr|min_lr|seed)=/.test(l));
  check(optim.length===6&&optim.includes('steps=1024')&&optim.includes('batch=1'),'Dense cap mismatch');
  await writeFile(fit,optim.join('\n')+'\n');
  summary.dense.config=fields(setting.split('\n').filter(l=>l.includes('=')).join(' '));
  cmd(b,['init',...args,'--config',config,'--out',dense]);
  const initial=fields(cmd(b,['inspect',...args,'--checkpoint',dense]));
  check(initial.experts==='1'&&initial.step==='0','Control is not a fresh dense model');
  summary.dense.parameters=Number(initial.parameters);
  function evaluate(step,checkpoint) {
    const ls=fields(cmd(b,['eval',...args,'--checkpoint',checkpoint,'--data',train]));
    check(+ls.step===step&&+ls.targets===summary.dataset.targets&&+ls.records===32&&Number.isFinite(+ls.nll),'Incomplete dense NLL');
    const text=cmd('./build/diagnose-sft',[tok,checkpoint,'16','1'],rows);
    const results=Object.fromEntries(data.map(x=>[x.id,{}]));
    for(const line of text.trimEnd().split('\n')) {
      const [kind,id,a,b,c,d]=line.split('\t');
      if(kind==='model') continue;
      check(results[id],'Wrong dense prediction ID');
      if(kind==='probe') {
        check(+b>=0&&+b<.001&&+c>=1,'Dense logit parity failed');
        results[id].firstRank=+c;
      } else {
        check(kind==='answer'&&a==='0'&&['eot','cap'].includes(c),'Invalid dense generation');
        results[id].answer=Buffer.from(d??'','hex').toString('utf8');
        results[id].stop=c;
      }
    }
    const predictions=data.map(x=>{
      const p=results[x.id];
      check(p.firstRank&&typeof p.answer==='string','Missing dense prediction');
      return {id:x.id,group:x.group,...p,exactWithEot:p.stop==='eot'&&norm(p.answer)===norm(x.reference)};
    });
    const checkResult={step,nll:+ls.nll,correct:predictions.filter(x=>x.exactWithEot).length,eot:predictions.filter(x=>x.stop==='eot').length,
      byGroup:Object.fromEntries(groups.map(g=>[g,predictions.filter(x=>x.group===g&&x.exactWithEot).length])),predictions};
    summary.dense.checks.push(checkResult);
    return checkResult.correct;
  }
  summary.dense.baseline=audit(dense);
  evaluate(0,dense);
  await save();
  let streak=0,step=0;
  const opt=join(out,'dense-optimizer.ethckpt'), next=join(out,'dense-next.ethckpt'), weights=join(out,'dense-eval.ethckpt');
  while(step<1024&&streak<2) {
    const prev=step; step+=32;
    phase=`dense updates ${prev+1}-${step}`;
    const sub=prev?['resume','--from',opt]:['finetune','--from',dense,'--config',fit];
    const trace=cmd(b,[...sub,...args,'--data',train,'--out',next,'--until',String(step),'--save-every','0']);
    await appendFile(join(out,'dense-updates.log'),trace);
    const updates=trace.split('\n').filter(l=>l.startsWith('train step=')).map(fields);
    check(updates.length===32&&updates.every((r,i)=>+r.step===prev+1+i&&Number.isFinite(+r.nll)&&Number.isFinite(+r.grad_norm)&&+r.grad_norm>0)&&
      updates.reduce((n,r)=>n+Number(r.targets),0)===summary.dataset.targets,'Dense optimizer did not complete the full fixture pass');
    await rename(next,opt);
    cmd(b,['export',...args,'--checkpoint',opt,'--out',weights]);
    streak=evaluate(step,weights)>=30?streak+1:0;
    await save();
  }
  phase='dense final label audit';
  summary.dense.final=audit(weights);
  summary.dense.stop=streak===2?'fit-pass':'update-cap';
  await save();
  notice('Dense fitting control',{parameters:summary.dense.parameters,stop:summary.dense.stop,
    checks:summary.dense.checks.map(({step,nll,correct,eot})=>[step,nll,correct,eot]),byGroup:summary.dense.checks.at(-1).byGroup,
    baselineNllByGroup:summary.dense.baseline.meanByGroup,finalNllByGroup:summary.dense.final.meanByGroup});
} catch(e) {
  console.error(`::error title=Fitting audit failed::${phase}: ${e.message.split('\n')[0].replace(/https?:\/\/\S+/g,'[url]')}`);
  process.exitCode=1;
}
