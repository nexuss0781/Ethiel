// Step 2 only: tiny controlled fitting experiment. Nothing is published to the Hub.
import {execFileSync} from 'node:child_process';
import {appendFile,mkdir,readFile,rename,rm,writeFile} from 'node:fs/promises';
import {performance} from 'node:perf_hooks';
import {join} from 'node:path';
import {Hub} from './transport.mjs';
import {check,datasetInfo,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';
import {squadUserPrompt} from './prepare-language-coherence.mjs';

const repo='Nexuss0781/ethiel', baseRev='4c752474e7c864ab504fbb9d48f7a2a7e4d68cbd';
const basePrefix='runs/wikipedia-en-moe-stage01b-coherence/pretrain/round-0024';
const baseSha='ea5ba75e1e8d17779a23b43e86aa82faab7582daa2333df59664b3f8815311f1';
const tokRev='284e1a77adb63b736c96967647930e9e45ea9a12', config='configs/stage-one-b-fitting-probe.conf';
const bin='./build/ethiel', out=process.argv[2], max=256, interval=32, threshold=30, maxNew=16, hardSeconds=1440;
const data=[];
const add=(group,prompt,reference)=>data.push({id:`f${String(data.length+1).padStart(2,'0')}`,group,prompt,reference});
const qa=(group,passage,question,reference)=>add(group,squadUserPrompt(passage,question),reference);
for(const [a,b,p,q] of [
  ['red','blue','The scarf is {}.','What color is the scarf?'],['Lima','Oslo','Mina flew to {}.','Where did Mina fly?'],
  ['Milo','Nora','{} fed the cat.','Who fed the cat?'],['desk','shelf','The keys are on the {}.','Where are the keys?'],
]) for(const answer of [a,b]) qa('entity',p.replace('{}',answer),q,answer);
for(const [a,b,p,q] of [
  ['2','5','There are {} pens in the box.','How many pens are in the box?'],['7','4','Bo picked {} apples.','How many apples did Bo pick?'],
  ['3','8','Room {} is open.','Which room is open?'],['2010','2014','The school opened in {}.','What year did the school open?'],
]) for(const answer of [a,b]) qa('numeric',p.replace('{}',answer),q,answer);
for(const word of ['lantern','copper','maple','orange']) add('instruction',`Reply with only this word: ${word}`,word);
for(const number of ['11','24','36','59']) add('instruction',`Write the number ${number} and nothing else.`,number);
for(const [p,q] of [
  ['Mina wore a red scarf.','What city was Mina born in?'],['Bo ate an apple.','What color was the apple?'],
  ['The bus stopped at the park.','What time did it stop?'],['Lina found an old book.','Who wrote the book?'],
  ['The dog slept by the door.','What is the name of the dog?'],['The school opened in July.','In what year did it open?'],
  ['Ada bought new shoes.','How much did the shoes cost?'],['Omar will take a trip.','Where will Omar go?'],
]) add('unanswerable',`Read the passage. If the answer is missing, reply Not stated.\n\nPassage: ${p}\n\nQuestion: ${q}`,'Not stated.');
const norm=s=>s.normalize('NFC').trim(); // Exact casing and punctuation after trimming surrounding whitespace only.
const escape=s=>s.replace(/[\\\r\n\t]/g,c=>({'\\':'\\\\','\r':'\\r','\n':'\\n','\t':'\\t'}[c]));
const announce=(title,x)=>console.log(`::notice title=${title}::${JSON.stringify(x).replace(/%/g,'%25')}`);
const run=(cmd,args,more={})=>execFileSync(cmd,args,{encoding:'utf8',stdio:['ignore','pipe','inherit'],timeout:240000,...more});
const fields=s=>Object.fromEntries(s.trim().split(/\s+/).filter(t=>t.includes('=')).map(t=>t.split('=')));
const start=performance.now(), elapsed=()=>Math.round((performance.now()-start)/1000);
let phase='setup';
try {
  check(out && data.length===32 && new Set(data.map(x=>x.prompt)).size===32 &&
    ['entity','numeric','instruction','unanswerable'].every(key=>data.filter(r=>r.group===key).length===8),'Invalid fitting fixture');
  const settings=Object.fromEntries((await readFile(config,'utf8')).split('\n').filter(l=>l.includes('=')).map(l=>l.split('=')));
  check(Number(settings.steps)===max && settings.batch==='1','Config differs from registered limits');
  await mkdir(out,{recursive:true});
  const source=new Hub('model',repo,baseRev), tokenizer=new Hub('model',repo,tokRev);
  phase='verify Stage 1B base and tokenizer SHA-256';
  const baseManifest=await source.json(`${basePrefix}/result.json`), archive=await tokenizer.json('Ethiel-7B-351/archive.json');
  check(baseManifest?.exactFirstPass && baseManifest.round===24 && baseManifest.checkpoint?.sha256===baseSha &&
    archive?.parameters===351085056,'Invalid starting checkpoint provenance');
  const base=join(out,'base.ethckpt'), tok=join(out,'tokenizer.ethtok'), train=join(out,'probe.ethdata'), t=['--tokenizer',tok];
  const fetchFile=async(h,path,dest,facts)=>{await h.download(path,dest);await verifyLocalFile(dest,{...facts,file:path});};
  await fetchFile(tokenizer,'Ethiel-7B-351/tokenizer.ethtok',tok,archive.files['tokenizer.ethtok']);
  await fetchFile(source,`${basePrefix}/global.ethckpt`,base,baseManifest.checkpoint);
  const identity=fields(run(bin,['inspect',...t,'--checkpoint',base]));
  check(identity.phase==='pretrain' && identity.optimizer==='0' && identity.parameters==='351085056','Wrong model for the diagnostic');
  phase='prepare and audit 32 assistant-masked examples';
  const lines=data.map(r=>`user:${escape(r.prompt)}\tassistant:${escape(r.reference)}`);
  const ts=lines.join('\n')+'\n', nativeInput=lines.map((line,i)=>`${data[i].id}\t${line}`).join('\n')+'\n';
  const kept=run(bin,['filter-sft',...t,'--context','192'],{input:ts,stdio:['pipe','pipe','inherit']});
  check(kept===ts,'A fixture row would be truncated');
  run(bin,['prepare',...t,'--phase','sft','--context','192','--input','-','--out',train],{input:ts,stdio:['pipe','pipe','inherit']});
  const prepared=datasetInfo(bin,tok,train);
  check(prepared.phase==='sft'&&prepared.records===32&&prepared.targets>32,'Bad prepared dataset');
  const report={protocol:'ethiel.step2.fitting-probe.v1',baseRev,baseSha,fixture:data,prepared:{...prepared,...await fileFacts(train)},
    config:settings,rules:{maxUpdates:max,interval,requiredCorrectAndEot:threshold,consecutive:2,maxNew,hardSeconds},checks:[],stopReason:null};
  const summary=join(out,'report.json'), log=join(out,'updates.log');
  async function save() {await writeFile(`${summary}.new`,JSON.stringify(report,null,2)+'\n');await rename(`${summary}.new`,summary);}
  announce('Step 2 verified disposable inputs',{baseRev,baseSha,records:prepared.records,assistantTargetsPerPass:prepared.targets,config:settings});
  await save();
  async function evaluate(step,ckpt,trainTrace) {
    const scores=fields(run(bin,['eval',...t,'--checkpoint',ckpt,'--data',train]));
    check(Number(scores.records)===32 && Number(scores.targets)===prepared.targets && Number.isFinite(+scores.nll),'Incomplete seen loss');
    const lines=run('./build/diagnose-sft',[tok,ckpt,String(maxNew),'1'],{input:nativeInput,stdio:['pipe','pipe','inherit']}).trimEnd().split('\n');
    const byId=new Map(data.map(r=>[r.id,{...r}]));
    for(const line of lines) {
      const [kind,id,a,b,c,d]=line.split('\t');
      if(kind==='model') {
        check(id===(step===0?'pretrain':'sft') && a==='351085056' && b==='6','Unexpected diagnostic model metadata'); continue;
      }
      const r=byId.get(id); check(r,'Unknown probe ID');
      if(kind==='probe') {
        check(Number.isFinite(+b) && +b<.001 && +c>=1 && +d>=1,'Cached vs full reference check failed');
        Object.assign(r,{prefixTokens:+a,cacheLogitDelta:+b,firstAnswerRank:+c,referenceEotRank:+d});
      } else {
        check(kind==='answer'&&a==='0'&&['eot','cap'].includes(c),'Unexpected generation record');
        const answer=Buffer.from(d??'','hex').toString('utf8');
        Object.assign(r,{answer,generatedTokens:+b,stop:c,exact:norm(answer)===norm(r.reference)});
      }
    }
    const rows=[...byId.values()];
    check(rows.every(r=>r.firstAnswerRank && typeof r.exact==='boolean'),'Missing free-running answers');
    // Exercise the production CLI independently of the batch diagnostic at baseline and the final scheduled limit.
    if(step===0 || step===max) {
      const row=rows[0];
      const answer=run(bin,['chat',...t,'--checkpoint',ckpt,'--prompt',row.prompt,'--max-new',String(maxNew),'--temperature','0']).replace(/\n$/,'');
      check(answer===row.answer,'Greedy diagnostic disagrees with the production CLI');
    }
    const ranks=rows.map(r=>r.firstAnswerRank).sort((a,b)=>a-b);
    const stats={step,seenLoss:+scores.nll,exact:rows.filter(r=>r.exact).length,exactWithEot:rows.filter(r=>r.exact&&r.stop==='eot').length,
      eot:rows.filter(r=>r.stop==='eot').length,firstAnswerRank1:ranks.filter(x=>x===1).length,medianFirstAnswerRank:(ranks[15]+ranks[16])/2,
      byGroup:Object.fromEntries(['entity','numeric','instruction','unanswerable'].map(g=>[g,rows.filter(r=>r.group===g&&r.exact&&r.stop==='eot').length])),
      trainTrace,elapsedSeconds:elapsed()};
    report.checks.push({...stats,answers:rows});
    await save();
    // A small number of checkpoints is guaranteed to be visible in the Actions annotations.
    if(step%64===0 || stats.exactWithEot>=threshold) announce('Step 2 fitting check',stats);
    return stats;
  }
  phase='untuned baseline free generation';
  await evaluate(0,base,null);
  let step=0, streak=0, previous;
  while(step<max && streak<2) {
    const remaining=hardSeconds-elapsed();
    if(remaining<90) {report.stopReason='elapsed-cap';break;}
    const goal=step+interval, saveOptimizer=join(out,'optimizer-next.ethckpt'), latest=join(out,'optimizer.ethckpt');
    const args=previous?['resume','--from',latest]:['finetune','--from',base,'--config',config];
    phase=`train updates ${step+1}-${goal}`;
    const trace=run(bin,[...args,...t,'--data',train,'--out',saveOptimizer,'--until',String(goal),'--save-every','0',
      '--log-every','1','--seconds',String(remaining-45)],{timeout:Math.max(240000,remaining*1000)});
    await appendFile(log,trace);
    const rows=trace.split('\n').filter(l=>l.startsWith('train step=')).map(fields);
    check(rows.length>0 && rows.length<=interval && rows.every((r,i)=>+r.step===step+i+1 && +r.targets>0 && Number.isFinite(+r.nll) &&
      Number.isFinite(+r.grad_norm)&&+r.grad_norm>0),'No valid optimizer progress or gradient');
    step+=rows.length;
    const targets=rows.reduce((sum,r)=>sum+Number(r.targets),0);
    check(step!==goal || targets===prepared.targets,'A full 32-update pass must account for every target');
    await rename(saveOptimizer,latest); previous=true;
    phase=`verify weights and free generation at step ${step}`;
    const weights=join(out,'eval.ethckpt');
    run(bin,['export',...t,'--checkpoint',latest,'--out',weights]);
    const state=fields(run(bin,['inspect',...t,'--checkpoint',weights]));
    check(+state.step===step&&state.phase==='sft'&&state.optimizer==='0','Optimizer handoff does not match trained step');
    const stats=await evaluate(step,weights,{targets,trainNll:rows.reduce((sum,r)=>sum+Number(r.targets)*Number(r.nll),0)/targets,
      minGradientNorm:Math.min(...rows.map(r=>+r.grad_norm)),maxGradientNorm:Math.max(...rows.map(r=>+r.grad_norm)),scheduled:step===goal});
    await rm(weights);
    streak=step===goal&&stats.exactWithEot>=threshold?streak+1:0;
    if(step!==goal) {report.stopReason='elapsed-cap';break;}
  }
  report.stopReason??=streak>=2?'fit-pass':'update-cap';
  report.completedUpdates=step; report.consecutivePasses=streak;
  await save();
  const rows=report.checks.map(x=>`| ${x.step} | ${x.seenLoss.toFixed(4)} | ${x.exactWithEot}/32 | ${x.medianFirstAnswerRank} |`);
  const best=Math.max(...report.checks.map(x=>x.exactWithEot));
  const terminal={stopReason:report.stopReason,step,consecutivePasses:streak,bestExactWithEot:best,checks:report.checks.map(({step,seenLoss,exactWithEot,medianFirstAnswerRank})=>[step,seenLoss,exactWithEot,medianFirstAnswerRank])};
  announce('Step 2 fitting decision',terminal);
  if(process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY,
    `## Step 2: ${report.stopReason}\n\n${step} updates; ${streak} consecutive passing checks. Seen fixture only.\n\n| Step | Seen loss | Exact and EOT | Median first rank |\n|---:|---:|---:|---:|\n${rows.join('\n')}\n\nNo weights published. Step 3 not started.\n`);
} catch(e) {
  console.error(`::error title=Step 2 infrastructure or verification failure::${phase}: ${e.message.split('\n')[0].replace(/https?:\/\/\S+/g,'[url]')}`);
  process.exitCode=1;
}
