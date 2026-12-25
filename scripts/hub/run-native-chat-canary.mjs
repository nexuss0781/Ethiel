// One CPU-only, prespecified decision tree. All checkpoints stay in scratch.
import {execFileSync,spawnSync} from 'node:child_process';
import {appendFile,mkdir,rename,rm,statfs,writeFile} from 'node:fs/promises';
import {performance} from 'node:perf_hooks';
import {join} from 'node:path';
import {Hub} from './transport.mjs';
import {check,datasetInfo,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';
import {materializeCoherence,validateCoherence} from './prepare-language-coherence.mjs';
import {stageOneB} from './stage-one-b.mjs';
import {escape,norm} from './fitting-fixture.mjs';
import {canary,oneTrain,oneValidation,multiTrain,multiValidation} from './native-chat-canary-data.mjs';

const [out,localTok]=process.argv.slice(2);
const baseRev='4c752474e7c864ab504fbb9d48f7a2a7e4d68cbd', repo=stageOneB.modelRepo;
const basePath=`runs/${stageOneB.series}/pretrain/round-0024`;
const baseSha='ea5ba75e1e8d17779a23b43e86aa82faab7582daa2333df59664b3f8815311f1';
const tokenizerPath='Ethiel-7B-351/tokenizer.ethtok';
const b='./build/ethiel', start=performance.now();
const opt={dense:{steps:1024,batch:1,warmup:16,lr:.003,min_lr:.00075,seed:42},
  canary:{steps:256,batch:1,warmup:16,lr:.0003,min_lr:.000075,seed:42},
  one:{steps:192,batch:1,warmup:16,lr:.00015,min_lr:.0000375,seed:42},
  multi:{steps:144,batch:1,warmup:12,lr:.0001,min_lr:.000025,seed:42}};
const arch={context:192,dim:96,layers:2,heads:4,kv_heads:2,hidden:256};
const rules={canary:{interval:32,pairs:8,consecutive:2,maxNew:12},one:{grounded:6,pairs:3,instructions:6,maxProseNllIncrease:.15},
  multi:{eachGroup:3,retainOneTurnGate:true,maxProseNllIncrease:.15},proseValidationLimit:16,controllerMinutes:74};
const elapsed=()=>Math.round((performance.now()-start)/1000);
const notice=(title,obj)=>console.log(`::notice title=${title}::${JSON.stringify(obj).replace(/%/g,'%25')}`);
const fields=s=>Object.fromEntries(s.trim().split(/\s+/).filter(x=>x.includes('=')).map(x=>x.split('=')));
const stepRows=text=>text.split('\n').filter(l=>l.startsWith('train step=')).map(fields);
const conf=(s)=>Object.entries(s).map(([k,v])=>`${k}=${v}`).join('\n')+'\n';
const tsv=r=>`user:${escape(r.user)}\tassistant:${escape(r.follow?r.first:r.answer)}`+
  (r.follow?`\tuser:${escape(r.follow)}\tassistant:${escape(r.answer)}`:'');
const run=(bin,args,input,limit=240000)=>execFileSync(bin,args,{input,encoding:'utf8',stdio:[input===undefined?'ignore':'pipe','pipe','inherit'],
  timeout:Math.max(1,Math.min(limit,74*60*1000-(performance.now()-start)))});
let phase='setup',save,report;
try {
  check(out,'Usage: run-native-chat-canary.mjs OUTPUT_DIR [LOCAL_TOKENIZER_FOR_DENSE_ONLY]');
  await mkdir(out,{recursive:true});
  const dest=join(out,'report.json'), tok=localTok??join(out,'tokenizer.ethtok'), a=['--tokenizer',tok];
  const checkPairDefinitions=rows=>{
    const pairs=new Map();
    for(const r of rows.filter(r=>r.pair!==undefined)) pairs.set(r.pair,[...(pairs.get(r.pair)??[]),r]);
    for(const [x,y,...extra] of pairs.values()) check(y&&!extra.length&&x.answer!==y.answer&&
      x.user.replace(x.answer,'[FACT]')===y.user.replace(y.answer,'[FACT]'),'Not a one-fact contrast pair');
    return pairs.size;
  };
  const frequencies=Object.fromEntries(canary.map(r=>[r.answer,canary.filter(x=>x.answer===r.answer).length]));
  check(canary.length===16&&new Set(canary.map(r=>r.user)).size===16&&checkPairDefinitions(canary)===8&&
    Object.keys(frequencies).length===8&&Object.values(frequencies).every(n=>n===2),'Invalid balanced canary');
  check(checkPairDefinitions(oneValidation)===4&&oneTrain.length===48&&oneValidation.length===16&&
    multiTrain.length===36&&multiValidation.length===12,'Pilot coverage mismatch');
  for(const [train,validation] of [[oneTrain,oneValidation],[multiTrain,multiValidation]]) {
    const training=new Set(train.map(tsv));
    check(validation.every(r=>!training.has(tsv(r))),'Validation row leaked into training');
  }
  report={schema:'ethiel.native-chat-canary.v1',rules,opt,arch,fixtures:{canary,oneTrain,oneValidation,multiTrain,multiValidation},stages:{},decision:null};
  save=async()=>{await writeFile(`${dest}.new`,JSON.stringify(report,null,2)+'\n');await rename(`${dest}.new`,dest);};
  const finish=async(decision)=>{report.decision=decision;report.elapsedSeconds=elapsed();await save();
    notice('Native conversational readiness decision',{decision,elapsedSeconds:elapsed()});};
  async function receive(h,path,dest,facts) {await h.download(path,dest);await verifyLocalFile(dest,{...facts,file:path});}
  if(!localTok) {
    phase='verify tokenizer';
    const h=new Hub('model',repo,stageOneB.modelRevision), archive=await h.json('Ethiel-7B-351/archive.json');
    check(archive?.parameters===351085056,'Unexpected tokenizer archive');
    await receive(h,tokenizerPath,tok,archive.files['tokenizer.ethtok']);
    report.tokenizerRevision=stageOneB.modelRevision;
  }
  report.tokenizer=await fileFacts(tok);
  await save();
  async function prepare(name,rows) {
    const path=join(out,`${name}.ethdata`), raw=rows.map(tsv).join('\n')+'\n';
    check(run(b,['filter-sft',...a,'--context','192'],raw)===raw,'Fixture truncation');
    run(b,['prepare',...a,'--phase','sft','--context','192','--input','-','--out',path],raw);
    const facts={...datasetInfo(b,tok,path),...await fileFacts(path)};
    check(facts.records===rows.length&&facts.targets>rows.length,'Invalid prepared data coverage');
    return {path,facts};
  }
  function greedy(ckpt,rows) {
    const input=rows.map(r=>`${r.id}\t${tsv(r)}`).join('\n')+'\n';
    const preds=new Map(rows.map(r=>[r.id,{...r}]));
    for(const line of run('./build/diagnose-sft',[tok,ckpt,String(rules.canary.maxNew),'1'],input).trimEnd().split('\n')) {
      const [kind,id,mode,tokens,stop,hex]=line.split('\t');
      if(kind==='model') continue;
      const p=preds.get(id);check(p,'Unknown sample');
      if(kind==='probe') {
        check(+tokens>=0&&+tokens<.001&&+stop>=1,'Native cache parity failed'); p.firstRank=+stop;
      } else {
        check(kind==='answer'&&mode==='0'&&['eot','cap'].includes(stop),'Invalid greedy decode');
        p.generated=Buffer.from(hex??'','hex').toString('utf8'); p.stop=stop;
        p.correct=stop==='eot'&&norm(p.generated)===norm(p.answer);
      }
    }
    const predictions=[...preds.values()];
    check(predictions.every(r=>r.firstRank&&typeof r.correct==='boolean'),'Missing greedy rows');
    const groups=Object.fromEntries([...new Set(rows.map(r=>r.group))].map(g=>[g,predictions.filter(r=>r.group===g&&r.correct).length]));
    const pairs=new Set(rows.filter(r=>r.pair!==undefined).map(r=>r.pair));
    return {exact:predictions.filter(p=>p.correct).length,eot:predictions.filter(p=>p.stop==='eot').length,
      completePairs:[...pairs].filter(i=>predictions.filter(p=>p.pair===i).every(p=>p.correct)).length,groups,predictions};
  }
  function dialogues(ckpt,rows) {
    // Production chat maintains the actual previous generated response in its KV cache.
    const input=rows.flatMap(r=>[r.user,r.follow,'/reset']).join('\n')+'\n/quit\n';
    const p=spawnSync(b,['chat',...a,'--checkpoint',ckpt,'--max-new','12','--temperature','0'],
      {input,encoding:'utf8',timeout:Math.max(1,Math.min(240000,74*60*1000-(performance.now()-start)))});
    check(p.status===0,'Native interactive chat failed or timed out');
    // The double prompt emitted by /reset separates independent dialogues.
    const chunks=p.stdout.split('you> you> ');
    check(chunks.length===rows.length+1&&chunks.at(-1)==='','Unexpected native interactive framing');
    const limited=(p.stderr.match(/generation stopped at/g)??[]).length;
    check(!/Turn leaves no generation room/.test(p.stderr),'Native chat context limit');
    const predictions=rows.map((r,i)=>{
      const turns=chunks[i].split('assistant> ').slice(1).map(s=>s.replace(/\nyou> $/,'').replace(/\n$/,''));
      check(turns.length===2,'Expected two generated assistant turns');
      return {...r,turns,exact:norm(turns[0])===r.first&&norm(turns[1])===r.answer};
    });
    return {capCount:limited,groups:Object.fromEntries([...new Set(rows.map(r=>r.group))].map(g=>[g,predictions.filter(r=>r.group===g&&r.exact).length])),predictions};
  }
  function loss(ckpt,path,limit) {
    const r=fields(run(b,['eval',...a,'--checkpoint',ckpt,'--data',path,...(limit?['--limit',String(limit)]:[])]));
    check(Number.isFinite(+r.nll)&&+r.records>0&&+r.targets>0,'Invalid evaluation');
    return {nll:+r.nll,records:+r.records,targets:+r.targets};
  }
  const canarySet=await prepare('canary',canary);
  async function fit(name,base,set,interval,score,gate) {
    phase=`${name} baseline`;
    const stage=report.stages[name]={dataset:set.facts,checks:[]};
    if(score) stage.checks.push({step:0,seenLoss:loss(base,set.path).nll,...score(base)});
    await save();
    const config=join(out,`${name}.conf`), optPath=join(out,`${name}-optimizer.ethckpt`), next=join(out,`${name}-next.ethckpt`);
    const result=join(out,`${name}-scratch.ethckpt`);
    await writeFile(config,conf(opt[name]));
    let streak=0;
    for(let step=interval;step<=opt[name].steps;step+=interval) {
      phase=`${name} updates ${step-interval+1}-${step}`;
      const trace=run(b,[...(step===interval?['finetune','--from',base,'--config',config]:['resume','--from',optPath]),
        ...a,'--data',set.path,'--out',next,'--until',String(step),'--save-every','0','--log-every','1'],undefined,720000);
      await appendFile(join(out,'updates.log'),`\n# ${phase}\n${trace}`);
      const u=stepRows(trace);
      check(u.length===interval&&u.every((r,i)=>+r.step===step-interval+i+1&&+r.targets>0&&Number.isFinite(+r.nll)&&
        Number.isFinite(+r.grad_norm)&&+r.grad_norm>0),'Incomplete or invalid optimizer trace');
      const expected=interval/set.facts.records;
      if(Number.isInteger(expected)) check(u.reduce((sum,r)=>sum+Number(r.targets),0)===expected*set.facts.targets,'Target accounting mismatch');
      await rename(next,optPath);
      phase=`${name} check ${step}`;
      run(b,['export',...a,'--checkpoint',optPath,'--out',result]);
      const state=fields(run(b,['inspect',...a,'--checkpoint',result]));
      check(+state.step===step&&state.phase==='sft'&&state.optimizer==='0','Wrong evaluated weights');
      stage.completedUpdates=step;
      if(score) {
        const m={step,seenLoss:loss(result,set.path).nll,...score(result)};
        stage.checks.push(m);
        streak=gate(m)?streak+1:0;
        if(name!=='dense'||step%128===0||streak>0) notice(`${name} contrast score`,{step,exact:m.exact,pairs:m.completePairs,eot:m.eot,nll:m.seenLoss});
      }
      await save();
      if(streak>=rules.canary.consecutive) break;
    }
    stage.stop=score?(streak>=rules.canary.consecutive?'pass':'update-cap'):'update-cap';
    await rm(optPath);
    await save();
    return result;
  }
  const denseInit=join(out,'dense-init.ethckpt'), denseConfig=join(out,'dense-init.conf');
  await writeFile(denseConfig,conf({...arch,...opt.dense}));
  run(b,['init',...a,'--config',denseConfig,'--out',denseInit]);
  const score=ckpt=>greedy(ckpt,canary), gate=m=>m.completePairs===8&&m.exact===16;
  await fit('dense',denseInit,canarySet,32,score,gate);
  if(report.stages.dense.stop!=='pass') await finish('no-go: dense control did not prove fixture learnability');
  else if(localTok) await finish('local smoke: dense gate passed; Stage 1B not requested');
  else {
    phase='verify disposable Stage 1B base';
    const fs=await statfs(out);check(fs.bavail*fs.bsize>=12_500_000_000,'Insufficient disposable disk');
    const baseHub=new Hub('model',repo,baseRev), meta=await baseHub.json(`${basePath}/result.json`);
    check(meta?.exactFirstPass&&meta.round===24&&meta.checkpoint?.sha256===baseSha,'Wrong Stage 1B lineage');
    const base=join(out,'base.ethckpt');await receive(baseHub,`${basePath}/global.ethckpt`,base,meta.checkpoint);
    const state=fields(run(b,['inspect',...a,'--checkpoint',base]));
    check(state.phase==='pretrain'&&state.optimizer==='0'&&state.parameters==='351085056','Wrong base checkpoint architecture');
    report.base={baseRev,baseSha};
    const candidate=await fit('canary',base,canarySet,32,score,gate);
    if(report.stages.canary.stop!=='pass') await finish('no-go: Stage 1B missed the contrast-pair fitting gate');
    else {
      phase='prepare pinned prose retention validation';
      const source=new Hub('model',repo,stageOneB.datasetRevision);
      const manifest=validateCoherence(await source.json('inputs/language-coherence/v1/pretrain.json'),'pretrain');
      const prose=join(out,'prose-validation.ethdata');
      report.prose={facts:await materializeCoherence(manifest,'validation',prose,tok,b),
        base:loss(base,prose,rules.proseValidationLimit),canary:loss(candidate,prose,rules.proseValidationLimit)};
      await save();
      await rm(base);
      const survivesProse=x=>x.records===report.prose.base.records&&x.targets===report.prose.base.targets&&
        x.nll<=report.prose.base.nll+rules.one.maxProseNllIncrease;
      const passesOne=m=>m.groups.grounded>=rules.one.grounded&&m.completePairs>=rules.one.pairs&&m.groups.instruction>=rules.one.instructions;
      report.oneTurnBefore=greedy(candidate,oneValidation);
      await save();
      const one=await fit('one',candidate,await prepare('one',oneTrain),48);
      await rm(candidate);
      phase='one-turn held-out answer and prose gates';
      report.oneTurn={score:greedy(one,oneValidation),prose:loss(one,prose,rules.proseValidationLimit)};
      const oneOK=passesOne(report.oneTurn.score)&&survivesProse(report.oneTurn.prose);
      notice('One-turn pilot gates',{pass:oneOK,groups:report.oneTurn.score.groups,pairs:report.oneTurn.score.completePairs,prose:report.oneTurn.prose,baseProse:report.prose.base});
      await save();
      if(!oneOK) await finish('no-go: one-turn pilot did not clear held-out answers and prose retention');
      else {
        report.multiTurnBefore=dialogues(one,multiValidation);
        await save();
        const multi=await fit('multi',one,await prepare('multi',multiTrain),36);
        phase='native multi-turn held-out and retention gates';
        report.multiTurn={score:dialogues(multi,multiValidation),one:greedy(multi,oneValidation),prose:loss(multi,prose,rules.proseValidationLimit)};
        const m=report.multiTurn;
        const multiOK=m.score.capCount===0&&Object.values(m.score.groups).every(n=>n>=rules.multi.eachGroup)&&passesOne(m.one)&&survivesProse(m.prose);
        notice('Native multi-turn pilot gates',{pass:multiOK,groups:m.score.groups,capCount:m.score.capCount,oneTurn:m.one.groups,prose:m.prose});
        await finish(multiOK?'pilot-green: keep model size fixed; next compare data and compute, not scale':'no-go: native multi-turn or retention gate missed');
      }
    }
  }
} catch(e) {
  if(report) {
    report.decision='inconclusive: infrastructure or verification stop';report.failurePhase=phase;
    try {await save();} catch { /* Preserve the original failure. */ }
  }
  console.error(`::error title=Native chat canary stopped::${phase}: ${e.message.split('\n')[0].replace(/https?:\/\/\S+/g,'[url]')}`);
  process.exitCode=1;
}
