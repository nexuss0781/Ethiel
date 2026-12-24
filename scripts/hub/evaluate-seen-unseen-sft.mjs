// Step 1 only: pinned checkpoints and corpus, read-only on the Hub; no optimizer is invoked.
import {execFileSync} from 'node:child_process';
import {appendFile,mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {Hub} from './transport.mjs';
import {check,digest,verifyLocalFile} from './dataset-metadata.mjs';
import {materializeCoherence,validateCoherence} from './prepare-language-coherence.mjs';

const repo='Nexuss0781/ethiel', prepared='358b84dfb565982d640a725fc0fdacd058417fcc';
const revisions={base:'4c752474e7c864ab504fbb9d48f7a2a7e4d68cbd',sft:'f1611fb7d8c49d4ac8ad7d50145faa9bdd7a31cd'};
const basePath='runs/wikipedia-en-moe-stage01b-coherence/pretrain/round-0024';
const sftPath='runs/wikipedia-en-moe-stage01b-final-sft/sft/run-51253101683/window-03';
const baseSha='ea5ba75e1e8d17779a23b43e86aa82faab7582daa2333df59664b3f8815311f1';
const sftSha='acf3020a1492e643f30e3769874813a2dd88015413ac3cb93472e274ef5feb6e';
const out=process.argv[2], bin='./build/ethiel', modes=['greedy','sample42','sample137'];
const esc=s=>s.replace(/[\\\r\n\t]/g,c=>({'\\':'\\\\','\r':'\\r','\n':'\\n','\t':'\\t'}[c]));
const norm=s=>s.normalize('NFKC').toLowerCase().trim().replace(/[.!?]+$/,'').replace(/\s+/g,' ').trim();
const announce=(title,x)=>console.log(`::notice title=${title}::${JSON.stringify(x).replace(/%/g,'%25')}`);
const matches=(a,b)=>a.group===b.group;
const cli=(cmd,args,extra={})=>execFileSync(cmd,args,{encoding:'utf8',timeout:240000,...extra});
const wrapper=(context,question)=>`Read the passage and answer the question using only the passage.\\n\\nPassage: ${context}\\n\\nQuestion: ${question}`.normalize('NFC').trim();
const ident=r=>`${r.path}:${r.index}`;
const hashKey=r=>digest(`ethiel-seen-unseen-v1:${ident(r)}`);
const byHash=(a,b)=>hashKey(a).localeCompare(hashKey(b));
const references=r=>[...new Set([r.answer,...r.alternatives.map(a=>a.normalize('NFC').trim()).filter(a=>a&&r.context.normalize('NFC').includes(a))])];
function eligible(r) {
  return r.context.length<=1250 && r.answer.length<=60 && r.prompt===wrapper(r.context,r.question);
}
function alternate(r) {
  // Use a unique literal span and preserve the question. Require test aliases to refer to that span.
  const old=r.answer, q=r.question.trim();
  let type, next;
  if(/^(1[0-9]{3}|20[0-9]{2})$/.test(old)) {type='year';next=String(Number(old)+3);}
  else if(/^how many\b/i.test(q) && /^[2-9][0-9]?$/.test(old)) {type='count';next=String(Number(old)+3);}
  else if(/^[A-Z][\p{L}.'’ -]{2,42}$/u.test(old) && /^who\b/i.test(q)) {type='person';next='Ari Vale';}
  else if(/^[A-Z][\p{L}.'’ -]{2,42}$/u.test(old) && /^where\b/i.test(q)) {type='place';next='Riverton';}
  else return null;
  const context=r.context.normalize('NFC'), at=context.indexOf(old);
  const wordChar=c=>c && /[\p{L}\p{N}]/u.test(c);
  if(at<0 || context.indexOf(old,at+old.length)>=0 || wordChar(context[at-1]) || wordChar(context[at+old.length]) ||
    norm(q).includes(norm(old)) || norm(context).includes(norm(next)) || norm(q).includes(norm(next))) return null;
  if(references(r).some(a=>!norm(a).includes(norm(old)) && !norm(old).includes(norm(a)))) return null;
  const prompt=wrapper(context.slice(0,at)+next+context.slice(at+old.length),r.question);
  check(prompt!==r.prompt && prompt.replace(next,old)===r.prompt,'Counterfactual changed more than one item');
  return {prompt,references:[next],oldAnswer:old,editType:type};
}
function pick(seen,unseen) {
  check(seen.length===2000 && unseen.length===80,'Unexpected SQuAD role counts');
  const trainGroups=new Set(seen.map(r=>r.group));
  const trainPrompts=new Set(seen.map(r=>r.prompt));
  check(unseen.every(r=>!trainGroups.has(r.group) && !trainPrompts.has(r.prompt)), 'SQuAD holdout overlaps SFT training');
  const left=seen.filter(eligible).sort(byHash), right=unseen.filter(eligible).sort(byHash), pairs=[];
  const edits=new Map([...left,...right].map(r=>[ident(r),alternate(r)]));
  const used=new Set(), buckets=[['editable',4,r=>Boolean(edits.get(ident(r)))],['who',2,r=>/^who\b/i.test(r.question)],
    ['where',2,r=>/^where\b/i.test(r.question)],['what',2,r=>/^what\b/i.test(r.question)],['other',2,r=>! /^(who|where|what)\b/i.test(r.question)]];
  for(const [type,max,condition] of buckets) {
    let count=0;
    for(const b of right.filter(condition)) {
      if(count>=max || used.has(ident(b))) continue;
      const distance=a=>Math.abs(a.context.length-b.context.length)+3*Math.abs(a.answer.length-b.answer.length);
      const a=left.filter(a=>condition(a)&&!used.has(ident(a))&&!matches(a,b)&&norm(a.answer)!==norm(b.answer)&&
        (type!=='editable'||edits.get(ident(a)).editType===edits.get(ident(b)).editType))
        .sort((x,y)=>distance(x)-distance(y)||byHash(x,y))[0];
      if(!a) continue;
      used.add(ident(a)); used.add(ident(b)); ++count;
      pairs.push({type,seen:a,unseen:b});
    }
  }
  const counts={eligibleSeen:left.length,eligibleUnseen:right.length,editableSeen:left.filter(r=>edits.get(ident(r))).length,
    editableUnseen:right.filter(r=>edits.get(ident(r))).length,pairs:pairs.length,editablePairs:pairs.filter(p=>p.type==='editable').length};
  announce('Seen vs unseen selection audit',counts);
  check(counts.pairs>=6 && counts.editablePairs>=2,'Too few matched or safely editable prompts');
  return pairs;
}
let phase='initialize';
try {
  check(out,'Missing output directory'); await mkdir(out,{recursive:true});
  phase='verify immutable corpus, model metadata, and tokenizer';
  const corpus=new Hub('model',repo,prepared), baseHub=new Hub('model',repo,revisions.base), sftHub=new Hub('model',repo,revisions.sft);
  const manifest=validateCoherence(await corpus.json('inputs/language-coherence/v1/sft.json'),'sft');
  const base=await baseHub.json(`${basePath}/result.json`), sft=await sftHub.json(`${sftPath}/handoff.json`);
  check(base?.exactFirstPass && base.round===24 && base.checkpoint?.sha256===baseSha&&sft?.finished&&sft.bestStep===5000&&
    sft.baseSha256===baseSha&&sft.sourceRevision===prepared&&sft.files?.['best-step-5000.ethckpt']?.sha256===sftSha,'Unverified checkpoint lineage');
  const tok=join(out,'tokenizer.ethtok'), models={base:join(out,'base.ethckpt'),sft:join(out,'sft.ethckpt')};
  async function receive(hub,remote,file,facts) {await hub.download(remote,file);await verifyLocalFile(file,{...facts,file:remote});}
  await receive(new Hub('model',repo,manifest.tokenizer.revision),`${manifest.tokenizer.folder}/tokenizer.ethtok`,tok,manifest.tokenizer);
  phase='rebuild and hash the exact SFT train and test splits';
  const rows={}, facts={};
  for(const role of ['train','test']) {
    facts[role]=await materializeCoherence(manifest,role,join(out,`${role}.ethdata`),tok,bin,verified=>{rows[role]=verified;});
  }
  check(facts.train.records===5000 && facts.train.targets===605497 && facts.test.records===200 && facts.test.targets===25427,
    'Unexpected audited train/test coverage');
  phase='select paired prompts without model output';
  const pairs=pick(rows.train,rows.test), items={};
  const allOriginals=new Set([...rows.train,...rows.test].map(r=>r.prompt));
  for(const [i,p] of pairs.entries()) for(const role of ['seen','unseen']) {
    const row=p[role], id=`p${i+1}-${role}`, refs=references(row);
    items[id]={role,pair:i+1,type:p.type,prompt:row.prompt,references:refs,source:{split:row.role,path:row.path,index:row.index}};
    if(p.type==='editable') {
      const cf=alternate(row);
      check(cf && !allOriginals.has(cf.prompt),'Invalid or known counterfactual input');
      items[`${id}-edited`]={...items[id],...cf,originalId:id};
    }
  }
  const input=Object.entries(items).map(([id,r])=>`${id}\tuser:${esc(r.prompt)}\tassistant:${esc(r.references[0])}`).join('\n')+'\n';
  for(const [which,hub,path,modelFacts,expectedPhase] of [['base',baseHub,`${basePath}/global.ethckpt`,base.checkpoint,'pretrain'],
    ['sft',sftHub,`${sftPath}/best-step-5000.ethckpt`,sft.files['best-step-5000.ethckpt'],'sft']]) {
    phase=`generate using verified ${which} weights`;
    await receive(hub,path,models[which],modelFacts);
    const stdout=cli('./build/diagnose-sft',[tok,models[which]],{input});
    for(const line of stdout.trimEnd().split('\n')) {
      const [kind,id,a,b,c,d]=line.split('\t');
      if(kind==='model') {check(id===expectedPhase&&Number(a)===351085056&&Number(b)===6,'Wrong checkpoint or delimiter');continue;}
      const item=items[id]; check(item,'Unknown diagnostic item');
      if(kind==='probe') {
        check(Number(a)>0&&Number.isFinite(+b)&&+b>=0&&+b<0.001&&+c>=1&&+d>=1,'Invalid prefix, cache parity, or rank');
        item[which]={promptTokens:+a,cacheDelta:+b,firstRank:+c,referenceEotRank:+d,answers:{}};
      } else {
        check(kind==='answer'&&modes[+a]&&['eot','cap'].includes(c),'Invalid diagnostic generation record');
        const text=Buffer.from(d??'','hex').toString('utf8');
        item[which].answers[modes[+a]]={text,tokens:+b,stop:c,pass:item.references.some(r=>norm(r)===norm(text))};
      }
    }
    const probe=items['p1-seen'];
    const actual=cli(bin,['chat','--tokenizer',tok,'--checkpoint',models[which],'--prompt',probe.prompt,'--max-new','32','--temperature','0','--seed','42']);
    check(actual.replace(/\n$/,'')===probe[which].answers.greedy.text,'Probe disagrees with native chat CLI');
    check(Object.values(items).every(r=>modes.every(m=>r[which]?.answers[m])),'Incomplete model results');
  }
  phase='score and save';
  const all=Object.values(items), metrics={};
  const median=list=>{const x=[...list].sort((a,b)=>a-b), i=Math.floor(x.length/2);return x.length%2?x[i]:(x[i-1]+x[i])/2;};
  for(const w of Object.keys(models)) {
    const summarize=group=>({count:group.length,medianFirstRank:median(group.map(r=>r[w].firstRank)),medianReferenceEotRank:median(group.map(r=>r[w].referenceEotRank)),
      ...Object.fromEntries(modes.map(m=>[m,{exact:group.filter(r=>r[w].answers[m].pass).length,eot:group.filter(r=>r[w].answers[m].stop==='eot').length}]))});
    const subset=(role,edits)=>all.filter(x=>x.role===role&&Boolean(x.originalId)===edits);
    const edited=all.filter(r=>r.originalId);
    metrics[w]={seen:summarize(subset('seen',false)),unseen:summarize(subset('unseen',false)),
      editedSeen:summarize(subset('seen',true)),editedUnseen:summarize(subset('unseen',true)),
      pairedEdits:Object.fromEntries(modes.map(m=>[m,{total:edited.length,
        bothCorrect:edited.filter(r=>r[w].answers[m].pass&&items[r.originalId][w].answers[m].pass).length,
        staleOldAnswer:edited.filter(r=>norm(r[w].answers[m].text)===norm(r.oldAnswer)).length}])),
      cacheMaxDelta:Math.max(...all.map(r=>r[w].cacheDelta))};
  }
  const report={protocol:'ethiel.sft-seen-unseen.v1',prepared,revisions,splitFacts:facts,source:manifest.sources.squad,
    matchedPairs:pairs.length,editablePairs:pairs.filter(p=>p.type==='editable').length,decoding:{maxNew:32,temperature:[0,0.7,0.7],seeds:[42,42,137],topK:30,topP:0.9},metrics,items};
  await writeFile(join(out,'report.json'),JSON.stringify(report,null,2)+'\n');
  announce('Seen vs unseen verified split coverage',{train:facts.train,test:facts.test,matchedPairs:report.matchedPairs,editablePairs:report.editablePairs});
  for(const [w,summary] of Object.entries(metrics)) announce(`Seen vs unseen ${w} results`,summary);
  for(const id of ['p1-seen','p1-seen-edited','p1-unseen','p1-unseen-edited']) {
    const r=items[id]; announce('Seen vs unseen raw example',{id,references:r.references,base:r.base.answers,sft:r.sft.answers});
  }
  if(process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY,
    `## Stage 1: seen vs unseen (no training)\n\n${pairs.length} matched SQuAD pairs, plus ${all.filter(x=>x.originalId).length} edits. Full prompts and output: workflow artifact.\n\n\`\`\`json\n${JSON.stringify(metrics,null,2)}\n\`\`\`\n`);
} catch(e) {
  console.error(`::error title=Seen vs unseen evaluation failed::${phase}: ${e.message.split('\n')[0].replace(/https?:\/\/\S+/g,'[url]')}`);
  process.exitCode=1;
}
