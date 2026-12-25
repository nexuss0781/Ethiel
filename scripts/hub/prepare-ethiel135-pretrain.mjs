// Bounded 10M-target pilot preparation. This program never launches an optimizer.
import {execFileSync} from 'node:child_process';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {canon,inventory,reader} from './audit-ethiel135-data.mjs';
import {check,datasetInfo,digest,fileFacts} from './dataset-metadata.mjs';

async function main() {
const [out,indexDir]=process.argv.slice(2);
check(out&&indexDir,'Usage: node prepare-ethiel135-pretrain.mjs OUT EXCLUSIONS_DIR');
const mixture=await readFile('configs/smollm2-shaped-english-data.json','utf8');
const config=JSON.parse(mixture), plan=config.pretraining, n=plan.pilot_target_tokens;
check(n===10000000 && plan.training_record_context===256 && plan.sources.map(s=>s.percent).join(',')==='60,25,15','Unexpected pilot plan');
const index=JSON.parse(await readFile(join(indexDir,'public-exclusion-manifest.json'),'utf8'));
const rawIndex=await readFile(join(indexDir,'public-exclusion-sha256.txt'),'ascii');
check(index.schema==='ethiel.public-exclusions.v1' && index.protocol==='ethiel-cpu-en-v2' && index.private_suite_accessed===false && index.sha256==='fd36784be5eeaeafef7b2a96ee19d2ada525b857dc1bb4d82b71d631bc398735' && digest(rawIndex)===index.sha256,'Public exclusion index mismatch');
const exclusion=new Set(rawIndex.trimEnd().split('\n'));
check(exclusion.size===index.digests && Object.keys(index.rows_by_task).length>=12,'Exclusion index incomplete');
await mkdir(out,{recursive:true});
const seen=new Set(), anchors=new Set(), domains=new Map(), templates=new Map();
const suspected=/\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\b(?:\d[ .()-]*){10,15}\b/iu;
const boilerplate=/cookie policy|accept all cookies|all rights reserved|subscribe to our newsletter/iu;
const english=new Set('the of and to is in for that on was with as this it by are an be from or at have not'.split(' '));
const rank=x=>digest('ethiel-135m-pilot|42|'+x);
const wordList=text=>text.normalize('NFKC').toLowerCase().match(/[a-z0-9]+/g)??[];
function overlap(words) {
  if(exclusion.has(digest('exact|'+words.join(' ')))) return true;
  for(let j=0;j+8<=words.length;j++) {
    const text=words.slice(j,j+8).join(' ');
    if(text.length>=30 && exclusion.has(digest('gram|'+text))) return true;
  }
  return false;
}
function splitFor(group) {
  const bucket=parseInt(rank(group).slice(0,8),16)%1000;
  return bucket<15?'test':bucket<30?'validation':'train';
}
const safeKeys=['train','validation','test'];
const all=[];
for(const [i,src] of plan.sources.entries()) {
  const target=n*src.percent/100, byteCap=target*7;
  const audit={source:src,rejected:{size:0,english:0,piiOrBoilerplate:0,quality:0,publicOverlap:0,duplicate:0,domainCap:0},scanned:0,bytes:0,files:[],targets:{}};
  const rows=Object.fromEntries(safeKeys.map(k=>[k,[]]));
  const list=await inventory(src,i); audit.license=list.license;
  check(audit.license,'Unresolved source license');
  const files=list.files.map(f=>({f,key:rank(src.config+'|'+f.path)})).sort((a,b)=>a.key.localeCompare(b.key)).map(x=>x.f);
  for(const file of files.slice(0,64)) {
    if(audit.bytes>=byteCap && rows.validation.length>=20 && rows.test.length>=20) break;
    const read=await reader(src,file,i);
    const fields=['text',...read.columns.filter(x=>['id','title','metadata','prompt','format','seed_data'].includes(x))];
    if(i===0) check(fields.includes('metadata'),`FineWeb provenance fields missing; schema: ${read.columns.join(',')}`);
    if(i===1) check(fields.includes('prompt') && fields.includes('format') && fields.includes('seed_data'),'Cosmopedia provenance fields missing');
    const blocks=Math.ceil(read.rows/640);
    const indices=[...new Set([0,1,2].map(j=>parseInt(rank(file.path+'|'+j).slice(0,8),16)%blocks))];
    if(audit.files.length%8===0) console.log(`Source ${i}: projected file ${audit.files.length+1}, accepted ${audit.bytes} bytes so far.`);
    audit.files.push({path:file.path,contentSha256:file.contentSha256,blocks:indices});
    for(const b of indices) {
      if(audit.bytes>=byteCap && rows.validation.length>=20 && rows.test.length>=20) break;
      const first=b*640;
      const got=await read.read(first,Math.min(first+640,read.rows),fields);
      for(const [j,row] of got.entries()) {
        ++audit.scanned;
        const text=typeof row.text==='string'?row.text.normalize('NFC').replace(/\s+/gu,' ').trim():'';
        const size=Buffer.byteLength(text);
        if(size<256||size>32000){++audit.rejected.size;continue;}
        if(suspected.test(text)||boilerplate.test(text)){++audit.rejected.piiOrBoilerplate;continue;}
        const words=wordList(text), common=words.filter(w=>english.has(w)).length;
        if(words.length<36||common<words.length*.11){++audit.rejected.english;continue;}
        let domain='', promptKey='', template='';
        if(i===0) {
          const score=Number(row.metadata?.int_score??row.metadata?.score);
          try {domain=new URL(row.metadata?.url).hostname.toLowerCase().replace(/^www\./,'');} catch {}
          if(!domain||row.metadata?.language!=='en'||Number(row.metadata?.language_score)<.8||!Number.isFinite(score)||score<3){++audit.rejected.quality;continue;}
          if((domains.get(domain)??0)+size>350000){++audit.rejected.domainCap;continue;}
        }
        if(i===1) {
          if(typeof row.prompt!=='string'||!row.prompt.trim()||typeof row.format!=='string'||typeof row.seed_data!=='string'){++audit.rejected.quality;continue;}
          promptKey=digest(canon(row.prompt));
          template=digest(row.format+'|'+words.slice(0,12).join(' '));
          if((templates.get(template)??0)>=12){++audit.rejected.quality;continue;}
        }
        if(i===2 && (row.id==null || typeof row.title!=='string' || !row.title.trim())){++audit.rejected.quality;continue;}
        const hash=digest(canon(text)), a=digest(words.slice(0,20).join(' ')), z=digest(words.slice(-20).join(' '));
        if(seen.has(hash)||anchors.has(a)||anchors.has(z)){++audit.rejected.duplicate;continue;}
        if(overlap(words)){++audit.rejected.publicOverlap;continue;}
        const group=i===2?'wiki-title|'+canon(row.title):i===0?'web-domain|'+domain:'generated-prompt|'+promptKey;
        const split=splitFor(group);
        if(split==='train' ? audit.bytes>=byteCap : rows[split].length>=96) continue;
        seen.add(hash);anchors.add(a);anchors.add(z);
        if(domain) domains.set(domain,(domains.get(domain)??0)+size);
        if(template) templates.set(template,(templates.get(template)??0)+1);
        if(split==='train') audit.bytes+=size;
        rows[split].push({text,hash,group:digest(group),file:file.path,row:first+j,...(i===2?{pageId:String(row.id)}:{})});
      }
    }
  }
  check(audit.bytes>=byteCap && rows.validation.length>=20&&rows.test.length>=20,`Source ${i} exhausted bounded candidates: ${audit.bytes}/${byteCap} bytes, ${rows.validation.length}/${rows.test.length} held-out docs; ${JSON.stringify(audit.rejected)}`);
  console.log(`::notice::Pretraining candidates ${i}: ${audit.bytes} train bytes; ${rows.validation.length} validation and ${rows.test.length} test documents.`);
  all.push({rows,audit,target});
}
const groups=new Map();
for(const {rows} of all) for(const split of safeKeys) for(const row of rows[split]) {
  check(!groups.has(row.group)||groups.get(row.group)===split,'Group crossed a split');
  groups.set(row.group,split);
}
const bin='./build/ethiel';
const run=(args,input)=>execFileSync(bin,args,{input,encoding:'utf8',stdio:[input===undefined?'ignore':'pipe','pipe','inherit'],maxBuffer:100*1024*1024});
const tok=join(out,'tokenizer.ethtok');
const text=(rows)=>rows.map(r=>r.text).join('\n')+'\n';
const seedPath=join(out,'tokenizer-input.tmp');
const seedRows=[];
for(const {rows,target} of all) {
  let bytes=0; const cap=18_000_000*target/n;
  for(const row of rows.train) {if(bytes>=cap) break; seedRows.push(row);bytes+=Buffer.byteLength(row.text);}
}
seedRows.sort((a,b)=>a.hash.localeCompare(b.hash));
await writeFile(seedPath,text(seedRows),{flag:'wx'});
const trained=run(['tokenizer','--input',seedPath,'--out',tok,'--vocab',String(config.target_vocab_entries),'--max-bytes','18100000']);
check(trained.includes(`vocab=${config.target_vocab_entries}\n`),'Native BPE did not reach the exact vocabulary target');
const files={tokenizer:await fileFacts(tok)}, validationContexts={}, selected=Object.fromEntries(safeKeys.map(k=>[k,[]]));
for(const {rows,audit,target} of all) for(const split of safeKeys) {
  const counts=run(['pretrain-lengths','--tokenizer',tok],text(rows[split])).trim().split('\n').map(Number);
  check(counts.length===rows[split].length,'Native target counts do not match candidate rows');
  let total=0;
  for(const [j,row] of rows[split].entries()) {
    const len=counts[j]; check(Number.isSafeInteger(len)&&len>0,'Invalid native target count');
    if(split==='train' && total+len>target) continue;
    selected[split].push({...row,source:audit.source.config}); total+=len;
  }
  if(split==='train') check(target-total<=counts.reduce((a,b)=>Math.max(a,b),0),'Unable to fill the source target quota');
  audit.targets[split]=total;
}
for(const split of safeKeys) {
  const list=selected[split]; list.sort((a,b)=>a.hash.localeCompare(b.hash));
  const expected=all.reduce((t,r)=>t+r.audit.targets[split],0);
  const path=join(out,`${split}.ethdata`);
  run(['prepare','--phase','pretrain','--input','-','--tokenizer',tok,'--out',path,'--context','256'],text(list));
  const actual=datasetInfo(bin,tok,path);
  check(actual.targets===expected,'Readback target mismatch');
  files[split]={...await fileFacts(path),...actual,documents:list.length,
    selectionSha256:digest(list.map(({text,...record})=>JSON.stringify(record)).join('\n'))};
  console.log(`::notice::Native pretraining ${split}: ${list.length} documents, ${actual.records} records, ${actual.targets} targets.`);
  if(split==='validation') for(const context of plan.validation_contexts.filter(c=>c!==plan.training_record_context)) {
    const validation=join(out,`validation-${context}.ethdata`);
    run(['prepare','--phase','pretrain','--input','-','--tokenizer',tok,'--out',validation,'--context',String(context)],text(list));
    const info=datasetInfo(bin,tok,validation);
    check(info.context===context&&info.targets===expected,'Validation repack changed the target set');
    validationContexts[context]={...await fileFacts(validation),...info,selectionSha256:files[split].selectionSha256};
  }
}
await writeFile(join(out,'wiki-groups.tmp'),[...new Set(safeKeys.flatMap(k=>all[2].rows[k].map(r=>r.group)))].sort().join('\n')+'\n',{flag:'wx'});
const report={schema:'ethiel.pretrain-pilot.v1',status:'prepared-no-optimizer',mixtureSha256:digest(mixture),exclusionsSha256:index.sha256,
  vocab:config.target_vocab_entries,tokenizerTrainingMembershipSha256:digest(seedRows.map(r=>r.hash).join('\n')),sources:all.map(x=>x.audit),files,validationContexts,
  limitations:['English, PII and boilerplate are heuristic screens. Exact digests and prefix/suffix anchors do not detect every paraphrase.', 'Source-level license metadata is not a claim of permission to publicly redistribute the prepared content.']};
await writeFile(join(out,'pretraining-pilot-manifest.json'),JSON.stringify(report,null,2)+'\n',{flag:'wx'});
console.log(`::notice::Verified ${report.vocab} native vocab entries; tokenizer SHA-256 ${files.tokenizer.sha256}; train quotas ${all.map(x=>x.audit.targets.train).join('/')}; public overlaps rejected ${all.map(x=>x.audit.rejected.publicOverlap).join('/')}.`);
}
main().catch(e=>{
  console.error(`::error::pretrain preparation failed: ${e.message.replace(/https?:\/\/[^\s]+/g,'[url omitted]').replace(/[\r\n]+/g,' ')}`);
  process.exitCode=1;
});
