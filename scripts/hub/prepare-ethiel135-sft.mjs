// Assemble the bounded assistant-target pilot using the already prepared Ethiel tokenizer.
import {execFileSync} from 'node:child_process';
import {readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {canon,checkRoles,inventory,reader} from './audit-ethiel135-data.mjs';
import {check,datasetInfo,digest,fileFacts} from './dataset-metadata.mjs';

async function main() {
const [out,indexDir]=process.argv.slice(2);
check(out&&indexDir,'Usage: node prepare-ethiel135-sft.mjs PREPARED_DIR EXCLUSIONS_DIR');
const tokenizer=join(out,'tokenizer.ethtok'), bin='./build/ethiel';
const base=JSON.parse(await readFile(join(out,'pretraining-pilot-manifest.json'),'utf8'));
const mixture=await readFile('configs/smollm2-shaped-english-data.json','utf8');
const {supervised_finetuning:plan}=JSON.parse(mixture);
check(base.mixtureSha256===digest(mixture) && base.files.tokenizer.sha256===(await fileFacts(tokenizer)).sha256,'Tokenizer or data plan drift');
const exclusionText=await readFile(join(indexDir,'public-exclusion-sha256.txt'),'ascii');
check(digest(exclusionText)===base.exclusionsSha256,'Public exclusion index mismatch');
const excluded=new Set(exclusionText.trimEnd().split('\n'));
const wikiGroups=new Set((await readFile(join(out,'wiki-groups.tmp'),'ascii')).trim().split('\n'));
const keys=['train','validation','test'], report=[], chosen=Object.fromEntries(keys.map(k=>[k,[]]));
const seen=new Set(), prefixes=new Set(), groups=new Map();
const cap=plan.training_record_context;
const clean=x=>typeof x==='string'?x.normalize('NFC').replace(/\s+/gu,' ').trim():'';
const dialogue=x=>x.normalize('NFC').replace(/\r\n?/gu,'\n').trim();
const words=x=>x.normalize('NFKC').toLowerCase().match(/[a-z0-9]+/g)??[];
const hash=x=>digest('ethiel135-sft|42|'+x);
const splitOf=x=>{const b=parseInt(hash(x).slice(0,8),16)%1000;return b<25?'test':b<50?'validation':'train';};
const risky=/\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\b(?:\d[ .()-]*){10,15}\b|\b(?:password|api key)\s*[:=]\s*\S+/iu;
const escape=x=>x.replace(/\\/g,'\\\\').replace(/\t/g,'\\t').replace(/\n/g,'\\n');
const native=(args,input)=>execFileSync(bin,args,{input,encoding:'utf8',stdio:[input===undefined?'ignore':'pipe','pipe','inherit'],maxBuffer:64*1024*1024});
function screened(value) {
  const tokens=words(value);
  if(excluded.has(digest('exact|'+tokens.join(' ')))) return false;
  for(let at=0;at+8<=tokens.length;at++) {
    const w=tokens.slice(at,at+8).join(' ');
    if(w.length>=30&&excluded.has(digest('gram|'+w)))return false;
  }
  return true;
}
function squad(row) {
  const passage=row.context, q=clean(row.question), title=clean(row.title).replaceAll('_',' '), a=row.answers;
  if(!q||!title||typeof passage!=='string'||!Array.isArray(a?.text)||!Array.isArray(a?.answer_start)||a.text.length!==a.answer_start.length)return null;
  const chars=Array.from(passage);
  if(a.text.some((t,i)=>typeof t!=='string'||!clean(t)||!Number.isInteger(a.answer_start[i])||a.answer_start[i]<0||chars.slice(a.answer_start[i],a.answer_start[i]+Array.from(t).length).join('')!==t))return null;
  return {turns:[{role:'user',content:`Answer the question using only the passage. If the passage does not answer it, say so. Passage: ${clean(passage)} Question: ${q}`},
    {role:'assistant',content:a.text.length?clean(a.text[0]):'The passage does not say.'}],
    missing:!a.text.length,title,question:q};
}
for(const [i,source] of plan.sources.entries()) {
  const listing=await inventory(source,i+3), isSquad=i===2;
  check(listing.license,'Missing SFT repository license');
  const quota=plan.pilot_target_tokens*source.percent/100;
  const stats={source,license:listing.license,scanned:0,invalid:0,pii:0,overlap:0,duplicate:0,context:0,unclassified:0,wikiTitleOverlap:0,blockedAbstentions:0,
    splits:Object.fromEntries(keys.map(k=>[k,{targets:0,records:0,abstentions:0,multiturn:0,groups:0,components:{}}]))};
  const familyCounts=new Map();
  const complete=()=>stats.splits.train.targets>=quota-256 && stats.splits.validation.records>=80 && stats.splits.test.records>=80;
  for(const f of listing.files) {
    if(complete()) break;
    const read=await reader(source,f,i+3), stride=1024;
    for(let start=0;start<read.rows&&!complete();start+=stride) {
      const stop=Math.min(start+stride,read.rows), fields=isSquad?['title','context','question','answers']:['source','messages'];
      if(!isSquad) {
        const origin=await read.read(start,stop,['source']);
        if(!origin.some(x=>source.source_allowlist.includes(x.source))) {stats.scanned+=origin.length;stats.unclassified+=origin.length;continue;}
      }
      const chunk=await read.read(start,stop,fields), candidates=[];
      for(const [j,row] of chunk.entries()) {
        ++stats.scanned;
        if(!isSquad&&!source.source_allowlist.includes(row.source)){++stats.unclassified;continue;}
        const rowInfo=isSquad?squad(row):{turns:row.messages,missing:false};
        if(!rowInfo||!checkRoles(rowInfo.turns)||rowInfo.turns.length>10){++stats.invalid;continue;}
        const turns=rowInfo.turns.map(t=>({role:t.role,content:dialogue(t.content)}));
        if(!checkRoles(turns)||turns.some(t=>t.content.length>6000)){++stats.invalid;continue;}
        const first=turns.find(t=>t.role==='user').content;
        const all=turns.map(t=>t.content);
        if(all.some(t=>risky.test(t))){++stats.pii;continue;}
        if(!all.every(screened)||(isSquad&&!screened(rowInfo.question))){++stats.overlap;continue;}
        if(isSquad&&wikiGroups.has(digest('wiki-title|'+canon(rowInfo.title)))){++stats.wikiTitleOverlap;continue;}
        const family=isSquad?'squad-title|'+canon(rowInfo.title):'instruction|'+words(first).slice(0,24).join(' ');
        const split=splitOf(family), h=digest(canon(first)), prefix=hash(family);
        // Keep SQuAD title groups intact, without treating every question on a title as a duplicate.
        if(seen.has(h)||(!isSquad&&prefixes.has(prefix))){++stats.duplicate;continue;}
        if(split==='train'?stats.splits.train.targets>=quota-256:stats.splits[split].records>=96)continue;
        const line=turns.map(t=>t.role+':'+escape(t.content)).join('\t');
        candidates.push({line,h,prefix,split,origin:isSquad?'SQuAD2':row.source,file:f.path,row:start+j,missing:rowInfo.missing,assistantTurns:turns.filter(t=>t.role==='assistant').length});
      }
      if(!candidates.length)continue;
      const targets=native(['filter-sft','--tokenizer',tokenizer,'--context',String(cap),'--target-counts','1'],
        candidates.map(r=>r.line).join('\n')+'\n').trimEnd().split('\n').map(Number);
      check(targets.length===candidates.length,'Native SFT counts do not match candidate rows');
      for(const [k,row] of candidates.entries()) {
        const len=targets[k];
        check(Number.isSafeInteger(len)&&len>=0,'Invalid native assistant target count');
        if(!len){++stats.context;continue;}
        if(seen.has(row.h)||(!isSquad&&prefixes.has(row.prefix))){++stats.duplicate;continue;}
        const s=stats.splits[row.split];
        if(row.split==='train'?s.targets+len>quota:s.records>=96)continue;
        const members=familyCounts.get(row.prefix)??0;
        if(row.split!=='train'&&members>=16)continue;
        if(row.missing&&s.abstentions+1>Math.floor((s.records+1)*.25)){++stats.blockedAbstentions;continue;}
        check(!groups.has(row.prefix)||groups.get(row.prefix)===row.split,'SFT family crossed splits');
        groups.set(row.prefix,row.split);seen.add(row.h);prefixes.add(row.prefix);
        chosen[row.split].push(row); s.targets+=len;++s.records;if(row.missing)++s.abstentions;if(row.assistantTurns>1)++s.multiturn;
        if(!members)++s.groups;
        familyCounts.set(row.prefix,members+1);
        s.components[row.origin]=(s.components[row.origin]??0)+len;
      }
    }
  }
  check(complete(),`SFT source ${i} failed quotas: ${JSON.stringify(stats.splits)}`);
  report.push(stats);
  console.log(`::notice::SFT source ${i}: ${JSON.stringify(stats.splits)}`);
}
const files={};
for(const split of keys) {
  const data=chosen[split].sort((a,b)=>a.h.localeCompare(b.h)), file=join(out,`sft-${split}.ethdata`);
  native(['prepare','--phase','sft','--input','-','--tokenizer',tokenizer,'--context',String(cap),'--out',file],data.map(r=>r.line).join('\n')+'\n');
  const info=datasetInfo(bin,tokenizer,file);
  check(info.targets===report.reduce((n,r)=>n+r.splits[split].targets,0)&&info.records===data.length,'SFT target/mask count mismatch');
  files[split]={...await fileFacts(file),...info,selectionSha256:digest(data.map(({line,...entry})=>JSON.stringify(entry)).join('\n'))};
  console.log(`::notice::Native SFT ${split}: ${info.records} conversations, ${info.targets} assistant/EOT targets.`);
}
await writeFile(join(out,'sft-pilot-manifest.json'),JSON.stringify({schema:'ethiel.sft-pilot.v1',status:'prepared-no-optimizer',sources:report,files,
  tokenizerSha256:base.files.tokenizer.sha256,mixtureSha256:base.mixtureSha256,exclusionsSha256:base.exclusionsSha256},null,2)+'\n',{flag:'wx'});
console.log(`::notice::Verified SFT train quotas ${report.map(x=>x.splits.train.targets).join('/')}; public overlaps rejected ${report.map(x=>x.overlap).join('/')}.`);
}
main().catch(e=>{
  console.error(`::error::sft preparation failed: ${e.message.replace(/https?:\/\/[^\s]+/g,'[url omitted]').replace(/[\r\n]+/g,' ')}`);
  process.exitCode=1;
});
