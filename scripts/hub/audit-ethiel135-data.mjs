// Inventory and sample six pinned public sources. Never print or publish source text.
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {parquetMetadataAsync, parquetReadObjects, parquetSchema} from 'hyparquet';
import {compressors} from 'hyparquet-compressors';
import {sourceFile,safeHubPath} from './source-ranges.mjs';
import {digest,check} from './dataset-metadata.mjs';

export const directories = ['fineweb-edu-dedup','cosmopedia-v2','20231101.en','data','data','squad_v2'];
export const expected = [ ['text'], ['text'], ['id','title','text'], ['messages','source'],
  ['messages','source'], ['id','title','context','question','answers'] ];
export async function api(path) {
  for (let i=0; i<4; i++) {
    try {
      const res=await fetch(`https://huggingface.co/api/datasets/${path}`, {signal:AbortSignal.timeout(40000)});
      if(res.ok) return await res.json();
      await res.body?.cancel();
      if(![408,429,500,502,503,504].includes(res.status) || i===3) throw Error(`Hub HTTP ${res.status}`);
    } catch(e) { if(i===3 || /^Hub HTTP/.test(e.message)) throw e; }
    await new Promise(resolve=>setTimeout(resolve,1000*2**i));
  }
  throw Error('Hub metadata budget exhausted');
}
export const canon = text => text.normalize('NFKC').toLowerCase().replace(/\s+/gu,' ').trim();
const validText=x=>typeof x==='string' && x.trim().length>0;
const suspectPII=/\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\b(?:\d[ .()-]*){10,15}\b/iu;
export function checkRoles(turns) {
  if(!Array.isArray(turns) || turns.length<2) return false;
  let next='user';
  for(const [i,turn] of turns.entries()) {
    if(!validText(turn?.content)) return false;
    if(i===0 && turn.role==='system') continue;
    if(turn.role!==next) return false;
    next=next==='user'?'assistant':'user';
  }
  return next==='user';
}
function checkAnswers(row) {
  const {context,answers}=row;
  if(!validText(context) || !Array.isArray(answers?.text) || !Array.isArray(answers?.answer_start) ||
     answers.text.length!==answers.answer_start.length) return 'invalid';
  if(!answers.text.length) return 'unanswerable';
  // SQuAD offsets count Unicode code points, not UTF-16 code units.
  const chars=Array.from(context);
  return answers.text.every((t,i)=>validText(t) && Number.isInteger(answers.answer_start[i]) && answers.answer_start[i]>=0 &&
    chars.slice(answers.answer_start[i],answers.answer_start[i]+Array.from(t).length).join('')===t) ? 'grounded' : 'bad-span';
}
export async function inventory(src,i) {
  check(/^[\w.-]+\/[\w.-]+$/.test(src.dataset) && /^[a-f0-9]{40}$/.test(src.revision) && src.split==='train','Invalid pinned source');
  const info=await api(`${src.dataset}/revision/${src.revision}`);
  check(info.sha===src.revision && !info.gated && !info.private,'Source does not resolve to the pinned public revision');
  const dir=directories[i];
  const tree=await api(`${src.dataset}/tree/${src.revision}/${dir}`);
  const files=tree.filter(f=>f.type==='file' && f.path.startsWith(dir+'/train-') && f.path.endsWith('.parquet'))
    .map(f=>({path:safeHubPath(f.path),bytes:f.size,contentSha256:f.lfs?.oid??null})).sort((a,b)=>a.path.localeCompare(b.path,'en'));
  const declared=new Set(files.map(f=>Number(f.path.match(/-of-(\d+)\.parquet$/)?.[1])));
  check(files.length>0 && declared.size===1 && declared.has(files.length),'Incomplete or unexpected Parquet train inventory');
  return {license:info.cardData?.license??info.tags?.find(t=>t.startsWith('license:'))?.slice(8)??null,files};
}
export async function reader(src,spec,index) {
  const file=await sourceFile({repo:src.dataset,revision:src.revision},spec);
  const metadata=await parquetMetadataAsync(file,{initialFetchSize:8,geoparquet:false});
  const columns=parquetSchema(metadata).children.map(c=>c.element.name);
  const rows=Number(metadata.num_rows);
  check(Number.isSafeInteger(rows) && rows>0 && expected[index].every(k=>columns.includes(k)),`Unexpected Parquet schema in ${spec.path}`);
  return {columns,rows,async read(start,end,fields) {
    const items=await parquetReadObjects({file,metadata,rowStart:start,rowEnd:end,columns:fields,compressors,geoparquet:false});
    check(items.length===end-start,'Incomplete Parquet read'); return items;
  }};
}
async function main() {
  const i=Number(process.argv[2]),out=process.argv[3];
  check(Number.isInteger(i)&&i>=0&&i<6&&out,'Usage: node audit-ethiel135-data.mjs SOURCE_INDEX OUT_DIR');
  const manifest=await readFile('configs/smollm2-shaped-english-data.json','utf8'), cfg=JSON.parse(manifest);
  const src=[...cfg.pretraining.sources,...cfg.supervised_finetuning.sources][i];
  const listing=await inventory(src,i);
  check(listing.license,'No recorded repository-level license; hold for review');
  const {files}=listing;
  const sampleFiles=i===4?files:[...new Set([files[0],files[Math.floor(files.length/2)],files.at(-1)])];
  const samples=[], stats={rows:0,piiHeuristic:0,exactWithinSample:0,empty:0,malformedRoles:0,grounded:0,unanswerable:0,badSpan:0};
  const categories=new Map(), seen=new Set();
  for(const file of sampleFiles) {
    const read=await reader(src,file,i);
    const fields=expected[i].concat(i<3?read.columns.filter(k=>['url','score','int_score','format','audience'].includes(k)):[]);
    const offsets=[...new Set([0, Math.max(0,Math.floor(read.rows/2)-64),Math.max(0,read.rows-128)])];
    for(const start of offsets) {
      const end=Math.min(read.rows,start+128);
      const rows=await read.read(start,end,fields);
      for(const row of rows) {
        ++stats.rows;
        let text='';
        if(i<3) { if(!validText(row.text)) ++stats.empty; else text=row.text; }
        if(i===3||i===4) {
          if(!checkRoles(row.messages)) ++stats.malformedRoles;
          else text=row.messages.map(m=>m.content).join('\n');
          // Print only short upstream taxonomy labels, not arbitrary values.
          const label=typeof row.source==='string'&&/^[\w .:/()-]{1,100}$/.test(row.source)?row.source:'unclassified';
          categories.set(label,(categories.get(label)??0)+1);
        }
        if(i===5) {
          const status=checkAnswers(row);
          ++stats[({grounded:'grounded',unanswerable:'unanswerable'})[status]??'badSpan'];
          if(validText(row.question)) text=row.question;
        }
        if(text) {
          if(suspectPII.test(text)) ++stats.piiHeuristic;
          const h=digest(canon(text));
          if(seen.has(h)) ++stats.exactWithinSample;
          seen.add(h);
        }
      }
    }
    samples.push({path:file.path,columns:read.columns,rowsInFile:read.rows,offsets});
  }
  const report={schema:'ethiel.data-source-audit.v1',sourceIndex:i,source:src,mixtureSha256:digest(manifest),
    status:'sampled-not-admitted',license:listing.license,files,samples,stats,sourceCategories:Object.fromEntries([...categories].sort())};
  await mkdir(out,{recursive:true}); await writeFile(join(out,`${i}.json`),JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  console.log(`::notice::Source ${i}: ${src.dataset}/${src.config}, license ${listing.license}; ${files.length} train files, ${stats.rows} sampled rows; ${Object.keys(report.sourceCategories).length} categories.`);
  if(i===4) console.log(`::notice::Tulu sampled source labels: ${JSON.stringify(report.sourceCategories)}`);
}
if(process.argv[1] && import.meta.url===new URL(process.argv[1], 'file:').href) main().catch(e=>{ console.error(`::error::Source audit failed: ${e.message.replace(/https?:\/\/[^\s]+/g,'[url omitted]')}`); process.exitCode=1; });
