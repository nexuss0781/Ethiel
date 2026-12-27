#!/usr/bin/env python3
"""Collect selected upstream source subsets. Output is quarantined, never an intake approval."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import unicodedata
from urllib.parse import urlsplit

from campaign import ROOT, digest, dump, fact, read, require
from native_cpu import DEFAULT
from native_cpu_applied_rules import select_applied
from native_cpu_frontier_rules import select_frontier
from native_cpu_practical_route import live_rows, select_route
from native_cpu_practical_plus import SENSITIVE_TOPICS, dotgov_row, public_rows, select_plus, stories_rows

SPEC=ROOT/'configs/ethiel-grounded-bulk-candidates.json'
EXPANSION=ROOT/'configs/ethiel-grounded-bulk-expansion.json'
SCALE=ROOT/'configs/ethiel-grounded-bulk-scale.json'
PRACTICAL_WAVE=ROOT/'configs/ethiel-grounded-bulk-practical.json'
WIKI_WAVE=ROOT/'configs/ethiel-grounded-bulk-wiki.json'
FRONTIER=ROOT/'configs/ethiel-grounded-bulk-frontier.json'
APPLIED=ROOT/'configs/ethiel-grounded-bulk-applied.json'
PLUS=ROOT/'configs/ethiel-grounded-bulk-practical-plus.json'
PLUS_RECOVERY=ROOT/'configs/ethiel-grounded-bulk-practical-plus-recovery.json'
ROUTED=ROOT/'configs/ethiel-grounded-bulk-routed.json'
ROUTED_REPAIR=ROOT/'configs/ethiel-grounded-bulk-routed-repair.json'
CATALOGS={'routed-repair':ROUTED_REPAIR,'routed':ROUTED,'base':SPEC,'expansion':EXPANSION,'scale':SCALE,'practical':PRACTICAL_WAVE,'wiki':WIKI_WAVE,'frontier':FRONTIER,'applied':APPLIED,'practical-plus':PLUS,'practical-plus-recovery':PLUS_RECOVERY}
MIB=1024*1024
WORD=re.compile('[a-z0-9]+')
CC_BY=re.compile(r'https?://creativecommons\.org/licenses/by/(?:2\.0|2\.5|3\.0|4\.0)/?(?:\s|$)',re.I)
OPEN_BY=re.compile(r'(?:Creative Commons - Attribution - )?https?://creativecommons\.org/licenses/by/(?:2\.0|2\.5|3\.0|4\.0)/?',re.I)
CC_BY_SA=re.compile(r'(?:Creative Commons - Attribution Share-Alike - )?https?://creativecommons\.org/licenses/by-sa/4\.0/?',re.I)
WORKED=re.compile(r'\b(?:worked example|example|solution|calculate|equation|step by step)\b',re.I)
PRACTICAL=re.compile(r'\b(?:budgeting|household|time management|meal plan|planning a trip|gardening|workplace|personal finance|food preparation|an emergency fund|public transportation|job interview)\b',re.I)
QUANT_TITLE=re.compile(r'\b(?:mathematics|algebra|statistics|probability|calculus|physics|econometrics|geometry|mechanics|numerical|quantitative|engineering|accounting|chemistry)\b',re.I)
PRACTICAL_TITLE=re.compile(r'\b(?:cookbook|cooking|gardening|horticulture|household|personal finance|career planning|adult education|workplace|community development|urban planning|transportation|literacy|public transit|job skills|home maintenance|environmental education|food preparation|energy efficiency|waste management)\b',re.I)
ARCHIVE_HOSTS={
    'globalvoices.org':('https://globalvoices.org/about/global-voices-attribution-policy/','CC BY publisher default; verify original article'),
    'www.appropedia.org':('https://www.appropedia.org/Appropedia:CC-BY-SA','CC BY-SA publisher default; verify page and imported materials'),
    'appropedia.org':('https://www.appropedia.org/Appropedia:CC-BY-SA','CC BY-SA publisher default; verify page and imported materials'),
}

GOV_COLLECTIONS={'GOVPUB','GAOREPORTS','BUDGET','ERP','COMPS','GPO','ECONI','HMAN','GOVMAN','CHRG'}
BENCH=re.compile(r'(?i)\b(?:hellaswag|winogrande|openbookqa|gsm8k|triviaqa|commonsenseqa|mmlu|ai2 reasoning challenge)\b')
EMAIL=re.compile(r'(?i)\b[a-z0-9_.+-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+\b')
US_PHONE=re.compile(r'(?<!\d)(?:\+1[-. ]?)?\(?[2-9]\d{2}\)?[-. ]\d{3}[-. ]\d{4}(?!\d)')


def routed_replacements():
    original=read(ROUTED)['sources']; repair=read(ROUTED_REPAIR); updated=repair['sources']
    old_pilots={s for s,v in original.items() if v['phase']=='pilot'}
    replace={s for s,v in updated.items() if v['phase']=='pilot'}
    require(replace<old_pilots and len(old_pilots-replace)==repair['planning']['verified_pilot_batches'] and
            set(updated)-replace==set(original)-old_pilots,'invalid routed resume overlay')
    require(all(original[s]==v for s,v in updated.items() if s not in replace),'follow-up spec drift')
    return replace


def words(text):
    return WORD.findall(unicodedata.normalize('NFKC',text).lower())


def stamp(kind,text):
    return sha256((kind+'|'+text).encode('ascii')).digest()


def overlap(tokens,exclusions):
    if len(tokens)>=3 and stamp('exact',' '.join(tokens)) in exclusions:
        return True
    for i in range(len(tokens)-7):
        chunk=' '.join(tokens[i:i+8])
        if len(chunk)>=30 and stamp('gram',chunk) in exclusions:
            return True
    return False


def exclude_index(path, expected):
    require(digest(path)==expected,'frozen public exclusion index wrong or missing')
    with path.open() as f:
        return {bytes.fromhex(line.strip()) for line in f if line.strip()}


def gethost(url):
    try:
        return urlsplit(url if '://' in url else 'https://'+url).hostname or ''
    except ValueError:
        return ''


def select_web(text,md,url,host):
    if host not in ARCHIVE_HOSTS:
        return None
    warc=md.get('warc_url')
    if not isinstance(warc,str) or gethost(warc)!=host or len(warc)>2500:
        return None
    parts=urlsplit(warc if '://' in warc else 'https://'+warc)
    path=parts.path.rstrip('/')
    if host=='globalvoices.org':
        if not re.match(r'^/20[0-9]{2}/[0-9]{2}/[0-9]{2}/[^/]+$',path) or re.search(r'(?i)\b(?:republished with permission|all rights reserved)\b',text):
            return None
    elif not path or ':' in path or path.startswith(('/w/','/index.php','/File','/Special')):
        return None
    if not re.search(r'\b(?:example|project|guide|community|planning|maintenance|transport|food|water|work|housing|education|garden)\b',text,re.I):
        return None
    evidence,claim=ARCHIVE_HOSTS[host]
    # A publisher-level lead is weaker than a document license. Never elevate it to approval.
    return {**md,'rights_evidence':evidence,'warc_url':warc},f'https://{host}{path}',claim,host.removeprefix('www.')+path,text


def select(kind,row):
    md=row.get('metadata',{})
    text=row.get('text'); sid=row.get('id')
    if not isinstance(md,dict) or not isinstance(text,str) or not isinstance(sid,(int,str)):
        return None
    if kind.startswith('route-'):
        return None if '\x00' in text or BENCH.search(text) else select_route(kind,row,text,md,sid)
    if kind.startswith('plus-'):
        return None if '\x00' in text or BENCH.search(text) else select_plus(kind,row,text,md,sid)
    if kind.startswith('applied-'):
        return None if '\x00' in text or BENCH.search(text) else select_applied(kind,row,text,md,sid)
    if kind.startswith('frontier-'):
        return None if '\x00' in text or BENCH.search(text) else select_frontier(kind,row,text,md,sid)
    url=md.get('url'); license=md.get('license'); group=str(sid)
    if not isinstance(url,str) or not url or len(url)>2500 or '\x00' in text or BENCH.search(text):
        return None
    host=gethost(url)
    # A pinned export uses synthetic .com labels. Reconstruct the official English
    # article URL only when all the export identity fields agree; never fetch the aliases.
    project='wikibooks' if kind.startswith('wikibooks-') else 'wikivoyage' if kind=='wikivoyage' else ''
    alias=f'{project}.com'
    if project and host==alias and md.get('wiki')==alias and row.get('source')==f'wiki/dump/{alias}':
        path=urlsplit(url).path
        if not path.startswith('/wiki/'):
            return None
        md={**md,'rights_evidence':'https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use','upstream_export_url':url}
        host=f'en.{project}.org'; url=f'https://{host}{path}'
    if kind=='open-web':
        return select_web(text,md,url,host)
    if not isinstance(license,str):
        return None
    if kind=='foodista':
        if host not in ('foodista.com','www.foodista.com') or not CC_BY.search(license):
            return None
        group=url.split('?',1)[0].rstrip('/')
    elif kind in ('govinfo','govinfo-filtered'):
        collection=row.get('collection') or str(sid).partition('-')[0]
        if collection not in GOV_COLLECTIONS or host not in ('www.govinfo.gov','govinfo.gov') or license!='Public Domain':
            return None
        group=str(sid).split('/',1)[0]
        if kind=='govinfo-filtered':
            path=urlsplit(url).path
            if not path.startswith(f'/content/pkg/{group}/'):
                return None
            url='https://www.govinfo.gov'+path
    elif kind=='pressbooks':
        subject=md.get('subject')
        if not CC_BY.search(license) or not re.search(r'\b(?:math\w*|statistic\w*|physics|chemistry|engineer\w*|quantitative|accounting|economics)\b',str(subject),re.I):
            return None
        if not WORKED.search(text) or len(re.findall(r'\d+',text))<5:
            return None
        group=md.get('book_url') or url.split('/chapter/',1)[0]
        if not isinstance(group,str) or not group:
            return None
    elif kind in ('pressbooks-practical','libretexts-practical'):
        if not OPEN_BY.fullmatch(license.strip()) or not md.get('author'):
            return None
        group=md.get('book_url')
        if not isinstance(group,str) or gethost(group)!=host:
            return None
        if kind=='libretexts-practical' and host not in {
                'workforce.libretexts.org','biz.libretexts.org','socialsci.libretexts.org',
                'human.libretexts.org','geo.libretexts.org'}:
            return None
        subject=' '.join(str(md.get(k,'')).replace('_',' ') for k in ('subject','title'))
        if not PRACTICAL_TITLE.search(subject) and not PRACTICAL.search(subject):
            return None
        if QUANT_TITLE.search(subject) or not re.search(r'\b(?:you|your|practice|process|steps|example|planning)\b',text,re.I):
            return None
    elif kind=='wikivoyage':
        if host!='en.wikivoyage.org' or str(md.get('namespace'))!='0' or not CC_BY_SA.fullmatch(license):
            return None
        if not re.search(r'(?im)^\s*(?:=+\s*)?(?:get in|get around|by train|by bus|by car|sleep)(?:\s*=+)?\s*$',text):
            return None
        # Keep subpages of a destination together; ShareAlike remains a pending review item.
        group=url.split('/wiki/')[-1].split('/',1)[0]
    elif kind=='libretexts':
        if host not in {'math.libretexts.org','stats.libretexts.org','phys.libretexts.org','chem.libretexts.org','eng.libretexts.org','biz.libretexts.org'}:
            return None
        if not OPEN_BY.fullmatch(license.strip()) or not WORKED.search(text) or len(re.findall(r'\d+',text))<5:
            return None
        group=md.get('book_url')
        if not isinstance(group,str) or gethost(group)!=host:
            return None
    elif kind=='oercommons':
        if host not in {'oercommons.org','www.oercommons.org'} or not OPEN_BY.fullmatch(license.strip()) or not PRACTICAL.search(text):
            return None
        group=url.partition('#')[0].partition('?')[0].rstrip('/')
    elif kind.startswith(('doab-','wikibooks-')):
        topic=kind.split('-',1)[1]
        title=md.get('title')
        if topic not in ('quantitative','practical') or not isinstance(title,str):
            return None
        if kind.startswith('wikibooks-'):
            if host!='en.wikibooks.org' or str(md.get('namespace'))!='0' or not CC_BY_SA.fullmatch(license):
                return None
            path=urlsplit(url).path
            if not path.startswith('/wiki/') or ':' in path:
                return None
            group=path.removeprefix('/wiki/').partition('/')[0]
            subject=group.replace('_',' ').replace('%20',' ')
        else:
            if not OPEN_BY.fullmatch(license.strip()) or not host or not md.get('author') or not md.get('publisher'):
                return None
            book=md.get('book_id')
            if not isinstance(book,(str,int)) or not str(book):
                return None
            group=str(book); subject=title
        if topic=='quantitative':
            if not QUANT_TITLE.search(subject) or not WORKED.search(text) or len(re.findall(r'\d+',text))<5:
                return None
        elif not PRACTICAL_TITLE.search(subject) or QUANT_TITLE.search(subject):
            return None
    elif kind=='gutenberg':
        lang=md.get('language'); title=md.get('title') or ''
        if license!='Public Domain' or lang not in ('en','eng',['en'],['eng'],['English']) or not isinstance(title,str):
            return None
        if re.search(r'\b(?:dictionary|index|encyclopedia|bibliograph\w*|textbook|sermons|catalog\w*)\b',title,re.I):
            return None
        if not re.search(r'(?im)^\s*(?:chapter|book|act)\s+(?:[ivxlcdm]+\b|\d+\b|one\b)',text[:160_000]):
            return None
    else:
        raise ValueError('unknown source rule')
    return md,url,license,group,text


def chunks(text, target=64*1024):
    # Keep paragraphs when present and bound single lines even in flat inputs.
    text=unicodedata.normalize('NFKC',text)
    text=EMAIL.sub('[email removed]',text); text=US_PHONE.sub('[phone removed]',text)
    buf=[]; used=0
    for block in re.split(r'\n\s*\n',text):
        remaining=' '.join(block.split())
        while remaining:
            if len(remaining)<=target:
                part,remaining=remaining,''
            else:
                cut=remaining.rfind(' ',0,target)
                if cut<target//2:
                    cut=target
                part,remaining=remaining[:cut],remaining[cut:].lstrip()
            if buf and used+len(part)+1>target:
                yield ' '.join(buf)
                buf=[]; used=0
            buf.append(part); used+=len(part)+1
    if buf:
        yield ' '.join(buf)


def rows(path,counters):
    with gzip.open(path,'rb') as f:
        while raw:=f.readline(32*MIB+1):
            if len(raw)>32*MIB:
                while raw and not raw.endswith(b'\n'):
                    raw=f.readline(MIB)
                counters['oversize_input_rows']+=1
                continue
            counters['input_rows']+=1
            obj=json.loads(raw)
            require(isinstance(obj,dict),'invalid pinned source row')
            yield obj


def parquet_rows(path,counters):
    from pyarrow.parquet import ParquetFile
    with ParquetFile(path) as dataset:
        for batch in dataset.iter_batches(batch_size=256,columns=['id','url','title','text']):
            for row in batch.to_pylist():
                counters['input_rows']+=1
                if not isinstance(row.get('text'),str) or len(row['text'])>2_000_000:
                    counters['oversize_input_rows']+=1
                else:
                    yield row


def decoded_parquet_rows(path,counters,decoder,source='govinfo'):
    from pyarrow.parquet import ParquetFile
    with ParquetFile(path) as dataset:
        cols=['identifier','dataset','mime_type','tokens']
        if source=='dotgov':
            cols+=['region_fallback','text_source']
        for batch in dataset.iter_batches(batch_size=8,columns=cols):
            for row in batch.to_pylist():
                counters['input_rows']+=1
                ids=row['tokens']
                if not ids or len(ids)>400_000 or row['dataset']!=source or row['mime_type'] not in ('text/plain','text/markdown'):
                    counters['decode_ineligible']+=1
                    continue
                if source=='dotgov' and (not dotgov_row(row['identifier'],'') or (row['text_source']!='v1' and row['region_fallback']=='body')):
                    counters['decode_ineligible']+=1
                    continue
                text=decoder.decode(ids,skip_special_tokens=True)
                if not text or len(text)>2_000_000:
                    counters['decode_ineligible']+=1
                    continue
                identifier=row['identifier']
                yield (dotgov_row(identifier,text) if source=='dotgov' else
                       {'id':identifier,'text':text,'metadata':{'provenance':identifier}})


def shard_window(files,spec):
    offset=spec.get('offset',0); size=spec['files']
    require(type(offset) is int and 0<=offset and type(size) is int and 1<=size<=32,'invalid source shard window')
    return files[offset:offset+size]


def split_holdout(rule,group):
    if rule in ('plus-govuk','plus-govuk-manual'):
        lane='govuk'
    elif rule=='applied-doab':
        lane='doab'
    elif rule.startswith(('wikibooks-','doab-')):
        lane=rule.partition('-')[0]
    else:
        lane=rule.removesuffix('-practical')
    return int.from_bytes(sha256((lane+':holdout-v1:'+group).encode()).digest()[:4],'big')%100==0


def recovery_tail(files,s):
    # Keep the old order and skip all shards assigned to successful old windows.
    bound=s['legacy_file_mib']*MIB
    old=[f for f in files if f.size<=bound]
    tail=old[s['offset']:]+[f for f in files if f.size>bound]
    return tail[:s['files']]


def hf_shards(s,root,card):
    from huggingface_hub import HfApi, hf_hub_download
    repo=s['repo']; rev=s['revision']; fmt=s.get('format','gzip')
    max_file=s.get('max_file_mib',768)
    require(fmt in ('gzip','parquet','stories') and type(max_file) is int and 1<=max_file<=(8192 if fmt=='stories' else 5120),'invalid input shard envelope')
    tree=HfApi().list_repo_tree(repo,path_in_repo=s['directory'] or None,recursive=True,
                                 revision=rev,repo_type='dataset',token=False)
    pattern={'parquet':r'\.parquet$','gzip':r'\.jsonl?\.gz$','stories':r'^faro_\d{4}\.tar\.gz$'}[fmt]
    names=s.get('file_names')
    files=sorted((x for x in tree if hasattr(x,'size') and 0<x.size<=max_file*MIB and
                  re.search(pattern,x.path) and x.path.startswith(s.get('path_prefix','')) and x.path.endswith(s.get('file_suffix',''))
                  and (names is None or x.path in names)),key=lambda x:sha256(x.path.encode()).digest())
    if s.get('omit_offsets'):
        files=[f for n,f in enumerate(files) if n not in s['omit_offsets']]
    files=recovery_tail(files,s) if s.get('legacy_file_mib') else shard_window(files,s)
    require(files and (not s.get('complete_window') or len(files)==s['files']),'selected window missing bounded upstream shards')
    with TemporaryDirectory(dir=root) as tmp:
        upstream=hf_hub_download(repo,'README.md',repo_type='dataset',revision=rev,token=False,cache_dir=tmp)
        shutil.copyfile(upstream,card)
    return files


def hf_rows(s,root,files,counters,records):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    from requests import RequestException
    from time import sleep
    repo=s['repo']; rev=s['revision']; fmt=s.get('format','gzip'); decoder=None
    if opts:=s.get('decoder'):
        from tokenizers import Tokenizer
        with TemporaryDirectory(dir=root) as tmp:
            decoder=Tokenizer.from_file(hf_hub_download(opts['repo'],'tokenizer.json',revision=opts['revision'],token=False,cache_dir=tmp))
    for f in files:
        require(shutil.disk_usage(root).free>=f.size+1024*MIB,'insufficient runner disk for pinned input shard')
        with TemporaryDirectory(dir=root) as tmp:
            for attempt in range(3):
                try:
                    local=Path(hf_hub_download(repo,f.path,repo_type='dataset',revision=rev,token=False,cache_dir=tmp))
                    break
                except (HfHubHTTPError, LocalEntryNotFoundError, RequestException) as e:
                    status=getattr(getattr(e,'response',None),'status_code',None)
                    if attempt==2 or status not in (None,408,429,500,502,503,504):
                        raise
                    counters['shard_download_retries']+=1
                    sleep(3*(attempt+1))
            claimed=getattr(getattr(f,'lfs',None),'sha256',None)
            fetched=digest(local)
            require(local.stat().st_size==f.size and (not claimed or claimed==fetched),'pinned source shard drift')
            records.append({'path':f.path,'sha256':fetched,'bytes':f.size})
            items=(decoded_parquet_rows(local,counters,decoder,s.get('decoded_dataset','govinfo')) if decoder is not None else
                   parquet_rows(local,counters) if fmt=='parquet' else
                   stories_rows(local,counters) if fmt=='stories' else rows(local,counters))
            for row in items:
                yield f.path,row
            counters['fully_read_shards']+=1


def collect(kind,root,exclusions,catalog=SPEC):
    spec=read(catalog); s=spec['sources'][kind]
    rule=s.get('rule',kind)
    folder=root/'sources'/s['bucket']/kind; folder.mkdir(parents=True)
    card=folder/'upstream-card.md'
    seen=set(); c=Counter(); budget=s['max_text_mib']*MIB; records=[]
    text=folder/'documents.txt'; provenance=folder/'provenance.jsonl'; hold=folder/'evaluation-candidate.txt'; limit=False
    routed=s.get('format','').startswith('route-')
    live=routed or s.get('format') in ('govuk','worldbank')
    if live:
        files=[]
        card.write_text('Live publisher snapshot. Captured response hashes are in candidate.json.\n'+s['source_policy']+'\n')
        items=live_rows(s,root,c,records) if routed else public_rows(s,c,records)
    else:
        files=hf_shards(s,root,card)
        items=hf_rows(s,root,files,c,records)
    from contextlib import closing
    with closing(items), text.open('wb') as train, hold.open('wb') as evaltext, provenance.open('w') as audit:
        for upstream_path,row in items:
            if catalog in (ROUTED,ROUTED_REPAIR) and not routed and isinstance(row.get('text'),str) and SENSITIVE_TOPICS.search(row['text']):
                c['source_rule_excluded']+=1
                continue
            item=select(rule,row)
            if item is None:
                c['source_rule_excluded']+=1
                continue
            md,url,license,group,body=item
            # Group before selecting train versus proposed prose holdout; never score benchmarks here.
            held=split_holdout(rule,group)
            for i, piece in enumerate(chunks(body)):
                terms=words(piece)
                if len(terms)<60:
                    c['short']+=1; continue
                fingerprint=stamp('doc',' '.join(terms))
                if fingerprint in seen:
                    c['exact_duplicate']+=1; continue
                seen.add(fingerprint)
                if overlap(terms,exclusions):
                    c['public_benchmark_overlap']+=1; continue
                raw=piece.encode('utf-8')+b'\n'
                if c['retained_bytes']+len(raw)>budget:
                    limit=True; break
                file=evaltext if held else train; file.write(raw)
                c['retained_bytes']+=len(raw); c['holdout' if held else 'train']+=1
                audit.write(json.dumps({'upstream_shard':upstream_path,'upstream_id':row['id'],'group':group,'url':url,
                         'license':license,'attribution':md.get('authors',md.get('author',row.get('author'))),
                         'upstream_title':md.get('title',row.get('title')),'rights_evidence':md.get('rights_evidence'),
                         'publisher':md.get('publisher'),'upstream_export_url':md.get('upstream_export_url'),'warc_url':md.get('warc_url'),'warc_date':md.get('warc_date'),
                         'archive_record':md.get('provenance'),'piece':i,'split':'holdout' if held else 'train',
                         'normalized_sha256':fingerprint.hex(),'text_sha256':sha256(raw[:-1]).hexdigest()},ensure_ascii=False)+'\n')
            if limit:
                break
    if catalog in (APPLIED,PLUS,PLUS_RECOVERY,ROUTED,ROUTED_REPAIR):
        if live:
            c['planned_pages']=s['files']
        else:
            c['visited_shards']=len(records)
            c['planned_shards']=len(files)
        c['retention_cap_reached']=int(limit)
    if catalog in (ROUTED,ROUTED_REPAIR):
        c['input_bytes']=c.get('wire_bytes',sum(r['bytes'] for r in records))
    counts=dict(c)
    # Empty results are diagnostic receipts, not a fabricated source shard.
    retained=[fact(p,root) for p in (text,hold,provenance,card) if p.stat().st_size]
    dump(root/'candidate.json',{'schema':'ethiel.grounded-bulk-tranche.v1','status':'candidate-not-approved',
         'recipe_sha256':digest(DEFAULT),'source_spec_sha256':digest(catalog),'source_id':kind,'source':s,
         'shards':records,'files':retained,'counts':counts,'exclusion_sha256':spec['public_exclusions']['sha256'],
         'limits':'Only within-source exact normalized duplicate removal and frozen public exact/8-word exclusion; not human review or source rights approval.'})
    print(json.dumps({'source':kind,'counts':counts},sort_keys=True))


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--exclusions',type=Path,required=True)
    p.add_argument('--catalog',choices=CATALOGS,default='base')
    a=p.parse_args(); catalog=CATALOGS[a.catalog]; spec=read(catalog)
    from time import monotonic
    start=monotonic()
    collect(a.source,a.out,exclude_index(a.exclusions,spec['public_exclusions']['sha256']),catalog)
    if catalog in (ROUTED,ROUTED_REPAIR):
        path=a.out/'candidate.json'; saved=read(path)
        saved['counts']['filter_seconds']=max(1,round(monotonic()-start))
        dump(path,saved)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        status=getattr(getattr(e,'response',None),'status_code',None)
        message=str(e) if type(e) is ValueError and '://' not in str(e) else type(e).__name__
        print(f'::error title=Bulk candidate acquisition::{message}',flush=True)
        raise SystemExit(f'Bulk candidate acquisition failed: {message}'+(f' (HTTP {status})' if status else '')) from None
