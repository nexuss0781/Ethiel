"""Bounded, credential-free Practical expansion readers. Retention is not rights approval."""
import gzip
from hashlib import sha256
import json
import re
from tempfile import TemporaryDirectory
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import quote, urlencode, urljoin

from native_cpu_applied_rules import COPY, SECRET
from native_cpu_frontier_rules import GUIDE, NOISE, parsed
from native_cpu_practical_plus import HOW, MANUAL, PRACTICAL, SENSITIVE_TOPICS, THIRD_PARTY, body_text, prose

MIB=1024*1024
EOT='https://eotarchive.s3.amazonaws.com/'
ARCHIVE='https://archive.org/'
ID=re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{1,126}')
SAFE_PATH=re.compile(r'[A-Za-z0-9_./-]{1,400}')
# Only publisher-owned paths with a practical purpose. An agency hostname is not a rights claim.
AGENCY={
    'consumer.ftc.gov': ('/articles/',), 'www.consumerfinance.gov': ('/consumer-tools/', '/ask-cfpb/'),
    'www.irs.gov': ('/credits-deductions/', '/individuals/'), 'www.sba.gov': ('/business-guide/',),
    'www.energy.gov': ('/energysaver/',), 'www.energystar.gov': ('/saveathome/',),
    'www.usa.gov': ('/',), 'www.bls.gov': ('/ooh/', '/careeroutlook/'),
    'www.census.gov': ('/programs-surveys/',), 'www.nhtsa.gov': ('/vehicle-safety/',),
    'www.nal.usda.gov': ('/human-nutrition-and-food-safety/',), 'www.fns.usda.gov': ('/snap/', '/wic/'),
    'www.osha.gov': ('/smallbusiness/', '/publications/'),
}
GOVPOLICY={'www.gov.scot':'https://www.gov.scot/publications/guide-to-information/pages/copyright/',
           'www.nidirect.gov.uk':'https://www.nidirect.gov.uk/articles/crown-copyright'}
PD=re.compile(r'(?i)\b(?:public domain|not in copyright|no known copyright restrictions)\b')
FED=re.compile(r'(?i)^(?:united states[., ]|u\.?s\.? department of |u\.?s\.? bureau of )')
OPEN=re.compile(r'https?://creativecommons\.org/(?:licenses/by(?:-sa)?/4\.0|publicdomain/zero/1\.0)/?')
DROP=re.compile(r'(?i)(?:/(?:sitemap|search|privacy|news|events)(?:[./_-]|$))|(?:\.pdf|\.xml|\.json)$')
DOCS={
    'kubernetes/website': ('content/en/docs/', 'CC BY 4.0'),
    'rust-lang/book': ('src/', 'MIT OR Apache-2.0'),
}


def within(path):
    return isinstance(path,str) and SAFE_PATH.fullmatch(path) and '..' not in path.split('/') and '//' not in path


def agency_url(value):
    p=parsed(value)
    if not p or p.query or p.fragment or not within(p.path) or DROP.search(p.path):
        return None
    host=p.hostname if p.hostname in AGENCY else 'www.'+p.hostname
    if not any(p.path.startswith(x) and len(p.path)>len(x) for x in AGENCY.get(host,())):
        return None
    return p._replace(scheme='https',netloc=host).geturl()


def select_route(rule,row,text,md,sid):
    if (not prose(text) or NOISE.search(text) or SECRET.search(text) or COPY.search(text)
            or THIRD_PARTY.search(text) or SENSITIVE_TOPICS.search(text)):
        return None
    title=md.get('title') or ''
    if not isinstance(title,str) or not md.get('rights_evidence') or not md.get('license'):
        return None
    lead=title+' '+text[:5200]
    if rule=='route-quantitative':
        from native_cpu_practical_plus import EXAMPLE, QUANT
        if not (QUANT.search(lead) and EXAMPLE.search(text) and len(re.findall(r'\b\d+(?:\.\d+)?\b',text))>=5):
            return None
    elif rule=='route-manuals':
        if not (MANUAL.search(lead) or GUIDE.search(title)) or not HOW.search(text[:16000]):
            return None
    elif not (PRACTICAL.search(lead) and (HOW.search(text[:16000]) or GUIDE.search(lead))):
        return None
    # Keep bounded sections across long guides rather than only their front matter.
    body=body_text(text)
    if len(body)>320_000:
        body=body[:320_000].rsplit('\n',1)[0] or body[:320_000]
    return md,md['url'],md['license'],md.get('group',str(sid)),body


class Fetch:
    def __init__(self,session,counters,receipts,spec):
        self.s=session; self.c=counters; self.receipts=receipts
        self.deadline=monotonic()+spec.get('minutes',65)*60
        self.limit=spec['download_mib']*MIB
        self.next=0

    def active(self):
        return monotonic()<self.deadline and self.c['wire_bytes']<self.limit

    def hosts(self,p,allowed):
        if not p or p.scheme!='https' or p.port not in (None,443):
            return False
        return p.hostname in allowed or ('archive-mirror' in allowed and re.fullmatch(r'(?:ia|dn)\d{4,8}(?:\.[a-z]{2,4})?\.archive\.org',p.hostname))

    def get(self,url,allowed,cap,dest=None,note=True,delay=.15):
        import requests
        origin=url
        for _ in range(4):
            try:
                if not self.active() or not self.hosts(parsed(url),allowed):
                    return None
            except ValueError:
                return None
            redirect=False
            for attempt in range(2):
                if not self.active():
                    return None
                sleep(max(0,self.next-monotonic())); self.next=monotonic()+delay
                try:
                    with self.s.get(url,timeout=(8,25),stream=True,allow_redirects=False) as r:
                        self.c['requests']+=1
                        if r.status_code in (301,302,303,307,308) and r.headers.get('Location'):
                            url=urljoin(url,r.headers['Location']); redirect=True; break
                        if r.status_code in (429,500,502,503,504):
                            self.c['retryable_http_errors']+=1
                            wait=r.headers.get('Retry-After','')
                            sleep(min(int(wait),25) if re.fullmatch(r'\d{1,4}',wait) else 2+attempt*3)
                            continue
                        if r.status_code!=200:
                            self.c['non_200']+=1; return None
                        h=sha256(); size=0; data=bytearray()
                        from contextlib import nullcontext
                        with dest.open('wb') if dest is not None else nullcontext() as stream:
                            for block in r.iter_content(64*1024):
                                size+=len(block); self.c['wire_bytes']+=len(block)
                                if size>cap or not self.active():
                                    self.c['download_envelope_hits']+=1; return None
                                h.update(block)
                                if stream is None: data.extend(block)
                                else: stream.write(block)
                        if note:
                            self.receipts.append({'path':origin,'bytes':size,'sha256':h.hexdigest()})
                        return bytes(data) if dest is None else True
                except requests.RequestException:
                    self.c['network_errors']+=1
            if not redirect:
                return None
        return None

    def json(self,url,hosts,cap=4*MIB):
        raw=self.get(url,hosts,cap)
        if raw is not None:
            try:
                return json.loads(raw)
            except (ValueError,UnicodeError):
                self.c['bad_json']+=1
        return None


def row(sid,text,url,title,license,evidence,publisher,group=None):
    return {'id':sid,'text':text,'metadata':{'title':title,'url':url,'license':license,'rights_evidence':evidence,
            'publisher':publisher,'author':publisher,'group':group or sid}}


def archive_identity(body,item,collection):
    m=body.get('metadata',{}); cols=m.get('collection',[])
    cols=[cols] if isinstance(cols,str) else cols
    if (m.get('identifier')!=item or m.get('mediatype')!='texts' or not isinstance(cols,list) or collection not in cols
            or m.get('access-restricted-item') in (True,'true','1') or m.get('language') not in ('eng','English')):
        return None
    creator=m.get('creator',''); rights=m.get('rights',''); license=m.get('licenseurl','')
    if not all(isinstance(x,str) for x in (creator,rights,license)) or re.search(r'(?i)all rights reserved|non.?commercial|no.?derivatives',rights):
        return None
    if OPEN.fullmatch(license) and creator:
        return creator,license
    if FED.match(creator) and PD.search(rights) and not license:
        return creator,'Item-level public-domain claim and federal creator; review pending'
    return None


def archive_rows(f,s):
    hosts={'archive.org'}; collection=s['collection']; query=s['query']
    for page in range(s['offset'],s['offset']+s['files']):
        if not f.active(): break
        params=[('q',f'collection:{collection} AND mediatype:texts AND language:eng AND ({query})'),('fl[]','identifier'),
                ('rows','60'),('page',str(page+1)),('sort[]','identifier asc'),('output','json')]
        listing=f.json(ARCHIVE+'advancedsearch.php?'+urlencode(params),hosts)
        if not isinstance(listing,dict): continue
        f.c['readable_listings']+=1
        for entry in listing.get('response',{}).get('docs',[]):
            if not f.active(): return
            item=entry.get('identifier','')
            if not isinstance(item,str) or not ID.fullmatch(item): continue
            metadata=ARCHIVE+'metadata/'+item
            body=f.json(metadata,hosts,3*MIB)
            if not isinstance(body,dict): continue
            identity=archive_identity(body,item,collection)
            if not identity:
                f.c['rights_unverified']+=1; continue
            creator,license=identity
            files=body.get('files',[])
            for obj in files:
                name=obj.get('name',''); size=str(obj.get('size',''))
                if (obj.get('format')!='DjVuTXT' or obj.get('private') in (True,'true','1') or not name.endswith('_djvu.txt')
                        or not SAFE_PATH.fullmatch(name) or '/' in name or not size.isascii() or not size.isdigit() or not 720<=int(size)<=2*MIB):
                    continue
                uri=ARCHIVE+'download/'+item+'/'+quote(name)
                raw=f.get(uri,hosts|{'archive-mirror'},2*MIB,delay=.30)
                if raw is not None:
                    if len(raw)!=int(size): f.c['length_mismatch']+=1; break
                    yield uri,row(item,raw.decode('utf-8','replace').replace('\f','\n\n'),ARCHIVE+'details/'+item,
                                  body['metadata'].get('title'),license,metadata,creator)
                break


EOT_PATH=re.compile(rb'(?:https://eotarchive\.s3\.amazonaws\.com/)?(crawl-data/EOT-2024/segments/[^/\s]+/wet/[a-zA-Z0-9_.-]+\.wet\.gz)')


def eot_window(compressed,offset,count,max_expanded=512*MIB):
    """Keep the original deterministic order using a heap, not a decompressed in-memory index."""
    from io import BytesIO
    from heapq import nsmallest
    if not (0<=offset<=1000 and 1<=count<=8):
        raise ValueError('invalid EOT shard window')

    def candidates():
        scanned=0
        with gzip.GzipFile(fileobj=BytesIO(compressed)) as source:
            while line:=source.readline(1025):
                scanned+=len(line)
                if scanned>max_expanded or len(line)>1024:
                    raise ValueError('EOT index exceeds streamed manifest envelope')
                if match:=EOT_PATH.fullmatch(line.strip()):
                    path=match[1]
                    yield sha256(path).digest(),path
    selected=nsmallest(offset+count,candidates())
    if len(selected)!=offset+count or len(set(selected))!=len(selected):
        raise ValueError('EOT WET index does not cover a unique planned window')
    return [p.decode('ascii') for _,p in selected[offset:]]


def eot_rows(f,s,root):
    from warcio.archiveiterator import ArchiveIterator
    hosts={'eotarchive.s3.amazonaws.com'}
    manifest=EOT+'crawl-data/EOT-2024/wet.paths.gz'
    raw=f.get(manifest,hosts,16*MIB)
    if not raw: return
    options=eot_window(raw,s['offset'],s['files'])
    f.c['readable_listings']+=1
    seen=set()
    for path in options:
        if not f.active(): break
        with TemporaryDirectory(dir=root) as tmp:
            local=Path(tmp)/'input.wet.gz'
            if not f.get(EOT+path,hosts,384*MIB,local): continue
            f.c['visited_shards']+=1
            with local.open('rb') as stream:
                for record in ArchiveIterator(stream,check_digests=False):
                    if monotonic()>=f.deadline: return
                    if record.rec_type!='conversion': continue
                    url=agency_url(record.rec_headers.get_header('WARC-Target-URI'))
                    if not url or url in seen: continue
                    seen.add(url)
                    text=record.content_stream().read(1024*1024+1)
                    if len(text)>1024*1024: continue
                    host=parsed(url).hostname
                    yield path,row(url,text.decode('utf-8','replace'),url,parsed(url).path.replace('-',' '),
                                   'Publisher authorship and reuse pending; not cleared',url,host)
    if not f.c['visited_shards']:
        raise ValueError('no selected EOT WET shard downloaded within its envelope')


def github_docs_rows(f,s):
    repo=s['repo']; revision=s['revision']; prefix,license=DOCS[repo]
    if repo!='kubernetes/website' or not re.fullmatch(r'[a-f0-9]{40}',revision):
        raise ValueError('invalid scoped documentation source')
    root=f'https://api.github.com/repos/{repo}/git/trees/'
    cursor=revision
    for part in prefix.strip('/').split('/'):
        response=f.json(root+cursor,{'api.github.com'})
        cursor=next((v.get('sha') for v in (response or {}).get('tree',[]) if v.get('type')=='tree' and v.get('path')==part),None)
        if not isinstance(cursor,str) or not re.fullmatch(r'[a-f0-9]{40}',cursor):
            raise ValueError('pinned documentation subtree could not be verified')
    index=f.json(root+cursor+'?recursive=1',{'api.github.com'})
    if not isinstance(index,dict) or index.get('truncated') or index.get('sha')!=cursor:
        raise ValueError('documentation subtree listing is missing or incomplete')
    f.c['readable_listings']+=1
    entries={}
    for v in index.get('tree',[]):
        path=v.get('path'); size=v.get('size'); blob=v.get('sha')
        if (v.get('type')!='blob' or not within(path) or not path.startswith(('tasks/','tutorials/','setup/'))
                or not path.endswith('.md') or path.endswith('_index.md') or type(size) is not int
                or not 720<=size<=384*1024 or not isinstance(blob,str) or not re.fullmatch(r'[a-f0-9]{40}',blob)):
            continue
        entries[path]=(size,blob)
    from hashlib import sha1
    # SHA-1 is used only to check the published Git blob identity, not as a security boundary.
    for path in sorted(entries,key=lambda p:sha256(p.encode()).digest())[:420]:
        if not f.active(): break
        size,claimed=entries[path]; path=prefix+path
        url=f'https://raw.githubusercontent.com/{repo}/{revision}/{path}'
        data=f.get(url,{'raw.githubusercontent.com'},384*1024)
        if data is None:
            continue
        if len(data)!=size or sha1(f'blob {size}\0'.encode()+data).hexdigest()!=claimed:
            f.c['upstream_blob_mismatch']+=1; continue
        f.c['verified_docs']+=1
        text=data.decode('utf-8','replace')
        text=re.sub(r'(?s)\A---\n.*?\n---\n','',text)
        text=re.sub(r'(?ms)^```[^\n]*\n.*?^```[^\n]*\n?','\n',text)
        uri=f'https://github.com/{repo}/blob/{revision}/{path}'
        yield url,row(path,text,uri,path.rsplit('/',1)[-1].replace('-',' '),license,
                      f'https://github.com/{repo}/blob/{revision}/LICENSE',repo,repo)
    if not f.c['verified_docs']:
        raise ValueError('could not retrieve any pinned documentation blobs')


def markdown_rows(f,s,root):
    import tarfile
    repo=s['repo']; revision=s['revision']; prefix,license=DOCS[repo]
    if 'NC' in license or not re.fullmatch(r'[a-f0-9]{40}',revision): raise ValueError('unsupported documentation source')
    link=f'https://codeload.github.com/{repo}/tar.gz/{revision}'
    with TemporaryDirectory(dir=root) as tmp:
        local=Path(tmp)/'docs.tar.gz'
        if not f.get(link,{'codeload.github.com'},256*MIB,local): return
        f.c['readable_listings']+=1
        with tarfile.open(local,'r|gz') as tar:
            for member in tar:
                if monotonic()>=f.deadline: return
                path=member.name.partition('/')[2]
                if (not member.isfile() or not within(path) or not path.startswith(prefix) or not path.endswith('.md')
                        or not 720<=member.size<=384*1024 or path.endswith('_index.md')): continue
                uri=f'https://github.com/{repo}/blob/{revision}/{path}'
                with tar.extractfile(member) as stream:
                    text=stream.read().decode('utf-8','replace')
                text=re.sub(r'(?s)\A---\n.*?\n---\n','',text)
                text=re.sub(r'(?ms)^```[^\n]*\n.*?^```[^\n]*\n?','\n',text)
                yield link,row(path,text,uri,path.rsplit('/',1)[-1].replace('-',' '),license,f'https://github.com/{repo}/tree/{revision}',repo,repo)


def direct_rows(f,s):
    from bs4 import BeautifulSoup
    for url in s['urls']:
        if not f.active(): break
        p=parsed(url)
        if not p or not within(p.path) or (p.hostname not in GOVPOLICY and not agency_url(url)):
            raise ValueError('out-of-scope direct publisher page')
        raw=f.get(url,{p.hostname},2*MIB,delay=.40)
        if not raw: continue
        f.c['readable_listings']+=1
        soup=BeautifulSoup(raw,'html.parser'); main=soup.find('main') or soup.find('article') or soup.find(id='content')
        if not main: continue
        heading=main.find('h1')
        title=heading.get_text(' ',strip=True) if heading else (soup.title.get_text(' ',strip=True) if soup.title else '')
        for el in main(['script','style','nav','aside','footer','form','iframe','figure']): el.decompose()
        paragraphs=[x.get_text(' ',strip=True) for x in main(['p','li','h2','h3','h4']) if not x.find_parent(['li','p'])]
        policy=GOVPOLICY.get(p.hostname,url)
        claim='Open Government Licence publisher default; review pending' if p.hostname in GOVPOLICY else 'First-party federal authorship/exceptions pending review'
        yield url,row(url,'\n\n'.join(paragraphs),url,title,claim,policy,p.hostname)


def live_rows(s,root,c,receipts):
    import requests
    with requests.Session() as session:
        session.trust_env=False
        system_ca=Path('/etc/ssl/certs/ca-certificates.crt')
        if system_ca.is_file():
            session.verify=str(system_ca)
        session.headers['User-Agent']='Ethiel public corpus research (bounded candidate preparation)'
        f=Fetch(session,c,receipts,s)
        fmt=s['format']
        iterator=(archive_rows(f,s) if fmt=='route-archive' else eot_rows(f,s,root) if fmt=='route-eot'
                  else markdown_rows(f,s,root) if fmt=='route-markdown' else github_docs_rows(f,s) if fmt=='route-github-docs' else direct_rows(f,s))
        from contextlib import closing
        with closing(iterator):
            for path,document in iterator:
                c['input_rows']+=1
                yield path,document
        if not c['readable_listings']:
            raise ValueError(f'no readable source response within route envelope (requests={c["requests"]}, '
                             f'non_200={c["non_200"]}, network_errors={c["network_errors"]}, '
                             f'cap_hits={c["download_envelope_hits"]})')
