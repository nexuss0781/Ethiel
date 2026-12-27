"""Practical+ selection and bounded source readers. All returned text is unapproved."""
import json
import re
import tarfile
from pathlib import PurePosixPath
from urllib.parse import unquote

from native_cpu_applied_rules import COPY, OPEN, SECRET
from native_cpu_frontier_rules import GUIDE, NOISE, basic_prose, parsed

DOTGOV_POLICY='https://www.usa.gov/website-policies'
GOVUK_POLICY='https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/'
NEWS_POLICY='https://www.loc.gov/collections/chronicling-america/about-this-collection/rights-and-access/'
WB_POLICY='https://www.worldbank.org/en/access-to-information/open-access-policy'
AGENCIES={'dol.gov','bls.gov','consumerfinance.gov','consumer.ftc.gov','ftc.gov','sba.gov','irs.gov',
          'usa.gov','hud.gov','energy.gov','energystar.gov','epa.gov','transportation.gov','transit.dot.gov',
          'faa.gov','nhtsa.gov','fns.usda.gov','usda.gov','census.gov','nces.ed.gov','ed.gov','acl.gov','ssa.gov'}
PRACTICAL=re.compile(r'\b(?:budget(?:ing)?|credit (?:card|report|score)|consumer|energy (?:saving|efficien\w*)|rent(?:ing|al)?|employment|payroll|training|job search|wages|workplace|benefits|small business|household|career|school|learning|lesson|public transport|public transit|water conservation|recycl\w*|home improvement|travel|housing|retirement|food storage|tax credit|childcare|saving|gardening|starting a business|insulation)\b',re.I)
HOW=re.compile(r'\b(?:checklist|instructions|handbook|user manual|guidance|procedure|frequently asked questions|before you|if you|you (?:can|must|should|need)|where to|what to|step [0-9]+)\b',re.I)
MANUAL=re.compile(r'\b(?:handbook|manual|toolkit|operator guide|user guide|technical guidance)\b',re.I)
THIRD_PARTY=re.compile(r'(?i)all rights reserved|except (?:where|as) otherwise (?:stated|noted).{0,45}third.party|used with (?:kind )?permission|reprinted with permission|not covered by the open government licence')
DROP_PATH=re.compile(r'(?i)/(?:search|news|speeches|press-releases?|rss|feeds?|calendar|events?|foia|privacy|404|sitemap|tag|topics|legislation)(?:[./_-]|$)')
ENGLISH=re.compile(r'\b(?:the|of|to|and|is|in|for|with|are|that|you|this)\b',re.I)
QUANT=re.compile(r'\b(?:probability|statistics|statistical|regression|algebra|geometry|optimization|numerical|econometric|estimators?|sampling|variance|equations?|algorithm|calculus|worked examples?)\b',re.I)
SENSITIVE_TOPICS=re.compile(r'(?i)\b(?:cryptanalys\w*|cryptographic|factorization attack|pathogen\w*|virolog\w*|exploit\w*|weapon\w*|warfare)\b')
EXAMPLE=re.compile(r'\b(?:worked example|numerical example|example [0-9]+|to illustrate|for example|suppose|first we calculate|we can calculate|consider (?:a|the) (?:sample|example))\b',re.I)
WB_LICENSE=re.compile(r'(?i)\b(?:CC BY 3\.0 IGO|CC BY 4\.0|creativecommons\.org/licenses/by/(?:3\.0/igo|4\.0))\b')
WB_RESTRICTED=re.compile(r'(?i)CC BY[- ](?:NC|ND)|creativecommons\.org/licenses/by-(?:nc|nd)|all rights reserved')
LC_ID=re.compile(r'(?:sn[0-9]{8}|[0-9]{10})')


def prose(text):
    return basic_prose(text) and len(ENGLISH.findall(text[:8000]))>=20 and text.count('\ufffd')<=2


def body_text(text):
    text=re.sub(r'(?im)^\s*(?:skip to (?:main )?content|accept (?:all )?cookies|sign up for updates|print this page|share this page|subscribe to .{0,70})\s*$', '', text)
    return text.strip()


def select_plus(rule,row,text,md,sid):
    if NOISE.search(text) or SECRET.search(text) or COPY.search(text):
        return None
    if rule=='plus-stories':
        date=md.get('date'); title=md.get('title'); lccn=md.get('lccn')
        if (not isinstance(date,str) or not re.fullmatch(r'18\d\d-\d\d-\d\d|19[012]\d-\d\d-\d\d',date)
                or date[:4]>'1928' or not isinstance(lccn,str) or not LC_ID.fullmatch(lccn) or not isinstance(title,str)
                or len(text)>35_000 or not prose(text) or THIRD_PARTY.search(text)
                or re.search(r'(?i)\b(?:advertisement|classified ads|patent medicines|prescription for)\b',title)):
            return None
        url=f'https://www.loc.gov/resource/{lccn}/{date}/'
        return {**md,'rights_evidence':NEWS_POLICY},url,'Historical U.S. newspaper; underlying public-domain claim; extraction CC BY 4.0',lccn+':'+date[:7],text
    if rule=='plus-arxiv':
        url=parsed(md.get('url')); license=md.get('license')
        if (not url or url.hostname!='arxiv.org' or not url.path.startswith('/abs/') or not isinstance(license,str)
                or not (OPEN.fullmatch(license.strip()) or license in ('Public Domain','CC0','http://creativecommons.org/publicdomain/zero/1.0/','https://creativecommons.org/publicdomain/zero/1.0/'))
                or not QUANT.search(text[:5000]) or SENSITIVE_TOPICS.search(text[:12_000])):
            return None
        clean=re.split(r'(?im)^\s*#+\s*(?:references|bibliography)\s*$',text,maxsplit=1)[0]
        out=[]
        for m in list(EXAMPLE.finditer(clean))[:20]:
            start=clean.rfind('\n\n',0,m.start())+2
            if start<2 or m.start()-start>480:
                start=max(0,m.start()-240)
            end=min(len(clean),m.end()+4600)
            if out and start<out[-1][0]:
                continue
            excerpt=clean[start:end].strip()
            if prose(excerpt) and not SENSITIVE_TOPICS.search(excerpt) and len(re.findall(r'\d+',excerpt))>=3:
                out.append((end,excerpt))
            if len(out)==4:
                break
        group=re.sub(r'v\d+$','',url.path.removeprefix('/abs/'))
        return ({**md,'rights_evidence':url.geturl()},url.geturl(),license,group,'\n\n'.join(t for _,t in out)) if out else None
    url=parsed(md.get('url')); title=md.get('title') or ''
    if not url or url.query or url.fragment or not isinstance(title,str) or THIRD_PARTY.search(text[:15_000]):
        return None
    if rule=='plus-dotgov':
        host=url.hostname.removeprefix('www.')
        if host not in AGENCIES or not url.path.strip('/') or DROP_PATH.search(url.path):
            return None
        guide=url.path.replace('-',' ').replace('_',' ')+' '+title
        if not PRACTICAL.search(guide+' '+text[:5000]):
            return None
        license='Unresolved first-party federal authorship and embedded rights; KL3M extraction claims CC BY 4.0'
        evidence=DOTGOV_POLICY
        group=host+'/'+ '/'.join(url.path.strip('/').split('/')[:2])
    elif rule in ('plus-govuk','plus-govuk-manual'):
        if url.hostname!='www.gov.uk' or not md.get('content_id'):
            return None
        guide=url.path.replace('-',' ')+' '+title
        if rule.endswith('manual') != bool(MANUAL.search(guide) or '/manual' in url.path or '/hmrc-internal-manuals/' in url.path):
            return None
        if not rule.endswith('manual') and not PRACTICAL.search(guide+' '+text[:3000]):
            return None
        license='Open Government Licence v3.0 publisher default; exclusions and page-level rights review pending'
        evidence=GOVUK_POLICY
        group=url.path.split('/contents',1)[0].split('/print',1)[0]
        if '/hmrc-internal-manuals/' in group:
            group='/'.join(group.split('/')[:3])
    elif rule=='plus-worldbank':
        if url.hostname!='documents.worldbank.org' or not WB_LICENSE.search(text[:18_000]) or WB_RESTRICTED.search(text[:18_000]):
            return None
        if not (PRACTICAL.search(title+' '+text[:5000]) and (GUIDE.search(title) or MANUAL.search(title) or EXAMPLE.search(text[:6000]))):
            return None
        license=WB_LICENSE.search(text[:18_000]).group(0)
        evidence=WB_POLICY
        group=str(md.get('report_number') or sid)
    else:
        raise ValueError('unknown Practical+ selector')
    text=body_text(text)
    if not (prose(text) and (GUIDE.search(text[:14000]) or HOW.search(text[:14000]))):
        return None
    return {**md,'rights_evidence':evidence},url.geturl(),license,group,text[:96_000]


def dotgov_row(identifier,text):
    m=re.fullmatch(r's3://data\.kl3m\.ai/documents/dotgov/([a-z0-9.-]+)(/[^?#]{1,1700})\.json',str(identifier))
    if not m or m[1].removeprefix('www.') not in AGENCIES or DROP_PATH.search(unquote(m[2])):
        return None
    return {'id':identifier,'text':text,'metadata':{'url':f'https://{m[1]}{m[2]}','provenance':identifier,'publisher':m[1]}}


def stories_rows(path,counters):
    # Never extract the tar or run upstream dataset code. Bound each member and stream in archive order.
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('.json'):
                continue
            if member.size>4*1024*1024:
                counters['oversize_members']+=1
                continue
            try:
                with archive.extractfile(member) as f:
                    scan=json.load(f)
            except (ValueError,UnicodeError):
                counters['invalid_members']+=1
                continue
            if not isinstance(scan,dict) or not isinstance(scan.get('full articles'),list):
                counters['invalid_members']+=1
                continue
            base=PurePosixPath(member.name).stem
            issue=scan.get('lccn'); issue=issue if isinstance(issue,dict) else {}
            lccn=next((str(v) for v in [PurePosixPath(member.name).parts[-2] if '/' in member.name else '',*issue.values(),*base.split('_')] if LC_ID.fullmatch(str(v))),None)
            if lccn is None:
                match=re.search(r'(?<![a-z0-9])(?:sn[0-9]{8}|[0-9]{10})(?![0-9])',member.name)
                lccn=match.group(0) if match else None
            date=base.split('_')[0]
            if re.fullmatch(r'\d{8}',date):
                date=f'{date[:4]}-{date[4:6]}-{date[6:]}'
            for ordinal,article in enumerate(scan['full articles']):
                counters['input_rows']+=1
                if not isinstance(article,dict) or not isinstance(article.get('article'),str):
                    counters['invalid_articles']+=1
                    continue
                yield {'id':f'{base}:{ordinal}','text':article['article'],'metadata':{'title':article.get('headline') or '',
                    'author':article.get('byline'),'publisher':issue.get('title'),'date':date,'lccn':lccn,'provenance':member.name}}


def worldbank_text_url(locator,sid):
    """Resolve the legacy WDS text link to the first-party static download endpoint."""
    p=parsed(locator)
    if (not p or p.hostname not in {'documents.worldbank.org','documents1.worldbank.org'}
            or not isinstance(sid,str) or not re.fullmatch(r'[0-9]{10,25}',sid)):
        return None
    match=re.fullmatch(r'/curated/en/'+sid+r'/(?:text|txt)/([A-Za-z0-9_.%-]{1,240}\.txt)',p.path)
    if not match or not re.fullmatch(r'[A-Za-z0-9_. -]{1,240}\.txt',unquote(match[1])):
        return None
    return f'https://documents1.worldbank.org/curated/en/{sid}/txt/{match[1]}'


def public_rows(spec,counters,receipts):
    """Retrieve bounded public API material, retaining response digests but no raw public artifact."""
    from hashlib import sha256
    import time
    from urllib.parse import urlencode, urljoin

    import requests
    from bs4 import BeautifulSoup

    mode=spec['format']
    hosts={'www.gov.uk'} if mode=='govuk' else {'search.worldbank.org','documents.worldbank.org','documents1.worldbank.org'}
    seen=set()
    with requests.Session() as session:
        session.trust_env=False
        session.headers['User-Agent']='Ethiel corpus preparation (public source review)'

        def read_url(url, cap):
            for _ in range(4):
                p=parsed(url)
                try:
                    allowed=p and p.hostname in hosts and p.port in (443,None)
                except ValueError:
                    allowed=False
                if not allowed or p.scheme!='https':
                    counters['out_of_scope_urls']+=1
                    return None
                if mode=='govuk':
                    time.sleep(.45)
                for attempt in range(3):
                    try:
                        response=session.get(url,stream=True,timeout=(8,24),allow_redirects=False)
                    except requests.RequestException:
                        counters['network_errors']+=1
                        time.sleep(1+attempt)
                        continue
                    with response:
                        if response.status_code in (301,302,303,307,308) and response.headers.get('Location'):
                            new=urljoin(url,response.headers['Location'])
                            # Some legacy first-party links redirect to their HTTP spelling.
                            # Upgrade only an allowlisted, credential-free, default-port endpoint.
                            target=parsed(new)
                            if mode=='worldbank' and target and target.hostname in hosts and target.scheme=='http':
                                try:
                                    if target.port in (None,80):
                                        new=target._replace(scheme='https',netloc=target.hostname).geturl()
                                except ValueError:
                                    pass
                            if new==url:
                                counters['redirect_loops']+=1
                                return None
                            url=new
                            break
                        if response.status_code in (429,500,502,503,504):
                            counters['retryable_http_errors']+=1
                            wait=response.headers.get('Retry-After','')
                            time.sleep(min(int(wait),30) if wait.isascii() and wait.isdigit() else 1+2*attempt)
                            continue
                        if response.status_code!=200:
                            counters['non_200']+=1
                            return None
                        try:
                            data=bytearray()
                            for part in response.iter_content(32*1024):
                                data.extend(part)
                                if len(data)>cap:
                                    counters['oversize_responses']+=1
                                    return None
                            return str(url),bytes(data)
                        except requests.RequestException:
                            counters['network_errors']+=1
                else:
                    return None
            return None

        def checked_json(url):
            item=read_url(url,8*1024*1024)
            if not item:
                return None
            address,data=item
            try:
                payload=json.loads(data)
            except ValueError:
                counters['invalid_json']+=1
                return None
            if not isinstance(payload,dict):
                counters['invalid_json']+=1
                return None
            return address,data,payload

        def note(address,data):
            receipts.append({'path':address,'sha256':sha256(data).hexdigest(),'bytes':len(data)})

        for slot in range(spec['offset'],spec['offset']+spec['files']):
            if mode=='govuk':
                params={'count':100,'start':slot*100,'order':'-public_timestamp','fields':'link,title',
                        'filter_content_store_document_type':spec['query']}
                endpoint='https://www.gov.uk/api/search.json?'+urlencode(params)
            else:
                params={'format':'json','rows':100,'os':slot*100,'lang_exact':'English','strdate':'2012-07-01',
                        'enddate':'2026-12-19','qterm':spec['query'],'fl':'txturl,display_title,repnb,guid,lang,docdt'}
                endpoint='https://search.worldbank.org/api/v3/wds?'+urlencode(params)
            counters['visited_pages']+=1
            listing=checked_json(endpoint)
            if listing is None:
                counters['listing_failures']+=1
                continue
            address,data,body=listing; note(address,data)
            results=body.get('results',[]) if mode=='govuk' else list(body.get('documents',{}).values())
            if not results:
                counters['empty_pages']+=1
                break
            for hit in results:
                if not isinstance(hit,dict):
                    continue
                counters['listed_rows']+=1
                if mode=='govuk':
                    path=hit.get('link')
                    if not isinstance(path,str) or not re.fullmatch(r'/[a-zA-Z0-9][a-zA-Z0-9_./-]{1,399}',path) or '..' in path.split('/') or path in seen:
                        continue
                    seen.add(path)
                    got=checked_json('https://www.gov.uk/api/content'+path)
                    if got is None:
                        counters['document_fetch_failures']+=1
                        continue
                    address,data,obj=got
                    if obj.get('locale','en')!='en' or obj.get('withdrawn_notice') or obj.get('document_type') in {'redirect','gone','placeholder'}:
                        counters['unavailable_content']+=1
                        continue
                    details=obj.get('details') or {}; content_id=obj.get('content_id')
                    if not isinstance(details,dict) or not isinstance(content_id,str):
                        counters['unavailable_content']+=1
                        continue
                    items=[details.get('body')]
                    if isinstance(details.get('parts'),list):
                        items += [p.get('body') for p in details['parts'] if isinstance(p,dict)]
                    # Manual landing pages often contain no prose. Do not ingest their index as content.
                    html='\n'.join(t for t in items if isinstance(t,str))
                    soup=BeautifulSoup(html,'html.parser')
                    for el in soup(['script','style','nav','aside','footer','form','iframe','figure']):
                        el.decompose()
                    for el in soup(['p','li','h1','h2','h3','h4','br','tr']):
                        el.append('\n')
                    text=soup.get_text(' ').strip()
                    attribution='GOV.UK'
                    links=obj.get('links') or {}
                    if isinstance(links,dict):
                        orgs=links.get('organisations') or links.get('primary_publishing_organisation') or []
                        if isinstance(orgs,list):
                            attribution=', '.join(str(o.get('title')) for o in orgs if isinstance(o,dict) and o.get('title')) or attribution
                    meta={'content_id':content_id,'url':'https://www.gov.uk'+path,'title':obj.get('title'),
                          'publisher':attribution,'warc_date':obj.get('public_updated_at'),'provenance':address}
                    sid=content_id
                else:
                    sid=hit.get('guid'); locator=worldbank_text_url(hit.get('txturl'),sid)
                    if not locator or sid in seen:
                        counters['unusable_text_links']+=1
                        continue
                    seen.add(sid)
                    got=read_url(locator,2*1024*1024)
                    if got is None:
                        counters['document_fetch_failures']+=1
                        continue
                    address,data=got; text=data.decode('utf-8','replace')
                    if text.lstrip().startswith(('<!DOCTYPE','<html','<HTML')):
                        counters['unavailable_content']+=1
                        continue
                    meta={'url':f'https://documents.worldbank.org/curated/en/{sid}','title':hit.get('display_title'),
                          'publisher':'World Bank','warc_date':hit.get('docdt'),'report_number':hit.get('repnb'),'provenance':address}
                counters['input_rows']+=1
                note(address,data)
                yield address,{'id':sid,'text':text.strip(),'metadata':meta}
        if counters['visited_pages']==counters['listing_failures']:
            raise ValueError('public API returned no readable listing pages')
