"""Conservative candidate selectors for the large-corpus intake. Rights must still be reviewed."""
import re
from urllib.parse import parse_qs, urlsplit

TOPIC=re.compile(r'\b(?:household|gardening|compost(?:ing)?|meal planning|cooking|home maintenance|home repair|personal finance|budgeting|job interview|career planning|workplace|time management|public transport(?:ation)?|cycling|food preparation|energy efficiency|community planning|lesson planning|study skills|sewing|water conservation)\b',re.I)
GUIDE=re.compile(r'\b(?:how to|guide|steps?|tutorial|walkthrough|instructions|worked example|practical example|what you need|you can|method)\b',re.I)
NOISE=re.compile(r'\b(?:subscribe to (?:my|our) channel|affiliate link|sponsored by|republished with permission|all rights reserved|answers onstartups|not the answer you.re looking for)\b',re.I)
BY=re.compile(r'(?:Creative Commons - Attribution - )?https?://creativecommons\.org/licenses/by/(?:2\.0|2\.5|3\.0|4\.0)/?',re.I)
CC_HOST='https://huggingface.co/datasets/common-pile/cccc_filtered'
WIKI_TERMS='https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use'
PAPER_FIELDS={'Mathematics','Physics','Economics','Engineering','Computer Science','Materials Science','Education'}
EXAMPLE=re.compile(r'\b(?:worked examples?|illustrative examples?|numerical examples?|as an example|to illustrate|for example, (?:we |let |consider |suppose )|consider (?:the case|an example))\b',re.I)


def parsed(url):
    try:
        if not isinstance(url,str) or len(url)>2500:
            return None
        p=urlsplit(url if '://' in url else 'https://'+url)
        return p if p.scheme in ('http','https') and p.hostname and p.username is None and p.password is None else None
    except ValueError:
        return None


def hostkey(p):
    return p.hostname.removeprefix('www.')


def basic_prose(text):
    if len(text)<720 or len(text)>2_000_000:
        return False
    sample=text[:24_000]
    if len(re.findall(r'[.!?][\s\n]',sample))<4:
        return False
    return sum(c.isalpha() for c in sample)*2>=len(sample)


def examples_only(text):
    # Keep explanatory passages, not entire PDFs with bibliography and unrelated experiments.
    paragraphs=re.split(r'\n\s*\n',text.split('\nReferences\n',1)[0])
    selected=[]
    for paragraph in paragraphs:
        if len(paragraph)<240 or not EXAMPLE.search(paragraph) or len(re.findall(r'\d+',paragraph))<2:
            continue
        if not basic_prose(paragraph):
            continue
        selected.append(paragraph[:6500])
        if len(selected)>=5:
            break
    return '\n\n'.join(selected)


def select_frontier(rule,row,text,md,sid):
    if rule=='frontier-wiki':
        title=row.get('title'); p=parsed(row.get('url'))
        if not p or hostkey(p)!='en.wikipedia.org' or not p.path.startswith('/wiki/') or p.query:
            return None
        if not isinstance(title,str) or ':' in title or re.match(r'(?i)^(?:list of |index of |outline of |timeline of |\d{4} in )',title):
            return None
        if '(disambiguation)' in title or not basic_prose(text):
            return None
        return {**md,'title':title,'rights_evidence':WIKI_TERMS,'author':'Wikipedia contributors'},p.geturl(),'Wikimedia CC BY-SA/GFDL; release review pending',str(sid),text
    if rule=='frontier-web':
        p=parsed(md.get('url')); warc=parsed(md.get('warc_url'))
        if not p or not warc or hostkey(p)!=hostkey(warc) or not warc.path or warc.path=='/' or not basic_prose(text):
            return None
        lead=warc.path.replace('-',' ').replace('_',' ')+' '+text[:2100]
        if not TOPIC.search(lead) or not GUIDE.search(lead) or NOISE.search(text[:12000]):
            return None
        if re.search(r'(?i)/(?:tag|search|category|user|talk|forum|login|cart)(?:[/:_.]|$)',warc.path):
            return None
        # This pinned release can lack a per-page license. Do not infer one or claim approval.
        url=warc._replace(query='',fragment='').geturl()
        license=md.get('license')
        return {**md,'rights_evidence':CC_HOST,'publisher':hostkey(warc)},url,license if isinstance(license,str) and license else 'Unresolved document rights; filtered crawl candidate',hostkey(warc)+warc.path.rstrip('/'),text
    if rule=='frontier-transcript':
        p=parsed(md.get('url')); title=row.get('title'); channel=row.get('channel_id'); seconds=row.get('duration')
        if not p or hostkey(p)!='youtube.com' or p.path!='/watch' or parse_qs(p.query).get('v')!=[str(sid)]:
            return None
        license=md.get('license'); description=row.get('description')
        if not isinstance(license,str) or not BY.fullmatch(license.strip()) or not isinstance(title,str) or not isinstance(channel,str) or not re.fullmatch(r'UC[\w-]{20,30}',channel):
            return None
        if not isinstance(seconds,int) or not 180<=seconds<=5400 or not basic_prose(text):
            return None
        # Require a recognizable subject and instructional intent; reject video-only passages and ads.
        lead=title+' '+(description[:800] if isinstance(description,str) else '')
        if not TOPIC.search(lead+' '+text[:1500]) or not GUIDE.search(lead+' '+text[:1200]) or NOISE.search(text):
            return None
        rate=len(text.split())*60/seconds
        if not 55<=rate<=260 or len(re.findall(r'as you can see|on the screen|click here|\[music\]',text,re.I))>8:
            return None
        return {**md,'title':title,'author':channel,'rights_evidence':f'https://www.youtube.com/channel/{channel}'},f'https://www.youtube.com/watch?v={sid}',license,channel,text
    if rule=='frontier-paper':
        p=parsed(md.get('oa_url')); fields=md.get('s2fieldsofstudy') or md.get('extfieldsofstudy')
        if not p or not isinstance(fields,list) or not any(isinstance(x,str) and x in PAPER_FIELDS for x in fields):
            return None
        if md.get('oa_license') not in ('CCBY','CC0'):
            return None
        body=examples_only(text)
        if not body:
            return None
        url=p._replace(query='',fragment='').geturl()
        doi=re.search(r'10\.\d{4,9}/[^\s?#]+',url,re.I)
        group=doi.group().removesuffix('.pdf').lower() if doi else str(sid)
        return {**md,'rights_evidence':url},url,md['oa_license'],group,body
    raise ValueError('unknown frontier source rule')
