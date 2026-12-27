"""Select practical prose for a private, unapproved pilot."""
import re

from native_cpu_frontier_rules import GUIDE, NOISE, TOPIC, basic_prose, parsed

GITHUB_TERMS='https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#6-contributions-under-repository-license'
GPO_TERMS='https://www.govinfo.gov/about/policies'
DOAB_CARD='https://huggingface.co/datasets/common-pile/doab_filtered'
REPO=re.compile(r'[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+')
DIAGNOSE=re.compile(r'\b(?:because|the cause|caused by|the problem|the reason|turns out|traced (?:it|this) to)\b',re.I)
RESOLVED=re.compile(r'\b(?:this (?:works|worked|fixed it|solved it)|(?:confirmed|verified|tested) (?:that|on|with|in)|(?:then|now) (?:it |this )?works|solved (?:by|with)|the fix is to)\b',re.I)
SOFTWARE=re.compile(r'\b(?:configuration|import|export|spreadsheet|formatting|rendering|build|installation|file format|plotting|parser|dependency|documentation|encoding|data frame)\b',re.I)
COPY=re.compile(r'(?im)^\s*\[?bot\]?\s*:|automatically generated (?:issue|pull request)|\[bot\]|copied (?:verbatim|from)|third.party copyright')
SECRET=re.compile(r'(?i)-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:gh[pousr]_[a-z0-9]{20,}|ghs_[a-z0-9]{20,}|AKIA[A-Z0-9]{16})\b|\b(?:token|secret|password|api[_ -]?key)\s*[:=]\s*[\w-]{16,}')
PASSAGE_TOPIC=re.compile(TOPIC.pattern+r'|\b(?:home budgeting|consumer guide|energy conservation|household energy|horticulture|small business|vocational training|career development|public transit|teaching methods|transportation planning)\b',re.I)
OPEN=re.compile(r'(?:Creative Commons - Attribution(?: Share-Alike)? - )?https?://creativecommons\.org/licenses/by(?:-sa)?/(?:2\.0|2\.5|3\.0|4\.0)/?',re.I)
GOV_ID=re.compile(r's3://data\.kl3m\.ai/documents/govinfo/GOVPUB/(GOVPUB-(?:A|C13|TD|HH|ED|EP|L|SBA)-[A-Za-z0-9-]+)/(?:[^/]+/)?(?:pdf|htm|txt|html)\.json')


def select_applied(rule,row,text,md,sid):
    if NOISE.search(text) or SECRET.search(text) or text.count('\ufffd')>5:
        return None
    if rule=='applied-github':
        p=parsed(md.get('url')); repo=md.get('repo'); license=md.get('license'); authors=md.get('authors')
        if (not p or p.hostname!='github.com' or p.query or p.fragment or not isinstance(repo,str)
                or not REPO.fullmatch(repo) or not isinstance(authors,list) or not authors
                or any(not isinstance(a,str) or a.lower().endswith('[bot]') for a in authors)):
            return None
        if not re.fullmatch(r'/'+re.escape(repo)+r'/(?:issues|pull)/[1-9][0-9]*',p.path,re.I):
            return None
        created=row.get('created')
        if (not isinstance(created,str) or not re.match(r'20[0-9]{2}-[0-9]{2}-[0-9]{2}',created) or created[:10]<'2017-03-01'
                or license not in ('MIT','Apache-2.0','BSD-2-Clause','BSD-3-Clause','ISC','CC0-1.0')):
            return None
        if len(text)>48_000 or COPY.search(text):
            return None
        body=re.sub(r'(?ms)^\s*```[^\n]*\n.*?^\s*```[^\n]*$','\n',text)
        body=re.sub(r'(?m)^\s*>[^\n]*','',body)
        if not basic_prose(body) or not (SOFTWARE.search(body[:5000]) and DIAGNOSE.search(body) and RESOLVED.search(body)):
            return None
        return {**md,'publisher':repo,'rights_evidence':GITHUB_TERMS},p.geturl(),license,repo.lower(),body
    if rule=='applied-gov':
        m=GOV_ID.fullmatch(str(sid))
        if not m:
            return None
        group=m[1]
        url=f'https://www.govinfo.gov/app/details/{group}'
        license='Unresolved original federal authorship and third-party rights; derivative mirror claim CC BY 4.0'
        group_label=group.split('-')[1]
        info={**md,'publisher':f'GovInfo document series {group_label}','rights_evidence':GPO_TERMS}
    elif rule=='applied-doab':
        p=parsed(md.get('url')); group=md.get('book_id'); license=md.get('license')
        if (not p or not isinstance(group,str) or not group or not md.get('author') or not md.get('publisher')
                or not isinstance(license,str) or not OPEN.fullmatch(license.strip())):
            return None
        url=p._replace(fragment='').geturl()
        info={**md,'rights_evidence':DOAB_CARD}
    else:
        raise ValueError('unknown applied source rule')
    # Choose instructional sections, not a whole work selected by a stray keyword.
    blocks=re.split(r'(?m)(?:\n\s*\n(?=#+\s)|\n\s*\n(?=(?:CHAPTER|Chapter)\s+[0-9IVX]))',text)
    kept=[]
    for block in blocks:
        if len(block)>48_000:
            block=block[:48_000].rsplit(None,1)[0]
        title=str(md.get('title') or '')
        if (basic_prose(block) and PASSAGE_TOPIC.search(title+' '+block[:6500])
                and GUIDE.search(block[:8000]) and not re.match(r'(?is)^\s*#+\s*(references|bibliography|index|contents)\b',block)):
            kept.append(block)
        if len(kept)>=4:
            break
    return (info,url,license,group,'\n\n'.join(kept)) if kept else None
