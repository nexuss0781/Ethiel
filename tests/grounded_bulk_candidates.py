#!/usr/bin/env python3
"""Spaced shard planning and source eligibility regression checks."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/fresh'))
from native_cpu_bulk_candidates import CATALOGS, MIB, recovery_tail, select, shard_window, split_holdout
from campaign import read
from native_cpu_practical_plus import dotgov_row, stories_rows, worldbank_text_url


def main():
    books={'book_id':'B','author':'Author','publisher':'Publisher',
           'title':'Introduction to Statistics','url':'https://example.org/book',
           'license':'Creative Commons - Attribution - https://creativecommons.org/licenses/by/4.0/'}
    row={'id':'S','metadata':books,'text':'Worked example: calculate the sum of 1, 2, 3, 4 and 5.'}
    assert select('doab-quantitative',row)[3]=='B'
    assert select('doab-practical',row) is None
    row['metadata']={**books,'license':'https://creativecommons.org/licenses/by-nc/4.0/'}
    assert select('doab-quantitative',row) is None
    row={'id':'W','metadata':{'title':'Cookbook/Meals','url':'https://en.wikibooks.org/wiki/Cookbook/Meals',
         'namespace':0,'license':'https://creativecommons.org/licenses/by-sa/4.0/'},'text':'How to prepare dinner.'}
    assert select('wikibooks-practical',row)[3]=='Cookbook'
    assert select('wikibooks-quantitative',row) is None
    row['metadata'].update(url='https://wikibooks.com/wiki/Cookbook/Meals',wiki='wikibooks.com')
    assert select('wikibooks-practical',row) is None
    row['source']='wiki/dump/wikibooks.com'
    assert select('wikibooks-practical',row)[1]=='https://en.wikibooks.org/wiki/Cookbook/Meals'
    for book in map(str,range(1000)):
        assert split_holdout('wikibooks-quantitative',book)==split_holdout('wikibooks-practical',book)
        assert split_holdout('doab-quantitative',book)==split_holdout('doab-practical',book)
    row={'id':'C','metadata':{'url':'globalvoices.org/2024/01/02/article/',
         'warc_url':'https://globalvoices.org/2024/01/02/article/'},'text':'Community housing and education.'}
    assert select('open-web',row)[0]['rights_evidence']
    row['metadata']['warc_url']='https://example.org/2024/01/02/article/'
    assert select('open-web',row) is None
    row={'id':'L','metadata':{'title':'Planning a household budget','author':'Writer',
         'url':'https://workforce.libretexts.org/Bookshelves/example/Chapter',
         'book_url':'https://workforce.libretexts.org/Bookshelves/example',
         'license':'https://creativecommons.org/licenses/by/4.0/'},'text':'Practice listing your household expenses.'}
    # A publisher's chapter must remain in the same split across both collection lanes.
    assert select('libretexts-practical',row)[3]==row['metadata']['book_url']
    for book in map(str,range(100)):
        assert split_holdout('libretexts-practical',book)==split_holdout('libretexts',book)
        assert split_holdout('pressbooks-practical',book)==split_holdout('pressbooks',book)
    prose=('Gardening helps families learn. Choose a sunny place for the bed. Add soil with care. '
           'Use a ruler to measure the depth. Check that seedlings receive regular light. '*9)
    row={'id':'12','title':'Raised garden beds','url':'https://en.wikipedia.org/wiki/Raised_bed_gardening','text':prose}
    assert select('frontier-wiki',row)[3]=='12'
    assert select('frontier-wiki',{**row,'title':'List of gardens'}) is None
    row={'id':'abc','text':prose,'metadata':{'url':'example.org/gardening-guide','warc_url':'https://www.example.org/gardening-guide'}}
    assert select('frontier-web',row)[2].startswith('Unresolved document rights')
    assert select('frontier-web',{**row,'text':prose+' Republished with permission.'}) is None
    row={'id':'abcdefghijk','title':'How to start gardening','duration':180,'channel_id':'UC1234567890123456789012',
         'text':prose*2,'metadata':{'license':'https://creativecommons.org/licenses/by/4.0/',
                                    'url':'https://www.youtube.com/watch?v=abcdefghijk'}}
    assert select('frontier-transcript',row)[3]==row['channel_id']
    row['metadata']['license']='https://creativecommons.org/licenses/by-nc/4.0/'
    assert select('frontier-transcript',row) is None
    row={'id':'P1','text':'Worked example with inputs 2 and 8. '+prose,'metadata':{
         'oa_url':'https://scholar.example.org/10.3333/example','oa_license':'CCBY','s2fieldsofstudy':['Mathematics']}}
    assert select('frontier-paper',row)[3]=='10.3333/example'
    assert select('frontier-paper',{**row,'text':prose}) is None
    body=('How to plan household gardening. This guide explains the steps to prepare the soil and check the result. '+prose)
    gov={'id':'s3://data.kl3m.ai/documents/govinfo/GOVPUB/GOVPUB-A-PURL-LPS101105/pdf.json','text':body}
    assert select('applied-gov',gov)[2].startswith('Unresolved original federal authorship')
    assert select('applied-gov',{**gov,'id':gov['id'].replace('data.kl3m.ai','example.org')}) is None
    assert select('applied-doab',{'id':'B.1','metadata':books,'text':body})[3]=='B'
    assert all(split_holdout('applied-doab',str(i))==split_holdout('doab-quantitative',str(i)) for i in range(200))
    row={'id':'42','created':'2020-01-02T03:04:00','metadata':{'repo':'example/docs','authors':['person'],
         'license':'MIT','url':'https://github.com/example/docs/issues/42'},
         'text':'The import failed because the spreadsheet used an older file format. This worked after exporting it again. '+prose}
    assert select('applied-github',row)[3]=='example/docs'
    assert select('applied-github',{**row,'created':'2016-01-01'}) is None
    assert select('applied-github',{**row,'text':row['text']+' password = abcdefghijklmnopqrstuvwxyz'}) is None
    assert select('applied-github',{**row,'metadata':{**row['metadata'],'authors':['automation[bot]']}}) is None
    assert select('applied-github',{**row,'text':prose}) is None
    public=('Saving energy at home. You can use this guide to check the insulation. '+prose.replace('Gardening','Home maintenance'))
    fed=dotgov_row('s3://data.kl3m.ai/documents/dotgov/www.energy.gov/guidance/saving-energy.json',public)
    assert select('plus-dotgov',fed)[2].startswith('Unresolved first-party')
    assert dotgov_row('s3://data.kl3m.ai/documents/dotgov/www.energy.gov/news/story.json',public) is None
    assert dotgov_row('s3://data.kl3m.ai/documents/dotgov/us-agencies.example.gov/home.json',public) is None
    govuk={'id':'guide1','text':public,'metadata':{'content_id':'guide1','url':'https://www.gov.uk/guidance/saving-energy'}}
    assert select('plus-govuk',govuk) and select('plus-govuk-manual',govuk) is None
    govuk['metadata']['url']='https://www.gov.uk/hmrc-internal-manuals/example/section'
    assert select('plus-govuk-manual',govuk)[3]=='/hmrc-internal-manuals/example'
    world={'id':'123','text':'CC BY 3.0 IGO. '+public,'metadata':{'url':'https://documents.worldbank.org/curated/en/123','title':'Household energy saving handbook'}}
    assert select('plus-worldbank',world) and select('plus-worldbank',{**world,'text':public}) is None
    paper={'id':'1234.5678','text':'Statistics and probability. Worked example 1: sample with 10 or 20 values. '+prose,
           'metadata':{'license':'https://creativecommons.org/licenses/by/4.0/','url':'https://arxiv.org/abs/1234.5678v2'}}
    assert select('plus-arxiv',paper)[3]=='1234.5678'
    with TemporaryDirectory() as d:
        path=Path(d)/'news.tar.gz'; c=Counter()
        scan=json.dumps({'lccn':{'title':'Gazette','lccn':'sn12345678'},'full articles':[{'headline':'Gardening at home','article':prose}]}).encode()
        with tarfile.open(path,'w:gz') as archive:
            member=tarfile.TarInfo('faro_1920/sn12345678/1920-03-04_1_edition01_001.json')
            member.size=len(scan); archive.addfile(member,BytesIO(scan))
        [article]=list(stories_rows(path,c))
        assert c['input_rows']==1 and select('plus-stories',article)[3]=='sn12345678:1920-03'
        assert select('plus-stories',{**article,'metadata':{**article['metadata'],'date':'1940-03-04'}}) is None
    guid='543761492970653971'
    direct=f'https://documents1.worldbank.org/curated/en/{guid}/txt/multi-page.txt'
    assert worldbank_text_url(f'http://documents.worldbank.org/curated/en/{guid}/text/multi-page.txt',guid)==direct
    assert worldbank_text_url(direct,guid)==direct
    assert worldbank_text_url(direct,'999999999999999999') is None
    assert worldbank_text_url(direct.replace('documents1.worldbank.org','example.org'),guid) is None
    assert worldbank_text_url(direct.replace('multi-page.txt','..%2Fpayload.txt'),guid) is None
    reserve=[SimpleNamespace(size=i*MIB,path=str(i)) for i in (765,790,766,768,850,760)]
    assert [f.path for f in recovery_tail(reserve,{'legacy_file_mib':768,'offset':3,'files':3})]==['760','790','850']
    recovery=read(CATALOGS['practical-plus-recovery'])['sources']
    previous=read(CATALOGS['practical-plus'])['sources']
    assert len(recovery)==8 and all(previous[name]['rule']==cfg['rule'] for name,cfg in recovery.items())
    assert all(cfg['max_file_mib']==8192 for cfg in recovery.values() if cfg['format']=='stories')
    seen={}
    for wave in CATALOGS:
        if wave in ('practical-plus-recovery','routed-repair'):
            continue  # a recovery is a replacement, not a disjoint wave
        for key,cfg in read(CATALOGS[wave])['sources'].items():
            rule=cfg.get('rule',key)
            if cfg.get('format','').startswith('route-'):
                # The route planner tests fixed live source identities separately.
                continue
            identity=(cfg.get('repo'),cfg.get('revision'),cfg.get('directory'),cfg.get('file_suffix'),rule,tuple(cfg.get('file_names',())),cfg.get('query'))
            positions=set(shard_window(list(range(256)),cfg))
            prior=seen.setdefault(identity,set())
            if wave=='wiki':
                assert cfg['reinspect_alias'] and positions==prior,key
            else:
                assert positions and not positions.intersection(prior),key
            prior.update(positions)
    print('Candidate source eligibility and disjoint shard windows passed.')


if __name__=='__main__':
    main()
