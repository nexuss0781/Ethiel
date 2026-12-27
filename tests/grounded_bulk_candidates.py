#!/usr/bin/env python3
"""Spaced shard planning and source eligibility regression checks."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/fresh'))
from native_cpu_bulk_candidates import CATALOGS, select, shard_window, split_holdout
from campaign import read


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
    seen={}
    for wave in CATALOGS:
        for key,cfg in read(CATALOGS[wave])['sources'].items():
            rule=cfg.get('rule',key)
            identity=(cfg['repo'],cfg['revision'],cfg['directory'],cfg.get('file_suffix'),rule)
            positions=set(shard_window(list(range(100)),cfg))
            prior=seen.setdefault(identity,set())
            if wave=='wiki':
                assert cfg['reinspect_alias'] and positions==prior,key
            else:
                assert positions and not positions.intersection(prior),key
            prior.update(positions)
    print('Candidate source eligibility and disjoint shard windows passed.')


if __name__=='__main__':
    main()
