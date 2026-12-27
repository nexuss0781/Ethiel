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
