#!/usr/bin/env python3
"""Acquire a bounded, pinned candidate tranche. Never mark it approved or start training."""
import argparse
from fnmatch import fnmatchcase
from hashlib import sha256
from html.parser import HTMLParser
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from campaign import ROOT, digest, dump, fact, read, require
from native_cpu import DEFAULT

SPECS=ROOT/'configs/ethiel-grounded-candidate-sources.json'
MAX_ARCHIVE=128*1024*1024
MAX_DOCUMENT=1024*1024


class Prose(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.body=False
        self.parts=[]

    def handle_starttag(self, tag, attrs):
        if tag=='body':
            self.body=True
        if tag in ('p','br','h1','h2','section'):
            self.parts.append(' ')

    def handle_endtag(self, tag):
        if tag=='body':
            self.body=False

    def handle_data(self, data):
        if self.body:
            self.parts.append(data)


def normalize(name, raw):
    text=raw.decode('utf-8-sig')
    if name.endswith('.xhtml'):
        parser=Prose(); parser.feed(text); parser.close(); text=''.join(parser.parts)
    elif name.endswith('.md') and text.startswith('---\n'):
        text=text.split('\n---\n',1)[1]
    return ' '.join(text.split())


def fetch(spec, archive):
    url=f'https://codeload.github.com/{spec["repo"]}/tar.gz/{spec["revision"]}'
    count=0
    with urlopen(url,timeout=60) as source, archive.open('xb') as dest:
        require(source.geturl()==url,'unexpected source redirect')
        while chunk:=source.read(1024*1024):
            count+=len(chunk)
            require(count<=MAX_ARCHIVE,'candidate source archive exceeds bound')
            dest.write(chunk)
    require(count>0,'empty source archive')


def matches(path, pattern):
    return path.count('/')==pattern.count('/') and fnmatchcase(path,pattern)


def acquire(spec, root, fetch_archive=fetch):
    name=spec['id']; bucket=spec['bucket']; rev=spec['revision']
    require(re.fullmatch('[a-z0-9-]+',name) and re.fullmatch('[0-9a-f]{40}',rev) and
            re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+',spec['repo']),'invalid candidate source identity')
    folder=root/'sources'/bucket/name; folder.mkdir(parents=True)
    reports=[]; counts={p:0 for p in spec['paths']}; license_paths={}
    with TemporaryDirectory(dir=root) as scratch:
        archive=Path(scratch)/'source.tar.gz'
        fetch_archive(spec,archive)
        archive_sha=digest(archive)
        expected_root=spec['repo'].split('/')[-1]+'-'+rev
        with tarfile.open(archive,'r:gz') as tar, (folder/'documents.txt').open('wb') as out:
            seen=set()
            for item in tar:
                if not item.isfile():
                    continue
                parts=PurePosixPath(item.name)
                if parts.is_absolute() or '..' in parts.parts or parts.parts[0]!=expected_root:
                    continue
                path=PurePosixPath(*parts.parts[1:]).as_posix()
                selected=[p for p in spec['paths'] if matches(path,p)]
                if path not in spec['licenses'] and not selected:
                    continue
                require(path not in seen and 0<item.size<=MAX_DOCUMENT,'duplicate or oversized candidate archive member')
                seen.add(path)
                with tar.extractfile(item) as fd:
                    raw=fd.read(MAX_DOCUMENT+1)
                require(len(raw)==item.size,'truncated candidate archive member')
                if path in spec['licenses']:
                    target=folder/f'upstream-license-{spec["licenses"].index(path):02}.txt'
                    target.write_bytes(raw); license_paths[path]=fact(target,root)
                else:
                    for p in selected:
                        counts[p]+=1
                    text=normalize(path,raw).encode('utf-8')
                    if len(text)>=300:
                        require(b'\x00' not in text and len(text)<=MAX_DOCUMENT,'invalid normalized candidate text')
                        reports.append({'upstream_path':path,'upstream_sha256':sha256(raw).hexdigest(),
                                        'text_sha256':sha256(text).hexdigest(),'bytes':len(text)})
                        out.write(text+b'\n')
    missing=sorted((set(spec['licenses'])-set(license_paths)) | {p for p,count in counts.items() if not count})
    require(not missing and reports,f'{name}: pinned documents or license files missing: {missing}')
    report=folder/'provenance.json'; dump(report,{'source':spec,'archive_sha256':archive_sha,
                                                'upstream_license_files':license_paths,'documents':reports})
    return {'source_id':name,'bucket':bucket,'documents':len(reports),'data':fact(folder/'documents.txt',root),
            'provenance':fact(report,root),'licenses':list(license_paths.values())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    cfg=read(DEFAULT); specs=read(SPECS)
    buckets={s['id'] for s in cfg['sources']}
    rows=specs['sources']
    require(specs['schema']=='ethiel.grounded-candidate-sources.v1' and rows and
            len({s['id'] for s in rows})==len(rows) and all(s['bucket'] in buckets for s in rows),'invalid source catalog')
    a.out.mkdir()
    entries=[acquire(s,a.out) for s in rows]
    dump(a.out/'candidate.json',{'schema':'ethiel.grounded-candidate-tranche.v1','status':'candidate-not-approved',
         'recipe_sha256':digest(DEFAULT),'source_specs_sha256':digest(SPECS),'entries':entries,
         'unrepresented_buckets':sorted(buckets-{r['bucket'] for r in entries}),
         'pending':['license-scope and jurisdiction review','benchmark exclusion','cross-source deduplication',
                    'stratified human review','holdout isolation','exact native target floors']})
    for item in entries:
        print(f'{item["bucket"]}: {item["documents"]} candidate documents, {item["data"]["bytes"]} normalized bytes')


if __name__=='__main__':
    main()
