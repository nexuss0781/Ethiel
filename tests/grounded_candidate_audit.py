#!/usr/bin/env python3
"""Offline fixture proving that candidate counts cannot promote or double-count holdout."""
from contextlib import contextmanager
from pathlib import Path
from collections import Counter
import sqlite3
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/fresh'))
from native_cpu_candidate_audit import HoldoutPassages, bounded_lines, fact, scan, stamp


def main():
    with TemporaryDirectory() as folder, sqlite3.connect(':memory:') as db:
        root=Path(folder)
        sources={'reference.txt':'Protected passage.\n', 'practical.txt':
                 'protected passage\nA UNIQUE document!\na unique document.\nBenchmark sentence exactly\n'}
        for path,value in sources.items():
            (root/path).write_text(value)
        train=fact(root/'practical.txt',root); holdout=fact(root/'reference.txt',root)

        @contextmanager
        def download(root,prefix,entry,revision,token):
            yield root/entry['path']

        stream=[('private',train,'practical','train',False),('private',holdout,'reference','holdout',False)]
        accepted={'':Counter()}
        with patch('native_cpu_candidate_audit.transient_remote',download):
            counts,sample=scan(db,root,stream,'revision',None,{stamp('exact','benchmark sentence exactly')},
                               {'practical':100,'reference':100,'quantitative':100},accepted)
        assert accepted['']['train_records']==1 and accepted['']['holdout_records']==1
        assert accepted['']['train_bytes']==counts['practical']['train_bytes']
        assert counts['practical']['train_records']==1
        assert counts['practical']['duplicates']==2
        assert counts['practical']['public_overlap']==1
        assert counts['practical']['shortfall_at_least']==100-len('A UNIQUE document!\n')
        assert counts['reference']['holdout_records']==1 and counts['reference']['candidate_target_upper_bound']==0
        assert counts['quantitative']['shortfall_at_least']==100
        assert len(sample)==1 and sample[0]['line']==2
        (root/'invalid.txt').write_text('no trailing newline')
        try:
            list(bounded_lines(root/'invalid.txt'))
        except ValueError:
            pass
        else:
            raise AssertionError('unframed source was accepted')
    words=[f'word{i}' for i in range(150)]
    passages=HoldoutPassages(); passages.add(words)
    assert passages.overlaps(['a','different','prefix']+words[1:64]+['different','suffix'])
    assert not passages.overlaps(words[1:38]+['different']+words[60:96])
    print('Candidate audit fixture passed')


if __name__=='__main__':
    main()
