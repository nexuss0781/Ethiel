#!/usr/bin/env python3
"""Compare incremental BPE against the simple original full-corpus counting rule."""
from collections import Counter
from pathlib import Path
import random
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def reference(corpus, goal, cap, minimum):
    seq=[]
    for line in corpus.split(b'\n'):
        if cap==0:
            break
        chars=line.removesuffix(b'\r')[:cap]
        seq.append([7+c for c in chars]); cap-=len(chars)
    merges=[]
    while 263+len(merges)<goal:
        counts=Counter((a,b) for x in seq for a,b in zip(x,x[1:]))
        if not counts:
            break
        a,b=min(counts,key=lambda p:(-counts[p],p))
        if counts[a,b]<minimum:
            break
        token=263+len(merges); merges.append((a,b)); fresh=[]
        for x in seq:
            y=[]; i=0
            while i<len(x):
                if i+1<len(x) and (x[i],x[i+1])==(a,b):
                    y.append(token); i+=2
                else:
                    y.append(x[i]); i+=1
            fresh.append(y)
        seq=fresh
    return merges


def main(binary):
    r=random.Random(42)
    with TemporaryDirectory() as d:
        for k in range(35):
            root=Path(d)
            lines=[''.join(r.choices('aaaabaabccdef 123é',k=r.randrange(1,190))) for _ in range(r.randrange(3,40))]
            corpus=('\n'.join(lines)+'\n').encode()
            source=root/'input'; source.write_bytes(corpus); out=root/'tokenizer'
            goal=(300,512,900)[k%3]; cap=(319,4096,16384)[k%3]; minimum=(2,3,4)[k%3]
            merges=reference(corpus,goal,cap,minimum)
            subprocess.run([binary,'tokenizer','--input',str(source),'--out',str(out),'--vocab',str(goal),
                            '--max-bytes',str(cap),'--min-count',str(minimum)],check=True,stdout=subprocess.DEVNULL)
            data=out.read_bytes()
            assert data[:8]==b'ETHBPE01' and struct.unpack_from('<I',data,8)[0]==len(merges)
            assert list(struct.iter_unpack('<II',data[12:-8]))==merges,k
    print('35 native tokenizers match the original algorithm merge-for-merge')


if __name__=='__main__':
    main(sys.argv[1])
