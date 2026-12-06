#!/usr/bin/env python3
"""Resolve exact historical runs from pinned status hashes; never choose latest by timestamp."""
from f02_source import A_PINS,B_PINS,C_PINS,sha,req,js
from f03_source import PINS
from pathlib import Path
import argparse,os,shlex
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();base=a.base.resolve()
expected={'STAGEA':A_PINS['status.json'],'STAGEB':B_PINS['status.json'],'STAGEC':C_PINS['status.json'],'F02':PINS['F']['status.json'],'F01':'04d4c655d4364808b3f7df5aa07d682da0934f6183c7639c02aad121b6952d00'}
# All historical runs are under PAPER1* at BASE. Search shallow only; overrides available.
roots=[]
for d in base.glob('PAPER1*'):
    if d.is_dir() and not d.name.startswith('PAPER1_FINAL_SUPPLEMENT'):
        roots.append(d);roots.extend(x for x in d.iterdir() if x.is_dir());roots.extend(x for c in list(d.iterdir()) if c.is_dir() for x in c.glob('*/status.json') if x.is_file())
files={q if q.is_file() else q/'status.json' for q in roots};files={q for q in files if q.is_file()};hashes={q:sha(q) for q in files}
for k,h in expected.items():
    if os.getenv(k):q=Path(os.environ[k]).resolve()/'status.json';req(q.is_file() and sha(q)==h,k+' override status hash mismatch');r=q.parent
    else:
        m=sorted({q.parent.resolve() for q,v in hashes.items() if v==h});req(len(m)==1,k+' exact status match count='+str(len(m))+'; export '+k+'=/absolute/frozen/run then retry');r=m[0]
    print('export '+k+'='+shlex.quote(str(r)))
