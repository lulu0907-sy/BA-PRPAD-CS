#!/usr/bin/env python3
"""Collect new experiment outputs without moving or modifying source files."""
from __future__ import annotations
import argparse,os,zipfile
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',default='/data/sy/BA-PRAD');ap.add_argument('--out',default=None);a=ap.parse_args()
    base=Path(a.base).resolve();supp=base/'supplement_P0_P1'
    p0=supp/'STEP02_P0_equal_burden_v1';p1=supp/'STEP02_P1_fixed_delta_v1'
    out=Path(a.out) if a.out else supp/'STEP02_RESULTS_TO_UPLOAD.zip'
    if out.exists():raise FileExistsError('Not overwriting: '+str(out))
    intended=[(p0,'P0_audit.json'),(p0,'P0_equal_burden.csv'),(p0,'P0_tradeoff_curve.csv'),
              (p0,'P0_case_splits.csv'),(p0,'P0_tradeoff_curve.png'),(p0,'FigS_UnitStability_existing.csv'),
              (p1,'P1_audit.json'),(p1,'P1_fixed_delta_case_audit.csv'),(p1,'P1_fixed_delta_manifest.csv')]
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for parent,filename in intended:
            f=parent/filename
            if f.is_file():
                z.write(f,arcname=parent.name+'/'+filename)
                print('ADDED',parent.name+'/'+filename)
            else:print('MISSING',f)
    print('STEP02_REPORT_ZIP='+str(out))

if __name__=='__main__':main()
