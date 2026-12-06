#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BA-PRPAD P0/P1 Step 01: non-destructive discovery only.

No large data arrays are loaded; nothing inside historical project/dataset is modified.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile
import zipfile

DEFAULT_BASE = Path('/data/sy/BA-PRAD')
UNITS = {('2019','31TCF'):454,('2019','31TCG'):797,('2019','31TDG'):686,
         ('2020','31TCF'):454,('2020','31TCG'):792,('2020','31TDG'):686}
TEXT_EXT = {'.csv','.tsv','.txt','.json','.jsonl','.parquet','.npy','.npz','.feather','.arrow','.pkl','.pickle'}
HIGH_VALUE = re.compile(r'(stage[_-]?(1[256789])|full[_-]?benchmark|semisynthetic|semisynth|five[_-]?method|5[_-]?method|freeze|frozen|unit[_-]?stability|figs[_-]?unit|score|prediction|predict|manifest|clean[_-]?control|candidate)',re.I)
NAME_SCORE = re.compile(r'(score|predict|prediction|results?|event|clean|summary|case|detail|full|record|parcel|meta|benchmark|figure|figs|unit)',re.I)
SOURCE_NEED = re.compile(r'^(config|utils|npy_table_io|stage6_ba_prpad|stage6_additional_baselines|stage6_anomaly_detection|15[a-z]_|16[a-z]_|17[a-z]_|18[a-z]_|19[a-z]_).*\.py$',re.I)
CODE_HIT = re.compile(r'(2\.5|delta|offset|sigma|median|mad|score|threshold|K\s*=|freeze|event_time|is_event|clean.control|np\.save|to_csv|pd\.read|load\(|save\(|FigS_UnitStability)',re.I)


def sha256_file(p:Path) -> str:
    d=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            d.update(block)
    return d.hexdigest()


def preview_file(p:Path)->dict:
    info={'path':str(p),'size_bytes':p.stat().st_size,'suffix':p.suffix.lower()}
    suffix=p.suffix.lower()
    try:
        if suffix in ('.csv','.tsv'):
            dialect='excel-tab' if suffix=='.tsv' else 'excel'
            with p.open('r',encoding='utf-8-sig',errors='replace',newline='') as f:
                rdr=csv.reader(f,dialect=dialect)
                info['header']=next(rdr,[])[:120]
                rows=[]
                for _,row in zip(range(2),rdr):
                    # No raw values exported; fields only.
                    rows.append(len(row))
                info['first_two_row_column_counts']=rows
        elif suffix=='.npy':
            # Read NumPy header only, not array contents.
            try:
                from numpy.lib import format as npfmt
                with p.open('rb') as f:
                    v=npfmt.read_magic(f)
                    if v==(1,0): shape,fortran,dtype=npfmt.read_array_header_1_0(f)
                    else: shape,fortran,dtype=npfmt.read_array_header_2_0(f)
                info.update({'shape':list(shape),'dtype':str(dtype),'fortran_order':bool(fortran)})
            except Exception as e: info['npy_header_error']=str(e)[:200]
        elif suffix=='.npz':
            with zipfile.ZipFile(p) as z:
                info['members']=[{'name':zinfo.filename,'size_bytes':zinfo.file_size} for zinfo in z.infolist()[:60]]
        elif suffix=='.parquet':
            try:
                import pyarrow.parquet as pq
                pf=pq.ParquetFile(p)
                info['columns']=pf.schema.names[:120]
                info['nrows']=pf.metadata.num_rows
            except ImportError: info['parquet_note']='pyarrow unavailable; header omitted'
            except Exception as e: info['parquet_error']=str(e)[:200]
        elif suffix=='.json':
            if p.stat().st_size<1_000_000:
                obj=json.loads(p.read_text(encoding='utf-8'))
                if isinstance(obj,dict): info['top_keys']=list(obj.keys())[:80]
                elif isinstance(obj,list): info['item_count']=len(obj)
        elif suffix=='.jsonl':
            with p.open(encoding='utf-8',errors='replace') as f:
                line=f.readline()
                if len(line)<100_000:
                    obj=json.loads(line)
                    if isinstance(obj,dict):info['top_keys']=list(obj.keys())[:80]
    except Exception as e:
        info['preview_error']=str(e)[:250]
    return info


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=DEFAULT_BASE)
    parser.add_argument('--max-previews',type=int,default=160)
    args=parser.parse_args()
    base=args.base.resolve()
    project=base/'baidu_download'/'BA_PRPAD_repro_final_v1'
    data=base/'datasets'/'Sen4AgriNet'/'data'
    if not project.is_dir() or not data.is_dir():
        raise SystemExit('FATAL: project or data path missing. BASE=%s PROJECT=%s DATA=%s'%(base,project,data))
    # Create output only in standalone BA-PRAD workspace, not under source project.
    stamp=dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    out_root=base/'supplement_P0_P1'
    out_root.mkdir(parents=True, exist_ok=True)
    out=out_root/('STEP01_'+stamp)
    j=1
    while out.exists():
        out=out_root/('STEP01_'+stamp+'_'+str(j));j+=1
    out.mkdir()

    units=[]
    for (year,tile),expected in UNITS.items():
        p=data/year/tile
        got=sum(1 for _ in p.glob('*.nc')) if p.is_dir() else 0
        units.append({'year':year,'tile':tile,'path':str(p),'nc_count':got,'expected':expected,'match':got==expected})
    total=sum(x['nc_count'] for x in units)

    code_files=[p for p in project.iterdir() if p.is_file() and p.suffix.lower()=='.py']
    source_pins=[]
    hits=[]
    code_for_bundle=[]
    for p in sorted(code_files):
        if SOURCE_NEED.search(p.name) or p.name in ('stage5_center_boundary.py','stage4_parcel_timeseries.py'):
            source_pins.append({'file':p.name,'size':p.stat().st_size,'sha256':sha256_file(p)})
            if p.stat().st_size<=1_500_000: code_for_bundle.append(p)
            try:
                for i,line in enumerate(p.read_text(encoding='utf-8',errors='replace').splitlines(),1):
                    if CODE_HIT.search(line):
                        hits.append({'source':p.name,'line':i,'excerpt':line.strip()[:240]})
            except Exception: pass
    # File names only: no opening of large datasets.
    found=[]
    all_file_count=0
    result_root=project/'output_npy_v1'
    for scan_root in (result_root, project/'logs', project/'_paper_result_tables_20260727_103650'):
        if not scan_root.exists(): continue
        for dirpath, dirs, files in os.walk(scan_root, followlinks=False):
            dirs[:]=[d for d in dirs if d not in ('__pycache__','.git','.venv','venv')]
            for name in files:
                all_file_count+=1
                p=Path(dirpath)/name
                rel=p.relative_to(project)
                special=bool(re.search(r'figs?.?unit.?stability|unit.?stability',str(rel),re.I))
                if p.suffix.lower() not in TEXT_EXT and not special: continue
                # prioritize stage/frozen and score tables, but do not assume schema
                s=(20 if special else 0)+5*bool(HIGH_VALUE.search(str(rel)))+3*bool(NAME_SCORE.search(name))
                if s==0: continue
                try:size=p.stat().st_size
                except OSError:continue
                found.append({'path':str(p),'rel':str(rel),'size_bytes':size,'suffix':p.suffix.lower(),'priority':s})
    found.sort(key=lambda x:(-x['priority'],0 if re.search(r'full|freeze|semisynthetic|figs',x['rel'],re.I) else 1,x['size_bytes'],x['rel']))

    # Preview ONLY small structured files. Avoid huge arrays by metadata-only headers.
    selected=[]
    for x in found:
        p=Path(x['path'])
        ext=x['suffix']
        if ext in ('.csv','.tsv','.json','.jsonl') and x['size_bytes']>300_000_000:continue
        if ext=='.npz' and x['size_bytes']>100_000_000:continue
        if ext not in ('.csv','.tsv','.json','.jsonl','.npy','.npz','.parquet'):continue
        selected.append(x)
        if len(selected)>=args.max_previews:break
    previews=[preview_file(Path(x['path'])) for x in selected]

    docs=[]
    for p in project.iterdir():
        if p.is_file() and (p.suffix.lower() in ('.md','.yml','.yaml') or p.name in ('requirements.txt','VERSION.txt')):
            if p.stat().st_size<1_000_000: docs.append(p)
    with tarfile.open(out/'selected_code_readonly.tar.gz','w:gz') as tf:
        for p in code_for_bundle+docs:
            tf.add(p,arcname=p.name,recursive=False)

    with (out/'candidate_result_files.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','rel','size_bytes','suffix','priority']);w.writeheader();w.writerows(found)
    with (out/'script_matches.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['source','line','excerpt']);w.writeheader();w.writerows(hits)
    (out/'table_headers.json').write_text(json.dumps(previews,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'source_sha256.json').write_text(json.dumps(source_pins,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'data_unit_counts.json').write_text(json.dumps(units,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'base':str(base),'source_project':str(project),'source_data':str(data),'output':str(out),
            'nc_total_count':total,'expected_nc_total':3869,'unit_counts':units,'code_file_count_at_project_root':len(code_files),
            'scanned_result_file_count':all_file_count,'prioritized_candidates':len(found),
            'previewed_headers':len(previews),'source_scripts_sha256_count':len(source_pins),
            'note':'No source code or dataset changed. No dataset SHA256 rehash. No experiments claimed run.'}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    important=[x for x in found if re.search(r'unit.?stability|figs.?unit',x['rel'],re.I)][:20]
    ready=[x for x in previews if any(re.search(r'score|event|label|clean|prediction|time',str(k),re.I) for k in (x.get('header') or x.get('columns') or x.get('top_keys') or []))][:30]
    lines=['BA-PRPAD P0/P1 STEP01 (read-only)','OUTPUT_DIR='+str(out),'DATA_6_UNITS='+str(total)+'/3869',
           'UNIT_COUNTS='+json.dumps([(x['year'],x['tile'],x['nc_count'],x['match']) for x in units]),
           'ROOT_PY_FILES='+str(len(code_files)),'SCANNED_RESULT_FILES='+str(all_file_count),
           'CANDIDATE_RESULT_FILES='+str(len(found)),'SCHEMA_PREVIEWS='+str(len(previews)),
           'SOURCE_FILES_PINNED='+str(len(source_pins)),
           'FIGS_UNIT_STABILITY_MATCHES='+str(len(important))]
    for x in important: lines.append('  FIGS_MATCH '+x['rel'])
    lines.append('POSSIBLE_SCORE_TABLES='+str(len(ready)))
    for x in ready[:20]: lines.append('  TABLE '+x['path']+' :: '+str(x.get('header') or x.get('columns') or x.get('top_keys'))[:180])
    lines+=['NEXT: inspect table_headers.json + selected_code_readonly.tar.gz before connecting original outputs to P0/P1.',
            'IMPORTANT: original data and frozen outputs untouched; no P0/P1 results reported.']
    (out/'summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
    # Convenient small result bundle (not the 143GB originals).
    with zipfile.ZipFile(out/'STEP01_REPORT_TO_UPLOAD.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for nm in ('report.json','data_unit_counts.json','source_sha256.json','script_matches.csv','table_headers.json','summary.txt','candidate_result_files.csv','selected_code_readonly.tar.gz'):
            z.write(out/nm,arcname=nm)
    print('REPORT_ZIP='+str(out/'STEP01_REPORT_TO_UPLOAD.zip'))

if __name__=='__main__': main()
