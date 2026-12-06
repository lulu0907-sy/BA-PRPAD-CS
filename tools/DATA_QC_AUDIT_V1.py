#!/usr/bin/env python3
"""Read-only BA-PRPAD-CS data/QC audit. No masks, injections, thresholds or model fitting.
Full historical common-cohort core support + frozen T2 screening support + S03 support.
Requires Python 3.10, numpy, pandas, netCDF4. New output directory only.
"""
from pathlib import Path
import argparse, hashlib, json, re, sys, traceback, warnings, zipfile, importlib.metadata
import numpy as np
import pandas as pd

BASE=Path('/data/sy/BA-PRAD')
RUNREL='PAPER1_FINAL_SUPPLEMENT_V1/run_20261205_143649_13117'
PROJECTREL='baidu_download/BA_PRPAD_repro_final_v1'
UNITS=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
K=['case_uid','raw_index']; PK=['unit','file','parcel_id']; M=['MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime','BA-PRPAD','BA-PRPAD-CS']; BA,CS=M[-2:]
PINS={
 'target_reference_comparison.csv.gz':'e8f1f39a793fb8e2206b5c00c3beebf03f7ae6031de9aff6e817e896e0f94201',
 'source_date_mapping.csv.gz':'004d4120ae810f2ed152d66abbe68438072d9e9a1f53ad6ecfb83ef33fe06478',
 'clean_scores.csv.gz':'403a80c01278362e562bb57c5a6d2bc541a01fba99f3644dda21db76c27a8134',
 'six_method_clean_scores.csv.gz':'295d1ce9f44e2b3f7951d641ab01a75cc7d9c1765fc76070331b14292d3dc5af',
 'six_method_event_scores.csv.gz':'6b05d8afd83b4be48b91173b781024bacdc2e6533ef62258084d67675efce5b7',
 'f02_input_sha256.csv':'3ceaf3fd5c440addc65b5781f654c18f6f3ee7b90ce16417e9338d2a3c72b10f',
 'f02_status.json':'1f3eaef11eb8f75252f6058271f0964df38ca34770a9017dfa18e0ebf8ccd298',
 'S02/scale_rows.csv.gz':'6df3093a58f72f3dd835ccff8c1b732db7250c62d63a920f550026feb008fdeb',
 'S03/status.json':'a0cb7424044dd1a7b0c0cd87ace57b5b17fdb46dcfd166a9c81a4eb227d0a0b6',
 'S03/partial_pauc.csv':'5878236591b30df25f2919c9b8b940fffb6d173e0c1484e3b422ed43c631fc89',
 'chronological_windows.csv':'7de2a646c0ccb5b5e0ac1da7c055bac3130bed4b6370d3d0214c1730559028d4',
 'new_clipping.csv':'8f15e6ff8d74d3ed2b8e3168ace42721e2da9b49b5f414d2ab09fe3acad875a7'}
ARCHIVE_SHA='80e5531713ba716df3e0395c7dd35112ec860e013884c589dc6d4d18641bd52d'
USED={}; CHECKS=[]; WARN=[]; HIST={}

def req(ok,msg):
    if not bool(ok): raise RuntimeError(msg)
def gate(ok,msg):
    req(ok,msg); CHECKS.append(dict(check=msg,status='PASS')); print('PASS',msg,flush=True)
def warn(msg):
    WARN.append(msg); CHECKS.append(dict(check=msg,status='REVIEW')); print('REVIEW',msg,flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def record(p,expected=None,hash_file=True):
    p=Path(p).resolve(); req(p.is_file(),'missing '+str(p)); st=p.stat(); key=str(p)
    if key in USED:
        old=USED[key];req((st.st_size,st.st_mtime_ns)==(old['bytes'],old['mtime_ns']),'input changed '+key)
        if not hash_file and not expected:return p
        if old['sha256']:
            req(expected is None or old['sha256']==expected,'hash conflict '+key);return p
    h=sha(p) if hash_file or expected else ''
    req(expected is None or h==expected,'SHA256 mismatch '+key)
    USED[key]=dict(path=key,bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=h,hash_status='historical_pin_match' if expected else 'computed_current_hash' if h else 'metadata_only')
    return p
def read(p,pin=None):return pd.read_csv(record(p,pin),float_precision='round_trip')
def save(d,p):d.to_csv(p,index=False)
def normfile(x):
    s=str(x).replace('\\','/').split('/')[-1];return s if s.endswith('.nc') else s+'.nc'
def boolcol(s):
    if pd.api.types.is_bool_dtype(s):return s.to_numpy(bool)
    x=s.astype(str).str.lower();req(x.isin(['true','false','1','0']).all(),'invalid Boolean field '+str(s.name));return x.isin(['true','1']).to_numpy()
def tc(names):
    x=sorted([s for s in names if re.fullmatch(r't\d+',s)],key=lambda s:int(s[1:]));req(x==[f't{i+1}' for i in range(len(x))] and x,'time columns not consecutive');return x
def npy(p,pin=None,hash_file=True):
    z=np.load(record(p,pin,hash_file),allow_pickle=False,mmap_mode='r');req(z.dtype.names is not None,'not structured NPY '+str(p));return z
def identity(a,unit=None):
    d=pd.DataFrame({k:a[k] for k in ('file','parcel_id')});d['file']=d.file.map(normfile);d['parcel_id']=d.parcel_id.astype('int64')
    d['unit']=unit if unit else pd.Series(a['year']).astype(str)+'_'+pd.Series(a['region']).astype(str).str.upper();return d[PK]
def require_unique(d,k,label):req(not d.duplicated(k).any(),'duplicate '+label)
def discover(man,name,pin=None,unit=None):
    z=man[man.path.map(lambda s:Path(s).name==name and (unit is None or Path(s).parent.name==unit))]
    if pin is not None:z=z[z.sha256==pin]
    z=z.drop_duplicates(['path','sha256']);req(len(z)==1,'ambiguous/missing manifest '+name+' '+str(z.path.tolist()));r=z.iloc[0];return Path(r.path),str(r.sha256)
def read_hist(man,name,pin=None,unit=None):
    p,h=discover(man,name,pin,unit);return read(p,h)
def summary(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)];n=len(x);d={'n':n}
    for k,q in [('min',0),('p01',.01),('p05',.05),('p25',.25),('median',.5),('p75',.75),('p95',.95),('p99',.99),('max',1)]:d[k]=float(np.quantile(x,q)) if n else np.nan
    for k,t in [('zero',1),('lt10',10),('lt30',30)]:
        a=int((x<t).sum());d[k+'_n']=a;d[k+'_pct']=100*a/n if n else np.nan
    return d

def code_audit(project,out):
    # Exact source lines with context; text search is evidence, not proof of execution.
    pat=re.compile(r'cloud|cirrus|shadow|snow|hollstein|qa60|scl|mask_and_scale|auto_mask|auto_scale|scale_factor|add_offset|_fillvalue|missing_value|valid_range|valid_min|valid_max|B04|B08|NDVI_MIN|NDVI_MAX|isfinite|isnan|filled\(|1e-6|10000|min_center_pixels|min_valid_times|min_parcel_size|crop_purity|connected_components',re.I)
    primary=re.compile(r'^(config|stage[1-6](?:_|\.)|npy_table_io|utils|main|run_pipeline)')
    files=[]; rows=[]; inventory=[]
    for p in sorted(list(project.glob('*.py'))+list(project.glob('*.sh'))):
        if p.suffix=='.py' and not primary.search(p.name):continue
        record(p);s=p.read_text(encoding='utf-8',errors='replace');lines=s.splitlines();files.append(p.name)
        inventory.append(dict(file=p.name,sha256=USED[str(p.resolve())]['sha256'],lines=len(lines)))
        for i,l in enumerate(lines):
            if pat.search(l):rows.append(dict(file=p.name,line=i+1,source=l,context='\n'.join(f'{j+1}: {lines[j]}' for j in range(max(0,i-2),min(len(lines),i+3)))))
    req(any('stage3' in f for f in files),'Stage3 source missing')
    save(pd.DataFrame(inventory),out/'source_inventory.csv');save(pd.DataFrame(rows),out/'source_qc_lines.csv')
    with (out/'source_stage3_exact.txt').open('w',encoding='utf8') as f:
        for p in sorted(project.glob('stage3*.py')):
            f.write('\n===== '+str(p)+' =====\n');f.write('\n'.join(f'{i+1}: {l}' for i,l in enumerate(p.read_text(encoding='utf8',errors='replace').splitlines())))
    print('SOURCE_AUDIT',len(files),len(rows),flush=True)

def attrs(obj):
    return {k:convert(obj.getncattr(k)) for k in obj.ncattrs()}
def convert(x):
    if isinstance(x,(tuple,list)):return [convert(v) for v in x]
    if isinstance(x,np.ndarray):return [convert(v) for v in x.tolist()] if x.ndim else convert(x.item())
    if isinstance(x,np.generic):return convert(x.item())
    if isinstance(x,bytes):return x.decode(errors='replace')
    if isinstance(x,float) and not np.isfinite(x):return str(x)
    if isinstance(x,(int,float,str,bool)) or x is None:return x
    return str(x)
def tree(g,prefix=''):
    rows=[]
    for n,v in g.variables.items():rows.append(dict(path=prefix+'/'+n,dtype=str(v.dtype),shape=list(v.shape),dimensions=list(v.dimensions),attrs=attrs(v)))
    for n,sub in g.groups.items():rows.extend(tree(sub,prefix+'/'+n))
    return rows

def decoded_dates(ds,band):
    from netCDF4 import num2date
    v=ds.groups[band].variables['time']; t=v[:];req(not np.ma.getmaskarray(t).any(),'masked time')
    return [str(i) for i in num2date(np.asarray(t),v.units,getattr(v,'calendar','standard'))]

def raw_header(p,dates,unit,file,full_hash=False):
    from netCDF4 import Dataset
    pin=HIST.get(str(p.resolve()));record(p,pin if full_hash else None,hash_file=full_hash)
    with Dataset(p,'r') as ds:
        a=ds.groups['B04'].variables['B04'];b=ds.groups['B08'].variables['B08']
        req(a.ndim==3 and a.shape==b.shape and a.shape[0]==len(dates),'band time/shape mismatch '+file)
        d0=decoded_dates(ds,'B04');d1=decoded_dates(ds,'B08');req(d0==d1,'B04/B08 time mismatch '+file)
        # Compare exact timestamps semantically, allowing ISO T/space serialization.
        req(pd.to_datetime(d0).equals(pd.to_datetime(dates)),'frozen date map mismatch '+file)
        va=tree(ds);ga=attrs(ds);maskvars=[v['path'] for v in va if re.search(r'cloud|cirrus|shadow|snow|hollstein|qa60|scl|quality|mask',v['path'],re.I)]
        return dict(unit=unit,file=file,raw_path=str(p),version=ga.get('version','NOT_DECLARED'),title=ga.get('title','NOT_DECLARED'),source=ga.get('source','NOT_DECLARED'),product_type=ga.get('product_type',ga.get('processing_level','NOT_DECLARED')),global_attrs=json.dumps(ga,ensure_ascii=False),groups='|'.join(ds.groups),quality_candidate_variables='|'.join(maskvars),B04_dtype=str(a.dtype),B08_dtype=str(b.dtype),B04_attrs=json.dumps(attrs(a),ensure_ascii=False),B08_attrs=json.dumps(attrs(b),ensure_ascii=False),n_dates=len(dates),variables=json.dumps(va,ensure_ascii=False))

def sample_raw(p,z,dates,unit,file):
    from netCDF4 import Dataset
    # Fixed first/middle/last timestamps, all stored Stage3 pixels for that patch/date.
    xs=z['x'].astype(int);ys=z['y'].astype(int);cols=tc(z.dtype.names);rows=[]
    with Dataset(p,'r') as ds:
        va=ds.groups['B04'].variables['B04'];vb=ds.groups['B08'].variables['B08']
        for j in sorted({0,len(dates)//2,len(dates)-1}):
            va.set_auto_maskandscale(True);vb.set_auto_maskandscale(True)
            r0=np.ma.asarray(va[j]);n0=np.ma.asarray(vb[j]);rm=np.ma.getmaskarray(r0);nm=np.ma.getmaskarray(n0)
            r=np.ma.asarray(r0,dtype=np.float32).filled(np.nan);n=np.ma.asarray(n0,dtype=np.float32).filled(np.nan)
            with np.errstate(divide='ignore',invalid='ignore'):
                nd=(n-r)/(n+r+1e-6)
            nd=np.asarray(nd,np.float32);outside=(nd<-.1)|(nd>1.);nd[outside]=np.nan
            a=nd[ys,xs].astype(float);b=np.asarray(z[cols[j]],float);both=np.isfinite(a)&np.isfinite(b)
            same=bool(np.array_equal(np.isfinite(a),np.isfinite(b)) and np.allclose(a[both],b[both],atol=2e-6,rtol=0))
            va.set_auto_maskandscale(False);vb.set_auto_maskandscale(False);rr=np.asarray(va[j]);nn=np.asarray(vb[j]);va.set_auto_maskandscale(True);vb.set_auto_maskandscale(True)
            def extrema(v):
                v=np.asarray(v);v=v[np.isfinite(v)];return (float(v.min()),float(v.max())) if len(v) else (np.nan,np.nan)
            rl,rh=extrema(rr);nl,nh=extrema(nn);rdl,rdh=extrema(r);ndl,ndh=extrema(n)
            rows.append(dict(unit=unit,file=file,raw_index=j,date=dates[j],frozen_pixels=len(z),masked_red_patch=int(rm.sum()),masked_nir_patch=int(nm.sum()),masked_either_patch=int((rm|nm).sum()),red_raw_min=rl,red_raw_max=rh,nir_raw_min=nl,nir_raw_max=nh,red_decoded_min=rdl,red_decoded_max=rdh,nir_decoded_min=ndl,nir_decoded_max=ndh,red_nonfinite_decoded=int((~np.isfinite(r)).sum()),nir_nonfinite_decoded=int((~np.isfinite(n)).sum()),ndvi_outside_patch=int(outside.sum()),ndvi_nonfinite_after_filter_patch=int((~np.isfinite(nd)).sum()),stage3_finite=int(np.isfinite(b).sum()),raw_replay_finite=int(np.isfinite(a).sum()),finite_mask_mismatch=int(np.count_nonzero(np.isfinite(a)!=np.isfinite(b))),max_abs_error=float(np.max(abs(a[both]-b[both]))) if both.any() else np.nan,replay_pass=same))
    return rows

def count_core(z,pids,n):
    # Counts by exact parcel ID and raw time index, no padded slots, no resampling.
    cols=tc(z.dtype.names);req(n<=len(cols),'Stage3 dates exceed time columns')
    req(set(['parcel_id','pixel_type','x','y'])<=set(z.dtype.names),'Stage3 fields missing')
    zpid=np.asarray(z['parcel_id'],dtype=np.int64);core=np.asarray(z['pixel_type']).astype(str)=='center';pids=np.asarray(pids,np.int64)
    sel=np.flatnonzero(core&np.isin(zpid,pids)); group=pd.Index(pids).get_indexer(zpid[sel]);req((group>=0).all(),'unmatched core group')
    static=np.bincount(group,minlength=len(pids));count=np.zeros((len(pids),n),np.int32);nonfinite=np.zeros(len(pids),np.int64);outside=np.zeros(len(pids),np.int64);padded=0
    for j,c in enumerate(cols):
        v=np.asarray(z[c][sel],float);finite=np.isfinite(v)
        if j>=n:padded+=int(finite.sum());continue
        count[:,j]=np.bincount(group[finite],minlength=len(pids));nonfinite+=np.bincount(group[~finite],minlength=len(pids));outside+=np.bincount(group[finite&((v<float(np.float32(-.1)))|(v>1))],minlength=len(pids))
    req(np.all(count<=static[:,None]),'daily core count > static');return static,count,nonfinite,outside,padded

def build_archive(a,run,out):
    # Resolve exact historical artifacts by original manifests, not recent timestamps.
    record(run/'S03/status.json',PINS['S03/status.json']);req(json.loads((run/'S03/status.json').read_text())['status']=='S03_COMPLETE','S03 incomplete')
    man=read(run/'S03/input_sha256.csv');fp,_=discover(man,'status.json',PINS['f02_status.json']);f02=a.f02.resolve() if a.f02 else fp.parent
    req(out!=f02 and f02 not in out.parents,'output inside frozen F02');record(f02/'status.json',PINS['f02_status.json']);req(json.loads((f02/'status.json').read_text())['status']=='F02_COMPLETE','F02 incomplete')
    fm=read(f02/'input_sha256.csv',PINS['f02_input_sha256.csv']);hist=pd.concat([man,fm]).drop_duplicates(['path','sha256']);gate(hist.groupby('path').sha256.nunique().max()==1,'historical input manifest consistency')
    HIST.update({str(Path(p).resolve()):str(h) for p,h in zip(hist.path,hist.sha256)})
    ref=read_hist(hist,'target_reference_comparison.csv.gz',PINS['target_reference_comparison.csv.gz']);dates=read_hist(hist,'source_date_mapping.csv.gz',PINS['source_date_mapping.csv.gz'])
    ref['file']=ref.file.map(normfile);ref['parcel_id']=ref.parcel_id.astype('int64');dates['file']=dates.file.map(normfile)
    require_unique(ref,K,'StageA target slot');require_unique(dates,['unit','file'],'date map');gate(len(ref)==43327 and ref.case_uid.nunique()==1152,'StageA target cardinality 43,327 / 1,152');gate(len(dates)==1810,'frozen date map 1,810 patches')
    gate(ref.groupby('case_uid')[PK].nunique().max().max()==1,'case identity stable');gate(not ref.duplicated(PK+['raw_index']).any(),'physical parcel slot identity unique')
    clean=read(f02/'six_method_clean_scores.csv.gz',PINS['six_method_clean_scores.csv.gz']);ev=read(f02/'six_method_event_scores.csv.gz',PINS['six_method_event_scores.csv.gz']);require_unique(clean,K,'F02 clean');gate(len(clean)==13665 and len(ev)==11520,'F02 archived score counts')
    # Exact historical common background selection, including 4-score support and old HOLD flags.
    bc=read_hist(hist,'clean_scores.csv.gz',PINS['clean_scores.csv.gz']);hk=[]
    for u in UNITS:
        d=read_hist(hist,'background_scores.csv.gz',unit=u)
        if 'raw_index' not in d:d=d.rename(columns={next(k for k in ('time_index','t_index') if k in d):'raw_index'})
        d=d[d.method.isin(['BA','CS','BA-PRPAD','BA_PRPAD','A4_Combined','BA-PRPAD-CS','BA-PRPAD-CS (Combined)'])].copy();d['common_valid']=boolcol(d.common_valid);hk.append(d[K+['common_valid']])
    h=pd.concat(hk).groupby(K).common_valid.agg(['min','max']).reset_index();gate((h['min']==h['max']).all(),'historical background common flags agree')
    bc=bc[np.isfinite(bc[['T0_BA','T0_CS','T2_BA','T2_CS']]).all(axis=1)];bg=clean.merge(bc.merge(h.loc[h['min'],K],on=K,validate='one_to_one')[K],on=K,validate='one_to_one');bg=bg[np.isfinite(bg[M]).all(axis=1)];gate(len(bg)==7219 and bg.case_uid.nunique()==192 and bg.cohort.eq('HOLD').all(),'exact HOLD background 7,219 observations / 192 cases')
    # S03 raw CSV authenticity: pinned final ZIP, or exact reconciliation with all six unit caches.
    zp=run/'S03/partial_event_scores.csv.gz';cp=run/'S03/clipping.csv'
    if a.archive:
        record(a.archive,ARCHIVE_SHA)
        with zipfile.ZipFile(a.archive) as z:
            zz={l.split(maxsplit=1)[1].strip().lstrip('*'):l.split()[0] for l in z.read('SHA256SUMS.txt').decode().splitlines() if l.strip()}
        s3=read(zp,zz['S03/partial_event_scores.csv.gz']);cl=read(cp,zz['S03/clipping.csv'])
    else:
        s3=read(zp);cl=read(cp)
        for df,fn,k in [(s3,'events.csv.gz',['case_uid','slot','shape','fraction','delta']),(cl,'clips.csv.gz',['case_uid','shape','fraction','delta'])]:
            other=pd.concat([read(run/'S03'/u/fn) for u in UNITS],ignore_index=True)
            pd.testing.assert_frame_equal(df.sort_values(k).reset_index(drop=True),other[df.columns].sort_values(k).reset_index(drop=True),check_exact=True)
        gate(True,'S03 event and clipping tables reconcile six unit caches')
    gate(len(s3)==13824 and s3.case_uid.nunique()==192 and len(cl)==4608,'S03 archive cardinality')
    s3['original_common_five']=boolcol(s3.original_common_five);s3['common_valid']=boolcol(s3.common_valid)
    gate(np.array_equal(s3.common_valid,np.isfinite(s3[M]).all(axis=1)),'S03 common score validity')
    orig=set(s3.loc[s3.original_common_five,'case_uid']);strict=orig-set(cl.loc[cl.clip_gate_fail==1,'case_uid']);gate(len(orig)==113 and len(strict)==107,'S03 nested subsets')
    oldcl=read_hist(hist,'new_clipping.csv',PINS['new_clipping.csv']);gate(orig==set(s3.case_uid)-set(oldcl.loc[oldcl.clip_gate_fail==1,'case_uid']),'S03 original common-five membership')
    win=read_hist(hist,'chronological_windows.csv',PINS['chronological_windows.csv']).set_index('case_uid');require_unique(s3,['case_uid','slot','shape','fraction','delta'],'S03 conditions')
    stable=s3.groupby(K).agg(n_core=('valid_core_pixels','nunique'),n_valid=('common_valid','nunique'));gate(stable.n_core.eq(1).all(),'S03 core count invariant across conditions')
    s3slot=s3.groupby(K,as_index=False).agg(valid_core_pixels=('valid_core_pixels','first'),common_valid_all_conditions=('common_valid','all'),slot=('slot','first'))
    gate(len(s3slot)==576 and all(list(g.sort_values('slot').raw_index)==[int(k) for k in str(win.loc[uid,'new_indices']).split('|')] for uid,g in s3slot.groupby('case_uid')),'S03 576 original event slots')
    gate(s3slot[s3slot.case_uid.isin(strict)].common_valid_all_conditions.all(),'107 joint cases all valid')
    s2=read(run/'S02/scale_rows.csv.gz',PINS['S02/scale_rows.csv.gz']);pre=s2[(s2.delta==0)&s2.case_type.isin(['clean_control','core_before_injection'])].copy();require_unique(pre,K,'S02 pre-injection slots')
    return ref,dates,clean,ev,bg,s3slot,orig,strict,pre

def main(a,out):
    project=(a.project or a.base/PROJECTREL).resolve();root=project/'output_npy_v1';raw=(a.raw_root or a.base/'datasets/Sen4AgriNet/data').resolve();run=(a.run_dir or a.base/RUNREL).resolve()
    for p in [project,root,raw,run]:req(p.is_dir(),'missing '+str(p));req(p!=out and p not in out.parents,'output inside historical input '+str(p))
    code_audit(project,out)
    ref,dates,clean,ev,bg,s3slot,orig,strict,pre=build_archive(a,run,out)
    cm_path=root/'common_set_summary_2019-2020_TCG-TCF-TDG_6units/common_set_parcel_manifest.npy';cm=identity(npy(cm_path,HIST.get(str(cm_path.resolve()))));require_unique(cm,PK,'historical common');gate(len(cm)==131401,'historical common 131,401 parcel-year records')
    targets=ref[PK].drop_duplicates();wanted=cm.merge(targets.assign(is_benchmark=True),on=PK,how='outer',indicator=True);wanted['is_common']=wanted._merge.ne('right_only');wanted['is_benchmark']=wanted._merge.ne('left_only');wanted=wanted.drop(columns='_merge');require_unique(wanted,PK,'union membership')
    header=[];replay=[];parts=[];parcelparts=[];scanned=0; mismatch_total=0;outside_total=0;padded_total=0
    for u in UNITS:
        wd=wanted[wanted.unit==u];d=dates[dates.unit==u];dm=dict(zip(d.file,d.dates.astype(str).str.split('|')));gate(set(wd.file)<=set(dm),'target date maps '+u)
        stage=root/u;sp=stage/'04_parcel_timeseries/parcel_center_timeseries_median.npy';s4=npy(sp,HIST.get(str(sp.resolve())));s4keys=identity(s4,u);require_unique(s4keys,PK,'Stage4 '+u);s4idx=pd.MultiIndex.from_frame(s4keys);s4cols=tc(s4.dtype.names)
        # Audit metadata for ALL files in frozen date map, raw replay on deterministic fixed patches.
        allfiles=sorted(dm);sample=set(allfiles[i] for i in sorted(set(np.linspace(0,len(allfiles)-1,min(a.replay_patches,len(allfiles)),dtype=int)))) if a.replay_patches else set()
        for file,seq in dm.items():
            year,reg=u.split('_');p=raw/year/('31'+reg)/file;header.append(raw_header(p,seq,u,file,a.hash_raw))
        for fi,(file,g) in enumerate(wd.groupby('file',sort=True),1):
            seq=dm[file];n=len(seq);pids=g.parcel_id.to_numpy(np.int64);idx=s4idx.get_indexer(pd.MultiIndex.from_frame(g[PK]));req((idx>=0).all(),'missing Stage4 target '+u+' '+file)
            cp=stage/'03_pixel_timeseries/chunks'/(Path(file).stem+'.npy');pin=HIST.get(str(cp.resolve()));z=npy(cp,pin,hash_file=not a.fast_metadata)
            static,counts,nf,ov,pad=count_core(z,pids,n);padded_total+=pad;outside_total+=int(ov.sum())
            med=np.column_stack([s4[c][idx] for c in s4cols[:n]]).astype(float);req(med.shape==counts.shape,'Stage4 time shape');mis=(counts>0)!=np.isfinite(med);mismatch_total+=int(mis.sum())
            if len(s4cols)>n:req(not any(np.isfinite(s4[c][idx]).any() for c in s4cols[n:]),'finite Stage4 padded slot '+file)
            frac=np.divide(counts,static[:,None],out=np.full(counts.shape,np.nan),where=static[:,None]>0)
            pp=g.copy();pp['static_core_pixels']=static;pp['actual_dates']=n;pp['valid_core_dates']=(counts>0).sum(1);pp['nonfinite_core_pixel_slots']=nf;pp['outside_ndvi_finite_pixels']=ov;pp['stage4_validity_mismatch_slots']=mis.sum(1);parcelparts.append(pp)
            df=pd.DataFrame({'unit':u,'file':file,'parcel_id':np.repeat(pids,n),'raw_index':np.tile(np.arange(n),len(g)),'date':np.tile(seq,len(g)),'static_core_pixels':np.repeat(static,n),'valid_core_pixels':counts.ravel(),'valid_core_fraction':frac.ravel(),'stage4_median_finite':np.isfinite(med).ravel(),'is_common':np.repeat(g.is_common.to_numpy(),n),'is_benchmark':np.repeat(g.is_benchmark.to_numpy(),n)})
            parts.append(df);scanned+=1
            if file in sample:
                year,reg=u.split('_');replay.extend(sample_raw(raw/year/('31'+reg)/file,z,seq,u,file));sample.remove(file)
            if fi%25==0:print('CORE_SCAN',u,fi,'/',wd.file.nunique(),flush=True)
        # Sampled metadata patches may not have any selected target; still replay if chunk exists.
        for file in sorted(sample):
            cp=stage/'03_pixel_timeseries/chunks'/(Path(file).stem+'.npy');req(cp.is_file(),'sampled Stage3 chunk missing '+file);z=npy(cp,HIST.get(str(cp.resolve())),hash_file=not a.fast_metadata);year,reg=u.split('_');replay.extend(sample_raw(raw/year/('31'+reg)/file,z,dm[file],u,file))
        print('UNIT_COMPLETE',u,len(wd),flush=True)
    hd=pd.DataFrame(header);save(hd,out/'netcdf_metadata_all.csv.gz');save(hd.groupby(['unit','version','title','product_type','quality_candidate_variables','B04_dtype','B08_dtype'],dropna=False).size().rename('patches').reset_index(),out/'netcdf_metadata_summary.csv')
    enc=[]
    for r in hd.itertuples(index=False):
        for band in ('B04','B08'):
            att=json.loads(getattr(r,band+'_attrs'));v=dict(unit=r.unit,band=band,dtype=getattr(r,band+'_dtype'))
            for name in ('scale_factor','add_offset','_FillValue','missing_value','valid_range','valid_min','valid_max','_Unsigned','units','long_name'):v[name]=json.dumps(att[name],ensure_ascii=False) if name in att else 'NOT_DECLARED'
            enc.append(v)
    ee=pd.DataFrame(enc);save(ee.groupby(list(ee.columns),dropna=False).size().rename('patches').reset_index(),out/'band_encoding_summary.csv')
    # Dataset version/release metadata, if locally present. Never infer remote commit from folder name.
    local_info=[]
    for folder in (raw,raw.parent):
        for p in sorted(folder.iterdir()):
            if p.is_file() and (p.name.lower().startswith(('readme','dataset_info','dataset_card','version')) or p.name=='.gitattributes') and p.stat().st_size<2**20:
                record(p);local_info.append({'path':str(p),'content':p.read_text(encoding='utf-8',errors='replace')})
        head=folder/'.git/HEAD'
        if head.is_file():
            record(head);v=head.read_text().strip();local_info.append({'path':str(head),'content':v})
            if v.startswith('ref: '):
                refpath=folder/'.git'/v[5:]
                if refpath.is_file():record(refpath);local_info.append({'path':str(refpath),'content':refpath.read_text().strip()})
    (out/'local_dataset_release_metadata.json').write_text(json.dumps(local_info,indent=2,ensure_ascii=False))
    rr=pd.DataFrame(replay);save(rr,out/'raw_ndvi_sample_replay.csv');
    if len(rr) and not rr.replay_pass.all():warn('raw vs Stage3 sample replay mismatch; inspect raw_ndvi_sample_replay.csv')
    if mismatch_total:warn('Stage3/Stage4 support mismatch slots: '+str(mismatch_total))
    if outside_total:warn('finite Stage3 core values outside NDVI interval: '+str(outside_total))
    if padded_total:warn('finite core values in padded columns: '+str(padded_total))
    parcels=pd.concat(parcelparts,ignore_index=True);require_unique(parcels,PK,'scanned parcels');gate(len(parcels)==len(wanted) and parcels.is_common.sum()==131401,'full common membership scanned')
    save(parcels,out/'parcel_static_and_time_support.csv.gz')
    z=pd.concat(parts,ignore_index=True);del parts;require_unique(z,PK+['raw_index'],'scanned parcel/date');z['n_vote_at_40pct']=np.ceil(.4*z.valid_core_pixels-1e-12).astype('int64');z.loc[z.valid_core_pixels==0,'n_vote_at_40pct']=0
    # All historical common real parcel dates, and all finite-core real dates, clearly separate.
    summary_rows=[]; static_rows=[]
    def add(label,frame,cols,store=summary_rows):
        for u in ['ALL']+UNITS:
            s=frame if u=='ALL' else frame[frame.unit==u]
            for c in cols:
                stat=summary(s[c])
                if c=='valid_core_fraction':
                    for k in ('zero','lt10','lt30'):
                        stat.pop(k+'_n',None);stat.pop(k+'_pct',None)
                store.append(dict(cohort=label,unit=u,metric=c,**stat))
    real=z[z.is_common];add('real_common_all_acquisition_slots',real,['valid_core_pixels','valid_core_fraction','n_vote_at_40pct']);add('real_common_nonempty_core_slots',real[real.valid_core_pixels>0],['valid_core_pixels','valid_core_fraction','n_vote_at_40pct'])
    add('real_common_parcels',parcels[parcels.is_common],['static_core_pixels','valid_core_dates'],static_rows)
    # Reference count is archived T2 exact-date reference, not a recomputation using date indices.
    q=ref.merge(z[z.is_benchmark][PK+['raw_index','date','static_core_pixels','valid_core_pixels','valid_core_fraction','n_vote_at_40pct']],on=PK+['raw_index'],validate='one_to_one',suffixes=('_ref','_stage3'));gate(len(q)==len(ref),'StageA dates match scanned Stage3 slots')
    if 'date_ref' in q:gate(pd.to_datetime(q.date_ref).equals(pd.to_datetime(q.date_stage3)),'StageA exact date replay')
    elif 'calendar_date' in q:gate(pd.to_datetime(q.calendar_date).dt.normalize().equals(pd.to_datetime(q.date).dt.normalize()),'StageA calendar date replay')
    else:warn('No explicit date field recognized in StageA: matched exact raw_index and frozen source date map only')
    q['reference_valid']=boolcol(q.T0_valid)&(q.T2_n>=10)&np.isfinite(q.T2_loc)&np.isfinite(q.T2_sigma)&(q.T2_sigma>0);q['rule_eligible']=q.reference_valid&(q.valid_core_pixels>0)
    pr=pre[K+['reference_sigma','BA','CS']].rename(columns={'BA':'pre_BA','CS':'pre_CS'});q=q.merge(pr,on=K,how='left',validate='one_to_one',indicator='pre_merge');q['pre_score_available']=q.pre_merge.eq('both');q['pre_score_valid']=q.pre_score_available&np.isfinite(q.pre_BA)&np.isfinite(q.pre_CS)
    # S02 pre-injection exact score/scale validity: compare on actual observed support.
    h=q[q.pre_score_available];same=np.isclose(h.reference_sigma,h.T2_sigma,rtol=0,atol=1e-12,equal_nan=True);valid_match=h.pre_score_valid==h.rule_eligible
    q['pre_sigma_matches_archive']=False;q.loc[h.index,'pre_sigma_matches_archive']=same
    q['pre_validity_matches_rule']=False;q.loc[h.index,'pre_validity_matches_rule']=valid_match.to_numpy()
    if not same.all() or not valid_match.all():warn('S02 pre-score/scale vs archived T2 rule mismatch; report by cohort, do not assume same reference')
    bkey=bg[K].assign(is_hold_background=True);q=q.merge(bkey,on=K,how='left',validate='one_to_one');q['is_hold_background']=q.is_hold_background.eq(True)
    q=q.merge(s3slot.rename(columns={'valid_core_pixels':'s03_archived_core_pixels'}),on=K,how='left',validate='one_to_one');s3=q[q.s03_archived_core_pixels.notna()];gate(len(s3)==576 and np.array_equal(s3.valid_core_pixels.to_numpy(),s3.s03_archived_core_pixels.to_numpy()),'all 576 S03 event core counts replay Stage3');q['is_s03']=q.s03_archived_core_pixels.notna();q['is_s03_113']=q.is_s03&q.case_uid.isin(orig);q['is_s03_107']=q.is_s03&q.case_uid.isin(strict);gate(q.is_s03_107.sum()==321 and q.is_hold_background.sum()==7219,'S03 primary and background denominators')
    if not q.loc[q.is_s03_107|q.is_hold_background,'rule_eligible'].all():warn('Some frozen S03 primary/background slots disagree with archived reference eligibility; do not relabel or drop')
    # F02 exact archived scored event support, deduplicate dose: no multiplication of parcel-days.
    e=ev.copy();e['BA_CS_valid']=np.isfinite(e[[BA,CS]]).all(axis=1);e['all_six_valid']=np.isfinite(e[M]).all(axis=1);eg=e.groupby(K,as_index=False).agg(F02_event_all_doses_BA_CS_valid=('BA_CS_valid','all'),F02_event_all_doses_six_valid=('all_six_valid','all'),F02_doses=('delta','nunique'));gate(eg.F02_doses.eq(5).all() and len(eg)==2304,'F02 unique event times 2304');q=q.merge(eg,on=K,how='left',validate='one_to_one')
    cc=clean[K+M].copy();cc['F02_clean_BA_CS_valid']=np.isfinite(cc[[BA,CS]]).all(axis=1);cc['F02_clean_six_valid']=np.isfinite(cc[M]).all(axis=1);q=q.merge(cc[K+['F02_clean_BA_CS_valid','F02_clean_six_valid']],on=K,how='left',validate='one_to_one')
    for label,f in [('benchmark_all_archived_slots',q),('benchmark_rule_eligible_slots',q[q.rule_eligible]),('benchmark_observed_pre_scores_valid',q[q.pre_score_valid]),('F02_event_all_doses_BA_CS_valid',q[q.F02_event_all_doses_BA_CS_valid.eq(True)]),('F02_clean_BA_CS_valid',q[q.F02_clean_BA_CS_valid.eq(True)]),('HOLD_background_common_7219',q[q.is_hold_background]),('S03_all_192_576_slots',q[q.is_s03]),('S03_original_113_339_slots',q[q.is_s03_113]),('S03_joint_107_321_slots',q[q.is_s03_107])]:
        add(label,f,['valid_core_pixels','valid_core_fraction','n_vote_at_40pct','T2_n'])
        if 'cohort' in f:
            for c,h0 in f.groupby('cohort'):add(label+'_'+str(c),h0,['valid_core_pixels','T2_n'])
    add('benchmark_parcels',parcels[parcels.is_benchmark],['static_core_pixels','valid_core_dates'],static_rows)
    save(pd.DataFrame(summary_rows),out/'daily_support_summary.csv');save(pd.DataFrame(static_rows),out/'static_support_summary.csv');save(q,out/'benchmark_slot_audit.csv.gz')
    # Count support violations/observed eligibility without silently excluding any slot.
    counts=[]
    for label,f in [('benchmark_all',q),('benchmark_rule_eligible',q[q.rule_eligible]),('HOLD_BG',q[q.is_hold_background]),('S03_107',q[q.is_s03_107]),('S03_113',q[q.is_s03_113]),('S03_192',q[q.is_s03])]:
        for u in ['ALL']+UNITS:
            h=f if u=='ALL' else f[f.unit==u];n=len(h)
            counts.append(dict(cohort=label,unit=u,slots=n,cases=h.case_uid.nunique(),core_zero=int(h.valid_core_pixels.eq(0).sum()),core_1_to_9=int(h.valid_core_pixels.between(1,9).sum()),core_10_to_29=int(h.valid_core_pixels.between(10,29).sum()),core_ge30=int(h.valid_core_pixels.ge(30).sum()),reference_lt10=int(h.T2_n.lt(10).sum()),reference_zero_mad=int(h.T2_sigma.eq(0).sum()),reference_nonfinite_mad=int((~np.isfinite(h.T2_sigma)).sum()),historical_invalid=int((~boolcol(h.T0_valid)).sum()),rule_eligible=int(h.rule_eligible.sum()),actual_pre_score_valid=int(h.pre_score_valid.sum())))
    save(pd.DataFrame(counts),out/'eligibility_counts.csv');save(q[q.rule_eligible & q.valid_core_pixels.lt(30)],out/'eligible_low_core_slots.csv.gz')
    if a.export_real_slots:save(real,out/'real_common_slots.csv.gz')
    # Histograms preserve exact count distribution without exporting millions of rows by default.
    hist=real.groupby(['unit','valid_core_pixels'],as_index=False).size();save(hist,out/'real_core_count_histogram.csv')
    save(pd.DataFrame([dict(unit=u,files=int((hd.unit==u).sum()),versions='|'.join(sorted(set(hd.loc[hd.unit==u,'version'].astype(str)))),quality_candidate_files=int(hd.loc[hd.unit==u,'quality_candidate_variables'].ne('').sum())) for u in UNITS]),out/'product_version_summary.csv')
    # Print publication-ready rows with denominator; only report actual counts.
    s=pd.DataFrame(summary_rows);print(s[(s.unit=='ALL')&s.metric.isin(['valid_core_pixels','T2_n'])][['cohort','metric','n','min','p01','p05','median','lt10_n','lt10_pct','lt30_n','lt30_pct']].to_string(index=False),flush=True)
    status=dict(status='DATA_QC_AUDIT_COMPLETE_WITH_REVIEW' if WARN else 'DATA_QC_AUDIT_COMPLETE',real_parcels=int(parcels.is_common.sum()),real_acquisition_slots=len(real),benchmark_cases=q.case_uid.nunique(),benchmark_slots=len(q),raw_headers=len(hd),raw_replay_rows=len(rr),stage3_chunks_scanned=scanned,stage4_support_mismatch_slots=mismatch_total,finite_ndvi_outside=outside_total,padded_core_finite=padded_total,warnings=WARN,limits=['Read-only audit of existing archives and metadata; not an independent rerun of preprocessing or cloud masks. Source text inspection does not prove upstream cloud screening.','Raw pixel replay uses fixed deterministic sample; full real-cohort counts use Stage3 stored values.','Reference statistics use archived T2 for benchmark only; real common-cohort spatial diagnosis reference protocol is distinct and is not represented by T2 benchmark counts.','Quantiles are pooled parcel-acquisition-slot distributions (not daily calendar averages); counts retain zeros and separate actual eligible support.','No NDVI validity, scores, thresholds or masks changed.'],numpy=np.__version__,pandas=pd.__version__,netCDF4=importlib.metadata.version('netCDF4'))
    (out/'status.json').write_text(json.dumps(status,indent=2,ensure_ascii=False));print(status['status'],flush=True)

def selftest():
    d=np.zeros(5,dtype=[('parcel_id','i8'),('pixel_type','U8'),('x','i8'),('y','i8'),('t1','f4'),('t2','f4'),('t3','f4')]);d['parcel_id']=[1,1,2,2,3];d['pixel_type']=['center','boundary','center','center','boundary'];d['t1']=[0,.2,.3,np.nan,.1];d['t2']=[np.nan,.2,.3,.4,.2];d['t3']=np.nan
    st,c,nf,ov,pad=count_core(d,[2,1,3],2);req(np.array_equal(st,[2,1,0]) and np.array_equal(c,[[1,2],[1,0],[0,0]]) and pad==0 and ov.sum()==0,'count test');req(summary([0,1,9,10,29,30])['lt10_n']==3 and summary([0,1,9,10,29,30])['lt30_n']==5,'summary test');print('SELFTEST_PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--project',type=Path);p.add_argument('--raw-root',type=Path);p.add_argument('--run-dir',type=Path);p.add_argument('--f02',type=Path);p.add_argument('--archive',type=Path,help='Optional exact final S01-S03 ZIP for historical raw table pins');p.add_argument('--outdir',type=Path);p.add_argument('--replay-patches',type=int,default=3);p.add_argument('--hash-raw',action='store_true',help='Hash all raw NetCDF inputs (expensive)');p.add_argument('--fast-metadata',action='store_true',help='Do not hash Stage3 chunks without an existing historical pin');p.add_argument('--export-real-slots',action='store_true');p.add_argument('--selftest',action='store_true');a=p.parse_args()
    if a.selftest:selftest();sys.exit(0)
    req(a.outdir is not None,'--outdir required');req(a.replay_patches>=1,'at least one raw replay patch per unit');out=a.outdir.resolve();base=a.base.resolve()
    for protected in [(a.project or base/PROJECTREL).resolve(),(a.raw_root or base/'datasets/Sen4AgriNet/data').resolve(),(a.run_dir or base/RUNREL).resolve()]:req(out!=protected and protected not in out.parents,'output overlaps historical data')
    out.mkdir(parents=True,exist_ok=False)
    try:main(a,out)
    except Exception:
        (out/'FAILED.txt').write_text(traceback.format_exc());raise
    finally:
        save(pd.DataFrame(CHECKS),out/'audit_checks.csv');save(pd.DataFrame(USED.values()),out/'input_provenance.csv')
