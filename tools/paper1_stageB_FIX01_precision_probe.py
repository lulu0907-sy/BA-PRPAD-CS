#!/usr/bin/env python3
"""Read-only probe of failed Stage B cache; no gate relaxation or metric run."""
import argparse, sys, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

p=argparse.ArgumentParser()
p.add_argument('--base', type=Path, required=True)
p.add_argument('--failed', type=Path, required=True)
p.add_argument('--stagea', type=Path, required=True)
a=p.parse_args(); base=a.base.resolve(); failed=a.failed.resolve(); A=a.stagea.resolve()
assert failed.parent==base and failed.name.startswith('PAPER1_TEMPORAL_STAGEB_'), 'unexpected failed run'
script=base/'tools/paper1_temporal_stageB_v1.py'
spec=importlib.util.spec_from_file_location('stageb',script); b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
assert b.sha(script)=='adadbff59fe20ad5665c893371ffa9b6d04a28685ab9cd123d0bd94b00bf9d23', 'unexpected v1 script'
for name,h in b.PINS.items(): b.req(b.sha(A/name)==h,'Stage A hash mismatch '+name)
def read(p): return pd.read_csv(p,float_precision='round_trip')
root=base/'baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1'
H=base/'STEP07_final_holdout_v1/run_20261129_202816_20308/A_E_holdout'
S5=base/'supplement_P0_P1/STEP05_PATHA_20261129_160229_43278/results'
f=read(A/'target_reference_comparison.csv.gz');c=read(failed/'clean_scores.csv.gz');e=read(failed/'event_scores.csv.gz')
b.req(len(e)==11520 and not c.duplicated(['case_uid','raw_index']).any() and not e.duplicated(['case_uid','raw_index','delta']).any(),'cache identity/cardinality')
(cp,_),(ep,_)=b.archived_dev(S5,set(f.loc[(f.cohort=='DEV')&(f.case_type=='core_level_shift'),'case_uid']))
dc=b.normal_scores(read(cp));de=b.normal_scores(read(ep));de=de[de.case_uid.isin(f.loc[(f.cohort=='DEV')&(f.case_type=='core_level_shift'),'case_uid'])&de.delta.isin(b.D)]
hb=pd.concat([b.normal_scores(read(H/u/'background_scores.csv.gz')) for u in b.U],ignore_index=True)
he=pd.concat([b.normal_scores(read(H/u/'event_scores.csv.gz')) for u in b.U],ignore_index=True)
grid=b.normal_scores(read(H/'threshold_grid.csv'));sc=['historical_T0_BA','historical_T0_CS'];hk=['case_uid','raw_index'];ek=hk+['delta']
print('CACHE',failed,'clean',len(c),'event',len(e)); print('DEV_ARCHIVES',cp,ep)
for name in ['clean_scores.csv.gz','event_scores.csv.gz','clipping_replay.csv','boundary_invariance.csv','reference_pool_audit.csv']:
    q=failed/name;print('CACHE_SHA256',name,b.sha(q))

def compare(old,new,keys,label):
    s=new.melt(id_vars=keys,value_vars=sc,var_name='method',value_name='replay');s['method']=s.method.str.rsplit('_',n=1).str[-1]
    z=old.merge(s,on=keys+['method'],how='left',validate='one_to_one',indicator=True)
    b.req((z._merge=='both').all(),label+' missing keys')
    print('\n===',label,'===')
    for m,g in z.groupby('method'):
        x=g.score.to_numpy(float); y=g.replay.to_numpy(float); v=np.isfinite(x)&np.isfinite(y); mism=int((np.isfinite(x)!=np.isfinite(y)).sum())
        xf=x[v].astype(np.float32);yf=y[v].astype(np.float32)
        b.req((xf>=0).all() and (yf>=0).all(),'negative score cannot use unsigned ULP')
        ulp=np.abs(xf.view(np.uint32).astype(np.int64)-yf.view(np.uint32).astype(np.int64));err=np.abs(x[v]-y[v]);th=grid[grid.method==m].sort_values('q').threshold.to_numpy(float)
        flips=(x[:,None]>th)!=(y[:,None]>th); print(m,'rows',len(g),'finite',int(v.sum()),'validity_mismatch',mism,'max_abs',float(err.max()) if len(err) else 0,'max_float32_ULP',int(ulp.max()) if len(ulp) else 0,'ULP_nonzero',int((ulp>0).sum()),'ULP_gt1',int((ulp>1).sum()),'threshold_flip_count',int(flips.sum()),'rows_with_flips',int(flips.any(1).sum()))
        if flips.any(): print('FLIP_EXAMPLES\n',g.loc[flips.any(1),keys+['score','replay']].head(5).to_string(index=False))
        if mism: print('VALIDITY_MISMATCH_BLOCKER')
    return z
z=compare(dc,c,hk,'DEV clean');compare(de,e,ek,'DEV core');compare(hb,c,hk,'HOLD clean');compare(he,e,ek,'HOLD event')
# Test precision hypotheses on up to 12 differing DEV clean observations, without changing any reference.
z=z[np.isfinite(z.score)&np.isfinite(z.replay)].copy();z['err']=abs(z.score-z.replay);z=z[z.err>1e-6].sort_values('err',ascending=False).head(12)
print('\n=== TARGETED PRECISION PROBE ===')
for row in z.itertuples():
    t=f[f.case_uid==row.case_uid].sort_values('raw_index');r=t.iloc[0];j=int(row.raw_index)
    path=root/r.unit/'03_pixel_timeseries/chunks'/(Path(r.file).stem+'.npy');arr=np.load(path,mmap_mode='r',allow_pickle=False);sel=arr[arr['parcel_id']==int(r.parcel_id)];x=sel['t'+str(j+1)][sel['pixel_type'].astype(str)=='center'].astype(np.float32).astype(float)[:,None]
    ref=t.iloc[j];loc=np.array([ref.T0_loc],float);sig=np.array([ref.T0_sigma],float);n=np.array([ref.T0_n],int);m=b.M.index(row.method)
    variants={'float64':(loc,sig),'loc_float32':(loc.astype(np.float32).astype(float),sig),'scale_float32':(loc,sig.astype(np.float32).astype(float)),'both_float32':(loc.astype(np.float32).astype(float),sig.astype(np.float32).astype(float))}
    got={k:float(b.vote(x,l,s,n)[0,m]) for k,(l,s) in variants.items()}
    print('PROBE',row.case_uid,j,row.method,'archive',float(row.score),'cached',float(row.replay),'candidates',got,'exact_float32',[k for k,v in got.items() if np.float32(v)==np.float32(row.score)])
print('\n=== HISTORICAL REFERENCE LOADER SOURCE ===')
source=base/'tools/STEP06_dual_branch_final_v1/step05_frozen.py'
for i,line in enumerate(source.read_text().splitlines(),1):
    if 20<=i<=67 or 90<=i<=98:print(f'{i}: {line}')
print('PRECISION_PROBE_COMPLETE; no historical gate changed; no performance summary run')
