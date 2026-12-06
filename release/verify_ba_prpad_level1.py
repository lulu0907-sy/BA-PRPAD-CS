#!/usr/bin/env python3
"""Replay selected frozen Level 1 statistics, without detector inference."""
import argparse, hashlib, json, sys, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
M=['MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime','BA-PRPAD','BA-PRPAD-CS']; K=['case_uid','raw_index']; MET=['center','boundary','all_pixel','parcel']
def rd(p):return pd.read_csv(p,float_precision='round_trip')
def area(b,y):
    b=np.r_[0.,b];y=np.r_[0.,y]
    if not np.isfinite(b).all() or not np.isfinite(y).all():return np.nan
    i=np.argsort(b,kind='stable');b=b[i];y=y[i];x,j=np.unique(b,return_index=True);v=np.maximum.accumulate(np.maximum.reduceat(y,j))
    if x[-1]<.30-1e-12:return np.nan
    k=x<.30;xx=np.r_[x[k],.30];yy=np.r_[v[k],np.interp(.30,x,v)];return float(np.sum(np.diff(xx)*(yy[1:]+yy[:-1])*.5)/.30)
def rates(v,t,mask=None):
    v=np.asarray(v,float);ok=np.isfinite(v);ok=ok if mask is None else ok&np.asarray(mask,bool);s=np.sort(v[ok]);return (len(s)-np.searchsorted(s,t,side='right'))/len(v) if len(v) else np.full(len(t),np.nan)
def compare(old,new,keys,label,cols=None):
    q=old.merge(new,on=keys,validate='one_to_one',suffixes=('_old','_new'));assert len(q)==len(old)==len(new),(label,len(old),len(new),len(q));err=0
    for c in (cols or [c for c in new if c not in keys]):
        x=q[c+'_old'].to_numpy(float);y=q[c+'_new'].to_numpy(float);assert np.allclose(x,y,rtol=0,atol=1e-12,equal_nan=True),(label,c,np.nanmax(abs(x-y)))
        if np.isfinite(x-y).any():err=max(err,float(np.nanmax(abs(x-y))))
    return dict(check=label,rows=len(q),max_abs_error=err,status='PASS')
def main(a):
    r=a.data.resolve();repo=a.repo.resolve();o=a.out.resolve();o.mkdir(parents=True,exist_ok=False);results=[]
    def record(f):
        try: results.append(f())
        except Exception as e:results.append(dict(check=f.__name__,status='FAIL',error=repr(e)))
        print(results[-1],flush=True);pd.DataFrame(results).to_csv(o/'level1_audit.csv',index=False)
    f1=r/'PAPER1_TEMPORAL_FINAL_F01_pOr3XjjV';f2=r/'PAPER1_TEMPORAL_FINAL_F02_FIX01_QNY8aO2c';f4=r/'PAPER1_F04_POST_REPAIR_DxIOSxdi/FINAL_FREEZE/frozen_F04_package';sup=r/'PAPER1_FINAL_SUPPLEMENT_V1/run_20261205_143649_13117';s1=sup/'S01_FIX01_20261205_150114';s3=sup/'S03';e1=r/'S03_EVIDENCE_V1/run_20261206_104818';e2=r/'E02_ALARM_TRANSITION_FULL6_V2/run_20261206_113249';e5=r/'E05_E06_SENSITIVITY_V1/E05_20261206_112207';e6=r/'E05_E06_SENSITIVITY_V1/E06_FIX01_20261206_113432'
    def manifest():
        m=rd(r/'export_manifest.csv');assert len(m)==384 and m.relative_path.is_unique
        for x in m.itertuples():
            p=(r/x.relative_path).resolve();assert p.is_relative_to(r) and p.stat().st_size==x.bytes and hashlib.sha256(p.read_bytes()).hexdigest()==x.sha256,x.relative_path
        return dict(check='Export manifest SHA256',rows=len(m),status='PASS',historical_pins=int(m.historical_pin_verified.sum()))
    record(manifest)
    clean=rd(f2/'six_method_clean_scores.csv.gz');event=rd(f2/'six_method_event_scores.csv.gz');clip=rd(r/'PAPER1_TEMPORAL_STAGEC_FIX01_WT7Whkvw/new_clipping.csv');badall=set(clip.loc[clip.clip_gate_fail==1,'case_uid']);th=rd(f2/'threshold_grid.csv');tg={m:g.sort_values('q').threshold.to_numpy() for m,g in th.groupby('method')};mem=rd(e6/'E06_background_membership.csv');bg={s:clean.merge(mem[mem.split==s][K],on=K,validate='one_to_one') for s in ['CAL','DEV_BG']};bg['HOLD_BG']=clean.merge(rd(e1/'background_membership.csv')[K],on=K,validate='one_to_one');assert [len(bg[s]) for s in ['CAL','DEV_BG','HOLD_BG']]==[3051,2647,7219]
    def sub(df,u):return df if u=='ALL' else df[df.unit==u]
    def f02():
        old=rd(f2/'six_method_pauc.csv');rows=[];keys=['cohort','track','unit','delta','method']
        for m in M:assert np.array_equal(np.quantile(bg['CAL'][m],1-th[th.method==m].sort_values('q').q.to_numpy(),method='higher'),tg[m]),m
        for x in old.itertuples():
            bad=set() if x.track=='all_cases' else set(clip.loc[(clip.delta==x.delta)&(clip.clip_gate_fail==1),'case_uid']) if x.track=='new_per_dose' else badall
            v=sub(event[(event.cohort==x.cohort)&(event.case_type=='core_level_shift')&(event.delta==x.delta)&~event.case_uid.isin(bad)],x.unit);b=sub(bg['DEV_BG' if x.cohort=='DEV' else 'HOLD_BG'],x.unit);t=tg[x.method];xx=rates(b[x.method],t);yy=rates(v[x.method],t,v.common_valid);yc=rates(v.loc[v.common_valid,x.method],t);yi=rates(v[x.method],t);rows.append(dict(**{k:getattr(x,k) for k in keys},cases=v.case_uid.nunique(),planned=len(v),common_event=int(v.common_valid.sum()),finite=int(np.isfinite(v[x.method]).sum()),background=len(b),pauc=area(xx,yy),pauc_common_event=area(xx,yc),pauc_individual_planned=area(xx,yi)))
        z=pd.DataFrame(rows);z.to_csv(o/'F02_pauc_recomputed.csv',index=False);return compare(old,z,keys,'F02 calibration and pAUC')
    record(f02)
    def f01():
        p=rd(f1/'parcel_metrics.csv.gz');keys=['unit','method','track','population'];p['diff']=p.all_pixel-p.parcel;p['absdiff']=p['diff'].abs();q=p.groupby(keys,as_index=False).agg(n_parcels=('parcel_uid','size'),**{m:(m,'mean') for m in MET},PPD_mean_parcel_abs=('absdiff','mean'),PPD_signed_mean=('diff','mean'));q['BBI']=q.boundary-q.center;q['PPD_region_abs']=abs(q.all_pixel-q.parcel);q['BFAC_rate_ratio']=q.boundary/q.all_pixel;old=rd(f1/'year_region_summary.csv').merge(q[keys],on=keys,validate='one_to_one');return compare(old,q,keys,'F01 archived parcel metrics to unit summaries')
    record(f01)
    def f04():
        script=repo/'PAPER1_F04_POST_REPAIR_DxIOSxdi/FINAL_FREEZE/frozen_F04_package/reproduce_fixed_target_tests.py';p=o/'F04_tests.csv';subprocess.run([sys.executable,str(script),'--base',str(r),'--out',str(p)],check=True);return compare(rd(f4/'tables/F04_fixed_target_paired_tests_Holm.csv'),rd(p),['cohort','delta','target','metric'],'F04 paired tests and Holm')
    record(f04)
    def s01():
        p=pd.concat([rd(f) for f in s1.glob('*_paired.csv.gz')]);q=p.groupby(['track','weight','unit'],as_index=False).agg(n=('parcel_uid','size'),**{m:(m,'mean') for m in MET});z=q.groupby(['track','weight'],as_index=False).agg(n=('n','sum'),units=('unit','size'),**{m:(m,'mean') for m in MET});z['BBI']=z.boundary-z.center;z['abs_BBI']=abs(z.BBI);z['RR']=z.boundary/z.center;return compare(rd(s1/'overall_macro.csv'),z,['track','weight'],'S01 boundary-weight macro')
    record(s01)
    def s03():
        sm=rd(e1/'case_membership.csv');se=rd(s3/'partial_event_scores.csv.gz');old=rd(s3/'partial_pauc.csv');rows=[];keys=['shape','fraction','delta','track','unit','method'];ids={t:set(sm.loc[sm[t],'case_uid']) for t in ['all_cases','original_common_five','new_joint_clip']}
        for x in old.itertuples():
            v=sub(se[(se['shape']==x.shape)&(se.fraction==x.fraction)&(se.delta==x.delta)&se.case_uid.isin(ids[x.track])],x.unit);b=sub(bg['HOLD_BG'],x.unit);t=tg[x.method];rows.append(dict(**{k:getattr(x,k) for k in keys},cases=v.case_uid.nunique(),planned=len(v),valid=int(v.common_valid.sum()),background=len(b),pauc=area(rates(b[x.method],t),rates(v[x.method],t,v.common_valid))))
        return compare(old,pd.DataFrame(rows),keys,'S03 partial pAUC')
    record(s03)
    def e01():
        old=rd(e1/'E01_bootstrap_summary.csv');v=rd(e1/'E01_replicates.csv.gz');rows=[]
        for x in old.itertuples():
            p=v.loc[v.track==x.track,x.comparison_id.replace('-','_')].dropna();lo,hi=np.quantile(p,[.025,.975]);rows.append(dict(track=x.track,comparison_id=x.comparison_id,ci_lower=lo,ci_upper=hi,supported=len(p)))
        return compare(old,pd.DataFrame(rows),['track','comparison_id'],'E01 CI from saved draws')
    record(e01)
    def e05():
        p=rd(e5/'E05_unit_metrics.csv');keys=['comparison_mask','reported_mask','weight'];z=p.groupby(keys,as_index=False).agg(n=('n','sum'),**{m:(m,'mean') for m in MET});z['BBI']=z.boundary-z.center;z['abs_BBI']=abs(z.BBI);return compare(rd(e5/'E05_macro_metrics.csv'),z,keys,'E05 unit-to-macro summary')
    record(e05)
    def e06():
        c=rd(e6/'E06_clean_scores.csv.gz').merge(mem,on=K,validate='many_to_one');v=rd(e6/'E06_event_scores.csv.gz');members=rd(e6/'E06_case_membership.csv');th6=rd(e6/'E06_threshold_grid.csv');tt={}
        for (t,m),g in th6.groupby(['tau','method']):
            q=g.sort_values('q');t0=np.quantile(c[(c.tau==t)&(c.split=='CAL')][m],1-q.q.to_numpy(),method='higher');assert np.array_equal(t0,q.threshold.to_numpy());tt[t,m]=t0
        ids={'all_cases':set(members.case_uid),**{k:set(members.loc[members[k],'case_uid']) for k in ['original_common_five','new_joint_clip']}};old=rd(e6/'E06_pauc.csv');keys=['track','tau','fraction','delta','method'];rows=[]
        for x in old.itertuples():
            b=c[(c.tau==x.tau)&(c.split=='DEV_BG')];g=v[(v.tau==x.tau)&(v.fraction==x.fraction)&(v.delta==x.delta)&v.case_uid.isin(ids[x.track])];t=tt[x.tau,x.method];rows.append(dict(**{k:getattr(x,k) for k in keys},cases=g.case_uid.nunique(),planned=len(g),valid=int(g.valid.sum()),background=len(b),pauc=area(rates(b[x.method],t),rates(g[x.method],t,g.valid))))
        return compare(old,pd.DataFrame(rows),keys,'E06 calibration and pAUC')
    record(e06)
    (o/'status.json').write_text(json.dumps(dict(status='SELECTED_LEVEL1_CHECKS_PASS' if all(x['status']=='PASS' for x in results) else 'REVIEW_REQUIRED',checks=results,limits=['No raw data or detector replay','E01 uses saved draws; E05 aggregates saved unit metrics','F03/S02/E02/E03/E04/DATA_QC, full F04 package and final figures not numerically rechecked','F02 bootstrap not independently regenerated'],environment=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__)),indent=2))
    if any(x['status']!='PASS' for x in results):sys.exit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
