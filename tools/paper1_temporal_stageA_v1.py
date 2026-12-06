#!/usr/bin/env python3
"""Read-only Stage A: reference location/scale impact, no detector scoring.
T0 raw index; T1 chronological rank; T2 exact calendar date, one value/parcel/day.
All comparisons refer to the same original target observation.
"""
import argparse, hashlib, json, re, sys, warnings
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

UNITS = [f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
DEV_SHA = '8b01da3f1495d6feb006f1b22c45f1edb7a2cfc0a819e8fcd3d498d415eec7d6'
HOLD_SHA = '7ff85ca7f0fc266fe99b9cde27039bde4368ee97f2a0713181c7274e4f0d9e40'
MODES = ('T0','T1','T2')

def req(ok, msg):
    if not ok: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def fn(x):
    s=str(x).replace('\\','/').split('/')[-1]
    return s if s.endswith('.nc') else s+'.nc'

def norm(df):
    df=df.copy()
    df['year']=df.year.astype(int).astype(str)
    df['region']=df.region.astype(str).str.replace(r'^31','',regex=True)
    df['unit']=df.year+'_'+df.region
    df['file']=df.file.map(fn)
    df['parcel_id']=pd.to_numeric(df.parcel_id,errors='raise').astype('int64')
    df['crop_label']=pd.to_numeric(df.crop_label,errors='raise').astype('int64')
    return df

def stats(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        n=np.isfinite(a).sum(axis=0)
        if not len(a): return n,np.full(a.shape[1],np.nan),np.full(a.shape[1],np.nan)
        m=np.nanmedian(a,axis=0)
        s=1.4826*np.nanmedian(np.abs(a-m),axis=0)
    return n,m,s

def aligned(x, files, date_map):
    """Return chronological and daily matrices and inverse target mappings."""
    days=sorted({z[:10] for seq in date_map.values() for z in seq})
    day_idx={d:i for i,d in enumerate(days)}
    chronological=np.full_like(x,np.nan)
    daily=np.full((len(x),len(days)),np.nan,dtype=float)
    maps={}
    for file, rows in files.items():
        seq=date_map[file]; n=len(seq)
        order=np.argsort(seq,kind='stable'); inv=np.argsort(order)
        ridx=np.asarray(rows,dtype=int)
        chronological[ridx,:n]=x[np.ix_(ridx,order)]
        groups=defaultdict(list)
        for j,z in enumerate(seq): groups[z[:10]].append(j)
        for day,js in groups.items():
            v=x[np.ix_(ridx,js)]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                daily[ridx,day_idx[day]]=np.nanmedian(v,axis=1)
        maps[file]=(inv,np.array([day_idx[z[:10]] for z in seq],int))
    return chronological,daily,maps

def calc_summary(g):
    target=g.target_finite.astype(bool)
    ans={'cases':int(g.case_uid.nunique()),'slots':len(g),'target_finite':int(target.sum())}
    for mode in MODES:
        n=g[mode+'_n']; valid=g[mode+'_valid'].astype(bool)
        ans[mode+'_n_ge10']=int((target&(n>=10)).sum())
        ans[mode+'_valid']=int(valid.sum())
        ans[mode+'_coverage']=float(valid.sum()/len(g)) if len(g) else None
        ans[mode+'_coverage_finite_target']=float(valid.sum()/target.sum()) if target.any() else None
        ans[mode+'_zero_scale']=int((target&(n>=10)&(g[mode+'_sigma']==0)).sum())
        ans[mode+'_median_n']=float(n[target].median()) if target.any() else None
    for mode in ('T1','T2'):
        a=g.T0_valid.astype(bool); b=g[mode+'_valid'].astype(bool); pair=a&b
        ans[mode+'_joint']=int(pair.sum()); ans[mode+'_lost']=int((a&~b).sum()); ans[mode+'_gained']=int((~a&b).sum())
        ans[mode+'_retain_T0']=float(pair.sum()/a.sum()) if a.any() else None
        dm=(g.loc[pair,mode+'_loc']-g.loc[pair,'T0_loc']).to_numpy()
        ds=(g.loc[pair,mode+'_sigma']-g.loc[pair,'T0_sigma']).to_numpy()
        ratio=(g.loc[pair,mode+'_sigma']/g.loc[pair,'T0_sigma']).to_numpy()
        for name,v in [('abs_loc_delta',np.abs(dm)),('abs_sigma_delta',np.abs(ds)),('sigma_ratio',ratio)]:
            for q in (.1,.5,.9): ans[f'{mode}_{name}_q{int(q*100)}']=float(np.quantile(v,q)) if len(v) else None
        ans[mode+'_loc_signed_median']=float(np.median(dm)) if len(dm) else None
        ans[mode+'_sigma_signed_median']=float(np.median(ds)) if len(ds) else None
        ans[mode+'_sigma_ratio_lt_half']=float((ratio<.5).mean()) if len(ratio) else None
        ans[mode+'_sigma_ratio_gt_two']=float((ratio>2).mean()) if len(ratio) else None
    return ans

def summarize(d):
    rows=[]
    for subset,g in [('all_observations',d),('event_slots',d[d.event_slot]),('non_event_observations',d[~d.event_slot])]:
        for cohort, sub in g.groupby('cohort'):
            rows.append(dict(subset=subset,cohort=cohort,unit='ALL',case_type='ALL',**calc_summary(sub)))
        for (cohort,unit),sub in g.groupby(['cohort','unit']):
            rows.append(dict(subset=subset,cohort=cohort,unit=unit,case_type='ALL',**calc_summary(sub)))
        for (cohort,unit,typ),sub in g.groupby(['cohort','unit','case_type']):
            rows.append(dict(subset=subset,cohort=cohort,unit=unit,case_type=typ,**calc_summary(sub)))
        for (cohort,typ),sub in g.groupby(['cohort','case_type']):
            rows.append(dict(subset=subset,cohort=cohort,unit='ALL',case_type=typ,**calc_summary(sub)))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--base',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); a=ap.parse_args()
    base=a.base.resolve(); out=a.out.resolve()
    req(out.parent==base and out.name.startswith('PAPER1_TEMPORAL_STAGEA_'),'output must be new dedicated directory under base')
    out.mkdir(exist_ok=True)
    req(not any(p.name not in ('audit.log','audit.pid') for p in out.iterdir()),'output directory not empty')
    root=base/'baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1'; project=root.parent
    raw=base/'datasets/Sen4AgriNet/data'; holdroot=base/'STEP07_final_holdout_v1/run_20261129_202816_20308/A_E_holdout'
    devpath=root/'12_semisynthetic_benchmark_v1/generated_cases_v1/full_generated_case_index.csv'
    hp=holdroot/'case_plan.csv'
    req(sha(devpath)==DEV_SHA,'development CSV SHA mismatch'); req(sha(hp)==HOLD_SHA,'holdout CSV SHA mismatch')
    d=norm(pd.read_csv(devpath)); h=norm(pd.read_csv(hp))
    for name,z in [('DEV',d),('HOLD',h)]:
        req(len(z)==z.case_uid.nunique()==576,name+' case count'); req(set(z.unit)==set(UNITS),name+' unit set')
        req(len(z.groupby(['unit','case_type']))==18 and (z.groupby(['unit','case_type']).size()==32).all(),name+' allocation')
    globids=set(zip(h.region,h.parcel_id)); req(len(globids)==576,'holdout identity duplicate')
    req(not globids & set(zip(d.region,d.parcel_id)),'dev-hold overlap')
    # netCDF imported only here so numerical functions can be unit-tested independently.
    from netCDF4 import Dataset,num2date
    sys.path.insert(0,str(project)); from npy_table_io import read_table
    inputs=[dict(kind='dev_cases',path=str(devpath),sha256=sha(devpath)),dict(kind='hold_cases',path=str(hp),sha256=sha(hp))]
    rows=[]; events=[]; mapping=[]; pools=[]
    for unit in UNITS:
        y,r=unit.split('_'); print('UNIT_START',unit,flush=True)
        p=root/unit/'04_parcel_timeseries/parcel_center_timeseries_median.npy'; digest=sha(p)
        inputs.append(dict(kind='stage4_median',path=str(p),sha256=digest))
        z=norm(read_table(p)).reset_index(drop=True)
        req(set(z.unit)=={unit},unit+' table unit mismatch')
        req(not z.duplicated(['file','parcel_id']).any(),unit+' duplicate key')
        cols=sorted([c for c in z.columns if re.fullmatch(r't\d+',str(c))],key=lambda c:int(c[1:]))
        req(cols==[f't{i+1}' for i in range(len(cols))] and len(cols)>0,unit+' time schema')
        x=z[cols].apply(pd.to_numeric,errors='raise').to_numpy(float); x[~np.isfinite(x)]=np.nan
        req(not ((x<-.100001)|(x>1.000001)).any(),unit+' NDVI range')
        byfile=z.groupby('file',sort=True).indices; date_map={}
        for f,ix in byfile.items():
            q=raw/y/('31'+r)/f
            def seq(ds,band):
                v=ds.groups[band].variables['time']; t=v[:]; req(not np.ma.getmaskarray(t).any(),'masked dates '+f)
                return tuple(str(vv) for vv in num2date(np.asarray(t),v.units,getattr(v,'calendar','standard')))
            with Dataset(str(q),'r') as ds:
                dates=seq(ds,'B04'); req(dates==seq(ds,'B08'),'band dates differ '+f)
            req(0<len(dates)<=len(cols),'time count '+f)
            req(not np.isfinite(x[np.asarray(ix),len(dates):]).any(),'finite padding '+f)
            date_map[f]=dates
            mapping.append(dict(unit=unit,file=f,path=str(q),n=len(dates),unique_days=len(set(t[:10] for t in dates)),decoded_time_sha256=hashlib.sha256('\n'.join(dates).encode()).hexdigest(),dates='|'.join(dates)))
        x1,x2,maps=aligned(x,byfile,date_map); mats=(x,x1,x2)
        allowed=np.array([(reg,pid) not in globids for reg,pid in zip(z.region,z.parcel_id)])
        au=holdroot/unit/'audit.json'; audit=json.loads(au.read_text()); inputs.append(dict(kind='hold_audit',path=str(au),sha256=sha(au)))
        req((~allowed).sum()==audit['reference_excluded'] and allowed.sum()==audit['fit_rows'],'holdout reference count mismatch '+unit)
        req(not set(zip(z.loc[allowed,'region'],z.loc[allowed,'parcel_id']))&globids,'holdout overlap '+unit)
        # Historical holdout audit pins median then mean Stage4 input.
        req(digest==audit['stage4_hashes'][0],'Stage4 median SHA not equal to STEP07 audit '+unit)
        pools.append(dict(unit=unit,stage4_rows=len(z),source_files=len(date_map),holdout_excluded=int((~allowed).sum()),holdout_pool=int(allowed.sum()),stage4_sha256=digest,holdout_sha_match=True,duplicate_day_files=sum(len(set(t[:10] for t in s))<len(s) for s in date_map.values())))
        ca=holdroot/unit/'case_audit.csv'; inputs.append(dict(kind='hold_windows',path=str(ca),sha256=sha(ca)))
        wa=pd.read_csv(ca,keep_default_na=False); req(wa.case_uid.is_unique and set(wa.case_uid)==set(h.loc[h.unit==unit,'case_uid']),'hold audit case mismatch '+unit)
        win=dict(zip(wa.case_uid,wa.window))
        lookup={(f,int(pid)):i for i,(f,pid) in enumerate(zip(z.file,z.parcel_id))}
        crops=z.crop_label.to_numpy(); cache={}
        for cohort,plan in [('DEV',d),('HOLD',h)]:
            for row in plan[plan.unit==unit].itertuples(index=False):
                uid=row.case_uid; f=row.file; i=lookup[(f,int(row.parcel_id))]; crop=int(row.crop_label)
                req(crops[i]==crop,'crop mismatch '+uid)
                dates=date_map[f]; n=len(dates); req(int(row.time_count)==n,'case time_count mismatch '+uid)
                order,day=maps[f]; idxs=(np.arange(n),order,day)
                if row.case_type=='clean_control': w=[]
                elif cohort=='DEV':
                    w=list(range(int(row.event_start_index),int(row.event_end_index)+1)); req(str(row.event_start_time_column)==f't{w[0]+1}' and str(row.event_end_time_column)==f't{w[-1]+1}','dev index mapping '+uid)
                else: w=[int(v) for v in str(win[uid]).split('|') if v!='']
                req((not w and row.case_type=='clean_control') or (len(w)==3 and w==list(range(w[0],w[0]+3)) and 0<=w[0] and w[-1]<n),'invalid archived window '+uid)
                sel=(crops==crop)&((np.arange(len(z))!=i) if cohort=='DEV' else allowed)
                req(not sel[i],'target in reference '+uid)
                if cohort=='HOLD' and crop in cache: ss=cache[crop]
                else:
                    ss=[stats(a[sel]) for a in mats]
                    if cohort=='HOLD': cache[crop]=ss
                stage=(row.actual_event_stage if cohort=='DEV' else row.stage)
                event_dates=[dates[j][:10] for j in w]
                if w:
                    ranks=[int(order[j]) for j in w]
                    events.append(dict(cohort=cohort,unit=unit,case_uid=uid,case_type=row.case_type,archived_stage=stage,raw_indices='|'.join(map(str,w)),calendar_dates='|'.join(event_dates),chronological_ranks='|'.join(map(str,ranks)),chronological_increasing=bool(np.all(np.diff(ranks)>0)),chronological_consecutive=bool(np.all(np.diff(ranks)==1)),span_days=(pd.Timestamp(max(event_dates))-pd.Timestamp(min(event_dates))).days))
                for j in range(n):
                    obs=np.isfinite(x[i,j]); rec=dict(cohort=cohort,unit=unit,case_uid=uid,case_type=row.case_type,crop_label=crop,file=f,parcel_id=row.parcel_id,raw_index=j,calendar_date=dates[j][:10],chronological_rank=int(order[j]),event_slot=j in w,target_finite=bool(obs),reference_pool_size=int(sel.sum()))
                    for mode,s,k in zip(MODES,ss,idxs):
                        nn,m,sd=(v[k[j]] for v in s); rec.update({mode+'_n':int(nn),mode+'_loc':m,mode+'_sigma':sd,mode+'_valid':bool(obs and nn>=10 and np.isfinite(m) and np.isfinite(sd) and sd>0)})
                    rows.append(rec)
            print('COHORT_DONE',unit,cohort,flush=True)
        req(sha(p)==digest,'Stage4 changed during audit '+unit)
    f=pd.DataFrame(rows); e=pd.DataFrame(events)
    req(len(f[['cohort','case_uid']].drop_duplicates())==1152 and not f.duplicated(['cohort','case_uid','raw_index']).any(),'output identities')
    req(len(e)==768 and f.event_slot.sum()==2304,'event counts')
    s=summarize(f)
    f.to_csv(out/'target_reference_comparison.csv.gz',index=False,compression='gzip')
    s.to_csv(out/'coverage_scale_summary.csv',index=False)
    e.to_csv(out/'archived_event_date_audit.csv',index=False)
    pd.DataFrame(mapping).to_csv(out/'source_date_mapping.csv.gz',index=False,compression='gzip')
    pd.DataFrame(pools).to_csv(out/'reference_pool_audit.csv',index=False)
    pd.DataFrame(inputs).to_csv(out/'source_sha256.csv',index=False)
    print(s[(s.unit=='ALL')&(s.case_type=='ALL')][['subset','cohort','slots','target_finite','T0_valid','T1_valid','T2_valid','T2_retain_T0','T2_abs_loc_delta_q50','T2_sigma_ratio_q50']].to_string(index=False),flush=True)
    result={'status':'STAGE_A_COMPLETE','targets':int(len(f[['cohort','case_uid']].drop_duplicates())),'slots':len(f),'event_slots':int(f.event_slot.sum()),'source_stage4_pins_matched':len(pools),'protocol':{'T0':'raw index reconstructed','T1':'stable timestamp sort, match rank of same target observation','T2':'exact calendar day; median across same-parcel same-day observations; no tolerance or interpolation','DEV':'same unit crop excluding target full file+parcel_id','HOLD':'same unit crop excluding all 576 holdout region+parcel_id across years','valid':'finite clean target core median, finite reference median, raw MAD scale >0, >=10 finite reference parcels'},'limits':['No reference score or detection inference; no performance conclusions.','T0 reconstructed from pinned Stage4; not independently matched to all archived Stage15 reference arrays.','Coverage is clean core median support, not six-method common-valid or injected-score support.','T2 support gains are diagnostic only, not permission to resurrect old invalid scores.','Stage4 hashes checked against STEP07 audits; raw NC full file hashes not verified; date coordinate digests recorded.','All results are descriptive; no phase B or thresholds selected.']}
    (out/'status.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('STAGE_A_REFERENCE_IMPACT_COMPLETE',flush=True)

if __name__=='__main__':
    main()
