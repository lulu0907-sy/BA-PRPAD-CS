#!/usr/bin/env python3
"""Final case-level holdout. Read-only inputs, frozen calibration, no result-driven selection."""
import argparse, hashlib, json, os, sys, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest
from fix03_core import sha, read_frozen_case_index, PROJECT_REL, STAGE15, STAGE16, SOURCE_PINS
from step04 import fixed
from stats06 import read as read06, area, weights, holm
from allocation import balanced_joint_allocation
BA='BA-PRPAD'; CS='BA-PRPAD-CS'; M=[BA,CS,'MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime']; D=[.05,.10,.15,.20,.25]; Q=np.arange(101)/100
U=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]; TYPES=['core_level_shift','boundary_only','clean_control']; SEED=70729
PIN='033c7f3852c8026777d2b1a93facd0cb402b89393d8e793a6eb5aa8146c86fef'
def req(x,msg):
    if not x: raise RuntimeError(msg)
def js(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def tab(p): return pd.DataFrame.from_records(np.load(p,allow_pickle=False))
def times(df): return sorted([x for x in df.columns if x.startswith('t') and x[1:].isdigit()],key=lambda x:int(x[1:]))
def basefile(x): return str(x).replace('\\','/').split('/')[-1]
def keys(df): return list(zip(df.region.astype(str),df.file.map(basefile),pd.to_numeric(df.parcel_id).astype(int)))
def stable(*a): return hashlib.sha256('|'.join(map(str,a)).encode()).hexdigest()
def map_chunk(p,u,raw):
    parts=str(raw).replace('\\','/').split('/'); req('output_npy_v1' in parts,'historical Stage3 path missing output anchor')
    tail=parts[parts.index('output_npy_v1')+1:]; req(len(tail)>=3 and tail[:2]==[u,'03_pixel_timeseries'] and all(s not in ('','.','..') for s in tail),'unexpected Stage3 mapping '+str(raw)); q=p/'output_npy_v1'/Path(*tail);req(q.is_file(),'missing mapped Stage3 '+str(q));return q

def plan(p,out,s4,s5,run6):
    ev,cl,og,sp,clip,meta=read06(s4,s5); req(js(run6/'A_statistics/audit.json')['status']=='PASS','STEP06 stats')
    idx,old=read_frozen_case_index(p);req(sha(idx)==PIN,'case index pin')
    root=p/'output_npy_v1'; poolroot=root/'12_semisynthetic_benchmark_v1'; poolpath=poolroot/'full_candidate_pool_holdout.npy'; au=js(poolroot/'full_candidate_pool_audit.json');req(sha(poolpath)==au['output_hashes']['pool_holdout'],'candidate pool pin')
    pool=tab(poolpath); pool_rows=len(pool); req(pool_rows==int(au['candidate_counts']['holdout_rows']),'pool count mismatch')
    excluded=set(pd.DataFrame(old).parcel_uid); blocked=set(keys(pd.DataFrame(old))); pilot_hash={}
    for label,rel in [('pilot_v1_manifest','12_semisynthetic_pilot_v1/pilot_parcel_manifest.npy'),('pilot_v2_manifest','12_semisynthetic_pilot_clip_safe_v2/pilot_clip_safe_v2_manifest.npy')]:
        q=root/rel; req(q.is_file() and au['pilot_manifest_hashes'].get(label)==sha(q),'missing or changed pilot manifest '+label);x=tab(q);excluded.update(x.parcel_uid.astype(str));pilot_hash[label]=sha(q)
        # UID is the historical canonical year|region|file|parcel_id; additionally exclude same patch/id if year omitted in grouping.
        for v in x.parcel_uid.astype(str):
            z=v.split('|');req(len(z)==4,'unexpected pilot UID '+v);blocked.add((z[1],basefile(z[2]),int(z[3])))
    needed={'year','region','file','parcel_id','parcel_uid','crop_label','time_count','size_quartile','boundary_ratio_quartile','source_stage3_path','center_count','boundary_count'};req(needed.issubset(pool.columns),'pool missing '+str(needed-set(pool.columns)))
    pool=pool.loc[~pool.parcel_uid.isin(excluded),sorted(needed)].copy();pool['year']=pool.year.astype(str).str.replace(r'\.0$','',regex=True);pool['identity']=keys(pool);blocked_rid={(a,c) for a,b,c in blocked};pool['region_pid']=[(a,c) for a,b,c in pool.identity];pool=pool.loc[~pool.identity.isin(blocked)&~pool.region_pid.isin(blocked_rid)].copy();req(pool.parcel_uid.is_unique,'duplicate pool UID')
    selected=[]; seen=set(); allocations=[]
    # Historical Stage15b exact marginal balancing; never force equal joint cells.
    # Identical feasible joint quota across the three case types; each type gets 8 per marginal quartile.
    for u in U:
        y,r=u.split('_');g=pool[(pool.year.astype(str)==y)&(pool.region.astype(str)==r)].copy();g['priority']=[stable(SEED,'select',v) for v in g.parcel_uid];g=g.sort_values('priority').loc[~g.region_pid.isin(seen)].drop_duplicates('region_pid');cells={}
        for i,b in enumerate(['Q1','Q2','Q3','Q4']):
            for j,a in enumerate(['Q1','Q2','Q3','Q4']):cells[i,j]=g[(g.size_quartile==a)&(g.boundary_ratio_quartile==b)]
        cap=np.array([[len(cells[i,j]) for j in range(4)] for i in range(4)]);alloc,cost=balanced_joint_allocation(cap//3,marginal_target=8);stage_count={typ:0 for typ in TYPES}
        for i in range(4):
            for j in range(4):
                n=int(alloc[i,j]);allocations.append(dict(unit=u,boundary_quartile=i+1,size_quartile=j+1,capacity=int(cap[i,j]),per_type=n,total=3*n));z=cells[i,j].head(3*n)
                for k,(_,row) in enumerate(z.iterrows()):
                    typ=TYPES[k//n];d=row.drop(labels=['identity','region_pid','priority']).to_dict();d['unit']=u;d['case_type']=typ;d['stage']=['early','middle','late'][stage_count[typ]%3];stage_count[typ]+=1;d['case_uid']=str(d['parcel_uid'])+'|STEP07|'+typ;selected.append(d);seen.add(row.region_pid)
        req(all(v==32 for v in stage_count.values()),'type allocation mismatch')
    pd.DataFrame(allocations).to_csv(out/'allocation.csv',index=False)
    df=pd.DataFrame(selected);req(len(df)==df.case_uid.nunique()==df.parcel_uid.nunique()==576,'selection count');req(not set(df.parcel_uid)&excluded,'development overlap');req((df.groupby(['unit','case_type','size_quartile']).size()==8).all() and (df.groupby(['unit','case_type','boundary_ratio_quartile']).size()==8).all(),'marginal quota mismatch');req(not set(keys(df))&blocked,'patch identity overlap');df.to_csv(out/'case_plan.csv',index=False)
    c4=pd.read_csv(s4/'five_doses/STEP04_clean_scores.csv');c4=c4[~c4.method.eq(BA)];cal=pd.concat([cl,c4],ignore_index=True);cal=cal[cal.split=='calibration'];req(set(cal.method)==set(M),'calibration methods');grid=[]
    for m in M:
        z=cal[cal.method==m];req(z.case_uid.nunique()==96 and np.isfinite(z.score).all(),'calibration identity '+m);q=np.quantile(z.score.to_numpy(),1-Q,method='higher');grid.extend(dict(method=m,q=float(t),threshold=float(v)) for t,v in zip(Q,q))
    gd=pd.DataFrame(grid);gd.to_csv(out/'threshold_grid.csv',index=False,float_format='%.17g');oldth=pd.read_csv(run6/'A_statistics/thresholds.csv');j=gd.merge(oldth,left_on=['method','q'],right_on=['method','target']);req(len(j)==6 and np.max(abs(j.threshold_x-j.threshold_y))<1e-12,'frozen 6 thresholds replay')
    save(out/'plan_lock.json',dict(seed=SEED,plan_sha256=sha(out/'case_plan.csv'),grid_sha256=sha(out/'threshold_grid.csv'),pool_sha256=sha(poolpath),pool_rows=pool_rows,eligible_after_exclusion=len(pool),pilot_hashes=pilot_hash,old_index_sha256=sha(idx),calibration_cases=96,old_calibration_replay=6,allocation_sha256=sha(out/'allocation.csv'),extra_exclusion='region+parcel_id across years (conservative); cannot prove geographic polygon disjointness',selection='historical Stage15b exact marginal balancing, 8 per quartile per type; identical feasible joint allocation across types; stage assigned cyclically; observation-only event windows; no score/scale/clip selection',reference='Exclude all new region+parcel_id values across both years before each unit reference fit; historical calibration thresholds unchanged; no external-region or real-damage claim'))
    print('STEP07_PLAN_LOCK_PASS',len(df),'pool_after_exclusion',len(pool),flush=True)

def reference_tables(p,u,df,global_ids):
    root=p/'output_npy_v1'/u/'04_parcel_timeseries'; man=js(p/STAGE16/'four_baselines/unit_runs'/u/'unit_run_manifest.json'); medman=js(p/STAGE15/'unit_runs'/u/'generation_unit_manifest.json'); paths=[root/'parcel_center_timeseries_median.npy',root/'parcel_center_timeseries_mean.npy'];req(sha(paths[0])==medman['source_stage4_center']['sha256'],'median pin '+u);req(sha(paths[1])==man['formal_path_hashes']['center'],'mean pin '+u)
    result=[]; target=set(keys(df))
    for path in paths:
        z=tab(path);z['crop_id']=pd.to_numeric(z.crop_label).astype(int);z['parcel_id']=pd.to_numeric(z.parcel_id).astype(int);z['key']=keys(z);req(z.key.is_unique,'duplicate Stage4 keys '+u);req(target.issubset(set(z.key)),'target missing '+str(path));cols=times(z);z[cols]=z[cols].apply(pd.to_numeric,errors='coerce');mask=np.array([(a,c) in global_ids for a,b,c in z.key],bool);ref=z.loc[~mask].copy();req(not set(ref.key)&target and not {(a,c) for a,b,c in ref.key}&global_ids,'test leakage');result.append((z,ref,cols,sha(path)))
    req(result[0][2]==result[1][2],'Stage4 time mismatch');return result

def event_window(nd,zone,stage,uid):
    n=nd.shape[1];obs=np.isfinite(nd[zone]).any(axis=0);starts=[k for k in range(n-2) if obs[k:k+3].all() and ['early','middle','late'][min(2,int(3*(k+1.5)/n))]==stage];return np.array(range(min(starts,key=lambda k:stable(SEED,uid,'window',k)),min(starts,key=lambda k:stable(SEED,uid,'window',k))+3),int) if starts else np.array([],int)
def std_score(curve,loc,scale):
    v=np.isfinite(curve)&np.isfinite(loc)&np.isfinite(scale)&(scale>0);return np.divide(abs(curve-loc),scale,out=np.full(curve.shape,np.nan),where=v)
def score_pair(nd,ce,ref):
    # Exact STEP05 BA/CS float32 scoring; no other candidates evaluated.
    x=np.asarray(nd,float)[ce];loc=np.asarray(ref['reference_median'],float);sig=np.asarray(ref['reference_sigma_raw'],float);n=np.asarray(ref['reference_valid_count'],int)
    valid=np.isfinite(loc)&np.isfinite(sig)&(sig>0)&(n>=10)&np.isfinite(x).any(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(x,axis=0);intra=1.4826*np.nanmedian(np.abs(x-med[None,:]),axis=0)
    def vote(scale):
        z=np.full(x.shape,np.nan);np.divide(np.abs(x-loc[None,:]),scale[None,:],out=z,where=np.isfinite(x)&valid[None,:]);z=z.astype(np.float32).astype(float);out=np.full(x.shape[1],np.nan)
        for t in np.flatnonzero(valid):
            a=z[:,t];a=a[np.isfinite(a)];k=len(a)-int(np.ceil(.4*len(a)-1e-12));out[t]=np.partition(a,k)[k]
        req(np.array_equal(np.isfinite(out),valid),'BA/CS validity changed');return out
    return {BA:vote(sig),CS:vote(np.hypot(sig,intra))}
def worker(args):
    p,u,df,out,global_ids=args; p=Path(p);out=Path(out);out.mkdir(exist_ok=False);sys.path.insert(0,str(p))
    for name,h in {**SOURCE_PINS,'run_prpad_threshold_sensitivity_fast.py':'1f20464b1c2969ea9c46d8ecda5bbfa999ec0e4f60bb84f69d131838211d7c09'}.items():req(sha(p/name)==h,'historical source changed '+name)
    import stage6_additional_baselines as orig
    import run_prpad_threshold_sensitivity_fast as mad_orig
    (mt,mref,cols,hm),(at,aref,cols2,ha)=reference_tables(p,u,df,global_ids); print('STEP07_REFERENCE_POOL_PASS',u,'median',len(mref),'mean',len(aref),flush=True); crops=set(df.crop_label.astype(int));models,ms=orig.fit_iforest_models(aref[aref.crop_id.isin(crops)],cols,.10,42);ms.to_csv(out/'iforest_fit_summary.csv',index=False);print('STEP07_IFOREST_FIT_PASS',u,len(models),flush=True)
    ev=[];bg=[];clips=[];audit=[];boundary=[];chunk_hash={}
    for raw,group in df.groupby('source_stage3_path',sort=True):
        q=map_chunk(p,u,raw);chunk_hash[str(q)]=sha(q); rawtab=np.load(q,allow_pickle=False,mmap_mode='r'); select=np.isin(rawtab['parcel_id'],group.parcel_id.astype(int));chunk=pd.DataFrame.from_records(rawtab[select]);del rawtab;ct=times(chunk);chunk['key']=keys(chunk)
        for _,r in group.iterrows():
            key=keys(pd.DataFrame([r]))[0];uid=r.case_uid;typ=r.case_type;crop=int(r.crop_label);g=chunk[chunk.key==key];req(len(g)>0,'missing pixel parcel '+uid);req(set(g.crop_label.astype(int))=={crop},'crop mismatch '+uid);n=int(r.time_count);ts=ct[:n];req(len(ts)==n and ts==cols[:n],'time prefix '+uid);nd=g[ts].to_numpy(np.float32).astype(float);ce=g.pixel_type.astype(str).str.lower().eq('center').to_numpy();ed=g.pixel_type.astype(str).str.lower().eq('boundary').to_numpy();req((ce|ed).all() and not (ce&ed).any() and ce.sum()==int(r.center_count) and ed.sum()==int(r.boundary_count),'geometry mismatch '+uid);req(np.all((nd[np.isfinite(nd)]>=-.1000001)&(nd[np.isfinite(nd)]<=1.0000001)),'NDVI range')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning); med=np.nanmedian(nd[ce],axis=0);mean=np.nanmean(nd[ce],axis=0);v=mref[mref.crop_id==crop][ts].to_numpy(float);loc=np.nanmedian(v,axis=0);sig=1.4826*np.nanmedian(abs(v-loc),axis=0);cnt=np.isfinite(v).sum(0);w=aref[aref.crop_id==crop][ts].astype(float);mu=w.mean().to_numpy();sd=w.std(ddof=1).fillna(0).replace(0,1e-6).to_numpy();ml,msig=mad_orig.robust_median_mad(w,ts);ml=np.asarray(ml,float);msig=np.asarray(msig,float)
            for table,curve in [(mt,med),(at,mean)]:
                a=table[table.key==key][ts].to_numpy(float);req(a.shape==(1,n) and np.allclose(a[0],curve,atol=2e-5,rtol=2e-5,equal_nan=True),'Stage3/4 mismatch '+uid)
            ref=dict(reference_median=loc,reference_sigma_raw=sig,reference_valid_count=cnt)
            def score_noif(x):
                # Same BA/CS scoring and original Stage16 mean/median references, without new target rows.
                z=score_pair(x,ce,ref);a=np.nanmean(x[ce],axis=0);s=std_score(a,mu,sd);psd=np.maximum(np.nan_to_num(sd,nan=1e-6),1e-6);return {BA:z[BA],CS:z[CS],'MeanSTD':s,'MedianMAD':std_score(a,ml,msig),'ParcelMeanSTD':std_score(a,mu,psd)},a
            xs=[nd];win=event_window(nd,ce if typ=='core_level_shift' else ed,r.stage,uid) if typ!='clean_control' else np.array([],int)
            # No replacement after selection. Unavailable windows are explicit end-to-end misses.
            for d in D:
                mask=np.zeros(nd.shape,bool)
                if len(win):mask[np.ix_(ce if typ=='core_level_shift' else ed,win)]=True;mask&=np.isfinite(nd)
                x,c=fixed(nd,mask,d);xs.append(x);clips.append(dict(unit=u,case_uid=uid,case_type=typ,delta=d,**c,window_available=len(win)==3))
            vals=[]; curves=[]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                for x in xs:
                    v,a=score_noif(x);vals.append(v);curves.append(a)
            curves=np.array(curves);ifscore=np.full(curves.shape,np.nan)
            for t,tc in enumerate(ts):
                mod=models.get((crop,tc));ok=np.isfinite(curves[:,t]);
                if mod is not None and ok.any():ifscore[ok,t]=-mod.score_samples(curves[ok,t,None])
            for j,v in enumerate(vals):v['IForestTime']=ifscore[j]
            valid=np.logical_and.reduce([np.isfinite(vals[0][m]) for m in M]);req(np.array_equal(np.isfinite(vals[0][BA]),np.isfinite(vals[0][CS])),'invalid reference resurrected');
            if typ=='clean_control':
                for t in range(n):
                    for m in M:bg.append((u,uid,t,m,vals[0][m][t],bool(valid[t])))
            else:
                for j,d in enumerate(D,1):
                    v=vals[j];req(np.array_equal(np.isfinite(v[BA]),np.isfinite(v[CS])),'BA/CS valid mismatch');
                    if typ=='boundary_only':
                        for m in M:req(np.array_equal(v[m],vals[0][m],equal_nan=True),'boundary score changed '+uid+' '+m)
                        boundary.append((u,uid,d,6,len(win)==3,int(np.isfinite(nd[ed][:,win]).sum()) if len(win) else 0))
                    for slot in range(3):
                        t=int(win[slot]) if len(win) else -1;ok=t>=0 and all(np.isfinite(v[m][t]) for m in M)
                        for m in M:ev.append((u,uid,typ,d,slot,t,m,float(v[m][t]) if t>=0 else np.nan,bool(ok)))
            audit.append(dict(unit=u,case_uid=uid,case_type=typ,stage=r.stage,window='|'.join(map(str,win)),time_count=n,common_valid_clean=int(valid.sum()),ba_valid_clean=int(np.isfinite(vals[0][BA]).sum()),reference_rows=int(len(w)),core_pixels=int(ce.sum()),boundary_pixels=int(ed.sum())))
    pd.DataFrame(ev,columns=['unit','case_uid','case_type','delta','slot','time_index','method','score','common_valid']).to_csv(out/'event_scores.csv.gz',index=False);pd.DataFrame(bg,columns=['unit','case_uid','time_index','method','score','common_valid']).to_csv(out/'background_scores.csv.gz',index=False);pd.DataFrame(clips).to_csv(out/'clipping.csv',index=False);pd.DataFrame(audit).to_csv(out/'case_audit.csv',index=False);pd.DataFrame(boundary,columns=['unit','case_uid','delta','methods_invariant','window_available','intended_observations']).to_csv(out/'boundary.csv',index=False);save(out/'audit.json',dict(unit=u,cases=len(df),stage4_hashes=[hm,ha],reference_excluded=len(at)-len(aref),fit_rows=len(aref),iforest_models=len(models),stage3_hashes=chunk_hash));print('STEP07_UNIT_PASS',u,len(df),flush=True);return u

def report(out):
    ev=pd.concat([pd.read_csv(out/u/'event_scores.csv.gz') for u in U]);bg=pd.concat([pd.read_csv(out/u/'background_scores.csv.gz') for u in U]);clip=pd.concat([pd.read_csv(out/u/'clipping.csv') for u in U]);aud=pd.concat([pd.read_csv(out/u/'case_audit.csv') for u in U]);req(len(aud)==576 and len(ev)==384*5*3*6 and len(clip)==2880,'result cardinality');ev=ev[ev.case_type=='core_level_shift'].copy();bg=bg[bg.common_valid].copy();req(bg.case_uid.nunique()==192,'missing entire background case; report unavailable');gd=pd.read_csv(out/'threshold_grid.csv');drops={d:set(clip[(clip.delta==d)&(clip.clip_gate_fail==1)].case_uid) for d in D};all_drop=set.union(*drops.values());rows=[];points=[];curve_rows=[];interp=[];tests=[];boot=[];rng=np.random.default_rng(SEED);B=10000
    def counts(z,ids,th):
        ans=[];ns=[]
        for uid in ids:
            a=z[z.case_uid==uid];x=np.sort(a.loc[a.common_valid,'score'].to_numpy(float));ans.append(len(x)-np.searchsorted(x,th,side='right'));ns.append(len(a))
        return np.array(ans,float),np.array(ns,float)
    for track in ['all_cases_descriptive','per_dose_clip_gate','common_5deltas_clip_gate']:
      for unit in ['ALL']+U:
        b=bg if unit=='ALL' else bg[bg.unit==unit];bids=sorted(b.case_uid.unique());bu=b.drop_duplicates('case_uid').set_index('case_uid').loc[bids].unit.to_numpy();do_boot=track=='common_5deltas_clip_gate' and unit=='ALL';bw=weights(bu,B,rng) if do_boot else None;delta_boot=[];delta_points=[]
        # Fixed denominator all selected core event slots, including invalid/missing times.
        for d in D:
          bad=set() if track=='all_cases_descriptive' else drops[d] if track=='per_dose_clip_gate' else all_drop
          e=ev[(ev.delta==d)&~ev.case_uid.isin(bad)];e=e if unit=='ALL' else e[e.unit==unit];pids=sorted(e.case_uid.unique());req(len(pids)>0,'empty positive set '+track+unit);pu=e.drop_duplicates('case_uid').set_index('case_uid').loc[pids].unit.to_numpy();pw=weights(pu,B,rng) if do_boot else None
          # Common track preserves case order and reuses paired resampling across doses for mean below.
          if do_boot:
            if d==D[0]: shared_pw=pw;shared_ids=pids
            else:req(pids==shared_ids,'common track identity');pw=shared_pw
          bv={};pv={};areas={};bres={};atpoint={}
          for m in M:
            th=gd[gd.method==m].sort_values('q').threshold.to_numpy();bc,bn=counts(b[b.method==m],bids,th);pc,pn=counts(e[e.method==m],pids,th);req((pn==3).all(),'event denominator');x=bc.sum(0)/bn.sum();y=pc.sum(0)/pn.sum();a=float(area(x,y));areas[m]=a;rows.append(dict(track=track,unit=unit,dose=d,method=m,pauc=a,positive_cases=len(pids),positive_slots=int(pn.sum()),valid_slots=int(e[e.method==m].common_valid.sum()),background_cases=len(bids),background_times=int(bn.sum()),max_supported_burden=float(x[-1])))
            if unit=='ALL':
              for j,q in enumerate(Q):curve_rows.append((track,d,m,q,th[j],x[j],y[j]))
              pairs={0.:0.}
              for b0,y0 in zip(x,y):pairs[float(b0)]=max(pairs.get(float(b0),0.),float(y0))
              xp=np.array(sorted(pairs));yp=np.array([pairs[b0] for b0 in xp]);
              for b0 in [.15,.20,.22,.30]:interp.append(dict(track=track,dose=d,method=m,actual_burden=b0,event_time=float(np.interp(b0,xp,yp)) if xp[-1]>=b0 else np.nan,supported=bool(xp[-1]>=b0)))
            if do_boot and m in [BA,CS]:bres[m]=area((bw@bc)/(bw@bn)[:,None],(pw@pc)/(pw@pn)[:,None])
            for t in [.15,.20,.25]:
                j=round(t*100);det=(e[e.method==m].common_valid & (e[e.method==m].score>th[j])).groupby(e[e.method==m].case_uid).sum().reindex(pids).to_numpy();atpoint[(m,t)]=det;points.append(dict(track=track,unit=unit,dose=d,method=m,target=t,threshold=th[j],actual_burden=x[j],event_time=y[j],event_majority=np.mean(det>=2),event_complete=np.mean(det==3),positive_cases=len(pids)))
          if do_boot:
            dif=bres[CS]-bres[BA];delta_boot.append(dif);delta_points.append(areas[CS]-areas[BA]);
            for t in [.15,.20,.25]:
                x=atpoint[(BA,t)];y=atpoint[(CS,t)];pval=float(wilcoxon(y,x,zero_method='wilcox',method='approx').pvalue) if np.any(x!=y) else 1.;tests.append(dict(dose=d,target=t,metric='event_time',delta=np.mean(y-x)/3,p=pval))
                for k,l in [(2,'event_majority'),(3,'event_complete')]:
                    n01=int(((x<k)&(y>=k)).sum());n10=int(((x>=k)&(y<k)).sum());tests.append(dict(dose=d,target=t,metric=l,delta=np.mean(y>=k)-np.mean(x>=k),p=binomtest(n01,n01+n10,.5).pvalue if n01+n10 else 1.,discordant_01=n01,discordant_10=n10))
        if do_boot:
          for d,x,v in zip(D+['mean'],delta_boot+[np.mean(delta_boot,axis=0)],delta_points+[float(np.mean(delta_points))]):
            q=x[np.isfinite(x)];ci=np.quantile(q,[.025,.975]) if len(q) else [np.nan,np.nan];boot.append(dict(dose=d,delta_pauc=v,ci_low=ci[0],ci_high=ci[1],n_supported=len(q),replicates=B))
    a=pd.DataFrame(rows);a.to_csv(out/'pauc.csv',index=False);pd.DataFrame(points).to_csv(out/'calibrated.csv',index=False);pd.DataFrame(curve_rows,columns=['track','dose','method','calibration_quantile','threshold','actual_burden','detection']).to_csv(out/'curves.csv',index=False);pd.DataFrame(interp).to_csv(out/'actual_burden_descriptive.csv',index=False);pd.DataFrame(boot).to_csv(out/'bootstrap.csv',index=False);t=pd.DataFrame(tests);t['holm_p_45']=holm(t.p);t.to_csv(out/'paired_tests.csv',index=False);aud.to_csv(out/'case_audit.csv',index=False);clip.to_csv(out/'clipping.csv',index=False)
    c=a[a.track=='common_5deltas_clip_gate'].pivot(index=['unit','dose'],columns='method',values='pauc');c['CS_minus_BA']=c[CS]-c[BA];c.to_csv(out/'unit_pauc.csv');z=c.groupby('unit').agg(mean_delta=('CS_minus_BA',lambda x:x.mean() if x.notna().all() else np.nan),supported_doses=('CS_minus_BA','count'));z.to_csv(out/'unit_direction.csv');bb=pd.concat([pd.read_csv(out/u/'boundary.csv') for u in U]);req(len(bb)==192*5 and (bb.methods_invariant==6).all(),'boundary checks incomplete');bb.to_csv(out/'boundary_invariance.csv',index=False)
    def safe(x):return float(x) if np.isfinite(x) else None
    means=c.loc['ALL',M].mean(axis=0,skipna=False);unit_delta=z.drop(index='ALL');primary=boot[-1];pos=int((unit_delta.mean_delta>0).sum());supported=int((unit_delta.supported_doses==5).sum());save(out/'science_decision.json',dict(primary='common_5deltas_clip_gate, end-to-end, 5-dose equal mean',mean_pauc={m:safe(means[m]) for m in M},cs_minus_ba=safe(means[CS]-means[BA]),cs_minus_medianmad=safe(means[CS]-means['MedianMAD']),cs_minus_iforest=safe(means[CS]-means['IForestTime']),bootstrap_mean_ci=[safe(primary['ci_low']),safe(primary['ci_high'])],bootstrap_supported=int(primary['n_supported']),positive_units=pos,supported_units=supported,unit_direction_gate=bool(pos>=5 and supported==6),mean_gain_0p03=bool(means[CS]-means[BA]>=.03),within_medianmad_0p02=bool(means[CS]-means['MedianMAD']>=-.02),decision='Report outcome regardless of direction; no new formula search or STEP08.'))
    print('STEP07_REPORT_PASS',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);ap.add_argument('--step04',type=Path,required=True);ap.add_argument('--step05',type=Path,required=True);ap.add_argument('--step06',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=6);a=ap.parse_args();p=a.base/PROJECT_REL;out=a.out;out.mkdir(parents=True,exist_ok=False);plan(p,out,a.step04,a.step05,a.step06);lock=js(out/'plan_lock.json');req(sha(out/'case_plan.csv')==lock['plan_sha256'] and sha(out/'threshold_grid.csv')==lock['grid_sha256'],'plan changed');df=pd.read_csv(out/'case_plan.csv');global_ids={(r,int(i)) for r,i in zip(df.region,df.parcel_id)};args=[(p,u,df[df.unit==u],out/u,global_ids) for u in U]
    with ProcessPoolExecutor(max_workers=min(6,a.workers)) as ex: req(set(ex.map(worker,args))==set(U),'unit failure')
    report(out);save(out/'audit.json',dict(status='STEP07_A_E_PASS',limitations=['New case identities excluded from all reference fit; same six units, not external regional validation.','Frozen calibration thresholds estimated from old reference population; test burden drift reported.','No verified normal or damaged labels; pAUC descriptive.','Event slots with missing reference or window counted as misses; common-valid background denominator.','No new formula selection.']));print('STEP07_A_E_PASS',flush=True)
if __name__=='__main__':main()
