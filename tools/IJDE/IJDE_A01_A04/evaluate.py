#!/usr/bin/env python3
"""Known-duplicate sensitivity. F02 fixed five doses and exact-date score archive."""
import argparse, json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import paper1_temporal_stageB_FIX02_resume as b
HERE=Path(__file__).resolve().parent
I=HERE/'inputs'
M=['MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime','BA-PRPAD','BA-PRPAD-CS']
D=[.05,.10,.15,.20,.25]
K=['case_uid','raw_index']
U=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
def read(p):return pd.read_csv(p,float_precision='round_trip')
def req(v,s):
 if not v:raise RuntimeError(s)
def area_batch(x,y):
 # Original area() monotone inputs, collapse ties to maximum detection.
 x=np.concatenate([np.zeros_like(x[...,:1]),x],axis=-1)
 y=np.concatenate([np.zeros_like(y[...,:1]),y],axis=-1)
 req(np.all(np.diff(x,axis=-1)>=-1e-12) and np.all(np.diff(y,axis=-1)>=-1e-12),'nonmonotone curves')
 idx=np.arange(x.shape[-1]);last=np.concatenate([np.diff(x,axis=-1)>0,np.ones_like(x[...,:1],dtype=bool)],axis=-1)
 j=np.minimum.accumulate(np.where(last,idx,x.shape[-1]-1)[...,::-1],axis=-1)[...,::-1]
 y=np.take_along_axis(y,j,axis=-1)
 dx=np.diff(x,axis=-1);width=np.maximum(0,np.minimum(x[...,1:],.3)-np.minimum(x[...,:-1],.3))
 ratio=np.divide(width,dx,out=np.zeros_like(width),where=dx>0)
 a=np.sum(width*(y[...,:-1]+ratio*np.diff(y,axis=-1)/2),axis=-1)/.3
 return np.where(x[...,-1]>=.3-1e-12,a,np.nan)
def load():
 c=read(I/'six_method_clean_scores.csv.gz');e=read(I/'six_method_event_scores.csv.gz');e.delta=e.delta.round(8)
 ids=read(I/'benchmark_identities.csv');edge=read(I/'selected_parcel_edge_flags.csv.gz')
 ids=ids.merge(edge[['unit','file','parcel_id','touches_outer_edge']],on=['unit','file','parcel_id'],validate='one_to_one')
 req(len(ids)==1152,'identity size')
 pairs=read(I/'collision_pairs.csv');drop=set(pairs.case_uid_hold);devdrop=set(pairs.case_uid_dev)
 calkeys=read(I/'calibration_observations.csv')[K]
 bgkeys=read(I/'E02_background_scores.csv.gz')
 ck=c.merge(calkeys,on=K,validate='one_to_one');hk=c.merge(bgkeys[K],on=K,validate='one_to_one')
 req(len(ck)==3051 and ck.case_uid.nunique()==96 and len(hk)==7219 and hk.case_uid.nunique()==192,'support')
 req(np.array_equal(hk.sort_values(K)[M].to_numpy(),bgkeys.sort_values(K)[M].to_numpy()),'HOLD BG score mismatch')
 dk=c.merge(read(I/'dev_bg_keys.csv'),on=K,validate='one_to_one').query('common_valid')
 req(len(dk)==2647,'DEV background')
 gate=read(I/'new_clipping.csv');gate.delta=gate.delta.round(8)
 t=read(I/'threshold_grid.csv');Q=t[t.method==M[0]].sort_values('q').q.to_numpy();b.Q=Q
 th=np.array([t[t.method==m].sort_values('q').threshold.to_numpy() for m in M])
 req(np.array_equal(th,np.array([b.thresholds(ck[m]) for m in M])),'threshold replay')
 return c,e,ids,drop,devdrop,ck,hk,dk,gate,Q,th

def evaluate(name,cohort,pool,bg,gate,Q,th,out,bootstrap=True):
 p0=pool[(pool.cohort==cohort)&(pool.case_type=='core_level_shift')].copy()
 rows=[];ops=[];boots=[];curve=[]; rng=np.random.default_rng(70729)
 for track in ['all_cases','new_per_dose','new_common_five']:
  for unit in ['ALL']+U:
   bg0=bg if unit=='ALL' else bg[bg.unit==unit]
   p1=p0 if unit=='ALL' else p0[p0.unit==unit]
   bids=sorted(bg0.case_uid.unique())
   bm,bn=b.matrix(bg0,bids,M,th);burden=bm.sum(0)/bn.sum()
   do=bootstrap and unit=='ALL' and track in ['all_cases','new_common_five']
   if do:
    bw=b.weights(bg0,bids,10000,rng)
    BC=(bw@bm.reshape(len(bids),-1)).reshape(-1,len(M),len(Q))/(bw@bn)[:,None,None]
    samples=[];pts=[];prev=None
   for d in D:
    bad=set() if track=='all_cases' else set(gate.loc[(gate.delta==d)&(gate.clip_gate_fail==1),'case_uid']) if track=='new_per_dose' else set(gate.loc[gate.clip_gate_fail==1,'case_uid'])
    p=p1[(p1.delta==d)&~p1.case_uid.isin(bad)].copy()
    pi=sorted(p.case_uid.unique()); req(len(pi)>0,'empty stratum')
    common=np.isfinite(p[M]).all(axis=1);p.loc[~common,M]=np.nan
    pm,pn=b.matrix(p,pi,M,th);req((pn==3).all(),'planned event denominator')
    Y=pm.sum(0)/pn.sum();v=np.array([b.area(x,y) for x,y in zip(burden,Y)])
    for j,m in enumerate(M):
     rows.append(dict(variant=name,cohort=cohort,track=track,unit=unit,delta=d,method=m,cases=len(pi),planned=int(pn.sum()),common_event=int(common.sum()),background=len(bg0),pauc=v[j]))
     for q in [.15,.20,.25]:
      k=int(np.argmin(abs(Q-q)));ops.append(dict(variant=name,cohort=cohort,track=track,unit=unit,delta=d,method=m,calibration_target=q,threshold=th[j,k],actual_burden=burden[j,k],detection=Y[j,k]))
     if unit=='ALL':
      for k,q in enumerate(Q):curve.append(dict(variant=name,cohort=cohort,track=track,delta=d,method=m,q=q,burden=burden[j,k],detection=Y[j,k]))
    if do:
     if prev is None:prev=pi;pw=b.weights(p,pi,10000,rng)
     req(pi==prev,'five-dose bootstrap membership changed')
     YC=(pw@pm.reshape(len(pi),-1)).reshape(-1,len(M),len(Q))/(pw@pn)[:,None,None]
     vv=area_batch(BC,YC)
     for k in [0,15,9999]:
      req(np.allclose(vv[k],[b.area(x,y) for x,y in zip(BC[k],YC[k])],atol=1e-12,equal_nan=True),'bootstrap vector area parity')
     samples.append(vv);pts.append(v)
   if do:
    for dose,ss,pt in zip(D+['mean'],samples+[np.mean(samples,axis=0)],pts+[np.mean(pts,axis=0)]):
     for j,m in enumerate(M[:-1]):
      zz=ss[:,-1]-ss[:,j];zz=zz[np.isfinite(zz)]
      lo,hi=np.quantile(zz,[.025,.975]) if len(zz) else (np.nan,np.nan)
      boots.append(dict(variant=name,cohort=cohort,track=track,dose=dose,contrast='CS_minus_'+m,estimate=pt[-1]-pt[j],ci_low=lo,ci_high=hi,supported=len(zz),replicates=10000))
 df=pd.DataFrame(rows)
 for n,a in [('pauc',df),('operating_points',pd.DataFrame(ops)),('curves',pd.DataFrame(curve)),('bootstrap',pd.DataFrame(boots))]:a.to_csv(out/f'{name}_{cohort}_{n}.csv',index=False)
 sm=df.groupby(['variant','cohort','track','unit','method'],as_index=False).agg(mean_pauc=('pauc',lambda x:x.mean() if x.notna().all() else np.nan),doses=('delta','nunique'))
 sm.to_csv(out/f'{name}_{cohort}_mean.csv',index=False)
 print(name,cohort,'COMPLETE',flush=True)
 return df

def main():
 a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--strict-scores',type=Path);args=a.parse_args()
 out=args.out;out.mkdir(parents=True,exist_ok=False)
 c,e,ids,drop,devdrop,cal,hbg,dbg,gate,Q,th=load()
 if args.strict_scores:
  status=json.loads((args.strict_scores/'status.json').read_text())
  req(status['status']=='A03_STRICT_SCORES_COMPLETE','strict fit not complete')
  exclusions=read(args.strict_scores/'strict_fit_exclusions.csv')
  k=['unit','file','parcel_id']
  target=ids[ids.case_uid.isin(set(cal.case_uid)|devdrop)]
  req(len(target)==97,'strict known exclusions expected 97')
  match=target[k].merge(exclusions[k],on=k,validate='one_to_one')
  req(len(match)==97,'strict fit exclusion identity mismatch')
  oldfit=read(I/'original_iforest_fit_summary.csv')
  newfit=pd.concat([read(args.strict_scores/u/'iforest_fit_summary.csv').assign(unit=u) for u in U])
  fitkey=['unit','crop_id','calendar_date']
  z=oldfit.merge(newfit,on=fitkey,validate='one_to_one',suffixes=('_old','_new'))
  req(len(z)==len(oldfit)==len(newfit) and (z.n_train_new<=z.n_train_old).all(),'strict fit counts increased or case keys changed')
  z.to_csv(out/'A03_fit_count_comparison.csv',index=False)
  cs=read(args.strict_scores/'six_method_clean_scores.csv.gz');es=read(args.strict_scores/'six_method_event_scores.csv.gz');es.delta=es.delta.round(8)
  for old,new,k in [(c,cs,K),(e,es,['case_uid','delta','slot','raw_index'])]:
   o=old.sort_values(k);n=new.sort_values(k);req(o[k].reset_index(drop=True).equals(n[k].reset_index(drop=True)),'strict score key mismatch')
   keep=[m for m in M if m!='IForestTime'];req(np.array_equal(o[keep].to_numpy(),n[keep].to_numpy(),equal_nan=True),'non-IF score drift')
  ck=cs.merge(cal[K],on=K,validate='one_to_one');ck=ck[~ck.case_uid.isin(devdrop)&np.isfinite(ck[M]).all(axis=1)]
  bg=cs.merge(hbg[K],on=K,validate='one_to_one');bg=bg[~bg.case_uid.isin(drop)&np.isfinite(bg[M]).all(axis=1)]
  req(ck.case_uid.nunique()==95,'strict calibration lost case')
  req(bg.case_uid.nunique()==191,'strict HOLD clean support lost case')
  tt=np.array([b.thresholds(ck[m]) for m in M])
  evaluate('A03','HOLD',es[~es.case_uid.isin(drop)],bg,gate,Q,tt,out)
  pd.DataFrame([dict(calibration_cases=ck.case_uid.nunique(),calibration_slots=len(ck),hold_bg_cases=bg.case_uid.nunique(),hold_bg_slots=len(bg))]).to_csv(out/'A03_support.csv',index=False)
  pd.DataFrame([dict(method=m,q=q,threshold=t) for m,ts in zip(M,tt) for q,t in zip(Q,ts)]).to_csv(out/'A03_thresholds.csv',index=False)
  summary=read(out/'A03_HOLD_mean.csv')
  ref=read(HERE/'results/screening/A02_HOLD_mean.csv')
  comparison=summary.merge(ref,on=['cohort','track','unit','method'],suffixes=('_A03','_A02'),validate='one_to_one')
  comparison['delta_mean_pauc']=comparison.mean_pauc_A03-comparison.mean_pauc_A02
  comparison.to_csv(out/'A03_vs_A02.csv',index=False)
  (out/'status.json').write_text(json.dumps({'status':'A03_EVALUATION_COMPLETE','strict_fit_removed_rows':len(exclusions),'calibration_cases':int(ck.case_uid.nunique()),'calibration_slots':len(ck),'hold_bg_cases':int(bg.case_uid.nunique()),'hold_bg_slots':len(bg),'bootstrap':10000,'fit_count_rows':len(z)},indent=2))
  print('A03_EVALUATION_COMPLETE',flush=True)
  return
 # replay source pAUC before changed protocols
 original=read(I/'six_method_pauc.csv');r=evaluate('REPLAY','HOLD',e,hbg,gate,Q,th,out,False)
 cols=['cohort','track','unit','delta','method'];z=r.merge(original,on=cols,validate='one_to_one',suffixes=('','_old'))
 req(len(z)==630 and np.allclose(z.pauc,z.pauc_old,atol=1e-12,equal_nan=True),'original pAUC replay mismatch')
 print('ORIGINAL_REPLAY_PASS',len(z),flush=True)
 eg=e[~e.case_uid.isin(drop)];hg=hbg[~hbg.case_uid.isin(drop)]
 ca=cal[~cal.case_uid.isin(devdrop)];req(ca.case_uid.nunique()==95,'A02 count')
 t2=np.array([b.thresholds(ca[m]) for m in M])
 pd.DataFrame([dict(method=m,q=q,threshold=t,original_threshold=o) for m,ts,os in zip(M,t2,th) for q,t,o in zip(Q,ts,os)]).to_csv(out/'A02_thresholds.csv',index=False)
 evaluate('A01','HOLD',eg,hg,gate,Q,th,out)
 evaluate('A02','HOLD',eg,hg,gate,Q,t2,out)
 ok=set(ids.loc[~ids.touches_outer_edge,'case_uid']);ok_hold=ok-drop
 # A04 fixed original thresholds; isolates edge exclusion on top of known HOLD dedup.
 evaluate('A04','HOLD',e[e.case_uid.isin(ok_hold)],hbg[hbg.case_uid.isin(ok_hold)],gate,Q,th,out)
 evaluate('A04','DEV',e[e.case_uid.isin(ok)],dbg[dbg.case_uid.isin(ok)],gate,Q,th,out)
 pd.DataFrame([dict(variant='A01',hold_cases=574,cal_cases=96,cal_slots=len(cal),hold_bg_slots=len(hg)),dict(variant='A02',hold_cases=574,cal_cases=95,cal_slots=len(ca),hold_bg_slots=len(hg)),dict(variant='A04',hold_cases=len(set(ids.loc[ids.cohort=='HOLD','case_uid'])&ok_hold),cal_cases=96,cal_slots=len(cal),hold_bg_slots=len(hbg[hbg.case_uid.isin(ok_hold)]))]).to_csv(out/'support.csv',index=False)
 print('A01_A02_A04_SCREENING_COMPLETE',flush=True)
if __name__=='__main__':main()
