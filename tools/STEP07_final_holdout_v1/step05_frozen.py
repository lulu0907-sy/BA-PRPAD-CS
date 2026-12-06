#!/usr/bin/env python3
"""Exploratory score ablation, read-only Stage15 + STEP04 cached baselines."""
import argparse, hashlib, json, warnings, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
import pandas as pd
import fix03_core as f
import step04 as s4
from p0_core import quantile_higher
D=s4.D
CAND=['A1_Floor03','A2_Floor05','A3_Floor08','A4_Combined','A5_CoreMean','A6_CoreMedian']
METHODS=list(f.METHODS)+CAND
BA='BA-PRPAD'
TRACKS=('all_cases','per_dose_clip','common_5doses')
Q=np.arange(101)/100
REQ=f.req

def scores(nd,center,old):
    x=np.asarray(nd,float)[center]; loc=np.asarray(old['reference_median'],float); sig=np.asarray(old['reference_sigma_raw'],float); count=np.asarray(old['reference_valid_count'],int)
    valid=np.isfinite(loc)&np.isfinite(sig)&(sig>0)&(count>=10)&np.isfinite(x).any(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(x,axis=0); mean=np.nanmean(x,axis=0)
        intra=1.4826*np.nanmedian(np.abs(x-med[None,:]),axis=0)
    def vote(scale):
        z=np.full(x.shape,np.nan); np.divide(np.abs(x-loc[None,:]),scale[None,:],out=z,where=np.isfinite(x)&valid[None,:]);z=z.astype(np.float32).astype(float)
        out=np.full(x.shape[1],np.nan)
        for t in np.flatnonzero(valid):
            a=z[:,t];a=a[np.isfinite(a)];n=len(a);k=n-int(np.ceil(.4*n-1e-12));out[t]=np.partition(a,k)[k]
        return out
    def aggregate(v):
        a=np.full(len(sig),np.nan);np.divide(np.abs(v-loc),sig,out=a,where=valid);return a.astype(np.float32).astype(float)
    res={BA:vote(sig),'A1_Floor03':vote(np.maximum(sig,.03)),'A2_Floor05':vote(np.maximum(sig,.05)),'A3_Floor08':vote(np.maximum(sig,.08)),'A4_Combined':vote(np.hypot(sig,intra)),'A5_CoreMean':aggregate(mean),'A6_CoreMedian':aggregate(med)}
    REQ(all(np.array_equal(np.isfinite(a),valid) for a in res.values()),'candidate validity mismatch')
    return res

def worker(args):
    project,u,cases,clean_times=args; root=Path(project)/f.STAGE15/'unit_runs'/u
    ev=[];cl=[];orig=[];clips=[];boundary=[]
    for r in cases:
        uid=r['case_uid'];typ=r['case_type'];tok=f.tok(uid)
        paths=[root/'clean_cases'/f'clean_{tok}.npz',root/'injected_cases'/f'injected_{tok}.npz',root/'clean_reference_cache'/f'reference_{tok}.npz']
        for p,k in zip(paths,('clean_case_sha256','injected_case_sha256','reference_sha256')):REQ(f.sha(p)==r[k],'source hash '+uid+' '+k)
        with np.load(paths[0],allow_pickle=False) as c,np.load(paths[1],allow_pickle=False) as old:
            REQ(f.sval(c,'case_uid')==f.sval(old,'case_uid')==uid,'UID mismatch')
            nd=np.asarray(c['ndvi_clean'],float);inj=np.asarray(old['ndvi_injected'],float);center=np.asarray(c['center_mask'],bool);mask=np.asarray(old['injection_intended_mask'],bool);gt=np.asarray(old['parcel_time_gt'],bool);evt=np.asarray(old['injection_time_gt'],bool)
            REQ(np.array_equal(c['time_columns'],old['time_columns']) and int(gt.sum())==(3 if typ=='core_level_shift' else 0),'GT/time mismatch')
            clean=scores(nd,center,old)
            if typ=='clean_control':
                for m,a in clean.items():
                    for t in clean_times[uid]:REQ(np.isfinite(a[t]),'invalid clean matched time');cl.append((u,uid,t,m,float(a[t])))
            if typ=='core_level_shift':
                for m,a in scores(inj,center,old).items():
                    for t in np.flatnonzero(gt):REQ(np.isfinite(a[t]),'invalid original positive');orig.append((u,uid,t,m,float(a[t])))
            for d in D:
                new,au=s4.fixed(nd,mask,d); clips.append((uid,d,int(au['clip_gate_fail'])))
                if typ=='clean_control':continue
                sc=scores(new,center,old)
                if typ=='core_level_shift':
                    for m,a in sc.items():
                        for t in np.flatnonzero(gt):REQ(np.isfinite(a[t]),'invalid fixed positive');ev.append((u,uid,t,m,d,float(a[t])))
                else:
                    for m,a in sc.items():
                        # verify core-only score unchanged for edge-only interventions, including missing values
                        REQ(np.array_equal(a,clean[m],equal_nan=True),'boundary-only score changed '+uid+' '+m);boundary.append((uid,d,m))
    return u,ev,cl,orig,clips,boundary

def curve(cal,bg,pos):
    REQ(len(cal)>0 and len(bg)>0 and len(pos)>0,'empty curve input')
    th=np.array([quantile_higher(cal,1-q) for q in Q]);ca=(cal[:,None]>th).mean(0);b=(bg[:,None]>th).mean(0);y=(pos[:,None]>th).mean(0)
    # Explicit no-alert endpoint for candidates whose heldout maximum exceeds calibration maximum.
    by={0.0:0.0}
    for x,v in zip(b,y):by[x]=max(by.get(x,0),v)
    x=np.array(sorted(by));yy=np.array([by[z] for z in x]);REQ(np.all(np.diff(yy)>=-1e-12),'nonmonotone curve')
    supported=x[0]<=0 and x[-1]>=.30
    xx=np.r_[0.,x[(x>0)&(x<.3)],.3]
    area=float(np.trapz(np.interp(xx,x,yy),xx)/.30) if supported else np.nan
    return th,ca,b,y,area,x,yy

def compare(got,ref,keys,label):
    a=got[got.method==BA].merge(ref[ref.method==BA],on=keys,how='outer',validate='one_to_one',indicator=True,suffixes=('_new','_ref'))
    REQ((a._merge=='both').all(),label+' keys differ');diff=np.abs(a.score_new-a.score_ref)
    REQ(np.allclose(a.score_new,a.score_ref,rtol=2e-6,atol=2e-6),label+' BA scores differ max '+str(diff.max()))
    REQ(np.array_equal(a.score_new>2,a.score_ref>2),label+' BA original decisions differ')
    print('STEP04_BA_REPLAY_PASS',label,len(a),'max_abs',float(diff.max()),flush=True)
    return float(diff.max())

def load_reference(run):
    man=json.loads((run/'STEP04_file_manifest.json').read_text()); entries={x['rel']:x for x in man['files']}
    names=['STEP04_audit.json','STEP04_event_scores.csv','STEP04_clean_scores.csv','STEP04_original_mad_scores.csv','STEP04_clipping_audit.csv','STEP04_partial_area_descriptive.csv']
    for name in names:
        rel='five_doses/'+name;p=run/rel; e=entries[rel];REQ(p.stat().st_size==e['bytes'] and f.sha(p)==e['sha256'],'STEP04 evidence hash '+name)
    p=run/'five_doses';a=json.loads((p/names[0]).read_text());REQ(a['status']=='STEP04_PASS','STEP04 not passed')
    ev=pd.read_csv(p/names[1]);ev=ev[ev.case_type=='core_level_shift'].copy();cl=pd.read_csv(p/names[2]);og=pd.read_csv(p/names[3]);clip=pd.read_csv(p/names[4]);pa=pd.read_csv(p/names[5]);REQ(len(ev)==14400 and len(cl)==29735 and len(og)==2880 and len(clip)==2880,'STEP04 counts')
    return a,ev,cl,og,clip,pa

def report(out,ev,cl,og,clip,pa):
    drops={d:set(clip.loc[(clip.delta==d)&(clip.clip_gate_fail==1),'case_uid']) for d in D};common=set().union(*drops.values());REQ(len(common)==113,'common exclusions changed')
    # Deterministic case-level split, within each unit, of common eligible positives.
    elig=ev[(ev.method==BA)&(~ev.case_uid.isin(common))][['unit','case_uid']].drop_duplicates();REQ(len(elig)==146,'common core count')
    split={}
    for u,g in elig.groupby('unit'):
        ids=sorted(g.case_uid,key=lambda uid:hashlib.sha256(('PATHA_V1|'+uid).encode()).hexdigest());n=len(ids)//2
        split.update({uid:('screen' if i<n else 'check') for i,uid in enumerate(ids)})
    elig['split']=elig.case_uid.map(split);elig.to_csv(out/'STEP05_internal_positive_split.csv',index=False)
    result=[];points=[];curves=[];fixed=[]
    # Baseline and candidates use same clean calibration set and strict score > threshold.
    for m in METHODS:
        cal=cl.loc[(cl.method==m)&(cl.split=='calibration'),'score'].to_numpy();bg=cl.loc[(cl.method==m)&(cl.split=='heldout_clean'),'score'].to_numpy();REQ(len(cal)==3137 and len(bg)==2810,'clean split denominator '+m)
        for track in TRACKS+('internal_screen','internal_check'):
            b=cal if track=='internal_screen' else bg
            for d in (*D,0.):
                if d==0 and track!='common_5doses':continue
                frame=og[og.method==m] if d==0 else ev[(ev.method==m)&(ev.delta==d)]
                drop=set() if track=='all_cases' else drops[d] if track=='per_dose_clip' else common
                frame=frame[~frame.case_uid.isin(drop)]
                if track.startswith('internal_'):frame=frame[frame.case_uid.map(split)==track.split('_')[1]]
                pos=frame.score.to_numpy();REQ(np.isfinite(pos).all(),'nonfinite event score')
                th,ca,bur,y,area,x,yy=curve(cal,b,pos)
                tag=dict(method=m,track=track,dose='original_MAD' if d==0 else str(d),positive_cases=frame.case_uid.nunique(),positive_times=len(pos),background_times=len(b),pauc_0_30=area,curve_background='calibration' if track=='internal_screen' else 'heldout_clean')
                result.append(tag)
                for q,t,c,bb,v in zip(Q,th,ca,bur,y):
                    row=dict(**tag,target_calibration_burden=q,threshold=t,calibration_burden=c,actual_burden=bb,detection=v)
                    if track in ('common_5doses','internal_screen','internal_check'):curves.append(row)
                    if int(round(q*100)) in (5,10,15,20,25,30):points.append(row)
                # Descriptive actual burden points, no extrapolation.
                for target in (.15,.20,.22,.30):fixed.append(dict(**tag,actual_burden=target,interpolated_detection=float(np.interp(target,x,yy)) if x[0]<=target<=x[-1] else np.nan))
    res=pd.DataFrame(result);base=res[(res.track=='common_5doses')&(res.method.isin(f.METHODS))&(res.dose!='original_MAD')].copy();base['delta_ndvi']=-base.dose.astype(float)
    chk=base.merge(pa,on=['method','delta_ndvi'],validate='one_to_one');REQ(len(chk)==25 and np.allclose(chk.pauc_0_30,chk.normalized_partial_area_0_30,atol=1e-12,rtol=0),'STEP04 pAUC replay differs')
    print('STEP04_PAUC_REPLAY_PASS 25/25',flush=True)
    res.to_csv(out/'STEP05_pauc.csv',index=False);pd.DataFrame(points).to_csv(out/'STEP05_calibrated.csv',index=False);pd.DataFrame(curves).to_csv(out/'STEP05_curves.csv',index=False);pd.DataFrame(fixed).to_csv(out/'STEP05_actual_burden_descriptive.csv',index=False)
    # Choose by equal-weight mean over all 5 doses using internal screen ONLY.
    agg=res[res.dose!='original_MAD'].groupby(['track','method']).agg(mean_pauc=('pauc_0_30','mean'),dose_count=('pauc_0_30','count')).reset_index();REQ((agg.dose_count==5).all(),'incomplete pAUC support')
    screen=agg[(agg.track=='internal_screen')&agg.method.isin(CAND)].sort_values(['mean_pauc','method'],ascending=[False,True]);winner=screen.iloc[0].method
    summary=agg.pivot(index='method',columns='track',values='mean_pauc').reset_index();summary['selected_on_screen']=summary.method==winner
    for benchmark in ('MedianMAD','IForestTime',BA):
        ref=float(summary.loc[summary.method==benchmark,'internal_check'].iloc[0]);summary['check_gap_vs_'+benchmark]=summary.internal_check-ref
    summary.to_csv(out/'STEP05_candidate_summary.csv',index=False)
    w=summary[summary.method==winner].iloc[0];gate=dict(selected=winner,check_mean_pauc=float(w.internal_check),check_gap_vs_BA=float(w['check_gap_vs_'+BA]),check_gap_vs_MedianMAD=float(w.check_gap_vs_MedianMAD),check_gap_vs_IForestTime=float(w.check_gap_vs_IForestTime),gain_at_least_0p03_vs_BA=bool(w['check_gap_vs_'+BA]>=.03),within_0p02_of_MedianMAD=bool(w.check_gap_vs_MedianMAD>=-.02),within_0p02_of_IForestTime=bool(w.check_gap_vs_IForestTime>=-.02))
    # Assess whether A5 is practically the existing MedianMAD ranking, not merely similar pAUC.
    eq=[]
    for label,frame,keys in [('clean',cl,['case_uid','time_index']),('fixed',ev,['case_uid','t_index','delta']),('original',og,['case_uid','t_index'])]:
        z=frame[frame.method=='A5_CoreMean'].merge(frame[frame.method=='MedianMAD'],on=keys,validate='one_to_one',suffixes=('_A5','_MAD'));REQ(len(z)>0,'equivalence join failed')
        a=z.score_A5;b=z.score_MAD;eq.append(dict(source=label,n=len(z),max_abs=float(np.max(np.abs(a-b))),spearman=float(a.rank().corr(b.rank())),fraction_score_close=float(np.mean(np.isclose(a,b,rtol=2e-6,atol=2e-6)))))
    pd.DataFrame(eq).to_csv(out/'STEP05_coremean_equivalence.csv',index=False)
    return gate

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',default='/data/sy/BA-PRAD');ap.add_argument('--step04',required=True);ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=6);a=ap.parse_args()
    project=Path(a.base)/f.PROJECT_REL;out=Path(a.out);REQ(not out.exists(),'output exists');out.mkdir(parents=True)
    audit,ev,cl,og,clip,pa=load_reference(Path(a.step04));idx,cases=f.read_frozen_case_index(project);REQ(f.sha(idx)==audit['source_index_sha256'],'source index differs')
    ba=cl[cl.method==BA];times=ba.groupby('case_uid').time_index.apply(list).to_dict();REQ(len(times)==192,'clean cases')
    tasks=[(str(project),u,[r for r in cases if f.unit_of(r)==u],times) for u in sorted({f.unit_of(r) for r in cases})]
    all_e=[];all_c=[];all_o=[];all_a=[];bb=[]
    with ProcessPoolExecutor(max_workers=min(max(1,a.workers),6)) as pool:
        for u,e,c,o,aa,b in pool.map(worker,tasks):
            all_e.extend(e);all_c.extend(c);all_o.extend(o);all_a.extend(aa);bb.extend(b);print('STEP05_UNIT_DONE',u,len(e),len(c),len(o),flush=True)
    ne=pd.DataFrame(all_e,columns=['unit','case_uid','t_index','method','delta','score']);nc=pd.DataFrame(all_c,columns=['unit','case_uid','time_index','method','score']);no=pd.DataFrame(all_o,columns=['unit','case_uid','t_index','method','score']);na=pd.DataFrame(all_a,columns=['case_uid','delta','clip_gate_fail']);REQ(len(ne)==7*2880 and len(nc)==7*5947 and len(no)==7*576 and len(bb)==192*5*7,'candidate counts')
    z=na.merge(clip,on=['case_uid','delta'],validate='one_to_one',suffixes=('_new','_old'));REQ(len(z)==2880 and (z.clip_gate_fail_new==z.clip_gate_fail_old).all(),'clipping membership changed')
    diffs=[compare(ne,ev,['case_uid','t_index','delta','method'],'fixed'),compare(nc,cl,['case_uid','time_index','method'],'clean'),compare(no,og,['case_uid','t_index','method'],'original')]
    nc=nc.merge(ba[['case_uid','time_index','split']],on=['case_uid','time_index'],validate='many_to_one');REQ(len(nc)==7*5947,'clean join failed')
    # Preserve exact cached baseline scores for comparisons; append only new methods.
    ev=pd.concat([ev,ne[ne.method!=BA]],ignore_index=True);cl=pd.concat([cl,nc[nc.method!=BA]],ignore_index=True);og=pd.concat([og,no[no.method!=BA]],ignore_index=True)
    ne.to_csv(out/'STEP05_new_event_scores.csv',index=False);nc.to_csv(out/'STEP05_new_clean_scores.csv',index=False);no.to_csv(out/'STEP05_new_original_scores.csv',index=False)
    gate=report(out,ev,cl,og,clip,pa)
    meta=dict(status='STEP05_PASS',gate=gate,case_count=len(cases),ba_replay_max_abs=diffs,boundary_score_invariance_checks=len(bb),limits=['Exploratory reuse of known 576-case benchmark; internal split is not independent external validation.','Selection uses screening core cases and calibration backgrounds; check uses separate core cases and heldout backgrounds, both previously evaluated in STEP04.','No threshold selection on injected cases; pAUC is post-hoc descriptive, not AUROC.','No changed spatial map generated. Original spatial branch remains frozen.','Scale floor does not rescue invalid zero-scale times; matched historical validity only.','No IForest refit or raw NC access.','Threshold > score cutoff; STEP04 quantile grid and interpolation convention, plus explicit no-alert endpoint when needed.'])
    (out/'STEP05_audit.json').write_text(json.dumps(meta,indent=2));print('STEP05_GATE',json.dumps(gate),flush=True);print('STEP05_PASS',out,flush=True)
if __name__=='__main__':main()
