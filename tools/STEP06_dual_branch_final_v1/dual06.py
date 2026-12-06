#!/usr/bin/env python3
"""Frozen CS formula; Stage18 supplement and Stage19 exact-mask rerun. Read-only historical inputs."""
from __future__ import annotations
import argparse, json, warnings, os, hashlib
from pathlib import Path, PureWindowsPath
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import fix03_core as f
from step04 import fixed
from stats06 import read, req, BA, CS, D, Q
import stage19_frozen_ops as h
from step05_frozen import scores as historical_seven_scores
from stats06 import area
PIN='033c7f3852c8026777d2b1a93facd0cb402b89393d8e793a6eb5aa8146c86fef'
ALLBA='BA-all-vote'; ALLCS='CS-all-vote'; METHODS=[BA,CS,ALLBA,ALLCS]

def scoring(x,center,ref,scale,count):
    x=np.asarray(x,float);core=x[center];n=np.isfinite(core).sum(0)
    rv=np.isfinite(ref)&np.isfinite(scale)&(scale>0)&(count>=10);valid=rv&(n>0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(core,axis=0);intra=1.4826*np.nanmedian(np.abs(core-med[None,:]),axis=0)
    # A single remaining core pixel has MAD=0, retained and explicitly logged.
    req(np.isfinite(intra[valid]).all(),'nonfinite intra on valid core')
    def score(values,s,weights):
        z=np.full(values.shape,np.nan);np.divide(np.abs(values-ref[None,:]),s[None,:]*weights[:,None],out=z,where=np.isfinite(values)&valid[None,:]);z=z.astype(np.float32).astype(float);out=np.full(x.shape[1],np.nan)
        for t in np.flatnonzero(valid):
            a=z[:,t];a=a[np.isfinite(a)];k=len(a)-int(np.ceil(.4*len(a)-1e-12));out[t]=np.partition(a,k)[k]
        req(np.array_equal(np.isfinite(out),valid),'validity changed');return out
    w=np.where(center,1.,1.5);wcore=np.ones(len(core));return {BA:score(core,scale,wcore),CS:score(core,np.hypot(scale,intra),wcore),ALLBA:score(x,scale,w),ALLCS:score(x,np.hypot(scale,intra),w)},valid,intra,n

def load_case(project,r):
    uid=r['case_uid'];u=f.unit_of(r);tok=f.tok(uid);root=project/f.STAGE15/'unit_runs'/u
    paths=[root/'clean_cases'/f'clean_{tok}.npz',root/'injected_cases'/f'injected_{tok}.npz',root/'clean_reference_cache'/f'reference_{tok}.npz']
    for p,key,pathkey in zip(paths,['clean_case_sha256','injected_case_sha256','reference_sha256'],['clean_case_path','injected_case_path','reference_path']):
        req(f.sha(p)==r[key],'frozen source mismatch '+uid+' '+key)
        if pathkey in r:
            historical=PureWindowsPath(str(r[pathkey]).replace('/','\\'));req(historical.name==p.name,'historical path basename mismatch '+uid)
    with np.load(paths[0],allow_pickle=False) as c,np.load(paths[1],allow_pickle=False) as j,np.load(paths[2],allow_pickle=False) as rr:
        req(f.sval(c,'case_uid')==f.sval(j,'case_uid')==f.sval(rr,'case_uid')==uid,'source UID mismatch')
        x=np.asarray(c['ndvi_clean'],float);y=np.asarray(j['ndvi_injected'],float);ce=np.asarray(c['center_mask'],bool);bo=np.asarray(c['boundary_mask'],bool);vm=np.asarray(c['valid_mask'],bool)
        req(np.array_equal(vm,np.isfinite(x)) and np.array_equal(vm,np.isfinite(y)) and np.array_equal(ce|bo,np.ones(len(ce),bool)) and not np.any(ce&bo),'source masks')
        req(np.array_equal(c['time_columns'],j['time_columns']) and np.array_equal(c['time_columns'],rr['time_columns']),'time identity')
        loc=np.asarray(rr['reference_median'],float);sig=np.asarray(rr['reference_sigma_raw'],float);cnt=np.asarray(rr['reference_valid_count'],int)
        for k,v in [('reference_median',loc),('reference_sigma_raw',sig),('reference_valid_count',cnt)]:req(np.array_equal(np.asarray(j[k]),v,equal_nan=True),'reference mismatch '+k)
        arrays=dict(ndvi_clean=x,ndvi_injected=y,valid_mask=vm,center_mask=ce,boundary_mask=bo,reference_location=loc,reference_scale=sig,reference_count=cnt,reference_valid=np.isfinite(loc)&np.isfinite(sig)&(sig>0)&(cnt>=10),injection_time_gt=np.asarray(j['injection_time_gt'],bool),parcel_time_gt=np.asarray(j['parcel_time_gt'],bool),intended=np.asarray(j['injection_intended_mask'],bool),time_columns=np.asarray(c['time_columns']).astype(str))
    return arrays

def calc(a,x):return scoring(x,a['center_mask'],a['reference_location'],a['reference_scale'],a['reference_count'])
def match_cached(vals,df,key,uid):
    if len(df)==0:return 0.
    z=0.
    for m in [BA,CS]:
        g=df[df.method==m];idx=g[key].to_numpy(int);d=np.abs(vals[m][idx]-g.score.to_numpy());req(len(d)>0 and np.isfinite(d).all() and d.max()<1e-12,'cached replay mismatch '+uid+' '+m);z=max(z,float(d.max()))
    return z

def preflight_worker(args):
    project,u,cases,ev,cl,og,clip,mask_hashes=args;records=[];maxerr=0.;bc=0;nc=0;nt=0;nv=0;cevs=0;ores=0
    for r in cases:
        uid=r['case_uid'];typ=r['case_type'];a=load_case(project,r);c,valid,_,_=calc(a,a['ndvi_clean']);o,vo,_,_=calc(a,a['ndvi_injected']);req(np.array_equal(valid,vo),'clean/injected validity');nt+=len(valid);nv+=valid.sum()
        mp=f.orig_mask_path(project/f.STAGE16,BA,u,uid);req(f.sha(mp)==mask_hashes[uid],'historical BA mask SHA '+uid)
        with np.load(mp,allow_pickle=False) as mm:
            req(np.array_equal(mm['reference_time_valid'],a['reference_valid']) and np.array_equal(mm['valid_mask'],a['valid_mask']) and np.array_equal(mm['center_mask'],a['center_mask']) and np.array_equal(mm['boundary_mask'],a['boundary_mask']),'historical BA validity/mask '+uid)
            for prefix,x0 in [('clean',a['ndvi_clean']),('injected',a['ndvi_injected'])]:
                left=h.compute_predictions(x0,a['valid_mask'],a['center_mask'],a['boundary_mask'],a['reference_location'],a['reference_scale'],a['reference_count'])
                req(np.array_equal(left['parcel_prediction_valid'],valid) and np.array_equal(left['parcel_prediction'],mm[prefix+'_parcel_prediction']) and np.array_equal(left['pixel_anomaly'],mm[prefix+'_pixel_anomaly']),'historical spatial/decision replay '+uid+' '+prefix)
        if typ=='clean_control':
            g=cl[cl.case_uid==uid];maxerr=max(maxerr,match_cached(c,g,'time_index',uid));nc+=len(g)//2
            for t in np.flatnonzero(valid):records.append(dict(unit=u,case_uid=uid,t=int(t),**{m:c[m][t] for m in METHODS}))
        elif typ=='core_level_shift':
            g=og[og.case_uid==uid];maxerr=max(maxerr,match_cached(o,g,'t_index',uid));ores+=len(g)//2
        elif typ=='boundary_only':
            for m in [BA,CS]:req(np.array_equal(c[m],o[m],equal_nan=True),'original boundary core invariance')
        if typ=='boundary_only':
            refdict=dict(reference_median=a['reference_location'],reference_sigma_raw=a['reference_scale'],reference_valid_count=a['reference_count'])
            historic_clean=historical_seven_scores(a['ndvi_clean'],a['center_mask'],refdict)
        for d in D:
            x,au=fixed(a['ndvi_clean'],a['intended'],d);g=clip[(clip.case_uid==uid)&(clip.delta==d)];req(len(g)==1 and int(g.clip_gate_fail.iloc[0])==au['clip_gate_fail'],'clip replay')
            if typ=='clean_control':continue
            s,v,_,_=calc(a,x);req(np.array_equal(v,valid),'fixed validity')
            if typ=='core_level_shift':
                g=ev[(ev.case_uid==uid)&(ev.delta==d)];maxerr=max(maxerr,match_cached(s,g,'t_index',uid));cevs+=len(g)//2
            else:
                for m in [BA,CS]:req(np.array_equal(c[m],s[m],equal_nan=True),'fixed boundary core invariance')
                historic_new=historical_seven_scores(x,a['center_mask'],refdict)
                for m in historic_clean:
                    req(np.array_equal(historic_clean[m],historic_new[m],equal_nan=True),'STEP05 seven-score boundary regression '+m);bc+=1
    return u,records,dict(unit=u,max_abs=maxerr,clean_matched=nc,fixed_matched=cevs,original_matched=ores,boundary_checks_new=bc,time_rows=nt,valid_rows=int(nv))

def counts_for(typ,a,v,sc,si,th):
    gt=a['parcel_time_gt'];event=a['injection_time_gt'];c=v&(sc>th);i=v&(si>th);p=gt&v;obs=int(p.sum());hit=int((p&i).sum());n=int(gt.sum());ed=event&v
    return dict(event_total=n,event_observed=obs,event_detected=hit,event_any_observed=int(hit>0) if obs else np.nan,event_majority_observed=int(hit>=int(np.ceil(obs/2))) if obs else np.nan,event_complete_observed=int(hit==obs) if obs else np.nan,event_any_end_to_end=int(hit>0) if n else np.nan,event_majority_end_to_end=int(hit>=2) if n else np.nan,event_complete_end_to_end=int(hit==3) if n else np.nan,background_valid=int(v.sum()) if typ=='clean_control' else 0,background_positive=int(c.sum()) if typ=='clean_control' else 0,boundary_event_observed=int(ed.sum()) if typ=='boundary_only' else 0,boundary_new_trigger=int((ed&~c&i).sum()) if typ=='boundary_only' else 0,boundary_new_trigger_all_times=int((v&~c&i).sum()) if typ=='boundary_only' else 0)

def formal_worker(args):
    project,u,cases,schedule,thresholds,split,clip,oldtime,out=args;out=Path(out);out.mkdir(exist_ok=False)
    rob=[];ab=[];diag=[];timeparts=[];abtime=[];nrow=0;nvalid=0;valid_original=0
    for r in cases:
        uid=r['case_uid'];typ=r['case_type'];a=load_case(project,r);x=a['ndvi_clean'];y=a['ndvi_injected'];c,v,inc,nc=calc(a,x);o,vo,ino,no=calc(a,y);valid_original+=int(v.sum());req(np.array_equal(v,vo),'valid original')
        for d in [0.,.15,.25]:
            z=y if d==0 else fixed(x,a['intended'],d)[0];s,vz,_,_=calc(a,z);req(np.array_equal(v,vz),'ablation validity')
            # Score vectors for all observed times, all cases; tracks applied downstream.
            t=np.arange(len(v));abtime.append(pd.DataFrame(dict(unit=u,case_uid=uid,case_type=typ,dose=d,t_index=t,valid=v,gt=a['parcel_time_gt'],injection_gt=a['injection_time_gt'],**{'clean_'+m:c[m] for m in METHODS},**{'injected_'+m:s[m] for m in METHODS})))
            for m in METHODS:
                for q in [.15,.20,.25]:ab.append(dict(unit=u,case_uid=uid,case_type=typ,dose=d,method=m,target=q,split=split.get(uid,''),**counts_for(typ,a,v,c[m],s[m],thresholds[(m,q)])))
        for _,r19 in schedule[schedule.case_uid==uid].iterrows():
            sid=str(r19.scenario_id);req(str(r19.clean_case_sha256)==r['clean_case_sha256'] and str(r19.reference_sha256)==r['reference_sha256'] and str(r19.injected_case_sha256)==r['injected_case_sha256'],'schedule source hash')
            p=h.regenerate_perturbation(a,r19);vm=p['perturbed_valid_mask'];cx=np.where(vm,x,np.nan);iy=np.where(vm,y,np.nan);sc,vc,ic,nn=calc(a,cx);si,vi,ii,ni=calc(a,iy);req(np.array_equal(vc,vi) and np.array_equal(vc,p['perturbed_evaluable']) and not np.any(vc&~v),'scenario validity drift')
            # Recompute the historic left response with the exact frozen formula; compare to archived Stage19 time records. No left output is rewritten.
            old=oldtime[(uid,sid)];req(len(old)==len(vc),'historic row count')
            for prefix,data in [('clean',x),('injected',y)]:
                left=h.compute_predictions(data,vm,a['center_mask'],a['boundary_mask'],a['reference_location'],a['reference_scale'],a['reference_count']);req(np.array_equal(left['parcel_prediction_valid'],vc),'left validity')
                for zone in ['center','boundary','all']:
                    for field in ['valid_count','anomaly_count']:
                        req(np.array_equal(left[f'{zone}_{field}'],old[f'{prefix}_{zone}_{field}'].to_numpy()),'historic left response mismatch '+uid+' '+sid+' '+prefix+' '+zone+' '+field)
                req(np.array_equal(left['parcel_prediction'],old[f'{prefix}_parcel_prediction'].to_numpy(bool)),'historic left decision mismatch')
            if typ=='boundary_only':
                for m in [BA,CS]:req(np.array_equal(sc[m],si[m],equal_nan=True),'robust core boundary drift '+uid+' '+sid)
            retained=vc&v;di=np.abs(ic[retained]-inc[retained]);rel=di/np.maximum(inc[retained],1e-6)
            diag.append(dict(unit=u,case_uid=uid,scenario=sid,missing_rate=float(r19.missing_date_rate),cloud_rate=float(r19.cloud_pixel_rate),n_valid=int(vc.sum()),n_single_core=int((vc&(nn==1)).sum()),n_intra_zero=int((vc&(ic==0)).sum()),n_nonfinite_intra=int((vc&~np.isfinite(ic)).sum()),intra_abs_median=float(np.median(di)) if len(di) else np.nan,intra_abs_p95=float(np.quantile(di,.95)) if len(di) else np.nan,intra_relative_p95=float(np.quantile(rel,.95)) if len(di) else np.nan))
            t=np.arange(len(vc));timeparts.append(pd.DataFrame(dict(unit=u,case_uid=uid,case_type=typ,scenario=sid,t_index=t,valid=vc,gt=a['parcel_time_gt'],injection_gt=a['injection_time_gt'],core_count=nn,intra_clean=ic,intra_injected=ii,intra_clean_unmasked=inc,clean_BA=sc[BA],injected_BA=si[BA],clean_CS=sc[CS],injected_CS=si[CS])))
            nrow+=len(vc);nvalid+=int(vc.sum())
            for m in [BA,CS]:
                for q in [.15,.20,.25]:rob.append(dict(unit=u,case_uid=uid,case_type=typ,scenario=sid,method=m,target=q,split=split.get(uid,''),**counts_for(typ,a,vc,sc[m],si[m],thresholds[(m,q)])))
    for name,data in [('robust_case',rob),('ablation_case',ab),('scale_diagnostics',diag)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    pd.concat(timeparts,ignore_index=True).to_csv(out/'robust_time.csv.gz',index=False,compression='gzip');pd.concat(abtime,ignore_index=True).to_csv(out/'ablation_time.csv.gz',index=False,compression='gzip')
    meta=dict(unit=u,case_scenarios=len(diag),time_rows=nrow,valid_rows=nvalid,original_valid=valid_original,left_response_replay='PASS');(out/'unit_audit.json').write_text(json.dumps(meta,indent=2));return meta

def aggregate(frame,keys):
    rows=[]
    for k,g in frame.groupby(keys,sort=False):
        p=g[g.case_type=='core_level_shift'];b=g[(g.case_type=='clean_control')&(g.split=='heldout_clean')];edge=g[g.case_type=='boundary_only'];s=lambda n,d:float(n/d) if d else np.nan
        row=dict(zip(keys,k if isinstance(k,tuple) else (k,)));row.update(positive_cases=len(p),event_total=int(p.event_total.sum()),event_observed=int(p.event_observed.sum()),event_detected=int(p.event_detected.sum()),event_time_observed=s(p.event_detected.sum(),p.event_observed.sum()),event_time_end_to_end=s(p.event_detected.sum(),p.event_total.sum()),background_valid=int(b.background_valid.sum()),background_positive=int(b.background_positive.sum()),actual_background_burden=s(b.background_positive.sum(),b.background_valid.sum()),boundary_new_trigger=int(edge.boundary_new_trigger.sum()),boundary_new_trigger_all_times=int(edge.boundary_new_trigger_all_times.sum()),boundary_event_observed=int(edge.boundary_event_observed.sum()))
        for c in ['event_any_observed','event_majority_observed','event_complete_observed','event_any_end_to_end','event_majority_end_to_end','event_complete_end_to_end']:row[c]=p[c].mean()
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);ap.add_argument('--step04',type=Path,required=True);ap.add_argument('--step05',type=Path,required=True);ap.add_argument('--stats',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=6);a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=False);project=a.base/f.PROJECT_REL
    req(json.loads((a.stats/'audit.json').read_text())['status']=='PASS','statistics not run');ev,cl,og,sp,clip,meta=read(a.step04,a.step05);idx,cases=f.read_frozen_case_index(project);req(f.sha(idx)==PIN,'absolute case index pin mismatch')
    # Full NPY index for historical path identity, not inferred alternative Stage4 tables.
    full=pd.DataFrame.from_records(np.load(idx,allow_pickle=False));by=full.set_index('case_uid');
    for r in cases:
        for k in ['clean_case_path','injected_case_path','reference_path']:r[k]=str(by.loc[r['case_uid'],k])
    broot=project/f.STAGE16/'ba_prpad_k2p0_tau0p4_bw1p5';bcase=broot/'ba_prpad_full_case_summary.npy';baud=json.loads((broot/'ba_prpad_full_run_audit.json').read_text());req(f.sha(bcase)==baud['output_hashes']['case_summary'],'Stage16 BA case summary pin');bm=pd.DataFrame.from_records(np.load(bcase,allow_pickle=False));req(len(bm)==576 and bm.case_uid.is_unique,'Stage16 BA case summary count');mask_hashes=bm.set_index('case_uid').prediction_mask_sha256.to_dict()
    units=sorted({f.unit_of(r) for r in cases});split=cl[['case_uid','split']].drop_duplicates().set_index('case_uid').split.to_dict();tasks=[(project,u,[r for r in cases if f.unit_of(r)==u],ev[ev.unit==u],cl[cl.unit==u],og[og.unit==u],clip[clip.unit==u],mask_hashes) for u in units]
    with ProcessPoolExecutor(max_workers=min(6,a.workers)) as pool: pf=list(pool.map(preflight_worker,tasks))
    pa=pd.DataFrame([x[2] for x in pf]);pa.to_csv(out/'preflight.csv',index=False);req(pa.time_rows.sum()==21333 and pa.valid_rows.sum()==20693 and pa.clean_matched.sum()==5947 and pa.fixed_matched.sum()==2880 and pa.original_matched.sum()==576 and pa.boundary_checks_new.sum()==6720 and pa.max_abs.max()<1e-12,'preflight counts/replay');print('STEP06_PREFLIGHT_PASS',pa.to_dict('records'),flush=True)
    # 6720 is the STEP05 historical 7-method invariance count, verified by hash above; new run rechecks all seven historical formulas for regression only, never selects a formula.
    ct=pd.DataFrame([r for x in pf for r in x[1]]);ct['split']=ct.case_uid.map(split);req(ct.case_uid.nunique()==192,'calibration cases');req(len(ct)==5947,'clean validity rows');th={};tr=[]
    for m in METHODS:
        cal=ct[ct.split=='calibration'][m].to_numpy();bg=ct[ct.split=='heldout_clean'][m].to_numpy();req(len(cal)==3137 and len(bg)==2810,'cal split rows')
        for q in [.15,.20,.25]:
            t=float(np.quantile(cal,1-q,method='higher'));th[m,q]=t;tr.append(dict(method=m,target=q,threshold=t,calibration_burden=float(np.mean(cal>t)),heldout_burden=float(np.mean(bg>t))))
    ts=pd.DataFrame(tr);known=pd.read_csv(a.stats/'thresholds.csv');j=ts.merge(known,on=['method','target'],suffixes=('_new','_old'));req(len(j)==6 and np.allclose(j.threshold_new,j.threshold_old,atol=1e-12,rtol=0),'calibration threshold replay');ts.to_csv(out/'thresholds.csv',index=False)
    root=project/'output_npy_v1/19_missing_cloud_robustness_v1';design=root/'design_freeze_v1';da=json.loads((design/'robustness_design_freeze_audit.json').read_text());req(da['status']=='passed' and da['input_hashes']['case_index']==PIN,'Stage19 design audit');reg=design/'robustness_scenario_registry.npy';sch=design/'robustness_case_scenario_schedule.npy';req(f.sha(reg)==da['output_hashes']['scenario_registry'] and f.sha(sch)==da['output_hashes']['case_scenario_schedule'],'Stage19 design hash');schedule=pd.DataFrame.from_records(np.load(sch,allow_pickle=False));registry=pd.DataFrame.from_records(np.load(reg,allow_pickle=False));req(len(registry)==22 and len(schedule)==12672 and not schedule.duplicated(['case_uid','scenario_id']).any() and set(schedule.case_uid)==set(by.index) and set(schedule.scenario_id)==set(registry.scenario_id),'Stage19 schedule identities');req((schedule.groupby('case_uid').size()==22).all(),'schedule case counts');req(f.sha(project/'19b_run_missing_cloud_robustness_benchmark.py')==h.HISTORICAL_SHA256,'Stage19 source pin mismatch')
    historical=root/'run_v1';oldp=historical/'robustness_full_time_predictions.npy';oldm=json.loads((historical/'robustness_run_manifest.json').read_text());req(f.sha(oldp)==oldm['output_hashes']['combined_time'],'historic Stage19 time hash');arr=np.load(oldp,allow_pickle=False,mmap_mode='r');cols=['case_uid','scenario_id','t_index_zero_based','experiment_id']+[f'{p}_{z}_{k}' for p in ['clean','injected'] for z in ['center','boundary','all'] for k in ['valid_count','anomaly_count']]+['clean_parcel_prediction','injected_parcel_prediction'];old=pd.DataFrame({c:arr[c] for c in cols});req(len(old)==469326 and not old.duplicated(['case_uid','scenario_id','t_index_zero_based']).any(),'historic Stage19 time count')
    tasks=[]
    for u in units:
        o=old[old.experiment_id==u];groups={k:g.sort_values('t_index_zero_based') for k,g in o.groupby(['case_uid','scenario_id'],sort=False)};rs=[r for r in cases if f.unit_of(r)==u];ss=schedule[schedule.case_uid.isin([r['case_uid'] for r in rs])];tasks.append((project,u,rs,ss,th,split,clip,groups,out/u))
    with ProcessPoolExecutor(max_workers=min(6,a.workers)) as pool:
        audits=[]
        for m in pool.map(formal_worker,tasks):audits.append(m);print('STEP06_UNIT_PASS',m,flush=True)
    req(sum(m['case_scenarios'] for m in audits)==12672 and sum(m['time_rows'] for m in audits)==469326,'Stage19 final counts')
    rb=pd.concat([pd.read_csv(out/u/'robust_case.csv') for u in units]);ab=pd.concat([pd.read_csv(out/u/'ablation_case.csv') for u in units]);req(len(rb)==12672*2*3 and len(ab)==576*3*4*3,'result row counts');req(rb.boundary_new_trigger_all_times.sum()==0,'new boundary triggers for core')
    aggregate(rb,['scenario','method','target']).to_csv(out/'stage19_summary.csv',index=False);aggregate(rb,['unit','scenario','method','target']).to_csv(out/'stage19_unit_summary.csv',index=False)
    # Three clipping tracks; original MAD subset evaluated on the common retained sample as well.
    drops={d:set(clip[(clip.delta==d)&(clip.clip_gate_fail==1)].case_uid) for d in D};common=set().union(*drops.values());frames=[]
    for track in ['all_cases_descriptive','per_dose_clip_gate','common_5deltas_clip_gate']:
        g=ab.copy();g=g[~g.case_uid.isin(common)] if track.startswith('common') else g[~((g.dose==.15)&g.case_uid.isin(drops[.15]))&~((g.dose==.25)&g.case_uid.isin(drops[.25]))] if track.startswith('per') else g
        r=aggregate(g,['dose','method','target']);r['track']=track;frames.append(r)
    pd.concat(frames).to_csv(out/'stage18_supplement_summary.csv',index=False)
    # Separate descriptive pAUC: frozen calibration grid, never tune on positive cases.
    at=pd.concat([pd.read_csv(out/u/'ablation_time.csv.gz') for u in units],ignore_index=True);pauc=[]
    for m in METHODS:
        cal=ct[ct.split=='calibration'][m].to_numpy();bg=ct[ct.split=='heldout_clean'][m].to_numpy();tt=np.quantile(cal,1-Q,method='higher');bur=(bg[:,None]>tt).mean(0)
        for d in [0.,.15,.25]:
            p=at[(at.dose==d)&at.gt&at.valid]
            for track in ['all_cases_descriptive','per_dose_clip_gate','common_5deltas_clip_gate']:
                z=p[~p.case_uid.isin(common)] if track.startswith('common') else p[~p.case_uid.isin(drops[d])] if track.startswith('per') and d else p
                y=(z['injected_'+m].to_numpy()[:,None]>tt).mean(0);pauc.append(dict(method=m,dose=d,track=track,positive_times=len(z),normalized_pauc_0_30=float(area(bur,y))))
    pd.DataFrame(pauc).to_csv(out/'stage18_pauc_descriptive.csv',index=False)
    sd=pd.concat([pd.read_csv(out/u/'scale_diagnostics.csv') for u in units],ignore_index=True);sd.groupby(['scenario','missing_rate','cloud_rate']).agg(case_count=('case_uid','size'),valid_times=('n_valid','sum'),single_core_times=('n_single_core','sum'),zero_intra_times=('n_intra_zero','sum'),nonfinite_intra_times=('n_nonfinite_intra','sum'),median_case_abs_drift=('intra_abs_median','median'),median_case_p95_abs_drift=('intra_abs_p95','median')).reset_index().to_csv(out/'stage19_scale_summary.csv',index=False)
    (out/'audit.json').write_text(json.dumps(dict(status='PASS',case_index_sha256=PIN,original_invalid_times=640,source_step05_boundary_checks=6720,new_core_checks=6720,stage19_case_scenarios=12672,stage19_time_rows=469326,units=audits,table1_scope='Frozen spatial response diagnosis only; old Parcel/PPD remain historical, not CS.',limits=['Same known 576 cases; not independent confirmation.','Stage19 original MAD only; synthetic occlusion not cloud radiometry.','All-pixel vote variants use core-based combined scale, boundary weight 1.5 and independently calibrated thresholds; historical A0-A5 unchanged.','Single valid core pixel retained, MAD=0, counts logged.','Thresholds frozen on unobscured calibration controls, never recalibrated under perturbation.']),indent=2));print('STEP06_FORMAL_PASS',out,flush=True)
if __name__=='__main__':main()
