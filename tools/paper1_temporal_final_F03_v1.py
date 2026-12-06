#!/usr/bin/env python3
"""F03: frozen DEV cases, exact-date references, chronological events, original Stage19 masks.
Read-only inputs. No model selection, no new scenarios, no calibration under degradation.
"""
import argparse, hashlib, importlib.util, json, warnings, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
PINS = {'A': {'status.json': '0815ce76414a2dc66bd3b5b785d4dff1a30e16b75c9ed33c2f79739fb901b910', 'target_reference_comparison.csv.gz': 'e8f1f39a793fb8e2206b5c00c3beebf03f7ae6031de9aff6e817e896e0f94201', 'source_date_mapping.csv.gz': '004d4120ae810f2ed152d66abbe68438072d9e9a1f53ad6ecfb83ef33fe06478'}, 'B': {'status.json': 'c956dafbb3ec3a567aa39f83f133287d1e293a9a3efee1013a98c779deeee330', 'clean_scores.csv.gz': '403a80c01278362e562bb57c5a6d2bc541a01fba99f3644dda21db76c27a8134'}, 'C': {'status.json': 'e66c8222dea55654f612174b6e3d445a43b4937fc3c0feafafbd3ae084092e21', 'chronological_windows.csv': '7de2a646c0ccb5b5e0ac1da7c055bac3130bed4b6370d3d0214c1730559028d4', 'new_clipping.csv': '8f15e6ff8d74d3ed2b8e3168ace42721e2da9b49b5f414d2ab09fe3acad875a7'}, 'F': {'status.json': '1f3eaef11eb8f75252f6058271f0964df38ca34770a9017dfa18e0ebf8ccd298', 'six_method_clean_scores.csv.gz': '295d1ce9f44e2b3f7951d641ab01a75cc7d9c1765fc76070331b14292d3dc5af', 'six_method_event_scores.csv.gz': '6b05d8afd83b4be48b91173b781024bacdc2e6533ef62258084d67675efce5b7', 'threshold_grid.csv': '36be995d1b43c24af2417cde8354336330460748225c7f050a294c6e5db6b5c3', 'five_dose_mean.csv': '693df7e1c81707f4666b9fc1be1e4aa82ee2621700c41f3e33cb64936913d169', 'six_method_pauc.csv': '5211f48eb77a4d9b73468dbd382d046c5bd5cac802e0c00bb425adbe3b9c1c40', 'input_sha256.csv': '3ceaf3fd5c440addc65b5781f654c18f6f3ee7b90ce16417e9338d2a3c72b10f', 'support.csv': '21925afc3ffbb0c5f050a11c165c1b490ba355489eacdf8543cfe6f7878d0050'}}
U=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
M=['BA-PRPAD','BA-PRPAD-CS','BA-all-vote','CS-all-vote']; D=[.15,.25]; Q=np.arange(101)/100
PIN='033c7f3852c8026777d2b1a93facd0cb402b89393d8e793a6eb5aa8146c86fef'
def req(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def read(p):return pd.read_csv(p,float_precision='round_trip')
def js(p):return json.loads(Path(p).read_text())
def module(p,name):
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def intra(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);return 1.4826*np.nanmedian(abs(x-np.nanmedian(x,axis=0)),axis=0)
def score(x,ce,loc,sig,ns,oldvalid,b,allvote=True):
    a=b.vote(x[ce],loc,sig,ns);a[~oldvalid]=np.nan
    if not allvote:return a
    v=np.isfinite(a).all(1);s=intra(x[ce]);w=np.where(ce,1.,1.5)[:,None];ans=[]
    for scale in (sig,np.hypot(sig,s)):
        z=np.full(x.shape,np.nan);np.divide(abs(x-loc),w*scale,out=z,where=np.isfinite(x)&v[None,:]);z=z.astype(np.float32).astype(float);o=np.full(len(v),np.nan)
        for t in np.flatnonzero(v):
            q=z[:,t];q=q[np.isfinite(q)];k=len(q)-int(np.ceil(.4*len(q)-1e-12));o[t]=np.partition(q,k)[k]
        ans.append(o)
    a=np.column_stack([a,*ans]);req(np.array_equal(np.isfinite(a),np.repeat(v[:,None],4,axis=1)),'vote validity');return a

def selftest():
    import types
    def vote(x,l,s,n):
        v=np.isfinite(x).any(0)&(n>=10)&(s>0);o=np.full((len(l),2),np.nan)
        for j,z in enumerate((s,np.hypot(s,intra(x)))):
            for k in np.flatnonzero(v):
                a=np.sort((abs(x[:,k]-l[k])/z[k]).astype(np.float32));a=a[np.isfinite(a)];o[k,j]=a[len(a)-int(np.ceil(.4*len(a)-1e-12))]
        return o
    x=np.array([[.1,.2],[.3,.4],[.5,.6],[.9,.9]]);ce=np.array([1,1,1,0],bool);b=types.SimpleNamespace(vote=vote);a=score(x,ce,np.zeros(2),np.ones(2),np.full(2,10),np.array([1,0],bool),b);y=x.copy();y[~ce]-=.2;c=score(y,ce,np.zeros(2),np.ones(2),np.full(2,10),np.array([1,0],bool),b);req(np.array_equal(a[:,:2],c[:,:2],equal_nan=True) and np.isnan(a[1]).all(),'selftest');print('SELFTEST_PASS')

def run(a):
    base=a.base.resolve();out=a.out.resolve();A=a.stagea.resolve();B=a.stageb.resolve();C=a.stagec.resolve();F=a.f02.resolve();req(out.parent==base and out.name.startswith('PAPER1_TEMPORAL_FINAL_F03_') and out.is_dir() and all(p.name in ('audit.log','audit.pid') for p in out.iterdir()),'unsafe output')
    inputs={}
    def pin(p,h=None):
        p=Path(p);key=str(p)
        if key not in inputs:inputs[key]=sha(p)
        req(h is None or inputs[key]==h,'SHA mismatch '+key);return p
    for k,folder,st in [('A',A,'STAGE_A_COMPLETE'),('B',B,'STAGE_B_COMPLETE'),('C',C,'STAGE_C_COMPLETE'),('F',F,'F02_COMPLETE')]:
        for n,h in PINS[k].items():pin(folder/n,h)
        req(js(folder/'status.json')['status']==st,'incomplete '+k)
    manifest=read(F/'input_sha256.csv');req(manifest.path.is_unique,'duplicate F02 manifest');mp=dict(zip(manifest.path,manifest.sha256))
    def oldpin(p):
        req(str(p) in mp,'missing F02 pin '+str(p));return pin(p,mp[str(p)])
    b=module(pin(base/'tools/paper1_temporal_stageB_FIX02_resume.py','9eda337a12887af9e0f2920984c30d1d98b42d94763b1d1270e19bf72887d571'),'f03_b')
    h=module(pin(base/'tools/STEP06_dual_branch_final_v1/stage19_frozen_ops.py','fdd21e5cd444cb2a8196f5bfa66370097dbf1a9a014ed6a9a12549ffa6500bc8'),'f03_ops')
    pin(base/'tools/STEP06_dual_branch_final_v1/dual06.py','f574a7c8aa15bf771eb2f854eb86d9e76a344975f4edc941bd1ed7e5b56bba2b')
    project=base/'baidu_download/BA_PRPAD_repro_final_v1';root=project/'output_npy_v1';stage15=root/'12_semisynthetic_benchmark_v1/generated_cases_v1';idx=pd.DataFrame.from_records(np.load(pin(stage15/'full_generated_case_index.npy',PIN),allow_pickle=False)).set_index('case_uid');req(len(idx)==576 and idx.index.is_unique,'case index')
    plan=read(oldpin(stage15/'full_generated_case_index.csv')).set_index('case_uid');req(set(plan.index)==set(idx.index),'CSV identities')
    design=root/'19_missing_cloud_robustness_v1/design_freeze_v1';da=js(pin(design/'robustness_design_freeze_audit.json'));req(da['status']=='passed' and da['input_hashes']['case_index']==PIN,'design audit');reg=pd.DataFrame.from_records(np.load(pin(design/'robustness_scenario_registry.npy',da['output_hashes']['scenario_registry']),allow_pickle=False));sch=pd.DataFrame.from_records(np.load(pin(design/'robustness_case_scenario_schedule.npy',da['output_hashes']['case_scenario_schedule']),allow_pickle=False));pin(project/'19b_run_missing_cloud_robustness_benchmark.py',h.HISTORICAL_SHA256)
    req(len(reg)==22 and reg.scenario_id.is_unique and len(sch)==12672 and not sch.duplicated(['case_uid','scenario_id']).any() and set(sch.case_uid)==set(idx.index) and set(sch.scenario_id)==set(reg.scenario_id) and (sch.groupby('case_uid').size()==22).all(),'schedule identities')
    reg.to_csv(out/'scenario_registry.csv',index=False)
    f=read(A/'target_reference_comparison.csv.gz');dev=f[f.cohort=='DEV'];hold=f[f.cohort=='HOLD'].drop_duplicates('case_uid');holdids={(r.unit.split('_')[1],int(r.parcel_id)) for r in hold.itertuples()};req(len(holdids)==576 and set(dev.case_uid)==set(idx.index) and len(dev)==21333,'A membership');dates=read(A/'source_date_mapping.csv.gz');wins=read(C/'chronological_windows.csv').set_index('case_uid');cc=read(C/'new_clipping.csv');cc['delta']=cc.delta.round(8);ci=cc.set_index(['case_uid','delta']);req(ci.index.is_unique,'clip keys')
    fc=read(F/'six_method_clean_scores.csv.gz');fc=fc[fc.cohort=='DEV'];fe=read(F/'six_method_event_scores.csv.gz');fe=fe[fe.cohort=='DEV'].copy();fe['delta']=fe.delta.round(8);fi=fc.set_index(['case_uid','raw_index']);ei=fe.set_index(['case_uid','delta','raw_index']);req(fi.index.is_unique and ei.index.is_unique,'F02 keys')
    bc=read(B/'clean_scores.csv.gz');bc=bc[np.isfinite(bc[b.G]).all(1)];s5=base/'supplement_P0_P1/STEP05_PATHA_20261129_160229_43278/results/STEP05_new_clean_scores.csv';dc=b.normal_scores(read(oldpin(s5)));dc=dc[dc.method=='BA'];ks=['case_uid','raw_index'];key=bc.merge(dc[ks+['split']],on=ks,validate='one_to_one').merge(fc[ks+['common_valid']],on=ks,validate='one_to_one');key=key[key.common_valid];cal=key[key.split=='calibration'];bg=key[key.split=='heldout_clean'];req(len(cal)==3051 and len(bg)==2647 and cal.case_uid.nunique()==96 and bg.case_uid.nunique()==96,'F02 support')
    grid=read(F/'threshold_grid.csv');th=np.array([grid[grid.method==m].sort_values('q').threshold.to_numpy(float) for m in M[:2]]);req(th.shape==(2,101),'grid');tq=[15,20,25]
    sys.path.insert(0,str(project));pin(project/'npy_table_io.py',mp[str(project/'npy_table_io.py')]);from npy_table_io import read_table
    cleanrows=[];eventrows=[];edge=[];rob=[];diag=[];checks=[];inval=0
    for u in U:
        print('UNIT_START',u,flush=True);med=read_table(oldpin(root/u/'04_parcel_timeseries/parcel_center_timeseries_median.npy'));med['file']=med.file.map(lambda s:str(s).replace('\\','/').split('/')[-1]);med['file']=med.file.map(lambda s:s if s.endswith('.nc') else s+'.nc');cols=sorted([c for c in med if re.fullmatch(r't\d+',str(c))],key=lambda c:int(c[1:]));X=med[cols].to_numpy(float);X[~np.isfinite(X)]=np.nan;dm={r.file:r.dates.split('|') for r in dates[dates.unit==u].itertuples()};days=sorted({s[:10] for seq in dm.values() for s in seq});dix={d:i for i,d in enumerate(days)};Y=np.full((len(med),len(days)),np.nan);maps={}
        for file,ix in med.groupby('file').indices.items():
            ds=[s[:10] for s in dm[file]];req(len(ds)==len(set(ds)),'duplicate day');ii=np.array([dix[s] for s in ds]);Y[np.ix_(ix,ii)]=X[np.ix_(ix,np.arange(len(ii)))];maps[file]=ii
        allow=np.array([(u.split('_')[1],int(p)) not in holdids for p in med.parcel_id]);crops=med.crop_label.to_numpy(int);lookup={(r.file,int(r.parcel_id)):i for i,r in enumerate(med.itertuples())};req(len(lookup)==len(med),'duplicate Stage4 keys')
        for num,(uid,t) in enumerate(dev[dev.unit==u].groupby('case_uid'),1):
            t=t.sort_values('raw_index');r=t.iloc[0];row=idx.loc[uid];typ=r.case_type;n=len(t);req(n==int(row.time_count) and t.raw_index.tolist()==list(range(n)) and typ==row.case_type,'case metadata');tok=hashlib.sha256(uid.encode()).hexdigest()[:24];ur=stage15/'unit_runs'/u
            paths=[ur/'clean_cases'/f'clean_{tok}.npz',ur/'injected_cases'/f'injected_{tok}.npz',ur/'clean_reference_cache'/f'reference_{tok}.npz']
            for p,k in zip(paths,('clean_case_sha256','injected_case_sha256','reference_sha256')):pin(p,str(row[k]));req(str(plan.loc[uid,k])==str(row[k]),'index hash conflict')
            with np.load(paths[0],allow_pickle=False) as c,np.load(paths[1],allow_pickle=False) as j,np.load(paths[2],allow_pickle=False) as rr:
                req(all(str(z['case_uid'].item())==uid for z in (c,j,rr)),'NPZ identity');x=np.asarray(c['ndvi_clean'],float);ce=np.asarray(c['center_mask'],bool);ed=np.asarray(c['boundary_mask'],bool);vm=np.asarray(c['valid_mask'],bool);loc0=np.asarray(rr['reference_median'],float);sig0=np.asarray(rr['reference_sigma_raw'],float);ns0=np.asarray(rr['reference_valid_count'],int);rv=np.isfinite(loc0)&np.isfinite(sig0)&(sig0>0)&(ns0>=10);req(x.ndim==2 and x.shape[1]==n and (ce|ed).all() and not (ce&ed).any() and np.array_equal(vm,np.isfinite(x)),'historical arrays');req(list(c['time_columns'].astype(str))==[f't{k+1}' for k in range(n)] and np.array_equal(c['time_columns'],j['time_columns']) and np.array_equal(c['time_columns'],rr['time_columns']),'time identity');req(all(np.array_equal(j[k],v,equal_nan=True) for k,v in [('reference_median',loc0),('reference_sigma_raw',sig0),('reference_valid_count',ns0)]),'historic reference arrays')
            oldvalid=t.T0_valid.to_numpy(bool);req(np.array_equal(oldvalid,rv&vm[ce].any(0)),'historical invalid mask drift '+uid);inval+=int((~oldvalid).sum());i=lookup[r.file,int(r.parcel_id)];mask=allow&(crops==int(r.crop_label));mask[i]=False;ns,loc,sig=b.stats(Y[mask][:,maps[r.file]]);x=x.astype(np.float32).astype(float);a0=score(x,ce,loc,sig,ns,oldvalid,b);meta=dict(unit=u,case_uid=uid,case_type=typ);refs=dict(valid_mask=vm,center_mask=ce,boundary_mask=ed,reference_valid=rv)
            ix=fc.loc[fc.case_uid==uid,'raw_index'].to_numpy(int);req(np.array_equal(a0[ix,:2],fi.loc[[(uid,int(k)) for k in ix],M[:2]].to_numpy(float),equal_nan=True),'F02 clean replay '+uid) if len(ix) else None
            checks.append(dict(**meta,clean_values=2*len(ix),event_values=0))
            for k in ix:cleanrows.append(dict(**meta,raw_index=int(k),**dict(zip(M,a0[k]))))
            inj={};nw=np.array([],int)
            if typ!='clean_control':
                w=wins.loc[uid];nw=np.array([int(k) for k in w.new_indices.split('|')]);req(bool(w.available) and len(nw)==3 and '|'.join(t.calendar_date.to_numpy()[nw])==w.new_dates,'window');zone=ce if typ=='core_level_shift' else ed
                for d in D:
                    mk=np.zeros(x.shape,bool);mk[np.ix_(zone,nw)]=True;mk&=np.isfinite(x);z,cl=b.fixed(x,mk,d);req(all(abs(float(v)-float(ci.loc[uid,d][k]))<=1e-10 for k,v in cl.items()),'clip replay '+uid);s=score(z,ce,loc,sig,ns,oldvalid,b);req(np.array_equal(s[nw,:2],ei.loc[[(uid,d,int(k)) for k in nw],M[:2]].to_numpy(float),equal_nan=True),'F02 event replay '+uid);checks[-1]['event_values']+=6;inj[d]=z
                    if typ=='boundary_only':req(np.array_equal(s[:,:2],a0[:,:2],equal_nan=True),'core boundary invariance '+uid)
                    for k in nw:eventrows.append(dict(**meta,delta=d,raw_index=int(k),**dict(zip(M,s[k])),**{'clean_'+m:v for m,v in zip(M,a0[k])}))
            # Use exactly the historical physical raw indices and pixel order, not the chronological ranks.
            bgi=bg.loc[bg.case_uid==uid,'raw_index'].to_numpy(int);in0=intra(x[ce]);valid0=np.isfinite(a0[:,0]);
            for _,sr in sch[sch.case_uid==uid].iterrows():
                for k in ('clean_case_sha256','reference_sha256','injected_case_sha256'):req(str(sr[k])==str(row[k]),'schedule hash '+uid)
                p=h.regenerate_perturbation(refs,sr);vv=p['perturbed_valid_mask'];cx=np.where(vv,x,np.nan);s0=score(cx,ce,loc,sig,ns,oldvalid,b,False);valid=np.isfinite(s0[:,0]);req(not (valid&~valid0).any(),'perturbation resurrects support');inc=intra(cx[ce]);cn=np.isfinite(cx[ce]).sum(0);dr=abs(inc[valid]-in0[valid]);diag.append(dict(**meta,scenario=str(sr.scenario_id),missing_rate=float(sr.missing_date_rate),cloud_rate=float(sr.cloud_pixel_rate),signature=p['signature'],dropped_dates=len(p['dropped_dates']),valid_times=int(valid.sum()),single_core_times=int((valid&(cn==1)).sum()),zero_intra_times=int((valid&(inc==0)).sum()),nonfinite_intra_times=int((valid&~np.isfinite(inc)).sum()),intra_abs_median=float(np.median(dr)) if len(dr) else np.nan,intra_abs_p95=float(np.quantile(dr,.95)) if len(dr) else np.nan))
                for d in D:
                    if typ=='clean_control':s1=s0
                    else:
                        zz=np.where(vv,inj[d],np.nan);s1=score(zz,ce,loc,sig,ns,oldvalid,b,False)
                        if typ=='boundary_only':req(np.array_equal(s0,s1,equal_nan=True),'degraded boundary core drift '+uid)
                    req(np.array_equal(np.isfinite(s0),np.isfinite(s1)),'injection validity')
                    for m in range(2):
                        for q in tq:
                            pred0=s0[:,m]>th[m,q];pred1=s1[:,m]>th[m,q];obs=int(valid[nw].sum()) if typ=='core_level_shift' else 0;hit=int(pred1[nw].sum()) if typ=='core_level_shift' else 0;planned=3 if typ=='core_level_shift' else 0
                            rob.append(dict(**meta,scenario=str(sr.scenario_id),delta=d,method=M[m],target=q/100,event_total=planned,event_observed=obs,event_detected=hit,event_majority_observed=float(hit>=(obs+1)//2) if obs else np.nan,event_complete_observed=float(hit==obs) if obs else np.nan,event_majority_end_to_end=float(hit>=2) if planned else np.nan,event_complete_end_to_end=float(hit==3) if planned else np.nan,background_planned=len(bgi),background_valid=int(valid[bgi].sum()),background_positive=int(pred0[bgi].sum()),boundary_new_trigger=int((~pred0&pred1).sum()) if typ=='boundary_only' else 0))
            if num%24==0:print('CASE_PROGRESS',u,num,96,flush=True)
        print('UNIT_DONE',u,flush=True)
    req(inval==640 and len(diag)==12672 and len(rob)==12672*2*2*3,'final counts');cl=pd.DataFrame(cleanrows);ev=pd.DataFrame(eventrows);rb=pd.DataFrame(rob);dg=pd.DataFrame(diag);ck=pd.DataFrame(checks);req(len(ev)==384*2*3 and rb.boundary_new_trigger.sum()==0 and dg.nonfinite_intra_times.sum()==0,'final event / invariance')
    cl.to_csv(out/'ablation_clean_scores.csv.gz',index=False);ev.to_csv(out/'ablation_event_scores.csv.gz',index=False);rb.to_csv(out/'robust_case.csv.gz',index=False);dg.to_csv(out/'scale_diagnostics.csv.gz',index=False);ck.to_csv(out/'F02_replay.csv',index=False)
    ca=cl.merge(cal[ks],on=ks,validate='one_to_one');bg2=cl.merge(bg[ks],on=ks,validate='one_to_one');req(len(ca)==3051 and len(bg2)==2647 and np.isfinite(ca[M]).all().all() and np.isfinite(bg2[M]).all().all(),'ablation support');tt=np.array([b.thresholds(ca[m]) for m in M]);req(np.array_equal(tt[:2],th),'F02 threshold replay');pd.DataFrame([dict(method=m,q=q,threshold=v) for m,t in zip(M,tt) for q,v in zip(Q,t)]).to_csv(out/'threshold_grid.csv',index=False)
    badall=set(cc.loc[cc.clip_gate_fail==1,'case_uid']);res=[];ops=[];rr=[]
    for track in ('all_cases','new_per_dose','new_common_five'):
        for d in D:
            bad=set() if track=='all_cases' else set(cc.loc[(cc.delta==d)&(cc.clip_gate_fail==1),'case_uid']) if track=='new_per_dose' else badall
            pos=ev[(ev.delta==d)&(ev.case_type=='core_level_shift')&~ev.case_uid.isin(bad)];edges=ev[(ev.delta==d)&(ev.case_type=='boundary_only')&~ev.case_uid.isin(bad)]
            for m,t in zip(M,tt):
                x=(bg2[m].to_numpy()[:,None]>t).mean(0);y=(pos[m].to_numpy()[:,None]>t).mean(0);v=b.area(x,y);res.append(dict(track=track,delta=d,method=m,pauc=v,cases=pos.case_uid.nunique(),planned=len(pos),finite=int(np.isfinite(pos[m]).sum())))
                for q in tq:ops.append(dict(track=track,delta=d,method=m,target=q/100,actual_burden=x[q],event_time_end_to_end=y[q],boundary_new_trigger=int(((edges['clean_'+m]<=t[q])&(edges[m]>t[q])).sum())))
            sub=rb[(rb.delta==d)&((rb.case_type=='clean_control')|~rb.case_uid.isin(bad))]
            for (sid,m,q),g in sub.groupby(['scenario','method','target']):
                p=g[g.case_type=='core_level_shift'];div=lambda x,y:float(x/y) if y else np.nan;rr.append(dict(track=track,delta=d,scenario=sid,method=m,target=q,positive_cases=len(p),event_total=int(p.event_total.sum()),event_observed=int(p.event_observed.sum()),event_detected=int(p.event_detected.sum()),event_time_observed=div(p.event_detected.sum(),p.event_observed.sum()),event_time_end_to_end=div(p.event_detected.sum(),p.event_total.sum()),event_majority_end_to_end=p.event_majority_end_to_end.mean(),event_complete_end_to_end=p.event_complete_end_to_end.mean(),event_majority_observed=p.event_majority_observed.mean(),event_complete_observed=p.event_complete_observed.mean(),background_valid=int(g.background_valid.sum()),background_planned=int(g.background_planned.sum()),actual_background_burden=div(g.background_positive.sum(),g.background_valid.sum()),boundary_new_trigger=int(g.boundary_new_trigger.sum())))
    rs=pd.DataFrame(res);old=read(F/'six_method_pauc.csv');old=old[(old.cohort=='DEV')&(old.unit=='ALL')&old.delta.isin(D)&old.method.isin(M[:2])];z=rs[rs.method.isin(M[:2])].merge(old,on=['track','delta','method'],suffixes=('_new','_old'));req(len(z)==12 and np.allclose(z.pauc_new,z.pauc_old,atol=1e-12,rtol=0),'F02 pAUC replay');z.to_csv(out/'F02_pauc_replay.csv',index=False);rs.to_csv(out/'ablation_pauc.csv',index=False);pd.DataFrame(ops).to_csv(out/'ablation_operating_points.csv',index=False);pd.DataFrame(rr).to_csv(out/'robust_summary.csv',index=False);dg.groupby('scenario').agg(cases=('case_uid','size'),valid_times=('valid_times','sum'),single_core_times=('single_core_times','sum'),zero_intra_times=('zero_intra_times','sum'),median_abs_drift=('intra_abs_median','median'),median_p95_drift=('intra_abs_p95','median')).reset_index().to_csv(out/'scale_summary.csv',index=False)
    pd.DataFrame([dict(path=p,sha256=s) for p,s in inputs.items()]).to_csv(out/'input_sha256.csv',index=False)
    (out/'status.json').write_text(json.dumps(dict(status='F03_COMPLETE',cases=576,scenarios=22,case_scenarios=len(dg),case_scenario_doses=len(dg)*2,old_invalid=inval,robust_rows=len(rb),F02_replay_values=int(ck.clean_values.sum()+ck.event_values.sum()),limits=['DEV exploratory only; fixed .15/.25 doses, F02 fixed 96 calibration controls and background support.','F03-A reuse F02. No calibration under degradation.','Stage19 masks regenerated with historical eligibility and exact signature; no new random masks. Stage19 design audit internal hashes checked, not an independently pinned design audit.','Occlusion proxy, not actual cloud contamination. Fixed calibration targets are not equal realized background burdens.','No independent external damage labels. F03 descriptive ablation/robustness; final inference and figures are separate.']),indent=2));print('F03_COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selftest',action='store_true');
    for k in ('base','stagea','stageb','stagec','f02','out'):p.add_argument('--'+k,type=Path)
    a=p.parse_args();selftest() if a.selftest else run(a)
