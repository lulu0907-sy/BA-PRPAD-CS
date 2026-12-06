#!/usr/bin/env python3
"""Stage C FIX01: source provenance correction, chronological 3-observation perturbation, T2 only. Read-only inputs.
Requires exact Stage B FIX02 helper in same tools directory. No tuning or refits.
"""
import argparse, hashlib, json, re, sys, warnings, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

BPINS={
 'status.json':'c956dafbb3ec3a567aa39f83f133287d1e293a9a3efee1013a98c779deeee330',
 'input_sha256.csv':'34e976f9f3048bba10c05b963222d10915f7d7f65b397d1e523019d8464e0c51',
 'clean_scores.csv.gz':'403a80c01278362e562bb57c5a6d2bc541a01fba99f3644dda21db76c27a8134',
 'event_scores.csv.gz':'20e716115e28d439e9695eedbe38f48a806af3e1781a76e5cddcdf26c0eb63c3',
 'clipping_replay.csv':'aa94ea9a8d3bd5a682f84ee975f789f8902504aed70d7b8d1cec4506328c283c',
 'strict_threshold_grid.csv':'ffbd26475cca15ac8837440042695ad4d800e03444304d3b9aee52faa4cb7313',
 'paired_pauc.csv':'569afba5a52a17f7a91a76283f96a0e3a7b71671aa73c39016fa40a6049a44e3'}
HELPER_SHA='9eda337a12887af9e0f2920984c30d1d98b42d94763b1d1270e19bf72887d571'
C=['T2_BA','T2_CS']; FOUR=['old_BA','old_CS','new_BA','new_CS']; SEED=70729

def req(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def read(p):return pd.read_csv(p,float_precision='round_trip')
def select_window(order,finite,stage,uid):
    """Three adjacent positions in full sorted observations; midpoint assigns third.
    Selection uses only zone data availability and fixed stage, not scores or reference.
    """
    order=np.asarray(order,int);finite=np.asarray(finite,bool);n=len(order)
    req(stage in ('early','middle','late'),'unexpected stage '+str(stage))
    eligible=[k for k in range(n-2) if min(2,int(3*(k+1.5)/n))==('early','middle','late').index(stage) and finite[order[k:k+3]].all()]
    if not eligible:return np.array([],int),0
    k=min(eligible,key=lambda k:hashlib.sha256(f'STAGEC|{SEED}|{uid}|{k}'.encode()).hexdigest())
    return order[k:k+3],len(eligible)

def run(a):
    base=a.base.resolve(); A=a.stagea.resolve(); B=a.stageb.resolve(); out=a.out.resolve()
    req(out.parent==base and out.name.startswith('PAPER1_TEMPORAL_STAGEC_') and out.is_dir() and all(p.name in ('audit.log','audit.pid') for p in out.iterdir()),'unsafe/nonfresh output')
    req(a.bootstrap==10000,'fixed bootstrap count')
    inputs={}
    def pin(p,h=None):
        p=Path(p);actual=sha(p);req(h is None or h==actual,'SHA mismatch '+str(p));inputs[str(p)]=actual;return p
    helper=pin(Path(__file__).resolve().parent/'paper1_temporal_stageB_FIX02_resume.py',HELPER_SHA)
    spec=importlib.util.spec_from_file_location('stageb_frozen',helper);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    D=b.D;U=b.U
    for name,h in BPINS.items():pin(B/name,h)
    for name,h in b.PINS.items():pin(A/name,h)
    req(json.loads((B/'status.json').read_text())['status']=='STAGE_B_COMPLETE','B incomplete')
    manifest=read(B/'input_sha256.csv'); req(manifest.path.is_unique,'B manifest duplicate'); pins=dict(zip(manifest.path,manifest.sha256))
    def oldpin(p):
        p=Path(p);req(str(p) in pins,'not in B manifest '+str(p));return pin(p,pins[str(p)])
    f=pd.read_csv(A/'target_reference_comparison.csv.gz');dates=pd.read_csv(A/'source_date_mapping.csv.gz');em=read(A/'archived_event_date_audit.csv').set_index('case_uid');req(len(f)==43327 and f.case_uid.nunique()==1152 and len(em)==768 and em.index.is_unique,'A count')
    req(not f.duplicated(['case_uid','raw_index']).any(),'A duplicate observation')
    hold=f[f.cohort=='HOLD'].drop_duplicates('case_uid');holdids={(r.unit.split('_')[1],int(r.parcel_id)) for r in hold.itertuples()};req(len(holdids)==576,'HOLD identities')
    root=base/'baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1';project=root.parent
    H=base/'STEP07_final_holdout_v1/run_20261129_202816_20308/A_E_holdout';S5=base/'supplement_P0_P1/STEP05_PATHA_20261129_160229_43278/results'
    # FIX02 manifest contains the historical DEV NPZs, not the Stage3 chunks
    # consumed by the original Stage B run. Use two independently anchored sources.
    devpath=oldpin(root/'12_semisynthetic_benchmark_v1/generated_cases_v1/full_generated_case_index.csv')
    plan=read(devpath);req(len(plan)==576 and plan.case_uid.is_unique and set(plan.case_uid)==set(f.loc[f.cohort=='DEV','case_uid']),'DEV index identity')
    plan=plan.set_index('case_uid')
    def devfile(row,pathkey,hashkey,subdir,u):
        name=str(row[pathkey]).replace(chr(92),'/').split('/')[-1]
        q=devpath.parent/'unit_runs'/u/subdir/name
        if not q.is_file():
            found=list(devpath.parent.rglob(name));req(len(found)==1,'missing/ambiguous DEV archive '+name);q=found[0]
        req(q.resolve().is_relative_to(devpath.parent.resolve()),'unsafe DEV source')
        req(pins.get(str(q))==str(row[hashkey]),'DEV manifest/index hash disagreement '+str(q))
        return oldpin(q)
    def devpixels(uid,r,u,n):
        row=plan.loc[uid]
        req(int(row.parcel_id)==int(r.parcel_id) and int(row.crop_label)==int(r.crop_label) and str(row.case_type)==str(r.case_type),'DEV archive metadata '+uid)
        req(str(row.file).replace(chr(92),'/').split('/')[-1]==r.file,'DEV archive file '+uid)
        pc=devfile(row,'clean_case_path','clean_case_sha256','clean_cases',u)
        pi=devfile(row,'injected_case_path','injected_case_sha256','injected_cases',u)
        with np.load(pc,allow_pickle=False) as c,np.load(pi,allow_pickle=False) as inj:
            req(str(c['case_uid'].item())==str(inj['case_uid'].item())==uid,'DEV NPZ UID '+uid)
            nd=np.asarray(c['ndvi_clean'],float);ce=np.asarray(c['center_mask'],bool)
            if 'boundary_mask' in c.files:ed=np.asarray(c['boundary_mask'],bool)
            elif 'parcel_mask' in c.files:ed=np.asarray(c['parcel_mask'],bool)&~ce
            elif 'boundary_mask' in inj.files:ed=np.asarray(inj['boundary_mask'],bool)
            elif 'parcel_mask' in inj.files:ed=np.asarray(inj['parcel_mask'],bool)&~ce
            else:raise RuntimeError('missing archived boundary/parcel mask '+uid+' clean keys='+str(c.files)+' injected keys='+str(inj.files))
            req(nd.shape[:-1]==ce.shape==ed.shape and nd.shape[-1]>=n and not (ce&ed).any(),'DEV NPZ shape '+uid)
            req(ce.sum()==int(row.center_count) and ed.sum()==int(row.boundary_count) and (ce|ed).sum()==int(row.pixel_count),'DEV NPZ zone counts '+uid)
            tc=np.asarray(c['time_columns']).astype(str);req(np.array_equal(tc,np.asarray(inj['time_columns']).astype(str)) and list(tc[:n])==[f't{k+1}' for k in range(n)],'DEV time columns '+uid)
            take=ce|ed
            x=nd[take,:n].astype(np.float32).astype(float);center=ce[take];edge=ed[take]
            evt=np.flatnonzero(np.asarray(inj['injection_time_gt'],bool));mask=np.asarray(inj['injection_intended_mask'],bool)
            req(mask.shape==nd.shape and not mask[...,n:].any() and not mask[~take].any(),'DEV archived mask shape '+uid)
            archived=mask[take,:n]
        return x,center,edge,evt,archived,str(pc)
    source_rows=[]
    clean=read(B/'clean_scores.csv.gz'); old=read(B/'event_scores.csv.gz');oc=read(B/'clipping_replay.csv');refp=read(B/'paired_pauc.csv')
    req(len(clean)==13665 and len(old)==11520 and len(oc)==5760,'B cache counts')
    old['delta']=old.delta.round(8);oc['delta']=oc.delta.round(8);oldidx=old.set_index(['case_uid','delta','raw_index']);oci=oc.set_index(['case_uid','delta']);req(oldidx.index.is_unique and oci.index.is_unique,'B duplicate')
    # Exact background and event support from Stage B; no new threshold fitting.
    dc=b.normal_scores(read(oldpin(S5/'STEP05_new_clean_scores.csv')));hk=['case_uid','raw_index'];ek=hk+['delta'];calkeys=dc[(dc.method=='BA')&(dc.split=='calibration')][hk];dbkeys=dc[(dc.method=='BA')&(dc.split=='heldout_clean')][hk]
    cal=clean.merge(calkeys,on=hk,validate='one_to_one');cal=cal[np.isfinite(cal[b.G]).all(axis=1)];req(len(cal)==3051 and cal.case_uid.nunique()==96,'cal support')
    db=clean.merge(dbkeys,on=hk,validate='one_to_one');db=db[np.isfinite(db[b.G]).all(axis=1)];req(len(db)==2647 and db.case_uid.nunique()==96,'DEV background support')
    hb=[];he=[]
    for u in U:
        hb.append(b.normal_scores(read(oldpin(H/u/'background_scores.csv.gz'))));he.append(b.normal_scores(read(oldpin(H/u/'event_scores.csv.gz'))))
    def common(d,keys):
        req(pd.api.types.is_bool_dtype(d.common_valid),'invalid common flag');g=d.groupby(keys).common_valid.agg(['min','max']).reset_index();req((g['min']==g['max']).all(),'common support differs');return g[keys+['min']].rename(columns={'min':'archived_common'})
    hb=common(pd.concat(hb),hk);he=common(pd.concat(he),ek);bg=clean[clean.cohort=='HOLD'].merge(hb,on=hk,validate='one_to_one');bg=bg[bg.archived_common & np.isfinite(bg[b.G]).all(axis=1)];req(len(bg)==7219 and bg.case_uid.nunique()==192,'HOLD background support')
    grid=read(B/'strict_threshold_grid.csv');Q=grid[grid.group==C[0]].sort_values('q').q.to_numpy(float);req(len(Q)==101,'grid length');b.Q=Q
    th=np.array([grid[grid.group==k].sort_values('q').threshold.to_numpy(float) for k in C]);req(np.array_equal(Q,grid[grid.group==C[1]].sort_values('q').q.to_numpy(float)),'grid mismatch');req(np.array_equal(th,np.array([b.thresholds(cal[k]) for k in C])),'T2 fixed grid replay')
    sys.path.insert(0,str(project));from npy_table_io import read_table
    newrows=[];winrows=[];clips=[];invar=[];replays=[]
    for u in U:
        print('UNIT_START',u,flush=True);unit=f[(f.unit==u)&(f.case_type!='clean_control')]
        z=read_table(oldpin(root/u/'04_parcel_timeseries/parcel_center_timeseries_median.npy')).reset_index(drop=True);z['file']=z.file.astype(str).str.replace('\\','/',regex=False).str.split('/').str[-1].map(lambda s:s if s.endswith('.nc') else s+'.nc');z['parcel_id']=z.parcel_id.astype(int);z['crop_label']=z.crop_label.astype(int)
        req(not z.duplicated(['file','parcel_id']).any(),'Stage4 keys');cols=sorted([c for c in z if re.fullmatch(r't\d+',str(c))],key=lambda c:int(c[1:]));X=z[cols].to_numpy(float);X[~np.isfinite(X)]=np.nan
        dm={r.file:r.dates.split('|') for r in dates[dates.unit==u].itertuples()};days=sorted({s[:10] for seq in dm.values() for s in seq});dayidx={d:i for i,d in enumerate(days)};Y=np.full((len(z),len(days)),np.nan);maps={}
        for file,ix in z.groupby('file').indices.items():
            ds=[s[:10] for s in dm[file]];req(len(ds)==len(set(ds)),'duplicate day');ii=np.array([dayidx[s] for s in ds]);Y[np.ix_(ix,ii)]=X[np.ix_(ix,np.arange(len(ii)))];maps[file]=ii
        allow=np.array([(u.split('_')[1],p) not in holdids for p in z.parcel_id]);lookup={(r.file,int(r.parcel_id)):i for i,r in enumerate(z.itertuples())};crops=z.crop_label.to_numpy();au=json.loads(oldpin(H/u/'audit.json').read_text());req((~allow).sum()==au['reference_excluded'],'pool mismatch')
        for file,ff in unit.groupby('file',sort=True):
            arr=None;pc=[];path=None
            if (ff.cohort=='HOLD').any():
                path=root/u/'03_pixel_timeseries/chunks'/(Path(file).stem+'.npy')
                hs=[h for p,h in au['stage3_hashes'].items() if str(p).replace(chr(92),'/').split('/')[-1]==path.name]
                req(len(hs)==1,'missing/ambiguous historical HOLD chunk hash '+str(path))
                if str(path) in pins:req(pins[str(path)]==hs[0],'HOLD hash conflict '+str(path))
                pin(path,hs[0]);arr=np.load(path,allow_pickle=False,mmap_mode='r');pc=sorted([c for c in arr.dtype.names if re.fullmatch(r't\d+',str(c))],key=lambda k:int(k[1:]))
            for uid,t in ff.groupby('case_uid',sort=True):
                t=t.sort_values('raw_index');r=t.iloc[0];n=len(t);req(t.raw_index.tolist()==list(range(n)),'index mismatch '+uid);i=lookup[(file,int(r.parcel_id))]
                if r.cohort=='DEV':
                    x,ce,ed,arch_evt,arch_mask,source=devpixels(uid,r,u,n)
                    anchor_type='STAGE15_NPZ_B_MANIFEST_AND_INDEX'
                else:
                    req(arr is not None and n<=len(pc),'HOLD index mismatch '+uid);sel=arr[arr['parcel_id']==int(r.parcel_id)];req(len(sel)>0 and set(sel['crop_label'].astype(int))=={int(r.crop_label)},'pixel identity '+uid);x=np.column_stack([sel[k] for k in pc[:n]]).astype(np.float32).astype(float);ce=sel['pixel_type'].astype(str)=='center';ed=sel['pixel_type'].astype(str)=='boundary';source=str(path);anchor_type='STEP07_AUDIT_STAGE3_HASH'
                req((ce|ed).all() and ce.any() and ed.any() and not (ce&ed).any(),'pixel zones '+uid)
                source_rows.append(dict(case_uid=uid,cohort=r.cohort,unit=u,source=source,sha256=inputs[source],anchor_type=anchor_type))
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(x[ce],axis=0)
                req(np.allclose(med,X[i,:n],atol=2e-5,rtol=2e-5,equal_nan=True),'stage3/4 median')
                # Match B strict reference computations exactly, including DEV exclusion.
                loc=t.T2_loc.to_numpy(float);sig=t.T2_sigma.to_numpy(float);ns=t.T2_n.to_numpy(int)
                if r.cohort=='DEV':
                    mask=allow&(crops==int(r.crop_label));mask[i]=False;ns,loc,sig=b.stats(Y[mask][:,maps[file]])
                def score(v):
                    a=b.vote(v[ce],loc,sig,ns);a[~t.T0_valid.to_numpy(bool),:]=np.nan;return a
                base_score=score(x);zone=ce if r.case_type=='core_level_shift' else ed;ow=t.loc[t.event_slot,'raw_index'].to_numpy(int);req(len(ow)==3,'old window length');order=np.argsort(t.chronological_rank.to_numpy(int));req(np.array_equal(t.chronological_rank.to_numpy(int)[order],np.arange(n)),'rank mismatch');stage=str(em.loc[uid,'archived_stage']);nw,ncand=select_window(order,np.isfinite(x[zone]).any(0),stage,uid)
                if r.cohort=='DEV':
                    req(np.array_equal(arch_evt,ow),'DEV archived event mismatch '+uid)
                    m=np.zeros(x.shape,bool);m[np.ix_(zone,ow)]=True;m &= np.isfinite(x)
                    req(np.array_equal(m,arch_mask),'DEV archived intended mask mismatch '+uid)
                meta=dict(cohort=r.cohort,unit=u,case_uid=uid,case_type=r.case_type);ndates=pd.to_datetime(t.calendar_date.to_numpy()[nw]);span=int((ndates[-1]-ndates[0]).days) if len(nw) else None
                gaps=np.diff(ndates.values).astype('timedelta64[D]').astype(int) if len(nw) else []
                winrows.append(dict(**meta,stage=stage,candidates=ncand,available=bool(len(nw)),old_indices='|'.join(map(str,ow)),new_indices='|'.join(map(str,nw)),new_dates='|'.join(map(str,t.calendar_date.to_numpy()[nw])),new_ranks='|'.join(map(str,t.chronological_rank.to_numpy()[nw])),span_days=span,max_gap_days=int(max(gaps)) if len(gaps) else None,shared_observations=len(set(ow)&set(nw))))
                def inject(win,d):
                    m=np.zeros(x.shape,bool)
                    if len(win):m[np.ix_(zone,win)]=True
                    m &= np.isfinite(x);return b.fixed(x,m,d)
                for d in D:
                    v,cl=inject(ow,d);oc0=oci.loc[(uid,d)];req(all(abs(float(cl[k])-float(oc0[k]))<=1e-10 for k in cl),'old clip replay '+uid);s=score(v);ar=oldidx.loc[[(uid,d,int(j)) for j in ow],C].to_numpy(float);req(np.array_equal(s[ow],ar,equal_nan=True),'B exact T2 old-score replay '+uid+' '+str(d));replays.append(dict(**meta,delta=d,rows=6,exact=True))
                    if len(nw):
                        v,cl=inject(nw,d);s=score(v)
                        if r.case_type=='boundary_only':req(np.array_equal(s,base_score,equal_nan=True),'new boundary changes core score '+uid);invar.append(dict(**meta,delta=d,pass_invariant=True))
                        clips.append(dict(**meta,delta=d,window_available=True,**cl))
                        for slot,j in enumerate(nw):newrows.append(dict(**meta,delta=d,slot=slot,raw_index=int(j),**dict(zip(C,s[j]))))
                    else:
                        clips.append(dict(**meta,delta=d,window_available=False,intended_n=0,clip_n=0,clip_ratio=np.nan,max_time_clip_ratio=np.nan,clip_gate_fail=np.nan))
                        for slot in range(3):newrows.append(dict(**meta,delta=d,slot=slot,raw_index=-1,T2_BA=np.nan,T2_CS=np.nan))
            del arr
        print('UNIT_DONE',u,flush=True)
    src=pd.DataFrame(source_rows);req(len(src)==768 and src.case_uid.is_unique and src.cohort.value_counts().to_dict()=={'DEV':384,'HOLD':384},'source count');src.to_csv(out/'event_source_provenance.csv',index=False)
    w=pd.DataFrame(winrows);nc=pd.DataFrame(clips);ne=pd.DataFrame(newrows);rr=pd.DataFrame(replays);req(len(w)==768 and len(nc)==3840 and len(ne)==11520 and rr.rows.sum()==23040,'C count');req(w.case_uid.is_unique and not ne.duplicated(['case_uid','delta','slot']).any(),'C keys')
    w.to_csv(out/'chronological_windows.csv',index=False);nc.to_csv(out/'new_clipping.csv',index=False);ne.to_csv(out/'new_event_scores.csv.gz',index=False);pd.DataFrame(invar).to_csv(out/'boundary_invariance.csv',index=False);rr.to_csv(out/'old_event_replay.csv',index=False)
    # Old six-method support, as in B. New two-method support; no new baseline fits.
    op=old[old.case_type=='core_level_shift'].copy();hp=op[op.cohort=='HOLD'].merge(he,on=ek,validate='one_to_one');hp.loc[~hp.archived_common,C]=np.nan;op=pd.concat([op[op.cohort=='DEV'],hp],ignore_index=True);np0=ne[ne.case_type=='core_level_shift'].copy()
    req(len(op)==len(np0)==5760,'core counts');oldbad=set(oc.loc[oc.clip_gate_fail==1,'case_uid']);newbad=set(nc.loc[(nc.clip_gate_fail==1)|~nc.window_available,'case_uid']);
    req(len(set(op[op.cohort=='DEV'].case_uid)-oldbad)==146 and len(set(op[op.cohort=='HOLD'].case_uid)-oldbad)==103,'B common gate')
    # Reproduce B T2 pAUC with the exact archived denominator and grid before comparisons.
    rep=[];res=[];boot=[];rng=np.random.default_rng(SEED)
    for cohort,background in [('DEV',db),('HOLD',bg)]:
        p0=op[op.cohort==cohort];p1=np0[np0.cohort==cohort];idsall=set(p0.case_uid);req(idsall==set(p1.case_uid) and len(idsall)==192,'core universe')
        for d in D:
            p=p0[(p0.delta==d)&~p0.case_uid.isin(oldbad)];bc=np.array([(background[k].to_numpy()[:,None]>tt).mean(0) for k,tt in zip(C,th)]);yc=np.array([(p[k].to_numpy()[:,None]>tt).mean(0) for k,tt in zip(C,th)]);v=np.array([b.area(x,y) for x,y in zip(bc,yc)]);ref=refp[(refp.cohort==cohort)&(refp.track=='common_five')&(refp.subset=='planned_event')&(refp.unit=='ALL')&(refp.delta==d)][C].to_numpy(float).ravel();req(len(ref)==2 and np.allclose(v,ref,atol=1e-12,rtol=0),'B pAUC replay '+cohort+str(d));rep.append(dict(cohort=cohort,delta=d,BA=v[0],CS=v[1],max_abs=float(np.max(np.abs(v-ref)))))
        for track in ('all_cases','new_per_dose','new_common_five','paired_common_five'):
            for unit in ['ALL']+U:
                bb=background if unit=='ALL' else background[background.unit==unit];bids=sorted(bb.case_uid.unique());bm,bn=b.matrix(bb,bids,C,th);bc=bm.sum(0)/bn.sum();do_boot=unit=='ALL' and track in ('all_cases','paired_common_five','new_common_five');
                if do_boot:
                    bw=b.weights(bb,bids,a.bootstrap,rng);BC=(bw@bm.reshape(len(bids),-1)).reshape(-1,2,len(Q))/(bw@bn)[:,None,None]
                points=[];samples=[];shared=None
                for d in D:
                    bad=set() if track=='all_cases' else set(nc.loc[(nc.delta==d)&((nc.clip_gate_fail==1)|~nc.window_available),'case_uid']) if track=='new_per_dose' else newbad if track=='new_common_five' else newbad|oldbad
                    p=p0[(p0.delta==d)&~p0.case_uid.isin(bad)];q=p1[(p1.delta==d)&~p1.case_uid.isin(bad)];
                    if unit!='ALL':p=p[p.unit==unit];q=q[q.unit==unit]
                    ids=sorted(p.case_uid.unique());req(set(ids)==set(q.case_uid),'pair cases');
                    if not ids:continue
                    pm,pn=b.matrix(p,ids,C,th);qm,qn=b.matrix(q,ids,C,th);req((pn==3).all() and (qn==3).all(),'planned denominator');ys=[pm.sum(0)/pn.sum(),qm.sum(0)/qn.sum()];vals=np.array([b.area(x,y) for Y0 in ys for x,y in zip(bc,Y0)]);g0=vals[1]-vals[0];g1=vals[3]-vals[2];g=np.array([g0,g1,g1-g0]);res.append(dict(cohort=cohort,track=track,unit=unit,delta=d,cases=len(ids),planned=3*len(ids),old_valid=int(np.isfinite(p[C]).all(1).sum()),new_valid=int(np.isfinite(q[C]).all(1).sum()),background=len(bb),**dict(zip(FOUR,vals)),gain_old=g0,gain_new=g1,delta_gain=g[2]));points.append(g)
                    if do_boot:
                        if shared is None:shared=(ids,b.weights(p,ids,a.bootstrap,rng))
                        req(ids==shared[0],'bootstrap cohort changed');pw=shared[1];Y0=(pw@pm.reshape(len(ids),-1)).reshape(-1,2,len(Q))/(pw@pn)[:,None,None];Y1=(pw@qm.reshape(len(ids),-1)).reshape(-1,2,len(Q))/(pw@qn)[:,None,None];v=np.array([[b.area(x,y) for yy in (y0,y1) for x,y in zip(bc0,yy)] for bc0,y0,y1 in zip(BC,Y0,Y1)]);g0=v[:,1]-v[:,0];g1=v[:,3]-v[:,2];samples.append(np.column_stack([g0,g1,g1-g0]))
                if do_boot and len(samples)==5:
                    for dose,ss,pt in zip(D+['mean'],samples+[np.mean(samples,axis=0)],points+[np.mean(points,axis=0)]):
                        for j,k in enumerate(('gain_old','gain_new','delta_gain')):
                            zz=ss[:,j];zz=zz[np.isfinite(zz)];lo,hi=np.quantile(zz,[.025,.975]) if len(zz) else [np.nan,np.nan];boot.append(dict(cohort=cohort,track=track,dose=dose,metric=k,estimate=pt[j],ci_low=lo,ci_high=hi,supported=len(zz),replicates=a.bootstrap))
    pd.DataFrame(rep).to_csv(out/'B_pauc_replay.csv',index=False);r=pd.DataFrame(res);r.to_csv(out/'paired_pauc.csv',index=False);pd.DataFrame(boot).to_csv(out/'bootstrap.csv',index=False);mean=r.groupby(['cohort','track','unit'])[FOUR+['gain_old','gain_new','delta_gain']].agg(lambda x:x.mean() if len(x)==5 and x.notna().all() else np.nan).reset_index();mean.to_csv(out/'five_dose_mean.csv',index=False)
    w.groupby(['cohort','unit','case_type','stage']).agg(cases=('case_uid','size'),available=('available','sum'),median_span_days=('span_days','median'),max_span_days=('span_days','max')).reset_index().to_csv(out/'window_summary.csv',index=False)
    for p,h in inputs.items():req(sha(p)==h,'input mutated '+p)
    pd.DataFrame(list(inputs.items()),columns=['path','sha256']).to_csv(out/'input_sha256.csv',index=False)
    print(mean[mean.unit=='ALL'].to_string(index=False),flush=True)
    (out/'status.json').write_text(json.dumps(dict(status='STAGE_C_COMPLETE',old_score_exact=True,old_pauc_replay=True,window_cases=len(w),available=int(w.available.sum()),bootstrap=a.bootstrap,primary='HOLD paired_common_five planned 3 slots; fixed T2 calibration/background; old vs chronological window',limits=['DEV pixels read from original hash-pinned Stage15 clean NPZ; HOLD chunks verified against hash-pinned STEP07 unit audit; no arbitrary new source hashes accepted.','No selection by scores, MAD, clipping or post-injection performance.','No eligible window is a miss on all_cases, excluded from clip-gated tracks and explicitly counted.','Three consecutive stored acquisitions sorted by date, not continuous daily damage; no maximum gap cutoff.','Stage thirds use chronological observation rank midpoint, not biological phenophase.','Historical invalid mask preserved; old HOLD uses archived six-method support, new uses BA/CS only.','Background and calibration conditional on Stage B fixed members; no other method scores.','Bootstrap paired by case, stratified by unit, conditional on calibration; unsupported integrals not extrapolated.','Paired common-five and new common-five populations may differ from historical 103 cases.','DEV exploratory; no tuning or historical output changes.']),indent=2),encoding='utf8')
    print('STAGE_C_CHRONOLOGICAL_EVENT_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--stagea',type=Path,required=True);p.add_argument('--stageb',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--bootstrap',type=int,default=10000);run(p.parse_args())
