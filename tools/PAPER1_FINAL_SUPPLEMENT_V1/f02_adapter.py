#!/usr/bin/env python3
"""Read-only F02 data adapter. Scoring/reference code derived from F02 FIX01 source."""
from f02_source import *
from f03_source import PINS
from types import SimpleNamespace

def setup(a,with_if=False):
    base=a.base.resolve();out=a.out.resolve();A=a.stagea.resolve();B=a.stageb.resolve();C=a.stagec.resolve();F=a.f02.resolve()
    project=base/'baidu_download/BA_PRPAD_repro_final_v1';root=project/'output_npy_v1';H=base/'STEP07_final_holdout_v1/run_20261129_202816_20308/A_E_holdout';S5=base/'supplement_P0_P1/STEP05_PATHA_20261129_160229_43278/results'
    inputs={}
    def pin(p,expected):
        p=Path(p);k=str(p)
        if k not in inputs:inputs[k]=sha(p)
        req(inputs[k]==expected,'SHA mismatch '+k);return p
    for folder,pins,status in [(A,A_PINS,'STAGE_A_COMPLETE'),(B,B_PINS,'STAGE_B_COMPLETE'),(C,C_PINS,'STAGE_C_COMPLETE'),(F,PINS['F'],'F02_COMPLETE')]:
        for k,h in pins.items():pin(folder/k,h)
        req(js(folder/'status.json')['status']==status,'phase incomplete '+str(folder))
    fm=read(F/'input_sha256.csv');req(fm.path.is_unique,'duplicate F02 input paths');pinset=dict(zip(fm.path,fm.sha256))
    def oldpin(p):
        req(str(p) in pinset,'missing F02 pin '+str(p));return pin(p,pinset[str(p)])
    helper=pin(base/'tools/paper1_temporal_stageB_FIX02_resume.py',HELPER_SHA)
    spec=importlib.util.spec_from_file_location('stageb_frozen',helper);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    s7=pin(base/'tools/STEP07_final_holdout_v1/step07.py','25dd20676f59a87cfcc72aec1ddf048565dca0dee35a0c789eb83027adcfce53');f7=pin(s7.with_name('fix03_core.py'),'db8a84de0e9e2800d22d8e641aacb77f50401ad9069b8643009fc7762f01d041')
    for name,h in source_pins(f7).items():pin(project/name,h)
    pin(project/'run_prpad_threshold_sensitivity_fast.py','1f20464b1c2969ea9c46d8ecda5bbfa999ec0e4f60bb84f69d131838211d7c09');pin(project/'utils.py','de87a7814ac727e86451f2e564c40bb5309a49c40f7dea4777dd95bfdcd2af76')
    sys.path.insert(0,str(project));import stage6_additional_baselines as orig;import run_prpad_threshold_sensitivity_fast as mad
    from npy_table_io import read_table
    f=pd.read_csv(A/'target_reference_comparison.csv.gz');dates=pd.read_csv(A/'source_date_mapping.csv.gz');w=read(C/'chronological_windows.csv').set_index('case_uid');cc=read(C/'new_clipping.csv');ee=read(C/'new_event_scores.csv.gz');bb=read(B/'clean_scores.csv.gz')
    req(len(f)==43327 and f.case_uid.nunique()==1152 and len(w)==768 and w.index.is_unique and w.available.all() and len(cc)==3840 and len(ee)==11520 and len(bb)==13665,'archive cardinality')
    req(not f.duplicated(['case_uid','raw_index']).any(),'A duplicates')
    for d in (cc,ee):d['delta']=d.delta.round(8)
    ci=cc.set_index(['case_uid','delta']);ei=ee.set_index(['case_uid','delta','raw_index']);bi=bb.set_index(['case_uid','raw_index']);req(ci.index.is_unique and ei.index.is_unique and bi.index.is_unique,'archive duplicate keys')
    hold=f[f.cohort=='HOLD'].drop_duplicates('case_uid');holdids={(r.unit.split('_')[1],int(r.parcel_id)) for r in hold.itertuples()};req(len(holdids)==576,'HOLD identities')
    devpath=oldpin(root/'12_semisynthetic_benchmark_v1/generated_cases_v1/full_generated_case_index.csv');plan=read(devpath).set_index('case_uid');req(len(plan)==576 and plan.index.is_unique,'DEV plan')
    req(set(plan.index)==set(f.loc[f.cohort=='DEV','case_uid']),'DEV membership')
    def devpixels(uid,r,u,n):
        row=plan.loc[uid];req(int(row.parcel_id)==int(r.parcel_id) and fn(row.file)==r.file,'DEV metadata')
        name=str(row.clean_case_path).replace('\\','/').split('/')[-1];p=devpath.parent/'unit_runs'/u/'clean_cases'/name
        if not p.is_file():
            found=list(devpath.parent.rglob(name));req(len(found)==1,'ambiguous/missing DEV NPZ '+uid);p=found[0]
        req(pinset.get(str(p))==str(row.clean_case_sha256),'DEV index hash mismatch '+uid)
        with np.load(oldpin(p),allow_pickle=False) as c:
            req(str(c['case_uid'].item())==uid,'DEV NPZ identity')
            nd=np.asarray(c['ndvi_clean'],float);ce=np.asarray(c['center_mask'],bool)
            if 'boundary_mask' in c.files:ed=np.asarray(c['boundary_mask'],bool)
            elif 'parcel_mask' in c.files:ed=np.asarray(c['parcel_mask'],bool)&~ce
            else:
                iname=str(row.injected_case_path).replace('\\','/').split('/')[-1];q=devpath.parent/'unit_runs'/u/'injected_cases'/iname
                if not q.is_file():
                    found=list(devpath.parent.rglob(iname));req(len(found)==1,'ambiguous DEV injection '+uid);q=found[0]
                req(pinset.get(str(q))==str(row.injected_case_sha256),'DEV injection hash mismatch')
                with np.load(oldpin(q),allow_pickle=False) as inj:
                    if 'boundary_mask' in inj.files:ed=np.asarray(inj['boundary_mask'],bool)
                    else:ed=np.asarray(inj['parcel_mask'],bool)&~ce
            req(nd.shape[:-1]==ce.shape==ed.shape and nd.shape[-1]>=n and not (ce&ed).any(),'DEV NPZ shape')
            req(ce.sum()==int(row.center_count) and ed.sum()==int(row.boundary_count),'DEV mask counts')
            req(list(np.asarray(c['time_columns']).astype(str)[:n])==[f't{k+1}' for k in range(n)],'DEV time columns')
            take=ce|ed;return nd[take,:n].astype(np.float32).astype(float),ce[take],ed[take]
    # Frozen B calibration/background member keys, no target labels used to choose thresholds.
    dc=b.normal_scores(read(oldpin(S5/'STEP05_new_clean_scores.csv')));hk=['case_uid','raw_index']
    calkeys=dc[(dc.method=='BA')&(dc.split=='calibration')][hk];dbkeys=dc[(dc.method=='BA')&(dc.split=='heldout_clean')][hk]
    hb=[]
    for u in U:hb.append(b.normal_scores(read(oldpin(H/u/'background_scores.csv.gz'))))
    z=pd.concat(hb);g=z.groupby(hk).common_valid.agg(['min','max']).reset_index();req((g['min']==g['max']).all(),'archive common flags');hbkeys=g[g['min']][hk]
    oldclean=bb.copy();oldclean=oldclean[np.isfinite(oldclean[b.G]).all(axis=1)]
    ck=oldclean.merge(calkeys,on=hk,validate='one_to_one');dk=oldclean.merge(dbkeys,on=hk,validate='one_to_one');hh=oldclean.merge(hbkeys,on=hk,validate='one_to_one')
    req((len(ck),len(dk),len(hh))==(3051,2647,7219),'B supports')
    clean=read(F/'six_method_clean_scores.csv.gz');event=read(F/'six_method_event_scores.csv.gz');event['delta']=event.delta.round(8);req(len(clean)==13665 and len(event)==11520,'F02 final scores');fc=clean.set_index(hk);fe=event.set_index(['case_uid','delta','raw_index']);req(fc.index.is_unique and fe.index.is_unique,'F02 final score keys')
    def subset(keys):
        v=clean.merge(keys[hk],on=hk,validate='one_to_one');return v[np.isfinite(v[M]).all(axis=1)].copy()
    ca,dv,ho=map(subset,(ck,dk,hh));req((len(ca),len(dv),len(ho))==tuple(js(F/'status.json')[k] for k in ('calibration_slots','dev_background_slots','hold_background_slots')),'F02 support mismatch')
    grid=read(F/'threshold_grid.csv');Q=grid[grid.method==M[0]].sort_values('q').q.to_numpy(float);req(len(Q)==101,'grid');th=np.array([grid[grid.method==m].sort_values('q').threshold.to_numpy(float) for m in M]);b.Q=Q;req(np.array_equal(th,np.array([b.thresholds(ca[m]) for m in M])),'frozen threshold replay')
    badall=set(cc.loc[cc.clip_gate_fail==1,'case_uid']);req(len(set(event[(event.cohort=='HOLD')&(event.case_type=='core_level_shift')].case_uid)-badall)==113,'HOLD common set');req(len(set(event[(event.cohort=='DEV')&(event.case_type=='core_level_shift')].case_uid)-badall)==142,'DEV common set')
    def cases(u,select):
        ud=out/u;ud.mkdir(exist_ok=True);unit=f[f.unit==u];print('UNIT_START',u,flush=True)
        au=js(oldpin(H/u/'audit.json'));r4=root/u/'04_parcel_timeseries';mp=oldpin(r4/'parcel_center_timeseries_median.npy');ap=pin(r4/'parcel_center_timeseries_mean.npy',au['stage4_hashes'][1]);req(sha(mp)==au['stage4_hashes'][0],'median audit conflict')
        med=norm(read_table(mp)).reset_index(drop=True);mean=norm(read_table(ap));mean=mean.set_index(['file','parcel_id']).loc[pd.MultiIndex.from_frame(med[['file','parcel_id']])].reset_index();req(np.array_equal(med.crop_label,mean.crop_label),'mean median crop identity')
        cols=sorted([c for c in med if re.fullmatch(r't\d+',str(c))],key=lambda c:int(c[1:]));req(cols==sorted([c for c in mean if re.fullmatch(r't\d+',str(c))],key=lambda c:int(c[1:])),'Stage4 columns')
        X=med[cols].to_numpy(float);A0=mean[cols].to_numpy(float);X[~np.isfinite(X)]=np.nan;A0[~np.isfinite(A0)]=np.nan
        dm={r.file:r.dates.split('|') for r in dates[dates.unit==u].itertuples()};days=sorted({s[:10] for seq in dm.values() for s in seq});dix={d:i for i,d in enumerate(days)};Y=np.full((len(med),len(days)),np.nan);W=np.full_like(Y,np.nan);maps={}
        for file,ix in med.groupby('file').indices.items():
            ds=[s[:10] for s in dm[file]];req(len(ds)==len(set(ds)),'duplicate day');ii=np.array([dix[s] for s in ds]);Y[np.ix_(ix,ii)]=X[np.ix_(ix,np.arange(len(ii)))];W[np.ix_(ix,ii)]=A0[np.ix_(ix,np.arange(len(ii)))];maps[file]=ii
        allow=np.array([(u.split('_')[1],int(p)) not in holdids for p in med.parcel_id]);req((~allow).sum()==au['reference_excluded'] and allow.sum()==au['fit_rows'],'reference membership')
        crops=med.crop_label.to_numpy();lookup={(r.file,int(r.parcel_id)):i for i,r in enumerate(med.itertuples())};daycols=[f't{i+1}' for i in range(len(days))]
        # Original IForestTime is one univariate model per crop and observation group, now grouped by exact date.
        if with_if:
            fit=pd.DataFrame(W[allow],columns=daycols);fit['crop_id']=crops[allow];fit=fit[fit.crop_id.isin(set(unit.crop_label.astype(int)))]
            models,ms=orig.fit_iforest_models(fit,daycols,.10,42);ms['calendar_date']=ms.time.map(dict(zip(daycols,days)));ms.to_csv(ud/'iforest_fit_summary.csv',index=False);print('IFOREST_T2_FIT',u,len(models),flush=True)
        for file,ff in unit.groupby('file',sort=True):
            arr=None;pc=[]
            if (ff.cohort=='HOLD').any():
                path=root/u/'03_pixel_timeseries/chunks'/(Path(file).stem+'.npy');hs=[h for p,h in au['stage3_hashes'].items() if str(p).replace('\\','/').split('/')[-1]==path.name];req(len(hs)==1,'HOLD chunk hash missing');pin(path,hs[0]);arr=np.load(path,allow_pickle=False,mmap_mode='r');pc=sorted([c for c in arr.dtype.names if re.fullmatch(r't\d+',str(c))],key=lambda k:int(k[1:]))
            for uid,t in ff.groupby('case_uid',sort=True):
                if not select(uid,ff[ff.case_uid==uid].iloc[0]):continue
                t=t.sort_values('raw_index');r=t.iloc[0];n=len(t);req(t.raw_index.tolist()==list(range(n)) and n==len(maps[file]),'target index');i=lookup[(file,int(r.parcel_id))];crop=int(r.crop_label)
                if r.cohort=='DEV':x,ce,ed=devpixels(uid,r,u,n);coords=None
                else:
                    sel=arr[arr['parcel_id']==int(r.parcel_id)];req(len(sel)>0 and set(sel['crop_label'].astype(int))=={crop},'HOLD pixel identity');x=np.column_stack([sel[k] for k in pc[:n]]).astype(np.float32).astype(float);ce=sel['pixel_type'].astype(str)=='center';ed=sel['pixel_type'].astype(str)=='boundary';coords=np.column_stack([sel['x'],sel['y']]).astype(int)
                req(ce.any() and ed.any() and (ce|ed).all() and not (ce&ed).any(),'pixel mask '+uid)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning);medcurve=np.nanmedian(x[ce],axis=0);mean_curve=np.nanmean(x[ce],axis=0)
                req(np.allclose(medcurve,X[i,:n],atol=2e-5,rtol=2e-5,equal_nan=True) and np.allclose(mean_curve,A0[i,:n],atol=2e-5,rtol=2e-5,equal_nan=True),'Stage3/4 mismatch '+uid)
                mask=allow&(crops==crop);mask[i]=False;di=maps[file];dcols=[daycols[j] for j in di]
                ns,loc,sig=b.stats(Y[mask][:,di]) if r.cohort=='DEV' else (t.T2_n.to_numpy(int),t.T2_loc.to_numpy(float),t.T2_sigma.to_numpy(float))
                if with_if:
                    ww=pd.DataFrame(W[mask][:,di],columns=dcols);mu,sd,ml,msig=baseline_stats(ww,dcols,mad);psd=np.maximum(np.nan_to_num(sd,nan=1e-6),1e-6)
                def score_noif(v):
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',RuntimeWarning);curve=np.nanmean(v[ce],axis=0)
                    a=b.vote(v[ce],loc,sig,ns);a[~t.T0_valid.to_numpy(bool),:]=np.nan
                    return np.column_stack([stdscore(curve,mu,sd),stdscore(curve,ml,msig),stdscore(curve,mu,psd),np.full(n,np.nan),a]),curve
                def batch_if(curves,slots):
                    curves=np.array(curves,float);z=np.full(curves.shape,np.nan)
                    for j in slots:
                        model=models.get((crop,dcols[j]));ok=np.isfinite(curves[:,j])
                        if model is not None and ok.any():z[ok,j]=-model.score_samples(curves[ok,j,None])
                    return z
                yield SimpleNamespace(uid=uid,t=t,r=r,x=x,ce=ce,ed=ed,coords=coords,loc=loc,sig=sig,ns=ns,score_noif=score_noif,batch_if=batch_if,n=n)
            del arr
    return SimpleNamespace(b=b,ca=ca,dv=dv,ho=ho,Q=Q,th=th,fc=fc,fe=fe,clean=clean,event=event,cc=cc,ci=ci,w=w,badall=badall,cases=cases,inputs=inputs)

def window(ctx,c):
    win=ctx.w.loc[c.uid];nw=np.array([int(j) for j in str(win.new_indices).split('|')],int);req(len(nw)==3 and np.array_equal(c.t.chronological_rank.to_numpy()[nw],np.arange(c.t.chronological_rank.to_numpy()[nw][0],c.t.chronological_rank.to_numpy()[nw][0]+3)),'window rank');req('|'.join(c.t.calendar_date.to_numpy()[nw])==win.new_dates,'window dates');return nw

def votes(ctx,c,v):
    a=ctx.b.vote(v[c.ce],c.loc,c.sig,c.ns);a[~c.t.T0_valid.to_numpy(bool),:]=np.nan;return a

def full_perturb(ctx,c,nw,d):
    mk=np.zeros(c.x.shape,bool);mk[np.ix_(c.ce,nw)]=True;mk&=np.isfinite(c.x);v,cl=ctx.b.fixed(c.x,mk,d);old=ctx.ci.loc[(c.uid,d)];req(all(abs(float(cl[k])-float(old[k]))<=1e-10 for k in cl),'clip replay '+c.uid);return v,cl

def replay(new,old,msg):
    req(np.array_equal(new,old,equal_nan=True),msg)
