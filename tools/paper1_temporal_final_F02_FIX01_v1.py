#!/usr/bin/env python3
"""Final update F02, exact-date six-method screening on pinned chronological windows.
Reads frozen inputs only. Outputs new evidence; never alters historical directories.
Uses the STEP07 baseline definitions for BOTH cohorts (DEV is exploratory).
F01/F03 source capture is read-only and does not execute historical runners.
"""
import argparse, ast, hashlib, importlib.util, json, re, shutil, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

D=[.05,.10,.15,.20,.25]
U=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
M=['MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime','BA-PRPAD','BA-PRPAD-CS']
BA=M[-2:]
HELPER_SHA='9eda337a12887af9e0f2920984c30d1d98b42d94763b1d1270e19bf72887d571'
A_PINS={'target_reference_comparison.csv.gz':'e8f1f39a793fb8e2206b5c00c3beebf03f7ae6031de9aff6e817e896e0f94201','source_date_mapping.csv.gz':'004d4120ae810f2ed152d66abbe68438072d9e9a1f53ad6ecfb83ef33fe06478','source_sha256.csv':'fd33fc58ac6565f7eca499270255881c94076442c787b107cfc464ac5e5b775b','status.json':'0815ce76414a2dc66bd3b5b785d4dff1a30e16b75c9ed33c2f79739fb901b910'}
B_PINS={'clean_scores.csv.gz':'403a80c01278362e562bb57c5a6d2bc541a01fba99f3644dda21db76c27a8134','strict_threshold_grid.csv':'ffbd26475cca15ac8837440042695ad4d800e03444304d3b9aee52faa4cb7313','input_sha256.csv':'34e976f9f3048bba10c05b963222d10915f7d7f65b397d1e523019d8464e0c51','status.json':'c956dafbb3ec3a567aa39f83f133287d1e293a9a3efee1013a98c779deeee330'}
C_PINS={'event_source_provenance.csv':'bb5c15feaee184862df365699953caf15cbff98da216324eb5409d73b8c1e30c','chronological_windows.csv':'7de2a646c0ccb5b5e0ac1da7c055bac3130bed4b6370d3d0214c1730559028d4','new_clipping.csv':'8f15e6ff8d74d3ed2b8e3168ace42721e2da9b49b5f414d2ab09fe3acad875a7','new_event_scores.csv.gz':'60b69898ccd360df4476a4e75ab2898ded9ec9e423cf35d1605b3cc6a92ad9c7','five_dose_mean.csv':'7e980cd676fa92840ff2f350477c2985c34c532bad2983c584c19cc6f52e8d01','input_sha256.csv':'a4f6fd0f3b56749e2f7c21e24a27307d32c8bff8eb030c27e1303aa2edb7a7b3','status.json':'e66c8222dea55654f612174b6e3d445a43b4937fc3c0feafafbd3ae084092e21'}

def req(v,msg):
    if not v: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for z in iter(lambda:f.read(2**20),b''): h.update(z)
    return h.hexdigest()
def read(p): return pd.read_csv(p,float_precision='round_trip')
def js(p): return json.loads(Path(p).read_text())
def save(p,d): Path(p).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8')
def fn(x):
    s=str(x).replace('\\','/').split('/')[-1]
    return s if s.endswith('.nc') else s+'.nc'
def norm(z):
    z=z.copy();z['file']=z.file.map(fn);z['parcel_id']=z.parcel_id.astype(int);z['crop_label']=z.crop_label.astype(int)
    req(not z.duplicated(['file','parcel_id']).any(),'duplicate Stage4 keys');return z

def stdscore(x,loc,scale):
    v=np.isfinite(x)&np.isfinite(loc)&np.isfinite(scale)&(scale>0)
    return np.divide(abs(x-loc),scale,out=np.full(x.shape,np.nan),where=v)

def baseline_stats(w,cols,mad):
    mu=w.mean().to_numpy(float);sd=w.std(ddof=1).fillna(0).replace(0,1e-6).to_numpy(float)
    ml,ms=mad.robust_median_mad(w,cols)
    return mu,sd,np.asarray(ml,float),np.asarray(ms,float)

def capture_sources(base,project,out):
    # No historical code is run here. Capture only code and small audit/summary files.
    dest=out/'F01_F03_source_evidence';dest.mkdir()
    files=set(project.glob('stage6*.py'))|set(project.glob('*common*set*.py'))|set(project.glob('16*_*.py'))|set(project.glob('run_prpad_threshold_sensitivity_fast.py'))
    files|={project/x for x in ('config.py','utils.py','npy_table_io.py','stage4_parcel_timeseries.py')}
    for folder in ('STEP06_dual_branch_final_v1','STEP07_final_holdout_v1'):
        files|=set((base/'tools'/folder).glob('*.py'))
    root=project/'output_npy_v1';common=root/'common_set_summary_2019-2020_TCG-TCF-TDG_6units'
    files|=set(common.glob('*.csv'))|set(common.glob('*.json'))
    files|=set(project.glob('*boundary*perturb*.py'))|set(project.glob('*stage19*.py'))|set(project.glob('*stage18*.py'))
    rows=[]
    for p in sorted(files):
        if p.is_file():
            rel=p.relative_to(base);q=dest/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q);rows.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
    pd.DataFrame(rows).to_csv(dest/'manifest.csv',index=False)
    print('F01_F03_SOURCE_CAPTURE',len(rows),flush=True)

def source_pins(p):
    tree=ast.parse(Path(p).read_text())
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='SOURCE_PINS' for x in node.targets):
            try:
                d=ast.literal_eval(node.value)
                if isinstance(d,dict):return d
            except (ValueError,TypeError):pass
    raise RuntimeError('Cannot recover literal SOURCE_PINS from '+str(p))

def run(a):
    base=a.base.resolve();out=a.out.resolve();A=a.stagea.resolve();B=a.stageb.resolve();C=a.stagec.resolve()
    req(out.parent==base and out.name.startswith('PAPER1_TEMPORAL_FINAL_F02_') and out.is_dir() and all(p.name in ('audit.log','audit.pid') for p in out.iterdir()),'unsafe or nonfresh output')
    req(a.bootstrap==10000,'bootstrap fixed at 10000')
    project=base/'baidu_download/BA_PRPAD_repro_final_v1';root=project/'output_npy_v1';H=base/'STEP07_final_holdout_v1/run_20261129_202816_20308/A_E_holdout';S5=base/'supplement_P0_P1/STEP05_PATHA_20261129_160229_43278/results'
    capture_sources(base,project,out)
    inputs={}
    def pin(p,expected):
        p=Path(p);key=str(p)
        if key in inputs:req(inputs[key]==expected,'inconsistent expected hash '+key);return p
        h=sha(p);req(h==expected,'SHA mismatch '+key);inputs[key]=h;return p
    for folder,pins,status in [(A,A_PINS,'STAGE_A_COMPLETE'),(B,B_PINS,'STAGE_B_COMPLETE'),(C,C_PINS,'STAGE_C_COMPLETE')]:
        for k,h in pins.items():pin(folder/k,h)
        req(js(folder/'status.json')['status']==status,'phase incomplete '+str(folder))
    req(js(C/'status.json')['available']==768,'C window availability')
    pinset={}
    for man in (read(A/'source_sha256.csv'),read(B/'input_sha256.csv'),read(C/'input_sha256.csv')):
        req(man.path.is_unique,'duplicate input manifest paths')
        for r in man.itertuples():
            req(r.path not in pinset or pinset[r.path]==r.sha256,'manifest hash conflict '+r.path);pinset[r.path]=r.sha256
    def oldpin(p):
        p=Path(p);req(str(p) in pinset,'missing historical input hash '+str(p));return pin(p,pinset[str(p)])
    helper=pin(Path(__file__).resolve().parent/'paper1_temporal_stageB_FIX02_resume.py',HELPER_SHA)
    spec=importlib.util.spec_from_file_location('stageb_frozen',helper);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    # The uploaded source evidence confirms that STEP07 imports SOURCE_PINS from fix03_core.
    s7=pin(base/'tools/STEP07_final_holdout_v1/step07.py','25dd20676f59a87cfcc72aec1ddf048565dca0dee35a0c789eb83027adcfce53')
    f7=pin(s7.with_name('fix03_core.py'),'db8a84de0e9e2800d22d8e641aacb77f50401ad9069b8643009fc7762f01d041')
    req(any(isinstance(n,ast.ImportFrom) and n.module=='fix03_core' and any(x.name=='SOURCE_PINS' and x.asname in (None,'SOURCE_PINS') for x in n.names) for n in ast.parse(s7.read_text()).body),'STEP07 import contract changed')
    sp=source_pins(f7)
    req(set(sp)=={'stage6_additional_baselines.py','config.py','npy_table_io.py'},'STEP07 source pins schema')
    for name,h in sp.items():pin(project/name,h)
    pin(project/'run_prpad_threshold_sensitivity_fast.py','1f20464b1c2969ea9c46d8ecda5bbfa999ec0e4f60bb84f69d131838211d7c09')
    # utils is anchored to the captured source, not claimed to be an original historical pin.
    pin(project/'utils.py','de87a7814ac727e86451f2e564c40bb5309a49c40f7dea4777dd95bfdcd2af76')
    print('STEP07_SOURCE_PINS_PASS',len(sp)+1,'historical source files; captured importer/provider/utils pinned',flush=True)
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
    # Per-unit checkpoints written only to the new directory.
    for u in U:
        print('UNIT_START',u,flush=True);ud=out/u;ud.mkdir();unit=f[f.unit==u]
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
        fit=pd.DataFrame(W[allow],columns=daycols);fit['crop_id']=crops[allow];fit=fit[fit.crop_id.isin(set(unit.crop_label.astype(int)))]
        models,ms=orig.fit_iforest_models(fit,daycols,.10,42);ms['calendar_date']=ms.time.map(dict(zip(daycols,days)));ms.to_csv(ud/'iforest_fit_summary.csv',index=False);print('IFOREST_T2_FIT',u,len(models),flush=True)
        cleanrows=[];eventrows=[];br=[];replay=[]
        for file,ff in unit.groupby('file',sort=True):
            arr=None;pc=[]
            if (ff.cohort=='HOLD').any():
                path=root/u/'03_pixel_timeseries/chunks'/(Path(file).stem+'.npy');hs=[h for p,h in au['stage3_hashes'].items() if str(p).replace('\\','/').split('/')[-1]==path.name];req(len(hs)==1,'HOLD chunk hash missing');pin(path,hs[0]);arr=np.load(path,allow_pickle=False,mmap_mode='r');pc=sorted([c for c in arr.dtype.names if re.fullmatch(r't\d+',str(c))],key=lambda k:int(k[1:]))
            for uid,t in ff.groupby('case_uid',sort=True):
                t=t.sort_values('raw_index');r=t.iloc[0];n=len(t);req(t.raw_index.tolist()==list(range(n)) and n==len(maps[file]),'target index');i=lookup[(file,int(r.parcel_id))];crop=int(r.crop_label)
                if r.cohort=='DEV':x,ce,ed=devpixels(uid,r,u,n)
                else:
                    sel=arr[arr['parcel_id']==int(r.parcel_id)];req(len(sel)>0 and set(sel['crop_label'].astype(int))=={crop},'HOLD pixel identity');x=np.column_stack([sel[k] for k in pc[:n]]).astype(np.float32).astype(float);ce=sel['pixel_type'].astype(str)=='center';ed=sel['pixel_type'].astype(str)=='boundary'
                req(ce.any() and ed.any() and (ce|ed).all() and not (ce&ed).any(),'pixel mask '+uid)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning);medcurve=np.nanmedian(x[ce],axis=0);mean_curve=np.nanmean(x[ce],axis=0)
                req(np.allclose(medcurve,X[i,:n],atol=2e-5,rtol=2e-5,equal_nan=True) and np.allclose(mean_curve,A0[i,:n],atol=2e-5,rtol=2e-5,equal_nan=True),'Stage3/4 mismatch '+uid)
                mask=allow&(crops==crop);mask[i]=False;di=maps[file];dcols=[daycols[j] for j in di]
                ns,loc,sig=b.stats(Y[mask][:,di]) if r.cohort=='DEV' else (t.T2_n.to_numpy(int),t.T2_loc.to_numpy(float),t.T2_sigma.to_numpy(float))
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
                s0,c0=score_noif(x);meta=dict(cohort=r.cohort,unit=u,case_uid=uid,case_type=r.case_type)
                if r.case_type=='clean_control':
                    s0[:,3]=batch_if([c0],range(n))[0]
                    ar=bi.loc[[(uid,j) for j in range(n)],['T2_BA','T2_CS']].to_numpy(float);req(np.array_equal(s0[:,-2:],ar,equal_nan=True),'B clean BA/CS exact replay '+uid);replay.append(dict(**meta,rows=n*2,exact=True))
                    for j in range(n):cleanrows.append(dict(**meta,raw_index=j,**dict(zip(M,s0[j]))))
                    continue
                win=w.loc[uid];nw=np.array([int(j) for j in str(win.new_indices).split('|')],int);req(len(nw)==3 and np.array_equal(t.chronological_rank.to_numpy()[nw],np.arange(t.chronological_rank.to_numpy()[nw][0],t.chronological_rank.to_numpy()[nw][0]+3)),'C window rank');req('|'.join(t.calendar_date.to_numpy()[nw])==win.new_dates,'C window dates')
                zone=ce if r.case_type=='core_level_shift' else ed;results=[];curves=[c0]
                for d in D:
                    mk=np.zeros(x.shape,bool);mk[np.ix_(zone,nw)]=True;mk&=np.isfinite(x);v,cl=b.fixed(x,mk,d);oldcl=ci.loc[(uid,d)];req(all(abs(float(cl[k])-float(oldcl[k]))<=1e-10 for k in cl),'C clip replay '+uid);s,cv=score_noif(v);ar=ei.loc[[(uid,d,int(j)) for j in nw],['T2_BA','T2_CS']].to_numpy(float);req(np.array_equal(s[nw,-2:],ar,equal_nan=True),'C event BA/CS exact replay '+uid);replay.append(dict(**meta,rows=6,exact=True))
                    if r.case_type=='boundary_only':req(np.array_equal(v[ce],x[ce],equal_nan=True) and np.array_equal(cv,c0,equal_nan=True),'boundary changed core input '+uid)
                    results.append(s);curves.append(cv)
                # The three event slots are the only event observations scored by IForest.
                # Boundary-only perturbations additionally prove full core input equality.
                iz=batch_if(curves,nw);s0[:,3]=iz[0]
                for k,(d,s) in enumerate(zip(D,results),1):
                    s[:,3]=iz[k]
                    if r.case_type=='boundary_only':req(np.array_equal(s,s0,equal_nan=True),'boundary changes core score '+uid);br.append(dict(**meta,delta=d,pass_invariant=True))
                    for slot,j in enumerate(nw):eventrows.append(dict(**meta,delta=d,slot=slot,raw_index=int(j),**dict(zip(M,s[j]))))
            del arr
        pd.DataFrame(cleanrows).to_csv(ud/'clean.csv.gz',index=False);pd.DataFrame(eventrows).to_csv(ud/'events.csv.gz',index=False);pd.DataFrame(br).to_csv(ud/'boundary.csv',index=False);pd.DataFrame(replay).to_csv(ud/'replay.csv',index=False);print('UNIT_DONE',u,len(cleanrows),len(eventrows),flush=True)
    clean=pd.concat([read(out/u/'clean.csv.gz') for u in U],ignore_index=True);event=pd.concat([read(out/u/'events.csv.gz') for u in U],ignore_index=True);event['delta']=event.delta.round(8);rep=pd.concat([read(out/u/'replay.csv') for u in U]);req(len(clean)==13665 and len(event)==11520 and rep.rows.sum()==50370,'score totals');req(not clean.duplicated(hk).any() and not event.duplicated(['case_uid','delta','slot']).any(),'score keys')
    req(sum(len(read(out/u/'boundary.csv')) for u in U)==1920,'boundary checks')
    clean['common_valid']=np.isfinite(clean[M]).all(axis=1);event['common_valid']=np.isfinite(event[M]).all(axis=1);clean.to_csv(out/'six_method_clean_scores.csv.gz',index=False);event.to_csv(out/'six_method_event_scores.csv.gz',index=False);rep.to_csv(out/'BA_CS_replay.csv',index=False)
    def subset(keys):
        v=clean.merge(keys[hk],on=hk,validate='one_to_one');return v,v[np.isfinite(v[M]).all(axis=1)].copy()
    ca0,ca=subset(ck);dv0,dv=subset(dk);ho0,ho=subset(hh)
    req(ca.case_uid.nunique()==96 and dv.case_uid.nunique()==96 and ho.case_uid.nunique()==192,'lost whole clean case; report support failure')
    support=[]
    for name,x,y in [('CAL',ca0,ca),('DEV_BG',dv0,dv),('HOLD_BG',ho0,ho)]:
        for u in ['ALL']+U:
            xx=x if u=='ALL' else x[x.unit==u];yy=y if u=='ALL' else y[y.unit==u];support.append(dict(split=name,unit=u,original=len(xx),six_common=len(yy),**{m:int(np.isfinite(xx[m]).sum()) for m in M}))
    pd.DataFrame(support).to_csv(out/'support.csv',index=False)
    grid=read(B/'strict_threshold_grid.csv');Q=grid[grid.group=='T2_BA'].sort_values('q').q.to_numpy(float);req(len(Q)==101,'grid');b.Q=Q
    th=np.array([b.thresholds(ca[m]) for m in M]);pd.DataFrame([dict(method=m,q=float(q),threshold=float(v)) for m,t in zip(M,th) for q,v in zip(Q,t)]).to_csv(out/'threshold_grid.csv',index=False)
    # If all original calibration slots survive, BA/CS thresholds must exactly replay B.
    if len(ca)==3051:
        oldth=np.array([grid[grid.group==m].sort_values('q').threshold.to_numpy(float) for m in ('T2_BA','T2_CS')]);req(np.array_equal(th[-2:],oldth),'B calibration threshold exact replay')
    # Historical STEP07 primary: a slot invalid for ANY method is a miss for ALL methods; all 3 slots remain in denominator. Report individual-valid and common-event-only sensitivity separately.
    positive=event[event.case_type=='core_level_shift'];badall=set(cc.loc[cc.clip_gate_fail==1,'case_uid']);rng=np.random.default_rng(70729);rows=[];curve=[];boot=[];op=[]
    for cohort,bg in [('DEV',dv),('HOLD',ho)]:
        p0=positive[positive.cohort==cohort];req(p0.case_uid.nunique()==192 and len(set(p0.case_uid)-badall)==(142 if cohort=='DEV' else 113),'C common gate')
        for track in ('all_cases','new_per_dose','new_common_five'):
            for unit in ['ALL']+U:
                bg0=bg if unit=='ALL' else bg[bg.unit==unit];bids=sorted(bg0.case_uid.unique());bm,bn=b.matrix(bg0,bids,M,th);burden=bm.sum(0)/bn.sum();do_boot=unit=='ALL' and track in ('all_cases','new_common_five');shared=None;samples=[];point=[]
                if do_boot:
                    bw=b.weights(bg0,bids,a.bootstrap,rng);BC=(bw@bm.reshape(len(bids),-1)).reshape(-1,len(M),len(Q))/(bw@bn)[:,None,None]
                for d in D:
                    bad=set() if track=='all_cases' else set(cc.loc[(cc.delta==d)&(cc.clip_gate_fail==1),'case_uid']) if track=='new_per_dose' else badall
                    p=p0[(p0.delta==d)&~p0.case_uid.isin(bad)];p=p if unit=='ALL' else p[p.unit==unit];ids=sorted(p.case_uid.unique());req(len(ids)>0,'empty event stratum');pi,ni=b.matrix(p,ids,M,th);common=np.isfinite(p[M]).all(axis=1);pcommon=p[common];pp=p.copy();pp.loc[~common,M]=np.nan;pm,pn=b.matrix(pp,ids,M,th);req((pn==3).all() and np.array_equal(pn,ni),'planned event denominator');Y=pm.sum(0)/pn.sum();Yi=pi.sum(0)/pn.sum();Yc=np.array([(pcommon[m].to_numpy()[:,None]>t).mean(0) for m,t in zip(M,th)]) if len(pcommon) else np.full_like(Y,np.nan)
                    v=np.array([b.area(x,y) for x,y in zip(burden,Y)]);vc=np.array([b.area(x,y) for x,y in zip(burden,Yc)]);vi=np.array([b.area(x,y) for x,y in zip(burden,Yi)]);point.append(v)
                    for j,m in enumerate(M):
                        rows.append(dict(cohort=cohort,track=track,unit=unit,delta=d,method=m,cases=len(ids),planned=int(pn.sum()),common_event=len(pcommon),finite=int(np.isfinite(p[m]).sum()),background=len(bg0),pauc=v[j],pauc_common_event=vc[j],pauc_individual_planned=vi[j]))
                        for k,q in enumerate(Q):curve.append(dict(cohort=cohort,track=track,unit=unit,delta=d,method=m,q=q,burden=burden[j,k],detection=Y[j,k],common_event_detection=Yc[j,k],individual_planned_detection=Yi[j,k]))
                        for q in (.15,.20,.25):
                            k=int(np.argmin(abs(Q-q)));op.append(dict(cohort=cohort,track=track,unit=unit,delta=d,method=m,calibration_target=q,threshold=th[j,k],actual_burden=burden[j,k],detection=Y[j,k]))
                    if do_boot:
                        if shared is None:shared=(ids,b.weights(p,ids,a.bootstrap,rng))
                        req(ids==shared[0],'bootstrap case set changed');pw=shared[1];YC=(pw@pm.reshape(len(ids),-1)).reshape(-1,len(M),len(Q))/(pw@pn)[:,None,None];vv=np.array([[b.area(x,y) for x,y in zip(bb,yy)] for bb,yy in zip(BC,YC)]);samples.append(vv)
                if do_boot:
                    for dose,pt,ss in zip(D+['mean'],point+[np.mean(point,axis=0)],samples+[np.mean(samples,axis=0)]):
                        for j,m in enumerate(M[:-1]):
                            zz=ss[:,-1]-ss[:,j];zz=zz[np.isfinite(zz)];lo,hi=np.quantile(zz,[.025,.975]) if len(zz) else (np.nan,np.nan);boot.append(dict(cohort=cohort,track=track,dose=dose,contrast='CS_minus_'+m,estimate=pt[-1]-pt[j],ci_low=lo,ci_high=hi,supported=len(zz),replicates=a.bootstrap))
    rr=pd.DataFrame(rows);rr.to_csv(out/'six_method_pauc.csv',index=False);pd.DataFrame(curve).to_csv(out/'curves.csv.gz',index=False);pd.DataFrame(op).to_csv(out/'calibrated_operating_points.csv',index=False);pd.DataFrame(boot).to_csv(out/'bootstrap.csv',index=False)
    summary=rr.groupby(['cohort','track','unit','method'],as_index=False).agg(mean_pauc=('pauc',lambda x:float(x.mean()) if x.notna().all() else np.nan),mean_common_event_pauc=('pauc_common_event',lambda x:float(x.mean()) if x.notna().all() else np.nan),mean_individual_planned_pauc=('pauc_individual_planned',lambda x:float(x.mean()) if x.notna().all() else np.nan),doses=('delta','nunique'));summary.to_csv(out/'five_dose_mean.csv',index=False)
    pd.DataFrame([dict(path=p,sha256=h) for p,h in inputs.items()]).to_csv(out/'input_sha256.csv',index=False)
    save(out/'status.json',dict(status='F02_COMPLETE',cohorts=1152,windows=768,bootstrap=a.bootstrap,calibration_slots=len(ca),dev_background_slots=len(dv),hold_background_slots=len(ho),limits=['T2 exact-date reference, original STEP07 baseline definitions used in both cohorts; DEV exploratory and IF fit includes non-HOLD DEV reference rows.','No new parameter selection, no window reselection. All calibration uses only original 96 controls, all-six support.','BA/CS historical invalid mask retained; other methods retain own source-defined scale and fit rules.','Primary follows STEP07: any-method invalid event is a miss for all six; denominator is all planned slots. Individual-valid planned and common-event-only pAUC reported separately.','Conditional on fixed calibration; no extrapolation. Bootstrap intervals unadjusted; fixed-target operating points are not equal realized burdens. Primary bootstrap uses all-six common-valid numerator.','F01/F03 source capture is read-only, not execution. F01 and F03 still pending.']))
    print('F02_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--stagea',type=Path,required=True);p.add_argument('--stageb',type=Path,required=True);p.add_argument('--stagec',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--bootstrap',type=int,default=10000);run(p.parse_args())
