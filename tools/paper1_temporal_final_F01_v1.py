#!/usr/bin/env python3
"""F01: date-corrected spatial response, historical algorithm semantics, read-only inputs."""
import argparse, hashlib, json, re, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
warnings.filterwarnings('ignore',category=RuntimeWarning)
SOURCE_PINS={'stage6_anomaly_detection.py': 'd2a374378169caf5049d8d49f6bf6dd55d0d4608eb2913ac59d992cfb42fefc6', 'stage6_ba_prpad.py': '02d0a950b06fae2644cf6530d1e4436b338204c57be72bad121f19e76d140338', 'stage6_additional_baselines.py': 'abd2e3a443ad7b958aa97ed3f0926f8191ba7b84acb596e14cb92bfe0ffebde9', 'run_prpad_threshold_sensitivity_fast.py': '1f20464b1c2969ea9c46d8ecda5bbfa999ec0e4f60bb84f69d131838211d7c09', 'config.py': 'cee80f17f9597e19f3e296474a6cc01a34f05e49a4b88252e96ac4220a2bc4aa', 'utils.py': 'de87a7814ac727e86451f2e564c40bb5309a49c40f7dea4777dd95bfdcd2af76', 'npy_table_io.py': '803be7be836da6e602c09e48d53dd61254e43cdd65d8d20396da69ebed921d7e', 'stage4_parcel_timeseries.py': 'c72e6dd933c8921fa4d2b47811f1d5be0537a8c0029c60d94fd5e10c43518165', 'build_common_parcel_summary_v2.py': '4c08a078174297a07c4bb89b684f871bfd1fa2dfea628cff8ec2722203d957ff'}
F02_PINS={'input_sha256.csv': '3ceaf3fd5c440addc65b5781f654c18f6f3ee7b90ce16417e9338d2a3c72b10f', 'status.json': '1f3eaef11eb8f75252f6058271f0964df38ca34770a9017dfa18e0ebf8ccd298'}
COMMON_PINS={'common_set_audit.json': '5b758a6754b22e0676a23ef5c5c4f7d3d24d0ea875d4fa7c8d077961974f4284', 'common_set_by_unit.csv': '093b80224326d5818b86e3899cd5f002a0aa58797533e79c1dd5ae6153073c0b', 'common_set_exclusion_report.csv': '9ac28cec374ffc10a36aae491e94f1125e2541cec75837de7f184dc36d372f06', 'common_set_overall_macro_summary.csv': '1566055b1edf752c28ebdedec28a73979607c1d84d0403af44ba4b21ecfb1f5b', 'common_set_pooled_summary.csv': 'bd6fd446275f9759420d7376ce04713beecce8fadf9e63e00cf2b3a2cafde150', 'common_set_year_macro_summary.csv': '5da53d00ef0723209b0f7e70acb6933ee4eea19fb56583542fb97d1d112b7886', 'common_set_year_region_method_summary.csv': '762cd420e311c980fa6f5345bab67effc096d7e5c7b6461607b68461c127b186'}
U=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
COUNTS=dict(zip(U,[15615,34189,16069,15568,33924,16163]))
M=['MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime','BA-PRPAD']
DIRS=dict(zip(M,['06_anomaly_k2.0','06_prpad_mad_k2.0','06_extra_parcel_meanstd_k2p0_tau0p4','06_extra_iforest_time_contam0p1_tau0p4','06_ba_prpad_k2p0_tau0p4_bw1p5']))
MET=['center','boundary','all_pixel','parcel']; EPS=1e-6
CASES={'2019_TCG':(1039730,13,150,107,43),'2020_TCG':(1530037,11,443,264,179),'2020_TCF':(1590591,12,177,104,73)}
COMMON_DIR='common_set_summary_2019-2020_TCG-TCF-TDG_6units'
COMMON_MANIFEST_SHA='7d3b5c5d20424a4aec5d325f80fd1ac8af55eaee959871eb95e6c915e5646bd2'

def req(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def csv(p): return pd.read_csv(p,float_precision='round_trip')
def js(p): return json.loads(Path(p).read_text())
def filename(x): return str(x).replace('\\','/').rsplit('/',1)[-1]
def keyframe(df):
    o=df.copy();o['year']=o.year.astype(str);o['region']=o.region.astype(str).str.upper();o['file']=o.file.map(filename);o['parcel_id']=o.parcel_id.astype('int64')
    o['parcel_uid']=o.year+'|'+o.region+'|'+o.file+'|'+o.parcel_id.astype(str)
    req(o.parcel_uid.is_unique,'duplicate full key');return o

def rate(a,v,axis=None):
    n=v.sum(axis=axis);s=(a&v).sum(axis=axis)
    return np.divide(s,n,out=np.full(np.shape(n),np.nan),where=n>0)

def median_without_sorted(s,idx):
    """Median after deleting one rank; idx=-1 means no deletion. s finite sorted."""
    idx=np.asarray(idx,int);out=np.full(idx.shape,np.nan)
    n=len(s)
    if n==0:return out
    keep=idx<0;out[keep]=np.median(s)
    if n>1:
        q=idx[~keep];m=n-1;lo=(m-1)//2;hi=m//2
        out[~keep]=(s[lo+(q<=lo)]+s[hi+(q<=hi)])/2
    return out

def loo_mad(v):
    """Exact order statistics, O(n log n); each target is omitted by rank."""
    v=np.asarray(v,float);valid=np.isfinite(v);s=np.sort(v[valid]);n=len(s)
    r=np.full(len(v),-1,int)
    if n:r[valid]=np.searchsorted(s,v[valid],side='left')
    loc=median_without_sorted(s,r);sc=np.full(len(v),np.nan)
    for m in np.unique(loc[np.isfinite(loc)]):
        z=loc==m;dev=np.sort(np.abs(s-m));d=np.full(z.sum(),-1,int);q=valid[z]
        if q.any():d[q]=np.searchsorted(dev,np.abs(v[z][q]-m),side='left')
        sc[z]=1.4826*median_without_sorted(dev,d)
    return loc,sc,n-valid.astype(int)

def loo_mean(v,fallback=False):
    """Float64 centered moments; historical fallback when <5 for ParcelMeanSTD."""
    v=np.asarray(v,float);ok=np.isfinite(v);n=int(ok.sum());cnt=n-ok.astype(int)
    if not n:return np.full(v.shape,np.nan),np.full(v.shape,np.nan),cnt
    mu=v[ok].mean();d=np.where(ok,v-mu,0.);s=d.sum();ss=(d*d).sum();a=s-d;b=ss-d*d
    if fallback:
        f=cnt<5;cnt=np.where(f,n,cnt);a=np.where(f,s,a);b=np.where(f,ss,b)
    off=np.divide(a,cnt,out=np.zeros_like(a),where=cnt>0)
    loc=np.where(cnt>0,mu+off,np.nan)
    var=np.divide(np.maximum(0,b-cnt*off*off),cnt-1,out=np.zeros_like(b),where=cnt>1)
    sd=np.sqrt(var);sd=np.where(cnt>0,sd,np.nan)
    return loc,sd,cnt

def floor_scale(v,all_small=False):
    return np.where(~np.isfinite(v)|((v<EPS) if all_small else (v==0)),EPS,v)

def readarr(p): return np.load(p,allow_pickle=False,mmap_mode='r')
def tcols(a): return sorted([n for n in a.dtype.names if re.fullmatch(r't\d+',n)],key=lambda n:int(n[1:]))
def values(a,cols,clip=False):
    raw=np.column_stack([a[c] for c in cols]);x=raw.astype(float);bad=~np.isfinite(raw)
    if clip:bad|=(raw<np.asarray(-.1,dtype=raw.dtype))|(raw>np.asarray(1.,dtype=raw.dtype))
    x[bad]=np.nan;return x

def summarize(f,m,u,track,pop,common):
    q=f.loc[common,MET];req(len(q)>0 and np.isfinite(q.to_numpy()).all(),'nonfinite summary')
    a=q.mean();diff=q.all_pixel-q.parcel
    return dict(unit=u,method=m,track=track,population=pop,n_parcels=len(q),**a.to_dict(),BBI=a.boundary-a.center,PPD_region_abs=abs(a.all_pixel-a.parcel),PPD_mean_parcel_abs=diff.abs().mean(),PPD_signed_mean=diff.mean(),BFAC_rate_ratio=a.boundary/a.all_pixel if a.all_pixel else np.nan)

def common_keys(tab):
    return set.intersection(*[set(f.index[np.isfinite(f[MET].to_numpy()).all(1)]) for f in tab.values()])

def overall(rows):
    x=pd.DataFrame(rows);cols=MET+['BBI','PPD_region_abs','PPD_mean_parcel_abs','PPD_signed_mean','BFAC_rate_ratio'];g=x.groupby(['track','population','method'],sort=False)
    return g[cols].mean().join(g.n_parcels.sum()).reset_index()

def run(a):
    base=a.base.resolve();out=a.out.resolve();A=a.stagea.resolve();F=a.f02.resolve();project=base/'baidu_download/BA_PRPAD_repro_final_v1';root=project/'output_npy_v1';common=root/COMMON_DIR
    req(out.parent==base and out.name.startswith('PAPER1_TEMPORAL_FINAL_F01_') and out.is_dir() and set(p.name for p in out.iterdir())<= {'audit.log','audit.pid'},'unsafe or nonfresh out')
    inputs={}
    def pin(p,expected=None,kind='current_snapshot'):
        p=Path(p);k=str(p)
        if k in inputs:
            if expected is not None:req(inputs[k]['sha256']==expected,'conflicting pin '+k)
            return p
        h=sha(p);req(expected is None or h==expected,'SHA mismatch '+k);st=p.stat();inputs[k]=dict(path=k,sha256=h,anchor=kind if expected is None else 'archive_sha256',bytes=st.st_size,mtime_ns=st.st_mtime_ns);return p
    for k,h in F02_PINS.items():pin(F/k,h)
    req(js(F/'status.json')['status']=='F02_COMPLETE','F02 incomplete')
    pins=dict(zip(csv(F/'input_sha256.csv').path,csv(F/'input_sha256.csv').sha256))
    def hist(p):
        req(str(p) in pins,'missing F02 archive pin '+str(p));return pin(p,pins[str(p)])
    hist(A/'source_date_mapping.csv.gz');hist(A/'status.json');req(js(A/'status.json')['status']=='STAGE_A_COMPLETE','A incomplete')
    dates=csv(A/'source_date_mapping.csv.gz');req(len(dates)==1810 and not dates.duplicated(['unit','file']).any(),'A date map shape')
    for k,h in SOURCE_PINS.items():pin(project/k,h)
    for k,h in COMMON_PINS.items():pin(common/k,h)
    manifest=keyframe(pd.DataFrame(readarr(pin(common/'common_set_parcel_manifest.npy',COMMON_MANIFEST_SHA))))
    req(len(manifest)==131401,'old common count')
    archived=csv(common/'common_set_year_region_method_summary.csv');archives={};oldrows=[];oldsets={}
    # Rebuild the complete historical common set directly from the five tables.
    for u in U:
        tables={}
        for m in M:
            p=pin(root/u/DIRS[m]/'pixel_vs_parcel_anomaly_comparison.npy');d=keyframe(pd.DataFrame(readarr(p))).set_index('parcel_uid');d2=pd.DataFrame(index=d.index)
            for c,candidates in zip(MET,[['center','center_overall_anomaly_rate','center_anomaly_rate'],['boundary','boundary_overall_anomaly_rate','boundary_anomaly_rate'],['all_pixel','all_overall_anomaly_rate','all_pixel_anomaly_rate'],['parcel','parcel_overall_anomaly_rate','parcel_anomaly_rate']]):
                k=next((k for k in candidates if k in d),None);req(k is not None,'schema '+m+' '+c);d2[c]=pd.to_numeric(d[k],errors='raise')
            tables[m]=d2
        old=common_keys(tables);want=set(manifest.loc[(manifest.year+'_'+manifest.region)==u,'parcel_uid']);req(old==want,'old common identity mismatch '+u)
        for m in M:
            r=summarize(tables[m],m,u,'T0_ARCHIVE','old_common',sorted(old));s=archived[(archived.year.astype(str)+'_'+archived.region==u)&(archived.method==m)];req(len(s)==1,'old summary key');s=s.iloc[0];req(int(s.n_parcels)==len(old),'old count')
            for k in MET+['BBI','PPD_region_abs','PPD_mean_parcel_abs','PPD_signed_mean','BFAC_rate_ratio']:req(np.isclose(r[k],s[k],atol=1e-12,rtol=0,equal_nan=True),'old summary mismatch '+u+' '+m+' '+k)
            oldrows.append(r)
        archives[u]=tables;oldsets[u]=old
    pd.DataFrame(oldrows).to_csv(out/'historical_replay.csv',index=False);print('HISTORICAL_COMMON_REPLAY_PASS',sum(map(len,oldsets.values())),flush=True)
    rows=list(oldrows);allframes=[];members=[];covers=[];case_rows=[];case_trajectories=[];replay_rows=[]
    for u in U:
        print('UNIT_START',u,flush=True);ud=root/u;r4=ud/'04_parcel_timeseries';r3=ud/'03_pixel_timeseries'
        # Core tables have historical pins (STEP07/F02). Boundary/all use new input snapshots plus Stage3 aggregate replay below.
        am=readarr(hist(r4/'parcel_center_timeseries_mean.npy'));ar=readarr(hist(r4/'parcel_center_timeseries_median.npy'));ab=readarr(pin(r4/'parcel_boundary_timeseries_mean.npy'));aa=readarr(pin(r4/'parcel_all_timeseries_mean.npy'))
        cols=tcols(am);req(cols==tcols(ar)==tcols(ab)==tcols(aa),'stage4 time schema');n=len(am);T=len(cols);req(n==COUNTS[u],'candidate count')
        keys=keyframe(pd.DataFrame({k:am[k] for k in ['year','region','file','parcel_id','crop_label']}));uid=keys.parcel_uid.to_numpy();req(set(keys.year+'_'+keys.region)=={u},'unit identity')
        def align(a):
            z=keyframe(pd.DataFrame({k:a[k] for k in ['year','region','file','parcel_id','crop_label']}));req(set(z.parcel_uid)==set(uid),'Stage4 key mismatch');ix=pd.Index(z.parcel_uid).get_indexer(uid);req(np.array_equal(z.crop_label.to_numpy()[ix],keys.crop_label.to_numpy()),'crop mismatch');return values(a,cols)[ix]
        mean_raw=values(am,cols);med_raw=align(ar);bound=align(ab);allv=align(aa);mean=values(am,cols,clip=True);med=med_raw.copy()
        med[(med<float(np.float32(-.1)))|(med>1.)]=np.nan
        crop=keys.crop_label.to_numpy();files=keys.file.to_numpy()
        dd=dates[dates.unit==u];mapping={filename(r.file):str(r.dates).split('|') for r in dd.itertuples()};req(set(mapping)==set(files),'date map identities '+u)
        day=np.full((n,T),'',dtype='U10')
        for f,ii in keys.groupby('file',sort=False).indices.items():
            ds=mapping[f];req(len(ds)<=T and len(ds)==len(set(x[:10] for x in ds)),'duplicate day/length '+f);day[ii,:len(ds)]=[x[:10] for x in ds];req(not any(np.isfinite(x[ii,len(ds):]).any() for x in (mean,med,bound,allv)),'finite Stage4 beyond NC '+f)
        # Each date/crop group contains at most one row per parcel, including rows with missing core value.
        i,j=np.where(day!='');g=pd.DataFrame({'i':i,'j':j,'crop':crop[i],'date':day[i,j]});size=keys.groupby('crop_label').size().to_dict();eligible=np.array([size[c]>=4 for c in crop]);
        loc_mean=np.full((n,T),np.nan);sd_mean=loc_mean.copy();loc_mad_mean=loc_mean.copy();sd_mad_mean=loc_mean.copy();loc_ba=loc_mean.copy();sd_ba=loc_mean.copy();ref_n_mean=np.zeros((n,T),int);ref_n_ba=ref_n_mean.copy();extra_loc=loc_mean.copy();extra_sd=loc_mean.copy();ifpred=[loc_mean.copy() for _ in range(3)];models=0
        for (c,d),q in g.groupby(['crop','date'],sort=True):
            ii=q.i.to_numpy();jj=q.j.to_numpy();v=mean[ii,jj];w=med[ii,jj];v_raw=mean_raw[ii,jj]
            lm,sm,nm=loo_mean(v);lr,sr,_=loo_mad(v);lb,sb,nb=loo_mad(w);le,se,_=loo_mean(v_raw,True)
            ref_n_mean[ii,jj]=nm;ref_n_ba[ii,jj]=nb;extra_loc[ii,jj]=le;extra_sd[ii,jj]=floor_scale(se,True)
            if size[c]>=4:
                loc_mean[ii,jj]=lm;sd_mean[ii,jj]=floor_scale(sm);loc_mad_mean[ii,jj]=lr;sd_mad_mean[ii,jj]=floor_scale(sr);loc_ba[ii,jj]=lb;sd_ba[ii,jj]=floor_scale(sb)
            z=v_raw[np.isfinite(v_raw)]
            if len(z)>=5:
                model=IsolationForest(n_estimators=100,contamination=.10,random_state=42,n_jobs=1).fit(z.reshape(-1,1));models+=1
                # Batch all 3 zones; preserve the original predict() decision, including ties.
                for dest,x in zip(ifpred,(mean_raw,bound,allv)):
                    xx=x[ii,jj];ok=np.isfinite(xx)
                    if ok.any():dest[ii[ok],jj[ok]]=(model.predict(xx[ok,None])==-1).astype(float)
        print('IFOREST_T2_FIT',u,models,flush=True)
        legacy={};supported={}
        # Local pixel metrics from archived tables (identical date-independent definitions).
        for m,l,s in [('MeanSTD',loc_mean,sd_mean),('MedianMAD',loc_mad_mean,sd_mad_mean)]:
            f=archives[u][m].reindex(uid).copy();q=np.isfinite(mean);v=q&np.isfinite(l);z=(abs(mean-l)>2*s)&v
            f['parcel']=rate(z,q,1);f.loc[~eligible,'parcel']=np.nan;legacy[m]=f
            h=f.copy();h['parcel']=rate(z,v,1);supported[m]=h
            covers.append(dict(unit=u,method=m,zone='parcel',target_valid=int(q[eligible].sum()),reference_supported=int(v.sum()),ref_1_or_2=int((v&(ref_n_mean<3)).sum())))
        for m in ['ParcelMeanSTD','IForestTime']:
            f=pd.DataFrame(index=uid)
            for col,x,pred in zip(MET[:3],(mean_raw,bound,allv),ifpred):
                q=np.isfinite(x)
                if m=='IForestTime':v=np.isfinite(pred);z=pred==1
                else:v=q&np.isfinite(extra_loc);z=np.divide(abs(x-extra_loc),extra_sd,out=np.full_like(x,np.nan),where=v)>2
                f[col]=rate(z,v,1);covers.append(dict(unit=u,method=m,zone=col,target_valid=int(q.sum()),reference_supported=int(v.sum()),ref_1_or_2=None))
            f['parcel']=f['center'];legacy[m]=f;supported[m]=f.copy()
        # BA pixel responses streamed once; replay Stage4 aggregates and T0 on fixed cases.
        b1=np.full((n,4),np.nan);b2=b1.copy();seen=np.zeros(n,bool);maxerr=0.;cnt=0;bcov=np.zeros((2,4),dtype=np.int64);loccov=0;smallcov=0
        man=readarr(pin(r3/'chunk_manifest.npy'));req(len(man)==len(mapping),'chunk count')
        bykey={(f,int(p)):k for k,(f,p) in enumerate(zip(files,keys.parcel_id))}
        for k,mr in enumerate(man):
            rel=Path(str(mr['chunk_file']).replace('\\','/'));req(not rel.is_absolute() and '..' not in rel.parts,'unsafe chunk path');p=r3/rel
            ar3=readarr(pin(p,pins.get(str(p))));req(tcols(ar3)==cols and len(ar3)==int(mr['row_count']),'chunk schema/rows '+str(p));f=filename(mr['source_file']);req(f in mapping,'manifest file');req(set(map(filename,np.unique(ar3['file'])))=={f},'pixel patch identity');
            sort=np.argsort(ar3['parcel_id'],kind='stable');ids=ar3['parcel_id'][sort];splits=np.flatnonzero(np.diff(ids))+1
            for ix in np.split(sort,splits):
                pid=int(ar3['parcel_id'][ix[0]]);h=bykey[(f,pid)];req(not seen[h],'duplicate pixel group');seen[h]=True;cnt+=1
                q=ar3[ix];req(set(q['crop_label'].astype(int))=={int(crop[h])},'pixel crop mismatch');x=values(q,cols,clip=True);typ=q['pixel_type'].astype(str);ce=typ=='center';ed=typ=='boundary';req(ce.any() and ed.any() and (ce|ed).all(),'invalid masks')
                # verify current unpinned chunks by the frozen Stage4 aggregate values, not claim old byte hashes.
                for vv,expect in [(np.nanmean(x[ce],0),mean_raw[h]),(np.nanmedian(x[ce],0),med_raw[h]),(np.nanmean(x[ed],0),bound[h]),(np.nanmean(x,0),allv[h])]:
                    req(np.array_equal(np.isfinite(vv),np.isfinite(expect)),'stage4 aggregate validity '+str(uid[h]));er=np.abs(vv-expect);finite=np.isfinite(er);maxerr=max(maxerr,float(er[finite].max()) if finite.any() else 0.);req(np.allclose(vv,expect,rtol=2e-5,atol=2e-5,equal_nan=True),'Stage4 aggregate mismatch '+str(uid[h]))
                if not eligible[h]:continue
                valid=np.isfinite(x);support=valid&np.isfinite(loc_ba[h]);an=(abs(x-loc_ba[h])>2*sd_ba[h]*np.where(ce,1.,1.5)[:,None])&support
                for bi,(dst,mask) in enumerate([(b1,valid),(b2,support)]):
                    dst[h,:3]=[rate(an[z],mask[z]) for z in (ce,ed,np.ones(len(x),bool))];r=rate(an[ce],mask[ce],0);dst[h,3]=rate(r>=.4,np.isfinite(r));bcov[bi,:3]+=[mask[z].sum() for z in (ce,ed,np.ones(len(x),bool))];bcov[bi,3]+=np.isfinite(r).sum()
                loccov+=int((np.isfinite(med[h])&np.isfinite(loc_ba[h])).sum());smallcov+=int((np.isfinite(med[h])&np.isfinite(loc_ba[h])&(ref_n_ba[h]<3)).sum())
                if u in CASES and pid==CASES[u][0]:
                    _,t,tot,nc,ne=CASES[u];req(len(x)==tot and ce.sum()==nc and ed.sum()==ne,'fixed example geometry');req(t<len(mapping[f]),'fixed case slot')
                    # Compute original local maps with source definitions (MeanSTD float32 statistics, MedianMAD float64).
                    core=pd.DataFrame(x[ce].astype(np.float32));mu=core.mean().to_numpy();ss=core.std().fillna(0).replace(0,EPS).to_numpy();ml=np.nanmedian(x[ce],0);ms=floor_scale(1.4826*np.nanmedian(abs(x[ce]-ml),0));amap=(abs(x-mu)>2*ss)&valid;mmap=(abs(x-ml)>2*ms)&valid
                    oldref=med[(crop==crop[h])&(np.arange(n)!=h)];oldloc=np.nanmedian(oldref,axis=0);oldsd=floor_scale(1.4826*np.nanmedian(abs(oldref-oldloc),axis=0));oldan=(abs(x-oldloc)>2*oldsd*np.where(ce,1.,1.5)[:,None])&valid
                    for name,mask0 in [('MeanSTD',amap),('MedianMAD',mmap),('BA-PRPAD',oldan)]:
                        oldrates=np.array([rate(mask0[z],valid[z]) for z in (ce,ed,np.ones(len(x),bool))]);arch=archives[u][name].loc[uid[h],MET[:3]].to_numpy(float);req(np.allclose(oldrates,arch,atol=1e-12,rtol=0,equal_nan=True),'fixed case historical pixel replay '+str(uid[h])+' '+name)
                    for z in range(len(x)):
                        case_rows.append(dict(unit=u,file=f,parcel_id=pid,raw_index=t,date=mapping[f][t],x=int(q['x'][z]),y=int(q['y'][z]),pixel_type=typ[z],ndvi=x[z,t],MeanSTD=int(amap[z,t]),MedianMAD=int(mmap[z,t]),BA_PRPAD_T0=int(oldan[z,t]),BA_PRPAD=int(an[z,t]),BA_reference_supported=bool(support[z,t])))
                    for t0,dt in enumerate(mapping[f]):
                        case_trajectories.append(dict(unit=u,file=f,parcel_id=pid,raw_index=t0,date=dt,core_mean=mean[h,t0],core_median=med[h,t0],reference_median=loc_ba[h,t0],reference_sigma=sd_ba[h,t0],n_reference=ref_n_ba[h,t0],core_rate=float(rate(an[ce,t0],support[ce,t0])),boundary_rate=float(rate(an[ed,t0],support[ed,t0])),all_rate=float(rate(an[:,t0],support[:,t0]))))
            if (k+1)%50==0 or k+1==len(man):print('BA_CHUNKS',u,k+1,len(man),cnt,flush=True)
        req(seen.all(),'missing candidate pixel groups '+u);legacy['BA-PRPAD']=pd.DataFrame(b1,index=uid,columns=MET);supported['BA-PRPAD']=pd.DataFrame(b2,index=uid,columns=MET)
        for j,col in enumerate(MET):covers.append(dict(unit=u,method='BA-PRPAD',zone=col,target_valid=int(bcov[0,j]),reference_supported=int(bcov[1,j]),ref_1_or_2=smallcov if col=='parcel' else None))
        replay_rows.append(dict(unit=u,parcels=cnt,chunks=len(man),stage4_max_abs_error=maxerr,iforest_models=models,ba_supported_core_median_slots=loccov))
        for track,tab in [('T2_LEGACY',legacy),('T2_SUPPORTED',supported)]:
            current=common_keys(tab);old=oldsets[u];pair=current&old;req(current and pair,'empty common '+u)
            for k0 in sorted(current|old):members.append(dict(unit=u,track=track,parcel_uid=k0,old_common=k0 in old,new_common=k0 in current,paired=k0 in pair))
            for m in M:
                f=tab[m];req(((f[MET]>=0)|(f[MET].isna())).all().all() and ((f[MET]<=1)|(f[MET].isna())).all().all(),'rate bounds')
                for pop,ss0 in [('new_common',current),('paired_old_new',pair)]:
                    ids0=sorted(ss0);rows.append(summarize(f,m,u,track,pop,ids0));sel=f.loc[ids0,MET].reset_index(names='parcel_uid');sel['unit']=u;sel['method']=m;sel['track']=track;sel['population']=pop;allframes.append(sel)
                # Paired T0 on exactly the same old/new members; avoid membership-effect confounding.
                rows.append(summarize(archives[u][m],m,u,track+'_T0_PAIRED','paired_old_new',sorted(pair)))
                sel=archives[u][m].loc[sorted(pair),MET].reset_index(names='parcel_uid');sel['unit']=u;sel['method']=m;sel['track']=track+'_T0_PAIRED';sel['population']='paired_old_new';allframes.append(sel)
            print('COMMON',u,track,len(current),'paired',len(pair),flush=True)
        print('UNIT_DONE',u,flush=True)
    req(len(case_rows)==770 and len({(r['unit'],r['file'],r['parcel_id']) for r in case_rows})==3,'fixed case identity/geometry total')
    # Expected totals: 150+443+177=770.
    pd.DataFrame(rows).to_csv(out/'year_region_summary.csv',index=False);overall(rows).to_csv(out/'overall_macro_summary.csv',index=False)
    frame=pd.concat(allframes,ignore_index=True);frame.to_csv(out/'parcel_metrics.csv.gz',index=False,compression='gzip');pooled=[]
    for (track,pop,m),g in frame.groupby(['track','population','method'],sort=False):
        z=g.set_index('parcel_uid');pooled.append(summarize(z,m,'POOLED',track,pop,z.index))
    for m in M:
        z=pd.concat([archives[u][m].loc[sorted(oldsets[u]),MET] for u in U]);pooled.append(summarize(z,m,'POOLED','T0_ARCHIVE','old_common',z.index))
    pd.DataFrame(pooled).to_csv(out/'pooled_summary.csv',index=False);pd.DataFrame(members).to_csv(out/'common_membership.csv.gz',index=False,compression='gzip');pd.DataFrame(covers).to_csv(out/'reference_coverage.csv',index=False);pd.DataFrame(replay_rows).to_csv(out/'stage4_aggregate_replay.csv',index=False)
    pd.DataFrame(case_rows).to_csv(out/'fixed_case_pixels.csv',index=False);pd.DataFrame(case_trajectories).sort_values(['unit','date']).to_csv(out/'fixed_case_trajectories.csv',index=False)
    # Final input checks: read-only status and unchanged stat metadata, with full SHA for small/high-level files; chunk hashes were computed during reading.
    for k,r in inputs.items():
        p=Path(k);st=p.stat();req(st.st_size==r['bytes'] and st.st_mtime_ns==r['mtime_ns'],'input modified '+k)
        if '/03_pixel_timeseries/chunks/' not in k:req(sha(p)==r['sha256'],'input SHA changed '+k)
    pd.DataFrame(inputs.values()).to_csv(out/'input_sha256.csv',index=False)
    status=dict(status='F01_COMPLETE',historical_common=131401,candidates=sum(COUNTS.values()),units=6,primary='T2_LEGACY reproduces historical denominator conventions; T2_SUPPORTED excludes missing references for affected metrics; compare both and report coverage',limits=['Historical replay is exact table aggregation, not a full T0 detector rerun.','Some Stage3 chunks and boundary/all Stage4 tables lack original byte pins; current SHA snapshots and all parcel aggregate replay are used, not claimed as historical byte identity.','T2 uses float64 reference arithmetic; original MeanSTD uses float32 inputs, rare threshold ties may differ.','MeanSTD and MedianMAD local pixel rates reused; no T2 date dependence.','Historical MeanSTD/MedianMAD/BA denominator includes finite target observations lacking a reference, as non-alert; supported sensitivity excludes these; no claims of normality.','Minimum three references is a crop-group eligibility rule, not a per-date finite count; sparse same-date references are reported. ParcelMeanSTD retains original fallback including target when <5 references.','Spatial aggregate baselines are zone-curve rates, not pixel rates.','Three real examples fixed to original physical observations; no RGB or CS screening trajectories generated here; no true damage labels.','No F02 rerun, no F03 run, no formula or parameter search.'])
    (out/'status.json').write_text(json.dumps(status,indent=2));print('F01_COMPLETE',flush=True)

def selftest():
    rng=np.random.default_rng(42)
    for n in range(1,60):
        for typ in range(3):
            v=rng.normal(size=n);v[rng.random(n)<.15]=np.nan
            if typ==1:v=np.round(v,1)
            if typ==2:v[:]=.5
            l,s,c=loo_mad(v);lm,sm,cm=loo_mean(v)
            for i in range(n):
                w=np.delete(v,i);w=w[np.isfinite(w)];m=np.median(w) if len(w) else np.nan;sig=1.4826*np.median(abs(w-m)) if len(w) else np.nan
                req(np.isclose(l[i],m,atol=1e-12,equal_nan=True) and np.isclose(s[i],sig,atol=1e-12,equal_nan=True) and c[i]==len(w),'loo mad test')
                req(np.isclose(lm[i],w.mean() if len(w) else np.nan,atol=1e-12,equal_nan=True) and np.isclose(sm[i],w.std(ddof=1) if len(w)>1 else 0 if len(w) else np.nan,atol=1e-12,equal_nan=True) and cm[i]==len(w),'loo mean test')
    print('SELFTEST_PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path);p.add_argument('--stagea',type=Path);p.add_argument('--f02',type=Path);p.add_argument('--out',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args()
    if a.selftest:selftest()
    else:
        req(all([a.base,a.stagea,a.f02,a.out]),'required paths');run(a)
