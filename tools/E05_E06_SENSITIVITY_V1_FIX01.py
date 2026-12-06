#!/usr/bin/env python3
"""FIX01: E06 DEV coordinate recovery from frozen clean NPZ; E05 unchanged.
E05 spatial scale replacement / E06 DEV voting-fraction sensitivity.
Read-only frozen inputs; never change formal tau=.40 or any prior results.
Requires original PAPER1_FINAL_SUPPLEMENT_V1 helpers on server.
"""
import argparse, hashlib, json, sys, warnings, traceback, itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

BASE=Path('/data/sy/BA-PRAD')
U=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
MET=['center','boundary','all_pixel','parcel']; M=['BA-PRPAD','BA-PRPAD-CS']
TAUS=(.2,.3,.4,.5,.6); F=(.2,.4,.6,1.); D=(.15,.25); K=['case_uid','raw_index']
STATUS={'stagea':'0815ce76414a2dc66bd3b5b785d4dff1a30e16b75c9ed33c2f79739fb901b910','stageb':'c956dafbb3ec3a567aa39f83f133287d1e293a9a3efee1013a98c779deeee330','stagec':'e66c8222dea55654f612174b6e3d445a43b4937fc3c0feafafbd3ae084092e21','f01':'04d4c655d4364808b3f7df5aa07d682da0934f6183c7639c02aad121b6952d00','f02':'1f3eaef11eb8f75252f6058271f0964df38ca34770a9017dfa18e0ebf8ccd298'}
DATE_SHA='004d4120ae810f2ed152d66abbe68438072d9e9a1f53ad6ecfb83ef33fe06478'
GRID_SHA='36be995d1b43c24af2417cde8354336330460748225c7f050a294c6e5db6b5c3'
S01_FIX='S01_FIX01_20261205_150114'

def req(ok,msg):
    if not bool(ok): raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return pd.read_csv(p,float_precision='round_trip')
def eq(a,b,atol=1e-12):return np.allclose(a,b,rtol=0,atol=atol,equal_nan=True)
def save(d,p):pd.DataFrame(d).to_csv(p,index=False)
def pin(p,h):
    req(Path(p).is_file() and sha(p)==h,'missing or SHA mismatch '+str(p));return Path(p)
def rate(a,v,axis=None):
    n=v.sum(axis=axis);return np.divide((a&v).sum(axis=axis),n,out=np.full(np.shape(n),np.nan),where=n>0)
def floor(s):return np.where(~np.isfinite(s)|(s==0),1e-6,s)

def resolve(a,need):
    # Resolve the original input paths from the existing S03 manifest, never latest by mtime.
    manifest=a.run_dir/'S03/input_sha256.csv'; man=read(manifest) if manifest.is_file() else pd.DataFrame(columns=['path','sha256'])
    for k in need:
        p=getattr(a,k)
        if p is None:
            z=man[(man.sha256==STATUS[k])&man.path.map(lambda x:Path(x).name=='status.json')].path.unique()
            valid=[Path(x).parent for x in z if Path(x).is_file()]
            if len(valid)==1:p=valid[0]
            else:
                # F01 is not necessarily a dependency of S03. Search small PAPER1 run directories only.
                hits=[]
                for d in a.base.glob('PAPER1*'):
                    if d.is_dir():
                        for f in d.rglob('status.json'):
                            if sha(f)==STATUS[k]:hits.append(f.parent)
                hits=sorted(set(hits));req(len(hits)==1,f'{k}: missing/ambiguous {hits}; pass --{k} explicitly');p=hits[0]
        p=Path(p).resolve();pin(p/'status.json',STATUS[k]);req(p!=a.out and p not in a.out.parents,'output within input '+str(p));setattr(a,k,p)
    req(a.src.is_dir(),'missing supplement source directory '+str(a.src));sys.path.insert(0,str(a.src))

def spatial_metrics(x,ce,loc,raw,actual):
    v=np.isfinite(x); supported=v&np.isfinite(loc); repl=np.isfinite(loc)&((raw==0)|~np.isfinite(raw))
    strict=np.isfinite(loc)&np.isfinite(raw)&(raw>0)
    req(not (np.isfinite(raw)&(raw<0)).any(),'negative MAD')
    residual=abs(x-loc); s=floor(raw); a=(residual>2*s)&supported; b=(residual>2*s*np.where(ce,1.,1.5)[:,None])&supported
    req(np.array_equal(a[ce],b[ce]) and not (b&~a).any(),'weight invariance')
    masks={'legacy':v,'location_supported':supported,'drop_replacement_only':v&~repl,'strict_positive_supported':v&strict}
    rows=[]
    for track,mask in masks.items():
        for w,z in [(1.,a),(1.5,b)]:
            r=rate(z[ce],mask[ce],0)
            rows.append(dict(mask=track,weight=w,**dict(zip(MET,[float(rate(z[k],mask[k])) for k in (ce,~ce,np.ones(len(x),bool))]+[float(rate(r>=.4,np.isfinite(r)))]))))
    # Counts: parcel-date, never pixel-date. Record both all acquisitions and target-supported ones.
    target=v.any(0);core=v[ce].any(0);lf=np.isfinite(loc);zero=lf&(raw==0);nonfinite=lf&~np.isfinite(raw)
    cnt={}
    for name,den in [('acquired',actual),('target_valid',actual&target),('core_valid',actual&core)]:
        cnt[name+'_n']=int(den.sum())
        for tag,m in [('loc_valid',lf),('loc_missing',~lf),('zero',zero),('nonfinite',nonfinite),('replaced',repl),('strict',strict)]:cnt[name+'_'+tag]=int((den&m).sum())
    for k,zone in [('core',ce),('boundary',~ce)]:
        cnt[k+'_valid_pixel_dates']=int((v[zone]&actual).sum());cnt[k+'_replaced_pixel_dates']=int((v[zone]&repl&actual).sum())
        for w,z in [('w1',a),('w15',b)]:
            cnt[k+'_'+w+'_responses']=int((z[zone]&actual).sum());cnt[k+'_'+w+'_replacement_responses']=int((z[zone]&repl&actual).sum())
    return rows,cnt

def spatial_unit(job):
    u,base,fp,A,out,src=job;sys.path.insert(0,str(src));import f01_source as f
    root=base/'baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1'/u
    pins=read(fp/'input_sha256.csv').set_index('path');req(pins.index.is_unique,'duplicate F01 pins');checked=[]
    def load(p):
        req(str(p) in pins.index,'unpinned F01 input '+str(p));r=pins.loc[str(p)];req(p.stat().st_size==int(r['bytes']),'size mismatch '+str(p));pin(p,r.sha256);checked.append(dict(path=str(p),sha256=r.sha256));return f.readarr(p)
    r4=root/'04_parcel_timeseries';r3=root/'03_pixel_timeseries';am=load(r4/'parcel_center_timeseries_mean.npy');ar=load(r4/'parcel_center_timeseries_median.npy');cols=f.tcols(am);req(cols==f.tcols(ar),'time schema')
    keys=f.keyframe(pd.DataFrame({k:am[k] for k in ['year','region','file','parcel_id','crop_label']}));uid=keys.parcel_uid.to_numpy();n=len(keys);T=len(cols);req(n==f.COUNTS[u],'candidate count')
    kr=f.keyframe(pd.DataFrame({k:ar[k] for k in ['year','region','file','parcel_id','crop_label']}));ix=pd.Index(kr.parcel_uid).get_indexer(uid);req((ix>=0).all() and np.array_equal(kr.crop_label.to_numpy()[ix],keys.crop_label.to_numpy()),'median alignment');med=f.values(ar,cols)[ix];med[(med<float(np.float32(-.1)))|(med>1.)]=np.nan
    dates=read(pin(A/'source_date_mapping.csv.gz',DATE_SHA));mapping={f.filename(r.file):str(r.dates).split('|') for r in dates[dates.unit==u].itertuples()};req(set(mapping)==set(keys.file),'date identities');day=np.full((n,T),'',dtype='U10')
    for file,ii in keys.groupby('file',sort=False).indices.items():
        ds=mapping[file];req(len(ds)<=T and len(ds)==len(set(x[:10] for x in ds)),'date length');day[ii,:len(ds)]=[x[:10] for x in ds];req(not np.isfinite(med[ii,len(ds):]).any(),'finite after dates')
    crop=keys.crop_label.to_numpy();i,j=np.where(day!='');g=pd.DataFrame(dict(i=i,j=j,crop=crop[i],date=day[i,j]));size=keys.groupby('crop_label').size().to_dict();l=np.full((n,T),np.nan);raw=l.copy()
    for (c,d),q in g.groupby(['crop','date'],sort=True):
        if size[c]>=4:
            ii=q.i.to_numpy();jj=q.j.to_numpy();ll,ss,_=f.loo_mad(med[ii,jj]);l[ii,jj]=ll;raw[ii,jj]=ss
    req(eq(f.floor_scale(raw),floor(raw),0),'original floor definition mismatch')
    membership=read(fp/'common_membership.csv.gz');membership=membership[membership.unit==u];want={t:set(membership.loc[(membership.track==t)&membership.new_common,'parcel_uid']) for t in ('T2_LEGACY','T2_SUPPORTED')};union=set.union(*want.values());req(union<=set(uid),'membership keys');bykey={(file,int(p)):k for k,(file,p) in enumerate(zip(keys.file,keys.parcel_id))};rows=[];counts=[];seen=set();man=load(r3/'chunk_manifest.npy')
    for k,mr in enumerate(man):
        rel=Path(str(mr['chunk_file']).replace('\\','/'));req(not rel.is_absolute() and '..' not in rel.parts,'unsafe chunk');a=load(r3/rel);file=f.filename(mr['source_file']);req(f.tcols(a)==cols and len(a)==int(mr['row_count']) and set(map(f.filename,np.unique(a['file'])))=={file},'chunk identity');sort=np.argsort(a['parcel_id'],kind='stable');ids=a['parcel_id'][sort]
        for ii in np.split(sort,np.flatnonzero(np.diff(ids))+1):
            if not len(ii):continue
            h=bykey[file,int(a['parcel_id'][ii[0]])];key=uid[h]
            if key not in union:continue
            req(key not in seen,'duplicate parcel');seen.add(key);q=a[ii];x=f.values(q,cols,True);typ=q['pixel_type'].astype(str);ce=typ=='center';req(ce.any() and (~ce).any() and (ce|(typ=='boundary')).all() and set(q['crop_label'].astype(int))=={int(crop[h])},'pixel identity');actual=day[h]!='';req(not np.isfinite(x[:,~actual]).any(),'finite padding')
            rr,cc=spatial_metrics(x,ce,l[h],raw[h],actual)
            if key in want['T2_LEGACY']:
                rows.extend(dict(unit=u,parcel_uid=key,population='legacy_fixed',**z) for z in rr);counts.append(dict(unit=u,parcel_uid=key,**cc))
            if key in want['T2_SUPPORTED']:
                rows.extend(dict(unit=u,parcel_uid=key,population='supported_original',**z) for z in rr if z['mask']=='location_supported')
        if (k+1)%50==0:print('E05_CHUNKS',u,k+1,len(man),flush=True)
    req(seen==union,'missing F01 members');save(rows,out/f'E05_{u}_parcel_metrics.csv.gz');save(counts,out/f'E05_{u}_counts.csv.gz');save(checked,out/f'E05_{u}_inputs.csv');print('E05_UNIT_PASS',u,len(counts),flush=True)

def summarize_e05(a):
    out=a.out;d=pd.concat([read(out/f'E05_{u}_parcel_metrics.csv.gz') for u in U],ignore_index=True);c=pd.concat([read(out/f'E05_{u}_counts.csv.gz') for u in U],ignore_index=True);req(len(c)==131401 and c.parcel_uid.is_unique,'primary 131401 membership')
    old=read(a.f01/'parcel_metrics.csv.gz');old=old[(old.method=='BA-PRPAD')&(old.population=='new_common')&old.track.isin(['T2_LEGACY','T2_SUPPORTED'])]
    v=d[(d.weight==1.5)&(((d.population=='legacy_fixed')&(d['mask']=='legacy'))|((d.population=='supported_original')&(d['mask']=='location_supported')))].copy();v['track']=np.where(v.population=='legacy_fixed','T2_LEGACY','T2_SUPPORTED');j=v.merge(old,on=['unit','parcel_uid','track'],suffixes=('_new','_old'),validate='one_to_one');req(len(j)==len(v)==len(old) and all(eq(j[m+'_new'],j[m+'_old']) for m in MET),'F01 per-parcel replay');print('E05_F01_REPLAY_PASS',len(j),flush=True)
    # Compare baseline on identical remaining parcel identities, in addition to full frozen cohort.
    v=d[d.population=='legacy_fixed'];p=v.pivot(index=['unit','parcel_uid'],columns=['mask','weight'],values=MET);rows=[]
    for mask in ['legacy','location_supported','drop_replacement_only','strict_positive_supported']:
        cols=[(m,mask,w) for m in MET for w in (1.,1.5)];keep=np.isfinite(p[cols]).all(axis=1);q=p.loc[keep];req(len(q)>0,'no comparable parcels '+mask)
        for population,xx in [('retained',q)]:
            for reportmask in dict.fromkeys(['legacy',mask]):
                for w in (1.,1.5):
                    for u in U:
                        g=xx.loc[xx.index.get_level_values('unit')==u];req(len(g)>0,'empty unit '+u)
                        r={m:float(g[(m,reportmask,w)].mean()) for m in MET};rows.append(dict(comparison_mask=mask,reported_mask=reportmask,unit=u,weight=w,n=len(g),**r))
    z=pd.DataFrame(rows);z['BBI']=z.boundary-z.center;z['abs_BBI']=abs(z.BBI);z.to_csv(out/'E05_unit_metrics.csv',index=False)
    q=z.groupby(['comparison_mask','reported_mask','weight'],as_index=False).agg(n=('n','sum'),**{m:(m,'mean') for m in MET});q['BBI']=q.boundary-q.center;q['abs_BBI']=abs(q.BBI);q.to_csv(out/'E05_macro_metrics.csv',index=False)
    p2=q.pivot(index=['comparison_mask','reported_mask'],columns='weight',values=['BBI','abs_BBI','center','boundary']);gain=pd.DataFrame({'absolute_BBI_reduction_pp':100*(p2['abs_BBI'][1.]-p2['abs_BBI'][1.5]),'signed_BBI_change_pp':100*(p2.BBI[1.5]-p2.BBI[1.]),'boundary_reduction_pp':100*(p2.boundary[1.]-p2.boundary[1.5]),'core_change_pp':100*(p2.center[1.5]-p2.center[1.])}).reset_index();gain.to_csv(out/'E05_boundary_weight_gain.csv',index=False)
    req(eq(gain.core_change_pp,0),'core changed by weight')
    num=[x for x in c if x not in ('unit','parcel_uid')];ct=c.groupby('unit')[num].sum();ct.loc['ALL']=ct.sum();ct=ct.reset_index();
    for den in ('acquired','target_valid','core_valid'):
        for tag in ('loc_valid','loc_missing','zero','nonfinite','replaced','strict'):ct[den+'_'+tag+'_pct']=100*ct[den+'_'+tag]/ct[den+'_n'].replace(0,np.nan)
        for tag in ('zero','nonfinite','replaced'):ct[den+'_'+tag+'_pct_of_loc_valid']=100*ct[den+'_'+tag]/ct[den+'_loc_valid'].replace(0,np.nan)
    ct.to_csv(out/'E05_replacement_counts.csv',index=False)
    # Optional independent S01 published comparison (both weights).
    anchor='F01 per-parcel replay';s01=a.s01
    if s01 is not None:
        s=read(s01/'overall_macro.csv');b=q[(q.comparison_mask=='legacy')&(q.reported_mask=='legacy')].merge(s[s.track=='T2_LEGACY'],on='weight',suffixes=('_new','_old'));req(len(b)==2 and all(eq(b[m+'_new'],b[m+'_old']) for m in MET+['BBI']),'S01 legacy macro replay');anchor+=' + S01 two weights'
    (out/'E05_status.json').write_text(json.dumps(dict(status='E05_COMPLETE',primary_parcels=len(c),anchor=anchor,limits=['Fixed original legacy parcel identities; paired retained support if exclusions cause undefined metrics. location_supported excludes missing location only; drop_replacement_only removes zero/nonfinite raw scale with finite location; strict_positive_supported also excludes missing location. Equal six-unit macro, not mean absolute parcel BBI. No new detection claim.']),indent=2));print('E05_COMPLETE',flush=True)

def scores(x,loc,sig,n,historical):
    valid=np.isfinite(loc)&np.isfinite(sig)&(sig>0)&(n>=10)&np.isfinite(x).any(0)&historical
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(x,axis=0);intra=1.4826*np.nanmedian(abs(x-med),axis=0)
    out=np.full((len(TAUS),x.shape[1],2),np.nan)
    for m,sc in enumerate((sig,np.hypot(sig,intra))):
        z=np.full(x.shape,np.nan);np.divide(abs(x-loc),sc,out=z,where=np.isfinite(x)&valid[None,:]);z=z.astype(np.float32).astype(float)
        for j in np.flatnonzero(valid):
            v=np.sort(z[:,j][np.isfinite(z[:,j])]);req(len(v)>0,'empty valid order statistic')
            for i,t in enumerate(TAUS):out[i,j,m]=v[len(v)-int(np.ceil(t*len(v)-1e-12))]
    req(np.array_equal(np.isfinite(out),np.broadcast_to(valid[None,:,None],out.shape)),'valid mask changed across tau');return out

def compact_order(coords,uid):
    # Same case-keyed S03 compact rule; fresh DEV masks, no use of HOLD masks.
    seed=int.from_bytes(hashlib.sha256(('S03|'+uid).encode()).digest()[:8],'little');rng=np.random.default_rng(seed);k=int(rng.integers(len(coords)));d=((coords-coords[k])**2).sum(1);return np.lexsort((coords[:,1],coords[:,0],d))
def mask_for(x,ce,nw,order,f):
    core=np.flatnonzero(ce);mask=np.zeros(x.shape,bool)
    for j in nw:
        cand=core[order[np.isfinite(x[core[order],j])]];k=int(np.ceil(f*len(cand)-1e-12));mask[cand[:k],j]=True
    req(not mask[~ce].any() and not (mask&~np.isfinite(x)).any(),'mask validity');return mask

def area(b,y):
    b=np.r_[0.,np.asarray(b,float)];y=np.r_[0.,np.asarray(y,float)]
    if not np.isfinite(b).all() or not np.isfinite(y).all():return np.nan
    i=np.argsort(b,kind='stable');b=b[i];y=y[i];x,idx=np.unique(b,return_index=True);v=np.maximum.accumulate(np.maximum.reduceat(y,idx))
    if x[-1]<.30-1e-12:return np.nan
    k=x<.30;xx=np.r_[x[k],.30];yy=np.r_[v[k],np.interp(.30,x,v)];return float(np.sum(np.diff(xx)*(yy[1:]+yy[:-1])*.5)/.30)

# FIX01: restore DEV coordinates from original checksum-pinned clean NPZ.
class DevCoordinates:
    def __init__(self, base, f02):
        self.base=Path(base); self.audit=[]
        man=read(pin(Path(f02)/'input_sha256.csv','3ceaf3fd5c440addc65b5781f654c18f6f3ee7b90ce16417e9338d2a3c72b10f'))
        self.init_manifest(man)
        # F02 itself used this exact case index and verified its historical hash.
        idx=self.base/'baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1/12_semisynthetic_benchmark_v1/generated_cases_v1/full_generated_case_index.csv'
        req(str(idx) in self.pins,'DEV case index missing from frozen F02 manifest '+str(idx))
        self.plan=read(pin(idx,self.pins[str(idx)]));req(len(self.plan)==576 and self.plan.case_uid.is_unique,'frozen DEV case index cardinality')
        req({'case_uid','clean_case_path','clean_case_sha256'}.issubset(self.plan.columns),'DEV index schema')
        self.plan=self.plan.set_index('case_uid',verify_integrity=True)
    def init_manifest(self,man):
        req({'path','sha256'}.issubset(man.columns) and man.path.is_unique,'F02 input manifest schema/duplicates')
        self.pins=dict(zip(man.path.astype(str),man.sha256.astype(str)))
        self.by_name={}
        for p,h in self.pins.items():
            self.by_name.setdefault(Path(p).name,[]).append((Path(p),h))
    def locate(self,row,unit):
        name=str(row.clean_case_path).replace(chr(92),'/').rsplit('/',1)[-1]
        h=str(row.clean_case_sha256);req(len(h)==64,'DEV index missing clean NPZ SHA')
        # Restrict to paths already recorded in F02; never pick an arbitrary recent copy.
        hits=[p for p,ph in self.by_name.get(name,[]) if ph==h and unit in p.parts and p.is_file()]
        req(len(hits)==1,f'DEV clean NPZ missing/ambiguous in F02 manifest: {name} {hits}')
        return pin(hits[0],h),h
    @staticmethod
    def extract(z,c):
        uid=str(c.uid);x=np.asarray(c.x,float);ce=np.asarray(c.ce,bool);n=int(c.n)
        req({'ndvi_clean','valid_mask','x','y','center_mask','boundary_mask','time_columns','case_uid','parcel_id','crop_label','source_file'}.issubset(z.files),'DEV NPZ missing coordinate/identity fields '+uid)
        req(str(z['case_uid'].item())==uid,'DEV NPZ case identity mismatch '+uid)
        req(int(z['parcel_id'].item())==int(c.r.parcel_id) and int(z['crop_label'].item())==int(c.r.crop_label),'DEV NPZ parcel/crop identity mismatch '+uid)
        fn=lambda v:str(v).replace(chr(92),'/').rsplit('/',1)[-1].removesuffix('.nc')
        req(fn(z['source_file'].item())==fn(c.r.file),'DEV NPZ source file mismatch '+uid)
        nd=np.asarray(z['ndvi_clean']);core=np.asarray(z['center_mask'],bool);edge=np.asarray(z['boundary_mask'],bool)
        req(nd.ndim>=2 and nd.shape[:-1]==core.shape==edge.shape and not (core&edge).any(),'DEV NPZ geometry shape '+uid)
        req(np.array_equal(np.asarray(z['valid_mask'],bool),np.isfinite(nd)),'DEV NPZ validity mismatch '+uid)
        req(n==x.shape[1] and nd.shape[-1]>=n and list(np.asarray(z['time_columns']).astype(str)[:n])==[f't{i+1}' for i in range(n)],'DEV NPZ time axis mismatch '+uid)
        take=core|edge
        frozen=nd[take,:n].astype(np.float32).astype(float)
        req(frozen.shape==x.shape and np.array_equal(frozen,x,equal_nan=True),'DEV NPZ versus adapter NDVI row order/value mismatch '+uid)
        req(ce.shape==(len(x),) and np.array_equal(core[take],ce),'DEV NPZ versus adapter core row order mismatch '+uid)
        if hasattr(c,'ed'):
            req(np.array_equal(edge[take],np.asarray(c.ed,bool)),'DEV NPZ versus adapter boundary row order mismatch '+uid)
        xx,yy=np.asarray(z['x']),np.asarray(z['y'])
        req(xx.shape==yy.shape==core.shape,'DEV NPZ x/y shape mismatch '+uid)
        xy=np.column_stack((xx[take],yy[take])).astype(float)
        req(np.isfinite(xy).all() and np.array_equal(xy,np.rint(xy)) and (xy>=0).all(),'DEV NPZ coordinates not finite nonnegative integers '+uid)
        coords=xy.astype(np.int64)
        req(coords.shape==(len(x),2) and len(np.unique(coords,axis=0))==len(coords),'DEV NPZ coordinates duplicate/malformed '+uid)
        return coords
    def get(self,c,unit):
        req(c.r.cohort=='DEV' and c.uid in self.plan.index,'coordinates requested outside frozen DEV '+str(c.uid))
        row=self.plan.loc[c.uid];p,h=self.locate(row,unit)
        with np.load(p,allow_pickle=False) as z:coords=self.extract(z,c)
        old=np.asarray(getattr(c,'coords',None));self.audit.append(dict(unit=unit,case_uid=c.uid,clean_npz=str(p),clean_sha256=h,adapter_coords_shape=str(old.shape),coordinate_order='x,y',pixels=len(coords),core_pixels=int(np.asarray(c.ce,bool).sum()),coordinate_sha256=hashlib.sha256(coords.astype('<i8').tobytes()).hexdigest(),ndvi_row_replay=True,core_row_replay=True))
        return coords

def e06(a):
    # Original S02 adapter (without IForest fitting); use exactly its reference reconstruction and controls.
    import f02_adapter as ad
    a.out.mkdir(parents=True,exist_ok=False) if not a.out.exists() else None
    for fn,h in {'six_method_clean_scores.csv.gz':'295d1ce9f44e2b3f7951d641ab01a75cc7d9c1765fc76070331b14292d3dc5af','six_method_event_scores.csv.gz':'6b05d8afd83b4be48b91173b781024bacdc2e6533ef62258084d67675efce5b7','input_sha256.csv':'3ceaf3fd5c440addc65b5781f654c18f6f3ee7b90ce16417e9338d2a3c72b10f'}.items():pin(a.f02/fn,h)
    ctx=ad.setup(a);devcoords=DevCoordinates(a.base,a.f02);Q=np.asarray(ctx.Q,float);req(len(Q)==101 and eq(Q,np.arange(101)/100),'original threshold grid')
    refgrid=read(pin(a.f02/'threshold_grid.csv',GRID_SHA));cr=[];er=[];clips=[];seen=set();maxerr=0.;idx4=TAUS.index(.4)
    def replay(x,y,label):
        nonlocal maxerr
        req(eq(x,y,1e-12),label+' score mismatch');v=np.isfinite(x)&np.isfinite(y)
        if v.any():maxerr=max(maxerr,float(abs(x[v]-y[v]).max()))
    for u in U:
        for c in ctx.cases(u,lambda uid,r:r.cohort=='DEV' and r.case_type in ('clean_control','core_level_shift')):
            req(c.r.cohort=='DEV' and c.uid not in seen,'duplicate/non-DEV case');seen.add(c.uid);x=np.asarray(c.x,float);ce=np.asarray(c.ce,bool);old=np.asarray(c.t.T0_valid,bool);sig=np.asarray(c.sig,float);loc=np.asarray(c.loc,float);n=np.asarray(c.ns,int)
            def sc(v):return scores(v[ce],loc,sig,n,old)
            pre=sc(x);orig=ctx.b.vote(x[ce],loc,sig,n);orig[~old]=np.nan;replay(pre[idx4],orig,'helper tau=.4 '+c.uid)
            if c.r.case_type=='clean_control':
                j=np.arange(c.n);replay(pre[idx4],ctx.fc.loc[[(c.uid,int(k)) for k in j],M].to_numpy(float),'F02 clean '+c.uid)
                for i,t in enumerate(TAUS):
                    for k in j:cr.append(dict(unit=u,case_uid=c.uid,raw_index=int(k),tau=t,**dict(zip(M,pre[i,k]))))
                continue
            nw=np.asarray(ad.window(ctx,c),int);req(len(nw)==3 and len(np.unique(nw))==3,'frozen event window')
            allcoords=devcoords.get(c,u);coords=allcoords[ce];order=compact_order(coords,c.uid)
            save(devcoords.audit,a.out/'E06_DEV_coordinate_audit.csv')
            for f in F:
                mask=mask_for(x,ce,nw,order,f)
                for d in D:
                    y,cl=ctx.b.fixed(x,mask,d);req(np.array_equal(x[~ce],y[~ce],equal_nan=True),'boundary changed');v=sc(y);req(np.array_equal(np.isfinite(pre),np.isfinite(v)),'reference or pixel validity changed')
                    if f==1.:replay(v[idx4,nw],ctx.fe.loc[[(c.uid,d,int(k)) for k in nw],M].to_numpy(float),'F02 full endpoint '+c.uid)
                    clips.append(dict(unit=u,case_uid=c.uid,fraction=f,delta=d,original_common_five=c.uid not in ctx.badall,**cl))
                    for i,t in enumerate(TAUS):
                        for k in nw:er.append(dict(unit=u,case_uid=c.uid,raw_index=int(k),tau=t,fraction=f,delta=d,original_common_five=c.uid not in ctx.badall,valid=bool(np.isfinite(v[i,k]).all()),valid_core_pixels=int(np.isfinite(x[ce,k]).sum()),intended_pixels=int(mask[:,k].sum()),mask_sha256=hashlib.sha256(np.asarray(allcoords[mask[:,k]],dtype='<i8').tobytes()).hexdigest(),**dict(zip(M,v[i,k]))))
        print('E06_UNIT_PASS',u,flush=True)
    req(len(devcoords.audit)==192 and len({r['case_uid'] for r in devcoords.audit})==192,'DEV coordinate audit cardinality');clean=pd.DataFrame(cr);event=pd.DataFrame(er);cl=pd.DataFrame(clips);req(len(seen)==384 and clean.case_uid.nunique()==192 and event.case_uid.nunique()==192 and len(event)==192*3*5*4*2,'DEV cardinality');req(not clean.duplicated(K+['tau']).any() and not event.duplicated(K+['tau','fraction','delta']).any(),'duplicate score keys');req(event.groupby(K+['fraction']).mask_sha256.nunique().max()==1,'mask changed across dose/tau')
    # Keep original F02 all-six common background slots, not a tau-specific selected subset.
    ca=clean.merge(ctx.ca[K],on=K,validate='many_to_one');dv=clean.merge(ctx.dv[K],on=K,validate='many_to_one');req(len(ca)==3051*5 and len(dv)==2647*5 and ca.case_uid.nunique()==dv.case_uid.nunique()==96 and set(ca.case_uid).isdisjoint(dv.case_uid),'96/96 frozen background support');req(np.isfinite(ca[M]).all().all() and np.isfinite(dv[M]).all().all(),'background validity')
    allids=set(event.case_uid);orig=set(event.loc[event.original_common_five,'case_uid']);strict=orig-set(cl.loc[cl.clip_gate_fail==1,'case_uid']);req(strict and len(orig)==142,'original DEV common-five count or empty joint-clipping subset');tracks={'all_cases':allids,'original_common_five':orig,'new_joint_clip':strict};gr=[];rows=[];cur=[];ops=[]
    for t in TAUS:
        th={m:np.quantile(ca.loc[ca.tau==t,m],1-Q,method='higher') for m in M}
        for m in M:
            if t==.4:replay(th[m],refgrid[refgrid.method==m].sort_values('q').threshold.to_numpy(float),'F02 threshold grid '+m)
            gr.extend(dict(tau=t,method=m,q=q,threshold=v) for q,v in zip(Q,th[m]))
        for tr,ids in tracks.items():
            for (f,d),g in event[(event.tau==t)&event.case_uid.isin(ids)].groupby(['fraction','delta']):
                for m in M:
                    bg=dv[dv.tau==t][m].to_numpy(float);burden=(bg[:,None]>th[m]).mean(0);det=(g[m].to_numpy(float)[:,None]>th[m])&g.valid.to_numpy(bool)[:,None];sens=det.mean(0);r=dict(track=tr,tau=t,fraction=f,delta=d,method=m,cases=len(ids),planned=len(g),valid=int(g.valid.sum()),background=len(bg));rows.append(dict(**r,pauc=area(burden,sens)))
                    cur.extend(dict(**r,q=q,burden=x,detection=y) for q,x,y in zip(Q,burden,sens))
                    for q in (.15,.20,.25):
                        k=int(np.argmin(abs(Q-q)));ops.append(dict(**r,target=q,threshold=th[m][k],actual_burden=burden[k],event_time=sens[k]))
    # F02 used planned denominator with method-specific finite scores (not all-six event intersection).
    # BA and CS share eligibility here, so the full-coverage tau=.4 points should also replay.
    f02p=read(pin(a.f02/'six_method_pauc.csv','5211f48eb77a4d9b73468dbd382d046c5bd5cac802e0c00bb425adbe3b9c1c40'))
    f02p=f02p[(f02p.cohort=='DEV')&(f02p.unit=='ALL')&f02p.delta.isin(D)&f02p.method.isin(M)&f02p.track.isin(['all_cases','new_common_five'])]
    r0=pd.DataFrame(rows);r0=r0[(r0.tau==.4)&(r0.fraction==1.)&r0.track.isin(['all_cases','original_common_five'])].copy();r0['track']=r0.track.replace({'original_common_five':'new_common_five'})
    rr=r0.merge(f02p,on=['track','delta','method'],suffixes=('_new','_old'),validate='one_to_one');req(len(rr)==len(r0)==len(f02p)==8 and eq(rr.pauc_new,rr.pauc_old) and np.array_equal(rr.planned_new,rr.planned_old) and np.array_equal(rr.background_new,rr.background_old),'F02 full endpoint pAUC replay');rr.to_csv(a.out/'E06_F02_endpoint_replay.csv',index=False)
    print('E06_F02_ENDPOINT_REPLAY_PASS',len(rr),flush=True)
    save(clean,a.out/'E06_clean_scores.csv.gz');save(event,a.out/'E06_event_scores.csv.gz');save(cl,a.out/'E06_clipping.csv');save(gr,a.out/'E06_threshold_grid.csv');save(rows,a.out/'E06_pauc.csv');save(cur,a.out/'E06_curves.csv.gz');save(ops,a.out/'E06_operating_points.csv')
    pp=pd.DataFrame(rows).pivot(index=['track','tau','fraction','delta','cases'],columns='method',values='pauc').reset_index();pp['CS_minus_BA']=pp[M[1]]-pp[M[0]];pp.to_csv(a.out/'E06_paired_gain.csv',index=False);sm=pp.groupby(['track','tau','fraction'],as_index=False).agg(cases=('cases','first'),**{m:(m,lambda v:v.mean() if v.notna().all() else np.nan) for m in M+['CS_minus_BA']});sm.to_csv(a.out/'E06_two_dose_mean.csv',index=False)
    save([dict(case_uid=i,original_common_five=i in orig,new_joint_clip=i in strict) for i in sorted(allids)],a.out/'E06_case_membership.csv');save(pd.concat([ctx.ca[K].assign(split='CAL'),ctx.dv[K].assign(split='DEV_BG')]),a.out/'E06_background_membership.csv')
    if hasattr(ctx,'inputs'):save([dict(path=k,sha256=v) for k,v in ctx.inputs.items()],a.out/'E06_adapter_inputs.csv')
    (a.out/'E06_status.json').write_text(json.dumps(dict(status='E06_COMPLETE',formal_tau=.4,dev_core_cases=192,calibration_cases=96,evaluation_cases=96,calibration_slots=3051,background_slots=2647,original_common_five=len(orig),joint_clip_cases=len(strict),max_tau04_replay_error=maxerr,limits=['DEV-only exploratory sensitivity; no optimal tau selected. Two-method event eligibility, not a six-method benchmark; full-coverage tau=.4 scores, calibration grid, and original planned-denominator BA/CS pAUC replay F02; new partial masks use two-method validity. Fresh deterministic compact DEV masks; no HOLD perturbation. Calibration thresholds fitted separately per method and tau on fixed 96 CAL only. Invalid planned events are misses; no extrapolation.']),indent=2));print('E06_COMPLETE',flush=True)

def selftest():
    x=np.array([[.1,.2,.3,.4],[.1,.3,.4,.5],[.5,.5,.7,.6],[.7,.8,.9,.7]]);ce=np.array([1,1,0,0],bool);loc=np.array([.1,.1,.1,np.nan]);raw=np.array([0,np.nan,.1,np.nan]);r,c=spatial_metrics(x,ce,loc,raw,np.ones(4,bool));req(c['acquired_zero']==1 and c['acquired_nonfinite']==1 and c['acquired_replaced']==2,'E05 counts');req(r[0]['center']==r[1]['center'],'weight invariance');req(r[4]['center']!=r[0]['center'],'drop replacement test');s=scores(x,np.zeros(4),np.array([1,1,0,1.]),np.array([10,10,10,10]),np.array([1,1,1,0],bool));req(np.isnan(s[:,2:]).all() and (np.diff(s[:,:2],axis=0)<=0).all(),'tau order/validity');coords=np.array([[0,0],[1,1]]);o=compact_order(coords,'synthetic');m=mask_for(x,ce,[0,1],o,.2);z=mask_for(x,ce,[0,1],o,1.);req((m<=z).all() and m.sum()==2 and z.sum()==4,'mask nesting');req(eq(area([0,.3,1],[0,.6,1]),.3),'pAUC');print('SELFTEST_PASS',flush=True)

def coordinate_selftest():
    from types import SimpleNamespace as NS
    from tempfile import TemporaryDirectory
    nd=np.array([[.2,.3],[.4,np.nan],[.6,.7]],dtype=np.float32);ce=np.array([True,False,True]);ed=~ce
    c=NS(uid='case',x=nd.astype(float),ce=ce,ed=ed,n=2,r=NS(parcel_id=1,crop_label=2,file='a.nc',cohort='DEV'),coords=None)
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/'2019_TCF'/'case.npz';p.parent.mkdir()
        np.savez(p,ndvi_clean=nd,valid_mask=np.isfinite(nd),x=[12,15,13],y=[8,9,8],center_mask=ce,boundary_mask=ed,time_columns=['t1','t2'],case_uid='case',parcel_id=1,crop_label=2,source_file='a.nc')
        h=sha(p);d=DevCoordinates.__new__(DevCoordinates);d.init_manifest(pd.DataFrame([dict(path=str(p),sha256=h)]));d.plan=pd.DataFrame([dict(case_uid='case',clean_case_path='old/path/case.npz',clean_case_sha256=h)]).set_index('case_uid');d.audit=[]
        got=d.get(c,'2019_TCF');req(np.array_equal(got,[[12,8],[15,9],[13,8]]),'coordinate recovery test')
        c.x=c.x[::-1]
        try:d.get(c,'2019_TCF')
        except RuntimeError as e:req('row order/value mismatch' in str(e),'wrong negative test failure')
        else:raise RuntimeError('coordinate mismatch must stop')
        c.x=nd.astype(float);c.ce=~ce
        try:d.get(c,'2019_TCF')
        except RuntimeError as e:req('core row order mismatch' in str(e),'wrong mask negative test failure')
        else:raise RuntimeError('core mismatch must stop')
    print('DEV_COORDINATE_SELFTEST_PASS',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--selftest',action='store_true');p.add_argument('--module',choices=['E05','E06'],default='E05');p.add_argument('--base',type=Path,default=BASE);p.add_argument('--src',type=Path);p.add_argument('--run-dir',type=Path);p.add_argument('--out',type=Path);p.add_argument('--workers',type=int,default=2)
    for k in (*STATUS,'s01'):p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if a.selftest:selftest();coordinate_selftest();return
    req(a.out is not None,'--out required');a.base=a.base.resolve();a.out=a.out.resolve();req(not a.out.exists(),'new output required');a.src=(a.src or a.base/'tools/PAPER1_FINAL_SUPPLEMENT_V1').resolve();a.run_dir=(a.run_dir or a.base/'PAPER1_FINAL_SUPPLEMENT_V1/run_20261205_143649_13117').resolve();req(a.run_dir not in a.out.parents and a.src not in a.out.parents,'output inside frozen source/run');resolve(a,('stagea','f01') if a.module=='E05' else ('stagea','stageb','stagec','f02'));a.out.mkdir(parents=True,exist_ok=False)
    try:
        save([dict(name=k,path=str(getattr(a,k)),sha256=sha(getattr(a,k)/'status.json')) for k in STATUS if getattr(a,k) is not None],a.out/'resolved_inputs.csv')
        files=['f01_source.py'] if a.module=='E05' else ['f02_adapter.py'];save([dict(path=str(a.src/f),sha256=sha(a.src/f)) for f in files],a.out/'helper_source_sha256.csv')
        if a.module=='E05':
            pin(a.stagea/'source_date_mapping.csv.gz',DATE_SHA)
            with ProcessPoolExecutor(max_workers=max(1,min(6,a.workers))) as ex:list(ex.map(spatial_unit,[(u,a.base,a.f01,a.stagea,a.out,a.src) for u in U]))
            summarize_e05(a)
        else:e06(a)
    except Exception:(a.out/'FAILED.txt').write_text(traceback.format_exc());raise
if __name__=='__main__':main()
