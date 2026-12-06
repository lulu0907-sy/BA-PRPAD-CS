#!/usr/bin/env python3
"""S01 FIX01: scalar metric serialization only; F01 paired spatial threshold ablation."""
from f01_source import *
import argparse
from concurrent.futures import ProcessPoolExecutor

def compare(x,ce,l,s):
    valid=np.isfinite(x); support=valid&np.isfinite(l)
    residual=abs(x-l); a=(residual>2*s)&support; b=(residual>2*s*np.where(ce,1.,1.5)[:,None])&support
    req(np.array_equal(a[ce],b[ce]) and not (b&~a).any(),'mask invariance')
    out={}
    for track,v in [('T2_LEGACY',valid),('T2_SUPPORTED',support)]:
        for w,z in [(1.,a),(1.5,b)]:
            r=rate(z[ce],v[ce],0);out[track,w]=[rate(z[k],v[k]) for k in (ce,~ce,np.ones(len(x),bool))]+[rate(r>=.4,np.isfinite(r))]
        req(np.array_equal(np.asarray(out[track,1.])[[0,3]],np.asarray(out[track,1.5])[[0,3]],equal_nan=True),'core rate/decision changed')
    return out

def unit(job):
    u,base,fp,A,out=job; root=base/'baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1'/u
    pins=csv(fp/'input_sha256.csv').set_index('path');req(pins.index.is_unique,'duplicate F01 pins'); checked=[]
    def load(p):
        req(str(p) in pins.index,'unpinned F01 input '+str(p));r=pins.loc[str(p)];req(p.stat().st_size==int(r['bytes']) and sha(p)==r.sha256,'F01 input mismatch '+str(p));checked.append(dict(path=str(p),sha256=r.sha256));return readarr(p)
    r4=root/'04_parcel_timeseries';r3=root/'03_pixel_timeseries';am=load(r4/'parcel_center_timeseries_mean.npy');ar=load(r4/'parcel_center_timeseries_median.npy');cols=tcols(am);req(cols==tcols(ar),'time schema')
    keys=keyframe(pd.DataFrame({k:am[k] for k in ['year','region','file','parcel_id','crop_label']}));uid=keys.parcel_uid.to_numpy();n=len(keys);T=len(cols);req(n==COUNTS[u],'candidate count')
    kr=keyframe(pd.DataFrame({k:ar[k] for k in ['year','region','file','parcel_id','crop_label']}));ix=pd.Index(kr.parcel_uid).get_indexer(uid);req((ix>=0).all() and np.array_equal(kr.crop_label.to_numpy()[ix],keys.crop_label.to_numpy()),'median alignment');med=values(ar,cols)[ix];med[(med<float(np.float32(-.1)))|(med>1.)]=np.nan
    dates=csv(A/'source_date_mapping.csv.gz');mapping={filename(r.file):str(r.dates).split('|') for r in dates[dates.unit==u].itertuples()};req(set(mapping)==set(keys.file),'date identities');day=np.full((n,T),'',dtype='U10')
    for f,ii in keys.groupby('file',sort=False).indices.items():
        ds=mapping[f];req(len(ds)<=T and len(ds)==len(set(x[:10] for x in ds)),'date length');day[ii,:len(ds)]=[x[:10] for x in ds];req(not np.isfinite(med[ii,len(ds):]).any(),'finite after dates')
    crop=keys.crop_label.to_numpy();i,j=np.where(day!='');g=pd.DataFrame(dict(i=i,j=j,crop=crop[i],date=day[i,j]));size=keys.groupby('crop_label').size().to_dict();l=np.full((n,T),np.nan);s=l.copy()
    for (c,d),q in g.groupby(['crop','date'],sort=True):
        if size[c]>=4:
            ii=q.i.to_numpy();jj=q.j.to_numpy();ll,ss,_=loo_mad(med[ii,jj]);l[ii,jj]=ll;s[ii,jj]=floor_scale(ss)
    membership=csv(fp/'common_membership.csv.gz');membership=membership[membership.unit==u];want={t:set(membership.loc[(membership.track==t)&membership.new_common,'parcel_uid']) for t in ('T2_LEGACY','T2_SUPPORTED')};union=set.union(*want.values());req(union<=set(uid),'membership keys'); bykey={(f,int(p)):k for k,(f,p) in enumerate(zip(keys.file,keys.parcel_id))};rows=[];seen=set();man=load(r3/'chunk_manifest.npy')
    for k,mr in enumerate(man):
        rel=Path(str(mr['chunk_file']).replace('\\','/'));req(not rel.is_absolute() and '..' not in rel.parts,'unsafe chunk');a=load(r3/rel);f=filename(mr['source_file']);req(tcols(a)==cols and len(a)==int(mr['row_count']) and set(map(filename,np.unique(a['file'])))=={f},'chunk identity');sort=np.argsort(a['parcel_id'],kind='stable');ids=a['parcel_id'][sort]
        for ii in np.split(sort,np.flatnonzero(np.diff(ids))+1):
            if not len(ii):continue
            h=bykey[f,int(a['parcel_id'][ii[0]])];key=uid[h]
            if key not in union:continue
            req(key not in seen,'duplicate parcel');seen.add(key);q=a[ii];x=values(q,cols,True);typ=q['pixel_type'].astype(str);ce=typ=='center';req(ce.any() and (~ce).any() and (ce|(typ=='boundary')).all() and set(q['crop_label'].astype(int))=={int(crop[h])},'pixel identity');res=compare(x,ce,l[h],s[h]);
            for (t,w),v in res.items():
                if key in want[t]:rows.append(dict(unit=u,parcel_uid=key,track=t,weight=w,pixels=len(x),boundary_fraction=float((~ce).mean()),**dict(zip(MET,map(float,v)))))
        if (k+1)%50==0:print('S01_CHUNKS',u,k+1,len(man),flush=True)
    req(seen==union,'missing F01 members');df=pd.DataFrame(rows);req(all(pd.api.types.is_float_dtype(df[m]) for m in MET),'nonfloating S01 metrics');req(np.isfinite(df[MET].to_numpy(dtype=np.float64)).all(),'nonfinite common members');df.to_csv(out/f'{u}_paired.csv.gz',index=False);pd.DataFrame(checked).to_csv(out/f'{u}_inputs.csv',index=False);print('S01_UNIT_PASS',u,len(df),flush=True)

def main(a):
    out=a.out;out.mkdir(parents=True,exist_ok=False);fp=a.f01;req(sha(fp/'status.json')=='04d4c655d4364808b3f7df5aa07d682da0934f6183c7639c02aad121b6952d00','F01 status mismatch');req(sha(a.stagea/'source_date_mapping.csv.gz')=='004d4120ae810f2ed152d66abbe68438072d9e9a1f53ad6ecfb83ef33fe06478','date map mismatch')
    with ProcessPoolExecutor(max_workers=min(6,a.workers)) as ex:list(ex.map(unit,[(u,a.base,fp,a.stagea,out) for u in U]))
    d=pd.concat([csv(out/f'{u}_paired.csv.gz') for u in U],ignore_index=True);arch=csv(fp/'parcel_metrics.csv.gz');arch=arch[(arch.method=='BA-PRPAD')&(arch.population=='new_common')&arch.track.isin(['T2_LEGACY','T2_SUPPORTED'])];j=d[d.weight==1.5].merge(arch,on=['unit','track','parcel_uid'],validate='one_to_one',suffixes=('_new','_old'));req(len(j)==len(arch)==len(d)//2,'F01 exact member replay');err=max(float(abs(j[m+'_new']-j[m+'_old']).max()) for m in MET);req(err<=1e-12,'F01 parcel metric replay failure '+str(err));req(len(j[j.track=='T2_LEGACY'])==131401,'paper primary cohort size');print('S01_F01_REPLAY_PASS',len(j),err,flush=True)
    d['area_bin']=pd.cut(d.pixels*0.01,[0,1,2,5,10,np.inf],right=False).astype(str);d['boundary_bin']=pd.cut(d.boundary_fraction,[0,.25,.5,.75,1.000001],right=False).astype(str)
    result=[]
    for name,groups in [('overall',[]),('area',['area_bin']),('boundary',['boundary_bin'])]:
        z=d.groupby(['track','weight','unit']+groups,as_index=False).agg(n=('parcel_uid','size'),**{m:(m,'mean') for m in MET});z['BBI']=z.boundary-z.center;z['abs_BBI']=abs(z.BBI);z['RR']=z.boundary/z.center;z.to_csv(out/f'{name}_unit.csv',index=False);v=z.groupby(['track','weight']+groups,as_index=False).agg(n=('n','sum'),units=('unit','nunique'),**{m:(m,'mean') for m in MET});v['BBI']=v.boundary-v.center;v['abs_BBI']=abs(v.BBI);v['RR']=v.boundary/v.center;v.to_csv(out/f'{name}_macro.csv',index=False)
    # Independently anchor the primary aggregate to the F04 publication package when present.
    import os
    f04=Path(os.environ.get('F04',str(a.base/'PAPER1_F04_UPLOAD_YAE5Zix7/PAPER1_F04_FREEZE_CANDIDATE_V1')))
    anchor='F01 per-parcel replay + F01 overall summary'
    macro=csv(out/'overall_macro.csv');old=csv(fp/'overall_macro_summary.csv');old=old[(old.method=='BA-PRPAD')&(old.population=='new_common')&old.track.isin(['T2_LEGACY','T2_SUPPORTED'])];q=macro[macro.weight==1.5].merge(old,on='track',suffixes=('_s01','_f01'));req(len(q)==2 and np.array_equal(q.n,q.n_parcels) and all(np.allclose(q[m+'_s01'],q[m+'_f01'],atol=1e-12,rtol=0) for m in MET+['BBI']),'F01 macro replay')
    if f04.is_dir():
        manifest=f04/'package_manifest.csv';req(sha(manifest)=='52126c2a3f62cecd4ae157dcb020f6a942e8293bbe69c7dca308267607a8f46e','F04 package manifest mismatch');man=csv(manifest).set_index('relative_path');rel='tables/F01_overall_macro_summary.csv';ref=f04/rel;req(sha(ref)==man.loc[rel,'sha256'] and ref.stat().st_size==int(man.loc[rel,'bytes']),'F04 summary SHA');r=csv(ref);r=r[(r.method=='BA-PRPAD')&(r.population=='new_common')&r.track.isin(['T2_LEGACY','T2_SUPPORTED'])];q=macro[macro.weight==1.5].merge(r,on='track',suffixes=('_s01','_f04'));req(len(q)==2 and all(np.allclose(q[m+'_s01'],q[m+'_f04'],atol=1e-12,rtol=0) for m in MET+['BBI']),'F04 macro mismatch');anchor+=' + F04 pinned aggregate';print('S01_F04_REPLAY_PASS',flush=True)
    else:print('F04_NOT_FOUND: F01 per-parcel and aggregate replay retained',flush=True)
    # Stratified paired bootstrap of the six-unit macro BBI; resample parcel-year within unit.
    rng=np.random.default_rng(7101);bs=[]
    for t,g in d.groupby('track'):
        ar=[];pt=[]
        for u in U:
            q=g[g.unit==u].pivot(index='parcel_uid',columns='weight',values=['center','boundary']);v=(q['boundary']-q['center']).to_numpy();pt.append(v.mean(0));n=len(v);r=[]
            for start in range(0,10000,32):
                ix=rng.integers(0,n,size=(min(32,10000-start),n));r.append(v[ix].mean(1))
            ar.append(np.concatenate(r))
        v=np.mean(ar,0);p=np.mean(pt,0)
        for label,x,e in [('signed_BBI_change',v[:,1]-v[:,0],p[1]-p[0]),('absolute_BBI_reduction',abs(v[:,0])-abs(v[:,1]),abs(p[0])-abs(p[1]))]:bs.append(dict(track=t,metric=label,estimate=e,ci_low=np.quantile(x,.025),ci_high=np.quantile(x,.975),replicates=10000))
    pd.DataFrame(bs).to_csv(out/'bootstrap.csv',index=False);(out/'status.json').write_text(json.dumps(dict(status='S01_COMPLETE',max_F01_replay_error=err,parcel_track_pairs=len(j),core_mask_change=0,core_vote_change=0,archive_anchor=anchor,primary_records=131401,limits=['Responses, not false positives. F01 denominators and epsilon floor preserved. Bootstrap stratified by unit, conditional on frozen references.']),indent=2));print('S01_COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument('--'+k,type=Path,required=True) for k in ('base','f01','stagea','out')];p.add_argument('--workers',type=int,default=3);main(p.parse_args())
