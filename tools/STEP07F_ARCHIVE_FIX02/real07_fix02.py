#!/usr/bin/env python3
"""Reconstruct three previously selected real cases; require original Stage6 counts and raw NC identity.
No case replacement and no inferred time membership. Historical tables are read only.
"""
import argparse, json, sys, io, hashlib, zipfile, traceback
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent.parent / "STEP07_final_holdout_v1"))
from step07 import req,sha,save,tab,times,basefile,PROJECT_REL,STAGE15,PIN,read_frozen_case_index
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def verify_entry(z,manifest,name):
    data=z.read(name);e=manifest[name];req(len(data)==e['bytes'] and hashlib.sha256(data).hexdigest()==e['sha256'],'STEP06 asset hash '+name);return data

def exact_row(path,file,pid):
    a=np.load(path,allow_pickle=False,mmap_mode='r');sel=(a['file']==file)&(a['parcel_id']==pid);return pd.DataFrame.from_records(a[sel])

def rgb(p,base,r,nd,x,y,t):
    from netCDF4 import Dataset
    nc=base/'datasets/Sen4AgriNet/data'/r['year']/('31'+r['region'])/basefile(r['file']);req(nc.is_file(),'NC missing '+str(nc));
    with Dataset(nc) as ds:
        def var(b):return ds.groups[b].variables[b]
        def arr(v):return np.ma.asarray(v,dtype=float).filled(np.nan)
        red=var('B04');nir=var('B08');req(red.ndim==3 and red.shape==nir.shape,'B04/B08 shape');req(red.shape[0]==nd.shape[1],'raw time count differs; no guessing date mapping')
        pid=arr(var('parcels')[:]).squeeze();req(pid.ndim==2 and pid.shape==red.shape[1:],'parcel raster shape');req(np.array_equal(x,x.astype(int)) and np.array_equal(y,y.astype(int)),'not integer pixel indices');x=x.astype(int);y=y.astype(int);candidates=[]
        for a,b,label in [(y,x,'yx'),(x,y,'xy')]:
            if np.min(a)<0 or np.min(b)<0 or np.max(a)>=pid.shape[0] or np.max(b)>=pid.shape[1] or not np.all(pid[a,b]==int(r['parcel_id'])):continue
            # Compare all observed historical NDVI, not just one attractive time slice.
            mx=0.;count=0;ok=True
            for k in range(nd.shape[1]):
                rr=arr(red[k])[a,b];nn=arr(nir[k])[a,b];den=nn+rr+1e-6;val=np.divide(nn-rr,den,out=np.full(len(a),np.nan),where=np.isfinite(den)&(den!=0));v=np.isfinite(nd[:,k]);
                if v.any():
                    if not np.isfinite(val[v]).all():ok=False;break
                    mx=max(mx,float(np.max(abs(val[v]-nd[v,k]))));count+=int(v.sum())
            if ok and count and mx<=2e-5:candidates.append((a,b,label,mx,count))
        req(len(candidates)==1,'RGB mapping not uniquely supported by parcel ID and NDVI '+str([(q[2],q[3]) for q in candidates]));a,b,label,mx,n=candidates[0];bands=[]
        for name in ['B04','B03','B02']:
            v=var(name);req(v.shape==red.shape and v.dimensions==red.dimensions,'RGB grid/time dimensions differ '+name);bands.append(arr(v[t]))
        full=np.stack(bands,axis=-1);pix=full[a,b];req(np.isfinite(pix).all(),'nonfinite RGB parcel pixels');lo,hi=np.percentile(pix,[2,98]);req(hi>lo,'degenerate RGB');norm=np.clip((full-lo)/(hi-lo),0,1);rgbpix=norm[a,b];time_meta={}
        for name,v in ds.variables.items():
            if v.ndim==1 and v.shape[0]==nd.shape[1] and name.lower() in ('time','date','dates','timestamp'):
                time_meta[name]=str(v[t]);time_meta[name+'_units']=str(getattr(v,'units',''))
        return pix,rgbpix,dict(path=str(nc),sha256=sha(nc),orientation=label,ndvi_max_abs=mx,ndvi_observations=n,raw_time_index=t,raw_time_metadata=time_meta,stretch=[float(lo),float(hi)])

def season_metrics(mask,valid):
    n=valid.sum(axis=0); h=(mask & valid).sum(axis=0)
    req(int(n.sum())>0,'empty seasonal observations')
    rate=np.divide(h,n,out=np.full(n.shape,np.nan,dtype=float),where=n>0)
    best=run=0
    for v in h>0:
        run=run+1 if v else 0;best=max(best,run)
    return dict(pixel_count=valid.shape[0],overall_anomaly_rate=float(h.sum()/n.sum()),mean_time_anomaly_rate=float(np.nanmean(rate)),max_time_anomaly_rate=float(np.nanmax(rate)),anomaly_time_count=int((h>0).sum()),max_anomaly_segment_length=int(best))

def local_time_axis(nd, local_ts, regional_ts, t, tc):
    local_ts=list(map(str,local_ts)); regional_ts=list(map(str,regional_ts))
    req(nd.ndim==2 and len(local_ts)==nd.shape[1], 'local time-axis length mismatch')
    req(len(set(local_ts))==len(local_ts) and len(set(regional_ts))==len(regional_ts), 'duplicate time labels')
    req(set(local_ts).issubset(regional_ts), 'local time labels absent from Stage4')
    req(0<=t<len(local_ts) and local_ts[t]==tc, 'selected local time mismatch')
    positions=[regional_ts.index(k) for k in local_ts]
    req(all(a<b for a,b in zip(positions,positions[1:])), 'local time order mismatch')
    return local_ts

def stage6(p,r,nd,ce,t,tc,local_ts):
    u=r['year']+'_'+r['region'];root=p/'output_npy_v1'/u;file=r['file'];pid=int(r['parcel_id']);crop=int(r['crop_label']);sys.path.insert(0,str(p));import run_prpad_threshold_sensitivity_fast as mad_orig
    # Real Stage6 BA uses historical floor, unlike Stage16's invalid-time protocol.
    q=root/'04_parcel_timeseries/parcel_center_timeseries_median.npy';m=tab(q);ts=times(m);local_ts=local_time_axis(nd,local_ts,ts,t,tc);m=m[(m.crop_label.astype(int)==crop)&~((m.file==file)&(m.parcel_id.astype(int)==pid))];req(len(m)>=10,'insufficient Stage6 peer rows');v=m[[tc]].astype(float);v=v.where((v>=-.1)&(v<=1.0));loc=float(v.median().iloc[0]);sig=float((1.4826*(v-loc).abs().median()).fillna(1e-6).replace(0,1e-6).iloc[0]);a=nd[:,t];valid=np.isfinite(a);c=pd.DataFrame(a[ce],columns=[tc]);mu=float(c.mean().iloc[0]);sd=float(c.std(ddof=1).fillna(0).replace(0,1e-6).iloc[0]);ml,ms=mad_orig.robust_median_mad(c,[tc]);
    masks={'BA-PRPAD':valid&(abs(a-loc)>2*sig*np.where(ce,1.,1.5)),'MeanSTD':valid&(abs(a-mu)>2*sd),'MedianMAD':valid&(abs(a-float(ml.iloc[0]))>2*float(ms.iloc[0]))};paths={'BA-PRPAD':root/'06_ba_prpad_k2p0_tau0p4_bw1p5/pixel_anomaly_records.npy','MeanSTD':root/'06_anomaly_k2.0/pixel_anomaly_records.npy','MedianMAD':root/'06_prpad_mad_k2.0/pixel_anomaly_summary_by_parcel.npy'};checks=[]
    for method,mask in masks.items():
        if method=="MedianMAD": continue
        path=paths[method];req(path.is_file(),'Stage6 table unavailable '+str(path));z=exact_row(path,file,pid)
        for zone,ix in [('center',ce),('boundary',~ce),('all',np.ones(len(ce),bool))]:
            row=z[z.pixel_type==zone];req(len(row)==1,'Stage6 key '+method+zone);rn=int(row['valid_count_'+tc].iloc[0]);ra=int(row['anomaly_count_'+tc].iloc[0]);n=int((valid&ix).sum());hits=int((mask&ix).sum());checks.append(dict(method=method,verification_level="selected_time_counts",zone=zone,time=tc,replayed_valid=n,archived_valid=rn,replayed_anomaly=hits,archived_anomaly=ra,match=(rn==n and ra==hits),path=str(path)))
    # MedianMAD archived only seasonal summaries, not selected-time counts.
    cfull=pd.DataFrame(nd[ce],columns=local_ts)
    ml_all,ms_all=mad_orig.robust_median_mad(cfull,local_ts)
    req(list(ml_all.index)==local_ts and list(ms_all.index)==local_ts,'MedianMAD output time order mismatch')
    full_valid=np.isfinite(nd)
    full_mask=full_valid & (np.abs(nd-np.asarray(ml_all,dtype=float)[None,:])>2*np.asarray(ms_all,dtype=float)[None,:])
    req(np.array_equal(full_mask[:,t],masks['MedianMAD']),'MedianMAD selected-time reconstruction mismatch')
    path=paths['MedianMAD'];req(path.is_file(),'MedianMAD seasonal archive unavailable '+str(path))
    z=exact_row(path,file,pid);req(len(z)==1,'MedianMAD seasonal archive key')
    row=z.iloc[0];req(str(row['anomaly_method'])=='prpad_mad' and float(row['pixel_k'])==2.0 and str(row['boundary_mode'])=='original' and int(row['crop_label'])==crop,'MedianMAD archive metadata')
    comparison=path.parent/'pixel_vs_parcel_anomaly_comparison.npy'
    zz=exact_row(comparison,file,pid);req(len(zz)==1,'MedianMAD comparison archive key')
    for zone,ix in [('center',ce),('boundary',~ce),('all',np.ones(len(ce),bool))]:
        observed=season_metrics(full_mask[ix],full_valid[ix])
        for field,value in observed.items():
            key=zone+'_'+field; archived=float(row[key]); archived2=float(zz.iloc[0][key]); integer=field in ('pixel_count','anomaly_time_count','max_anomaly_segment_length')
            tol=0. if integer else 1e-7
            match=bool(np.isfinite(value) and np.isfinite(archived) and np.isfinite(archived2) and abs(value-archived)<=tol and abs(archived-archived2)<=tol)
            checks.append(dict(method='MedianMAD',verification_level='whole_season_summary',zone=zone,time='ALL',metric=field,replayed=float(value),archived=archived,comparison_archive=archived2,abs_error=float(abs(value-archived)),match=match,path=str(path),comparison_path=str(comparison)))
    return masks,checks

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);ap.add_argument('--step06-zip',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();p=a.base/PROJECT_REL;a.out.mkdir(parents=True,exist_ok=False);idx,old=read_frozen_case_index(p);req(sha(idx)==PIN,'case index pin');lookup={r['case_uid']:r for r in old};root=p/'output_npy_v1/common_set_summary_2019-2020_TCG-TCF-TDG_6units';cm=root/'common_set_parcel_manifest.npy';req(sha(cm)=='7d3b5c5d20424a4aec5d325f80fd1ac8af55eaee959871eb95e6c915e5646bd2','common set pin');common=tab(cm);req(len(common)==131401,'common rows');
    for name,h in {'stage6_ba_prpad.py':'02d0a950b06fae2644cf6530d1e4436b338204c57be72bad121f19e76d140338','stage6_anomaly_detection.py':'d2a374378169caf5049d8d49f6bf6dd55d0d4608eb2913ac59d992cfb42fefc6','run_prpad_threshold_sensitivity_fast.py':'1f20464b1c2969ea9c46d8ecda5bbfa999ec0e4f60bb84f69d131838211d7c09'}.items():req(sha(p/name)==h,'Stage6 source pin '+name)
    stat=[];checkrows=[];fig,axes=plt.subplots(3,7,figsize=(18,9),layout='constrained')
    with zipfile.ZipFile(a.step06_zip) as z:
        manifest={e['rel']:e for e in json.loads(z.read('file_manifest.json'))};prefix='C_real_preview_FIX01_20261129_180441_62119/';selected=pd.read_csv(io.BytesIO(verify_entry(z,manifest,prefix+'selected_cases.csv')));req(len(selected)==3,'preview identities');th=pd.read_csv(io.BytesIO(verify_entry(z,manifest,'A_statistics/thresholds.csv')));cut=float(th[(th.method=='BA-PRPAD-CS')&(th.target==.20)].threshold.iloc[0]);save(a.out/'common_identity.json',dict(rows=len(common),columns=list(common.columns),unique_parcels=int(common.parcel_uid.nunique()),sha256=sha(cm),time_membership_verified=False,reason='parcel manifest has no time key'))
        for i in range(3):
            j=i+1;result=dict(case=j,status='BLOCKED');
            try:
                src=json.loads(verify_entry(z,manifest,prefix+f'case{j}_source.json'));uid=src['case_uid'];r=lookup[uid];req(uid==selected.iloc[i].case_uid and r['case_type']=='clean_control','preview identity');req(int((common.parcel_uid==r['parcel_uid']).sum())==1,'common parcel membership');assets=np.load(io.BytesIO(verify_entry(z,manifest,prefix+f'case{j}_assets.npz')),allow_pickle=False);s=pd.read_csv(io.BytesIO(verify_entry(z,manifest,prefix+f'case{j}_scores.csv')));t=int(assets['time_index']);req(t==src['selected_time'],'time index');nd=assets['ndvi'];ce=assets['center'].astype(bool);x=assets['x'];y=assets['y'];tc=str(s.time.iloc[t]);result.update(case_uid=uid,time=tc,common_parcel_member=True)
                # Confirm preview arrays originate from frozen clean cache, not just the exported asset.
                token=hashlib.sha256(uid.encode()).hexdigest()[:24];cp=p/STAGE15/'unit_runs'/(r['year']+'_'+r['region'])/'clean_cases'/f'clean_{token}.npz';req(sha(cp)==src['clean_sha256']==r['clean_case_sha256'],'clean cache hash');
                with np.load(cp,allow_pickle=False) as raw:
                    req(np.array_equal(raw['ndvi_clean'],nd,equal_nan=True) and np.array_equal(raw['center_mask'],ce) and np.array_equal(raw['x'],x) and np.array_equal(raw['y'],y) and str(raw['time_columns'][t])==tc,'clean asset identity')
                    local_ts=[str(v) for v in raw['time_columns']]
                    req(local_ts==s.time.astype(str).tolist(),'frozen score/cache time-axis mismatch')
                    req(len(local_ts)==nd.shape[1] and len(set(local_ts))==len(local_ts),'frozen local time-axis shape or duplicate')
                    result['local_time_columns']=local_ts
                    result['local_time_count']=len(local_ts)
                pix,rgbpix,rgbmeta=rgb(p,a.base,r,nd,x,y,t);result['rgb']=rgbmeta
                np.savez_compressed(a.out/f'case{j}_rgb.npz',x=x,y=y,raw_rgb=pix,rgb=rgbpix,time_index=t);masks,checks=stage6(p,r,nd,ce,t,tc,local_ts);checkrows.extend(dict(case=j,**q) for q in checks);req(all(q['match'] for q in checks),'Stage6 archived count or seasonal-summary mismatch');result['stage6_ba_meanstd_selected_time_count_match']=True;result['stage6_medianmad_seasonal_summary_match']=True;result['stage6_medianmad_selected_time_archive_available']=False;result['stage16_mask_equal']={k:bool(np.array_equal(v[np.isfinite(nd[:,t])],assets[k.replace('-','_')][np.isfinite(nd[:,t])].astype(bool))) for k,v in masks.items()};np.savez_compressed(a.out/f'case{j}_final_assets.npz',x=x,y=y,raw_rgb=pix,rgb=rgbpix,ndvi=nd[:,t],center=ce,**{k.replace('-','_'):v for k,v in masks.items()});s.to_csv(a.out/f'case{j}_scores.csv',index=False)
                fields=[('RGB',rgbpix),('NDVI',nd[:,t]),('Core / Boundary',ce),*masks.items()];xx=(x-x.min()).astype(int);yy=(y-y.min()).astype(int)
                for col,(label,val) in enumerate(fields):
                    ax=axes[i,col];w=xx.max()+1;h=yy.max()+1
                    if label=='RGB': grid=np.ones((h,w,3));grid[yy,xx]=val;ax.imshow(grid,interpolation='nearest')
                    else:
                        grid=np.full((h,w),np.nan);grid[yy,xx]=val;ax.imshow(grid,cmap='RdYlGn' if label=='NDVI' else 'viridis' if label=='Core / Boundary' else 'Reds',vmin=-.1 if label=='NDVI' else 0,vmax=1,interpolation='nearest')
                    ax.set_title(label+'*' if label=='MedianMAD' else label,fontsize=9);ax.axis('off')
                ax=axes[i,6];ax.plot(s.BA,label='BA',lw=1);ax.plot(s.CS,label='CS',lw=1);ax.axhline(cut,ls='--',lw=.7,label='CS 20% cal.');ax.axvline(t,color='grey',lw=.7);ax.legend(fontsize=6);ax.set_title(f"{r['year']}_{r['region']} | {tc}",fontsize=9);result['status']='RGB_AND_STAGE6_MIXED_REPLAY_PASS';print('STEP07F_CASE_PASS',j,uid,flush=True)
            except Exception as e:
                result['error']=str(e);print('STEP07F_CASE_BLOCKED',j,repr(e),flush=True);traceback.print_exc();
                for ax in axes[i]:ax.axis('off')
                axes[i,0].text(.1,.5,'CASE BLOCKED',transform=axes[i,0].transAxes)
            stat.append(result);save(a.out/f'case{j}_audit.json',result)
    if checkrows:
        cr=pd.DataFrame(checkrows); cr[cr.verification_level=='selected_time_counts'].to_csv(a.out/'stage6_count_replay.csv',index=False); cr[cr.verification_level=='whole_season_summary'].to_csv(a.out/'medianmad_seasonal_replay.csv',index=False)
    passed=sum(r['status']=='RGB_AND_STAGE6_MIXED_REPLAY_PASS' for r in stat);save(a.out/'audit.json',dict(status='PASS' if passed==3 else 'PARTIAL_BLOCKED',passed=passed,case_count=3,limits=['BA-PRPAD and MeanSTD masks reconstructed with selected-time archived per-zone count checks. MedianMAD reconstructed from pinned formula with whole-season summary checks only; selected-time archived counts unavailable. No archived pixel-mask replay.','Common parcel membership verified; no time-keyed common-cohort manifest.','No real anomaly labels.']));
    if passed==3:
        fig.suptitle('Reconstructed real-observation responses (*MedianMAD: whole-season archive checks only)', fontsize=11)
        fig.savefig(a.out/'real_cases_stage6_rgb_mixed_verified.pdf',dpi=600);fig.savefig(a.out/'real_cases_stage6_rgb_mixed_verified.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'});fig.savefig(a.out/'real_cases_stage6_rgb_mixed_verified.png',dpi=180)
    else:fig.savefig(a.out/'partial_preview_NOT_FINAL.png',dpi=120)
    plt.close(fig);print('STEP07F_STATUS',passed,'/3',flush=True);sys.exit(0 if passed==3 else 2)
if __name__=='__main__':main()
