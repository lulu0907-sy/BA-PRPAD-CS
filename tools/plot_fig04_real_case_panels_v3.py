#!/usr/bin/env python3
"""Read-only publication renderer for the three frozen STEP07-F FIX02 cases.
Original three rows retain verified masks; default fourth row replays pinned Stage6 formulas
for a low-response date of the same Case 1. No model fitting or new benchmark.
V2: six spatial elements per case, borderless and annotation-free, 3.4 x 4 cm.
V3: four rows (Case 1 high/low, Cases 2/3); white RGB outlines with dark halo.
Low/high response does not establish true normal/abnormal status.
"""
import argparse, hashlib, io, json, math, re, zipfile, sys, copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from PIL import Image, ImageDraw, ImageFont

BASE=Path('/data/sy/BA-PRAD')
STEP06_REL='STEP06_dual_branch_final_v1/run_20261129_174507_43168/STEP06_RESULTS_FIX01_20261129_180441_62119.zip'
CASES=[(1,'2019_TCG',1039730,'t14',107,43,(92,6),(5,6),100,'Small parcel'),
       (2,'2020_TCG',1530037,'t12',264,179,(0,0),(15,137),200,'Elongated parcel'),
       (3,'2020_TCF',1590591,'t13',104,73,(0,0),(5,10),100,'Irregular high-boundary parcel')]
METHODS=['BA_PRPAD','MeanSTD','MedianMAD']
HEADERS=['Real Parcel Metadata','True-Color RGB','NDVI','Core / Boundary','BA-PRPAD','MeanSTD','MedianMAD','Parcel Score Trajectory']
NAMES=['metadata','rgb','ndvi','core_boundary','ba_prpad','meanstd','medianmad','trajectory']
CORE='#258B87'; BOUNDARY='#E7B94F'; ANOM='#C92F3B'; NORMAL='#DCE7EF'; OUTSIDE='#EAF1F6'; INVALID='#9CA3AF'
BA='#45688B'; CS='#187B66'; CUT='#9D4245'; EDGE='#A6B8C3'
CMAP=LinearSegmentedColormap.from_list('ndvi_paper',['#FFFFBD','#B6DA70','#55AA43','#14813D','#005629']); CMAP.set_bad('#FFFFFF')
NORM=Normalize(.10,.85,clip=True)
DPI=600
MAP_WIDTH_CM=3.4
MAP_HEIGHT_CM=4.0
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','Liberation Sans','DejaVu Sans'], 'font.size':11,'axes.labelsize':12,'xtick.labelsize':10,'ytick.labelsize':10,'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white','axes.unicode_minus':False})

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def read_json(p): return json.loads(p.read_text())
def pass_values(s): return s.astype(str).str.strip().str.lower().isin(['true','1']).all()
def locate(base,explicit):
    if explicit: return explicit.resolve()
    roots=[p for p in base.glob('*STEP07*') if p.is_dir()]
    found=[]
    for root in roots:
        for p in root.rglob('case1_final_assets.npz'):
            d=p.parent
            try:
                a=read_json(d/'audit.json')
                if a.get('status')=='PASS' and int(a.get('passed',0))==3 and (d/'medianmad_seasonal_replay.csv').is_file(): found.append(d.resolve())
            except (OSError,ValueError,TypeError): pass
    found=sorted(set(found))
    require(len(found)==1,'Need one verified FIX02 result directory; use --cases. Candidates: '+str(found))
    return found[0]
def read_threshold(p):
    with zipfile.ZipFile(p) as z:
        name='A_statistics/thresholds.csv'; raw=z.read(name)
        man={e['rel']:e for e in json.loads(z.read('file_manifest.json'))}
        e=man[name]; require(len(raw)==e['bytes'] and hashlib.sha256(raw).hexdigest()==e['sha256'],'STEP06 thresholds hash mismatch')
        t=pd.read_csv(io.BytesIO(raw))
    cuts={}
    for method in ('BA-PRPAD','BA-PRPAD-CS'):
        q=t[(t.method==method)&np.isclose(t.target.astype(float),.20,atol=1e-12,rtol=0)]
        require(len(q)==1,'No unique 20% calibration cutoff: '+method)
        v=float(q.threshold.iloc[0]); require(np.isfinite(v) and v>0,'Invalid cutoff'); cuts[method]=v
    return cuts

FIX02_PINS={'audit.json': 'f4143bcfa5856f5ce8fdbdfa3b22bcb40cf963307c4f1ed70cbbee4223cae04c', 'case1_audit.json': '2eac4843359d9fca41e46fe670e920bdff3136128b4db84f1a4184fbf7247d55', 'case1_final_assets.npz': '265a86b9dd816dde91d5acff3b682ef4b3703da23b84f98787340fd90dfaf5d4', 'case1_rgb.npz': '766c07de5a354f03da7bf60ac6efc7b7087a6d4c1a9915cc636c35ae322856e7', 'case1_scores.csv': '12cf1476cc02e4cf6b4d27fb3cf91d9e9cb675b716a36005be6d636b6c6e9193', 'case2_audit.json': 'e44c42e42b762d51291e386eb9a54c589a728d78becb4b59bd26c8b455cb60a8', 'case2_final_assets.npz': 'e4ad2592e6a3530992cf063fb393bc544de023e219ce1908a74d49b5b63c8903', 'case2_rgb.npz': 'ac37b5dfd19f40e2eabe46cdf044a0c82d1c3468b7c334a272a961c82d8828de', 'case2_scores.csv': 'ada209091eae87ebbb7d1c620f103412ffdf2e95cd2f8f7b10732dcb0574d576', 'case3_audit.json': 'a5acf3aa2ea33724c0da20d11805c6e4ccd6a72b6031c9b910d7bba338519294', 'case3_final_assets.npz': 'd7fa4c736ef4f851f59005ce6e2e1933b52b678dca6aa0cca13247be3b1102e0', 'case3_rgb.npz': '155bd62feda6db44c3fd40b521482b6d5d5a46fd348e3f53ab11ce8aa080c902', 'case3_scores.csv': '5674ea43f634b3cdfa0ba703e8fd0e41e44e1c5814dd053cf039765937fcde67', 'common_identity.json': '5fb7e87c84996fb0b091572affd27d16ceee1fe7c3b959ce896b3ef7891e3914', 'medianmad_seasonal_replay.csv': 'b03f12256a6732ff9ebdf42d6051030931f6f6dc382413002e1c123a9e6b0679', 'stage6_count_replay.csv': 'd49290408386555c74cdfb6a5a733ad9dfbaf60fc6817946a1bbf2f32ef7ddd8'}

def verify_audits(d):
    for name,h in FIX02_PINS.items():
        require((d/name).is_file() and sha(d/name)==h,"FIX02 archive member changed: "+name)
    a=read_json(d/'audit.json'); require(a.get('status')=='PASS' and int(a.get('passed',0))==3,'FIX02 must be 3/3 PASS')
    s=pd.read_csv(d/'stage6_count_replay.csv'); m=pd.read_csv(d/'medianmad_seasonal_replay.csv')
    require(len(s)==18 and pass_values(s['match']),'Stage6 selected-time count audit failed')
    require(set(m['case'])=={1,2,3} and set(m.method)=={'MedianMAD'} and len(m)==54 and pass_values(m['match']),'MedianMAD seasonal audit incomplete or failed')
    return s,m

def vec(z,k,n=None,binary=False):
    a=np.asarray(z[k]); require(a.ndim==1 and (n is None or a.size==n),f'Bad vector {k}: {a.shape}')
    if binary: require(np.isin(a,[0,1]).all(),f'Nonbinary {k}'); a=a.astype(bool)
    return a

def nc_arr(a): return np.ma.asarray(a,dtype=float).filled(np.nan)

def crop_window(rows,cols,H,W):
    """Smallest 17:20 native-pixel crop containing every target pixel.
    Prefer one cell of context on all sides; shift inside NC, never stretch.
    """
    rmin,rmax=int(rows.min()),int(rows.max()); cmin,cmax=int(cols.min()),int(cols.max())
    bh,bw=rmax-rmin+1,cmax-cmin+1
    kmin=max(1,math.ceil(bh/20),math.ceil(bw/17))
    k=max(kmin,math.ceil((bh+2)/20),math.ceil((bw+2)/17))
    if 20*k>H or 17*k>W: k=kmin
    h,w=20*k,17*k
    require(h<=H and w<=W,'Cannot fit full parcel in native 17:20 crop inside NC; no pixels discarded')
    r0=min(max((rmin+rmax-h+1)//2,0),H-h)
    c0=min(max((cmin+cmax-w+1)//2,0),W-w)
    require(r0<=rmin<=rmax<r0+h and c0<=cmin<=cmax<c0+w,'Crop would lose parcel pixels')
    return r0,c0,h,w

def load_case(d,base,c,stage):
    from netCDF4 import Dataset
    j,unit,pid,tc,nc,nb,ba,ms,metres,kind=c; n=nc+nb
    a=read_json(d/f'case{j}_audit.json'); require(a.get('status')=='RGB_AND_STAGE6_MIXED_REPLAY_PASS',f'Case {j} not mixed PASS')
    require(str(a.get('time'))==tc,f'Case {j} selected label mismatch')
    rgbmeta=a['rgb']; orient=rgbmeta['orientation']; require(orient in ('yx','xy'),'Unknown raster orientation')
    raw=Path(rgbmeta['path']); raw=raw if raw.is_file() else base/'datasets/Sen4AgriNet/data'/unit[:4]/('31'+unit.split('_')[1])/raw.name
    require(raw.is_file(),f'Missing original NC {raw}'); require(sha(raw)==rgbmeta['sha256'],f'NC SHA256 mismatch: {raw}')
    asset=d/f'case{j}_final_assets.npz'; rgbfile=d/f'case{j}_rgb.npz'; scorefile=d/f'case{j}_scores.csv'
    with np.load(asset,allow_pickle=False) as z, np.load(rgbfile,allow_pickle=False) as r:
        x=vec(z,'x',n); y=vec(z,'y',n); require(np.isfinite(x).all() and np.isfinite(y).all() and np.array_equal(x,x.astype(int)) and np.array_equal(y,y.astype(int)),'Noninteger coordinates')
        require(np.array_equal(x,r['x']) and np.array_equal(y,r['y']),'RGB coordinates differ')
        x=x.astype(int); y=y.astype(int); rows,cols=(y,x) if orient=='yx' else (x,y)
        require(len(set(zip(rows,cols)))==n,'Duplicate parcel pixels')
        nd=vec(z,'ndvi',n).astype(float); core=vec(z,'center',n,True); require(np.isfinite(nd).all(),'Selected time has invalid NDVI; cannot label all as normal')
        require(int(core.sum())==nc and int((~core).sum())==nb,'Core/boundary counts differ')
        masks={k:vec(z,k,n,True) for k in METHODS}; raw_rgb=np.array(z['raw_rgb']); cached_rgb=np.array(z['rgb']); require(raw_rgb.shape==cached_rgb.shape==(n,3),'RGB shape mismatch')
        require(np.array_equal(raw_rgb,r['raw_rgb']) and np.array_equal(cached_rgb,r['rgb']),'Cached RGB arrays mismatch')
        ti=int(np.asarray(r['time_index']).item()); require(ti==int(rgbmeta['raw_time_index']),'Raw time index mismatch')
    scores=pd.read_csv(scorefile); require({'time','valid','BA','CS'}<=set(scores.columns),'Missing frozen score columns')
    require(0<=ti<len(scores) and str(scores.time.iloc[ti])==tc,'Score/raw time mapping mismatch')
    labels=scores.time.astype(str).tolist(); require(len(set(labels))==len(labels) and all(re.fullmatch(r't\d+',s) for s in labels),'Expected unique original t-index labels')
    ticks=np.array([int(s[1:]) for s in labels]); require(np.all(np.diff(ticks)>0),'Time labels not increasing')
    valid=scores.valid.astype(str).str.lower().isin(['true','1']).to_numpy(); require(valid[ti],'Selected score time invalid')
    vals=scores[['BA','CS']].apply(pd.to_numeric,errors='raise').to_numpy(float); require(np.isfinite(vals[valid]).all(),'Nonfinite valid scores')
    vals[~valid]=np.nan # preserve gaps, never fill missing observations
    for key,expected,archname in [('BA_PRPAD',ba,'BA-PRPAD'),('MeanSTD',ms,'MeanSTD')]:
        mask=masks[key]; got=(int((mask&core).sum()),int((mask&~core).sum())); require(got==expected,f'{unit}/{key}: {got} != frozen {expected}')
        q=stage[(stage['case']==j)&(stage.method==archname)]; require(len(q)==3 and set(q.zone)=={'center','boundary','all'} and set(q.time)=={tc},'Missing selected time audit')
        for zone,nn,hh in [('center',nc,got[0]),('boundary',nb,got[1]),('all',n,sum(got))]:
            v=q[q.zone==zone].iloc[0]; require(all(float(v[k])==nn for k in ['replayed_valid','archived_valid']) and all(float(v[k])==hh for k in ['replayed_anomaly','archived_anomaly']),'Archived count mismatch')
    # Shared native 10-m crop: width:height = 17:20; no outer canvas margins.
    with Dataset(raw) as ds:
        def var(k): return ds.groups[k].variables[k]
        red=var('B04'); nir=var('B08'); require(red.ndim==3 and red.shape==nir.shape and red.shape[0]==len(scores),'NC time/grid mismatch')
        H,W=red.shape[1:]; require(rows.min()>=0 and cols.min()>=0 and rows.max()<H and cols.max()<W,'Parcel coordinates outside tile')
        pr=nc_arr(var('parcels')[:]).squeeze(); require(pr.shape==(H,W) and np.all(pr[rows,cols]==pid),'Original parcel raster ID mismatch')
        require(int((pr==pid).sum())==n,'Parcel raster pixel count mismatch')
        r0,c0,h,w=crop_window(rows,cols,H,W)
        ra,rb=r0,r0+h; ca,cb=c0,c0+w
        rr=rows-r0; cc=cols-c0
        full=np.empty((h,w,3),dtype=float)
        for k,b in enumerate(['B04','B03','B02']):
            vv=var(b); require(vv.shape==red.shape and vv.dimensions==red.dimensions,'RGB band misalignment'); full[:,:,k]=nc_arr(vv[ti,ra:rb,ca:cb])
        require(np.allclose(full[rr,cc],raw_rgb,rtol=0,atol=0,equal_nan=True),'Raw RGB parcel pixels do not match archive')
        lo,hi=map(float,rgbmeta['stretch']); require(hi>lo,'Bad RGB stretch')
        rgb=np.clip((full-lo)/(hi-lo),0,1); require(np.allclose(rgb[rr,cc],cached_rgb,rtol=0,atol=1e-7),'RGB stretch replay mismatch'); rgb[~np.isfinite(rgb).all(axis=2)]=1
        nraw=nc_arr(nir[ti,ra:rb,ca:cb]); redraw=full[:,:,0]; den=nraw+redraw+1e-6
        ndgrid=np.divide(nraw-redraw,den,out=np.full_like(den,np.nan),where=np.isfinite(den)&(den!=0)); require(np.allclose(ndgrid[rr,cc],nd,rtol=0,atol=2e-5),'Raw NDVI differs from frozen selected-time NDVI')
        # Within parcel use exact archived NDVI; only surroundings are read from NC.
        ndgrid[rr,cc]=nd
    inside=np.zeros((h,w),bool); inside[rr,cc]=True
    seg=[]
    for r,col in zip(rr,cc):
        for dr,dc,p0,p1 in [(-1,0,(col-.5,r-.5),(col+.5,r-.5)),(1,0,(col-.5,r+.5),(col+.5,r+.5)),(0,-1,(col-.5,r-.5),(col-.5,r+.5)),(0,1,(col+.5,r-.5),(col+.5,r+.5))]:
            q,vcol=r+dr,col+dc
            if not (0<=q<h and 0<=vcol<w and inside[q,vcol]): seg.append([p0,p1])
    counts={k:int(v.sum()) for k,v in masks.items()}
    return dict(spec=c,height=h,width=w,crop_origin=[r0,c0],rr=rr,cc=cc,inside=inside,outline=seg,rgb=rgb,ndvi=ndgrid,core=core,masks=masks,counts=counts,ticks=ticks,vals=vals,time_index=ti,source=str(raw),nc_sha256=rgbmeta['sha256'],asset_sha256=sha(asset),scores_sha256=sha(scorefile),full_observations=len(scores),rgb_stretch=[lo,hi],x=x,y=y)


# Stage6 replay functions copied unchanged from archived FIX02 code.
req=require
def tab(p): return pd.DataFrame.from_records(np.load(p,allow_pickle=False))
def times(df): return sorted([x for x in df.columns if x.startswith('t') and x[1:].isdigit()],key=lambda x:int(x[1:]))
def exact_row(path,file,pid):
    a=np.load(path,allow_pickle=False,mmap_mode='r');sel=(a['file']==file)&(a['parcel_id']==pid);return pd.DataFrame.from_records(a[sel])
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

def additional_case1_low(base, zpath, original, limits):
    """Select a fully observed low-response date by archived counts, then replay.
    Prefer zero total response; otherwise choose the lowest core count below 0.40.
    This is descriptive case selection, not independent validation.
    """
    from netCDF4 import Dataset
    p=base/'baidu_download/BA_PRPAD_repro_final_v1'
    for name,h in {'stage6_ba_prpad.py':'02d0a950b06fae2644cf6530d1e4436b338204c57be72bad121f19e76d140338','stage6_anomaly_detection.py':'d2a374378169caf5049d8d49f6bf6dd55d0d4608eb2913ac59d992cfb42fefc6','run_prpad_threshold_sensitivity_fast.py':'1f20464b1c2969ea9c46d8ecda5bbfa999ec0e4f60bb84f69d131838211d7c09'}.items():
        require(sha(p/name)==h,'Historical Stage6 source changed: '+name)
    prefix='C_real_preview_FIX01_20261129_180441_62119/'
    with zipfile.ZipFile(zpath) as z:
        man={e['rel']:e for e in json.loads(z.read('file_manifest.json'))}
        def read(name):
            key=prefix+name;b=z.read(key);e=man[key];require(len(b)==e['bytes'] and hashlib.sha256(b).hexdigest()==e['sha256'],'STEP06 archive member mismatch: '+key);return b
        src=json.loads(read('case1_source.json'))
        with np.load(io.BytesIO(read('case1_assets.npz')),allow_pickle=False) as a:
            nd=np.array(a['ndvi']);ce=np.array(a['center'],dtype=bool);x=np.array(a['x']);y=np.array(a['y'])
    uid=src['case_uid'];year,region,file,pid=uid.split('|')[:4];pid=int(pid)
    root=p/'output_npy_v1';cache=root/'12_semisynthetic_benchmark_v1/generated_cases_v1'
    idx=cache/'full_generated_case_index.npy';require(sha(idx)=='033c7f3852c8026777d2b1a93facd0cb402b89393d8e793a6eb5aa8146c86fef','Case index pin mismatch')
    ix=tab(idx);q=ix[ix.case_uid==uid];require(len(q)==1,'Case 1 frozen identity not unique');r=q.iloc[0].to_dict()
    require(int(r['year'])==int(year) and str(r['region'])==region and str(r['file'])==file and int(r['parcel_id'])==pid,'Case 1 identity mismatch');r['year']=year
    token=hashlib.sha256(uid.encode()).hexdigest()[:24];cp=cache/'unit_runs'/f'{year}_{region}'/'clean_cases'/f'clean_{token}.npz'
    require(sha(cp)==src['clean_sha256']==r['clean_case_sha256'],'Frozen clean cache hash mismatch')
    with np.load(cp,allow_pickle=False) as a:
        require(np.array_equal(a['ndvi_clean'],nd,equal_nan=True) and np.array_equal(a['center_mask'],ce) and np.array_equal(a['x'],x) and np.array_equal(a['y'],y),'Clean cache identity mismatch');ts=list(map(str,a['time_columns']))
    require(np.array_equal(ce,original['core']) and ts==[f't{v}' for v in original['ticks']],'Case geometry/time mismatch')
    h,w=original['height'],original['width'];r0,c0=original['crop_origin'];rr,cc=original['rr'],original['cc']
    high=original['time_index'];n=len(ce);nc=int(ce.sum());nb=n-nc
    require(np.array_equal(x.astype(int),original['x']) and np.array_equal(y.astype(int),original['y']),'Case coordinates mismatch')
    require(np.allclose(nd[:,high],original['ndvi'][rr,cc],rtol=0,atol=2e-5),'Original high response NDVI mismatch')
    rec=exact_row(root/f'{year}_{region}'/'06_ba_prpad_k2p0_tau0p4_bw1p5/pixel_anomaly_records.npy',file,pid)
    require(len(rec)==3 and set(rec.pixel_type)=={'center','boundary','all'},'Stage6 BA archive key mismatch');rec=rec.set_index('pixel_type');candidates=[];low_candidates=[]
    for k,t in enumerate(ts):
        if k==high or not np.isfinite(nd[:,k]).all() or not np.isfinite(original['vals'][k]).all():continue
        if not limits[0]<=int(t[1:])<=limits[1]:continue
        if not all(float(rec.loc[zone,'valid_count_'+t])==nn for zone,nn in [('center',nc),('boundary',nb),('all',n)]):continue
        ch=float(rec.loc['center','anomaly_count_'+t]);bh=float(rec.loc['boundary','anomaly_count_'+t]);ah=float(rec.loc['all','anomaly_count_'+t])
        require(0<=ch<=nc and 0<=bh<=nb and ch+bh==ah,'Inconsistent archived counts at '+t)
        if ah==0:candidates.append(k)
        if ch/nc<.40:low_candidates.append((k,ch,bh,ah))
    if candidates:
        ti=min(candidates,key=lambda k:(k>high,abs(k-high),k));selection_rule='zero total response; nearest earlier date preferred'
    else:
        require(bool(low_candidates),'No fully valid below-vote Case 1 observation in display window; use --time-window full or --three-rows')
        ti=min(low_candidates,key=lambda q:(q[1],q[3],q[0]>high,abs(q[0]-high),q[0]))[0];selection_rule='minimum core count below 0.40; ties by total count, earlier and nearest date'
    tc=ts[ti]
    # Regression replay of the previously verified high-response date, then the new date.
    for k in (high,ti):
        masks,checks=stage6(p,r,nd,ce,k,ts[k],ts)
        require(all(q['match'] for q in checks),'Stage6 count/seasonal replay mismatch: '+ts[k])
        if k==high:require(all(np.array_equal(masks[m],original['masks'][m.replace('-','_')]) for m in masks),'High-date masks changed')
    masks={m.replace('-','_'):v for m,v in masks.items()};require(float(masks['BA_PRPAD'][ce].mean())<.40,'Low-date BA core vote not below 0.40')
    with Dataset(original['source']) as ds:
        def var(k):return ds.groups[k].variables[k]
        raw=var('B04');nir=var('B08');require(raw.shape==nir.shape and raw.shape[0]==len(ts),'NC grid mismatch')
        for b in ('B03','B02'):require(var(b).shape==raw.shape and var(b).dimensions==raw.dimensions,'RGB alignment mismatch')
        full=np.stack([nc_arr(var(k)[ti,r0:r0+h,c0:c0+w]) for k in ('B04','B03','B02')],axis=-1)
        require(np.isfinite(full[rr,cc]).all(),'Invalid RGB parcel pixels at additional date')
        nraw=nc_arr(nir[ti,r0:r0+h,c0:c0+w]);den=nraw+full[:,:,0]+1e-6
        ng=np.divide(nraw-full[:,:,0],den,out=np.full((h,w),np.nan),where=np.isfinite(den)&(den!=0))
        require(np.allclose(ng[rr,cc],nd[:,ti],rtol=0,atol=2e-5),'Additional date NC NDVI mismatch');ng[rr,cc]=nd[:,ti]
        lo,hi=original['rgb_stretch'];rgb=np.clip((full-lo)/(hi-lo),0,1);rgb[~np.isfinite(rgb).all(axis=2)]=1
    ba=(int((masks['BA_PRPAD']&ce).sum()),int((masks['BA_PRPAD']&~ce).sum()));ms=(int((masks['MeanSTD']&ce).sum()),int((masks['MeanSTD']&~ce).sum()))
    c=copy.copy(original);c.update(spec=(4,original['spec'][1],pid,tc,nc,nb,ba,ms,original['spec'][8],'Case 1 low response'),rgb=rgb,ndvi=ng,masks=masks,counts={m:int(v.sum()) for m,v in masks.items()},time_index=ti,replay_checks=checks,selection_candidates=[ts[q[0]] for q in low_candidates],selection_rule=selection_rule,clean_cache_sha256=src['clean_sha256'])
    print('CASE1_LOW_REPLAY_PASS',tc,c['counts'],flush=True);return c


def raster(ax,c,img,cmap=None,norm=None):
    h,w=c['height'],c['width']
    require(img.shape[:2]==(h,w),'Map grid differs from crop')
    ax.imshow(img,interpolation='nearest',origin='upper',cmap=cmap,norm=norm,aspect='equal')
    ax.set(xlim=(-.5,w-.5),ylim=(h-.5,-.5))
    ax.set_axis_off() # no ticks, spines, labels or outer border

def outline(ax,c,color='white',lw=1.2):
    ax.add_collection(LineCollection(c['outline'],colors=color,linewidths=lw,capstyle='butt',joinstyle='miter'))

def categorical(c,values,colors):
    h,w=c['height'],c['width']; arr=np.empty((h,w,3));arr[:]=to_rgb(OUTSIDE); arr[c['rr'],c['cc']]=np.array([to_rgb(colors[int(v)]) for v in values]);return arr

def draw_panel(ax,c,i,cut,limits,ymax):
    j,unit,pid,tc,nc,nb,ba,ms,metres,kind=c['spec']; n=nc+nb
    if i==1:
        raster(ax,c,c['rgb']); outline(ax,c,'#334155',1.25); outline(ax,c,'white',.65) # fine white outline with dark halo
    elif i==2: raster(ax,c,c['ndvi'],CMAP,NORM);outline(ax,c)
    elif i==3: raster(ax,c,categorical(c,c['core'],[BOUNDARY,CORE]))
    elif 4<=i<=6:
        k=METHODS[i-4]; raster(ax,c,categorical(c,c['masks'][k],[NORMAL,ANOM])); outline(ax,c,EDGE,.8)
    else:
        t=c['ticks']; keep=(t>=limits[0])&(t<=limits[1]); v=c['vals']; ax.plot(t[keep],v[keep,0],color=BA,ls='--',lw=1.9,label='BA-PRPAD');ax.plot(t[keep],v[keep,1],color=CS,lw=2.0,label='BA-PRPAD-CS');ax.axhline(cut['BA-PRPAD'],color=BA,ls=':',lw=1.1,label='BA 20% cal.');ax.axhline(cut['BA-PRPAD-CS'],color=CS,ls=':',lw=1.1,label='CS 20% cal.'); mark=int(tc[1:]); ax.axvline(mark,color='#777777',ls=':',lw=1.1);ax.text(mark,.97*ymax,tc,ha='left',va='top',fontsize=11)
        ax.set_xlim(limits[0]-.25,limits[1]+.25);ax.set_ylim(0,ymax); ax.set_ylabel('Parcel score'); step=2 if limits[1]-limits[0]<=18 else max(2,math.ceil((limits[1]-limits[0])/8)); xt=list(range(limits[0],limits[1]+1,step));ax.set_xticks(xt);ax.set_xticklabels([f't{x}' for x in xt]);ax.tick_params(axis='x',labelbottom=(j==3),length=3);ax.yaxis.set_major_locator(MaxNLocator(nbins=5));ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f' if ymax<=2 else '%.2g'))
        if j==3: ax.set_xlabel('Observation index t')
        if j==1: ax.legend(loc='upper left',frameon=True,facecolor='white',edgecolor='#D6DCE0',fontsize=9,handlelength=2.1,borderpad=.35,labelspacing=.35)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(axis='both',width=.8)

def save(fig,path,svg=True):
    fig.savefig(path.with_suffix('.png'),dpi=DPI,facecolor='white');
    if svg: fig.savefig(path.with_suffix('.svg'),dpi=DPI,facecolor='white')
    plt.close(fig)
def legend(out,svg):
    fig=plt.figure(figsize=(10.5,1.05)); cax=fig.add_axes([.055,.47,.27,.20]); cb=fig.colorbar(plt.cm.ScalarMappable(norm=NORM,cmap=CMAP),cax=cax,orientation='horizontal',ticks=[.10,.40,.70,.85]);cb.ax.set_xticklabels(['0.10','0.40','0.70','0.85']);cb.set_label('NDVI',labelpad=2);cb.outline.set_linewidth(.6)
    fig.legend(handles=[Patch(facecolor=CORE,label='Core ($C_p$)'),Patch(facecolor=BOUNDARY,label='Boundary ($B_p$)'),Patch(facecolor=ANOM,label='Anomalous (response = 1)'),Patch(facecolor=NORMAL,edgecolor=EDGE,label='Normal (response = 0)')],loc='center left',bbox_to_anchor=(.36,.50),ncol=2,frameon=False,fontsize=11,columnspacing=1.7,handlelength=1.8)
    save(fig,out/'legend',svg)
def preview(out,row_ids):
    # Assemble ONLY independently rendered panels, not the supplied illustration.
    thumbs=[]; scale=.34
    for j in row_ids:
        row=[]
        for i,n in enumerate(NAMES[1:],start=1):
            with Image.open(out/f'case{j}'/f'{i+1:02d}_{n}.png') as im:
                im=im.convert('RGB'); target_h=round(MAP_HEIGHT_CM/2.54*DPI*scale); row.append(im.resize((round(im.width*target_h/im.height),target_h),Image.Resampling.LANCZOS))
        thumbs.append(row)
    widths=[x.width for x in thumbs[0]]; h=thumbs[0][0].height; gap=12; margin=20; header=55; footer=110
    w=sum(widths)+gap*(len(widths)-1)+margin*2; H=header+len(row_ids)*h+gap*(len(row_ids)-1)+footer+margin; canvas=Image.new('RGB',(w,H),'white'); dr=ImageDraw.Draw(canvas)
    try: font=ImageFont.truetype(matplotlib.font_manager.findfont(matplotlib.font_manager.FontProperties(family='Liberation Sans',weight='bold')),22)
    except Exception: font=ImageFont.load_default()
    x=margin
    for name,ww in zip(HEADERS[1:],widths): dr.text((x+ww/2,header/2),name,font=font,fill='black',anchor='mm');x+=ww+gap
    for r,row in enumerate(thumbs):
        x=margin
        for im in row: canvas.paste(im,(x,header+r*(h+gap)));x+=im.width+gap
    with Image.open(out/'legend.png') as im:
        im=im.convert('RGB'); nw=min(w-2*margin,round(im.width*footer/im.height)); im=im.resize((nw,footer),Image.Resampling.LANCZOS);canvas.paste(im,((w-nw)//2,H-footer))
    canvas.save(out/'full_grid_preview.png',dpi=(300,300))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--cases',type=Path,help='Exact verified FIX02 directory');p.add_argument('--step06-zip',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--time-window',default='t1:t17',help='t1:t17 to match reference, or full for complete archived series');p.add_argument('--dpi',type=int,default=600);p.add_argument('--png-only',action='store_true');p.add_argument('--three-rows',action='store_true',help='Only the three already verified selected dates; no additional Stage6 replay');a=p.parse_args()
    global DPI;DPI=a.dpi; require(100<=DPI<=1200,'DPI must be 100–1200');d=locate(a.base,a.cases);z=a.step06_zip or a.base/STEP06_REL;require(not a.out.exists(),'Output exists; choose new directory')
    stage,_=verify_audits(d);cut=read_threshold(z);print('SOURCE_CASES=',d,'FROZEN_CUTS=',cut,flush=True)
    cases=[load_case(d,a.base,c,stage) for c in CASES]
    if a.time_window=='full': limits=(min(int(c['ticks'].min()) for c in cases),max(int(c['ticks'].max()) for c in cases))
    else:
        mt=re.fullmatch(r't(\d+):t(\d+)',a.time_window);require(mt is not None,'Use t1:t17 or full');limits=tuple(map(int,mt.groups())); require(limits[0]<limits[1],'Bad time window')
        for c in cases:
            require(limits[0] in c['ticks'] and limits[1] in c['ticks'],'Requested window endpoints absent from frozen series; use --time-window full')
            require(limits[0]<=int(c['spec'][3][1:])<=limits[1],'Selected date outside requested window')
    if not a.three_rows:
        low=additional_case1_low(a.base,z,cases[0],limits);cases.insert(1,low)
    vv=[c['vals'][(c['ticks']>=limits[0])&(c['ticks']<=limits[1])] for c in cases]; allv=np.concatenate(vv).ravel();finite=allv[np.isfinite(allv)];require(finite.size and min(finite.min(),*cut.values())>=0,'Scores outside supported nonnegative display; inspect archive')
    mx=max(float(finite.max()),*cut.values());ymax=max(1.,math.ceil(mx*5)/5);print('TIME_WINDOW=',limits,'YMAX=',ymax,flush=True)
    a.out.mkdir(parents=True,exist_ok=False); report=[]
    for c in cases:
        j=c['spec'][0]; dr=a.out/f'case{j}';dr.mkdir()
        for i,name in enumerate(NAMES[1:],start=1):
            if i==7:
                fig=plt.figure(figsize=(4.1,2.65)); ax=fig.add_axes([.15,.23,.82,.72])
            else:
                fig=plt.figure(figsize=(MAP_WIDTH_CM/2.54,MAP_HEIGHT_CM/2.54)); ax=fig.add_axes([0,0,1,1])
            draw_panel(ax,c,i,cut,limits,ymax)
            if i!=7:
                require(not ax.texts,'Unexpected annotation in map')
            path=dr/f'{i+1:02d}_{name}'; save(fig,path,not a.png_only)
            if i!=7:
                with Image.open(path.with_suffix('.png')) as im:
                    require(abs(im.width-MAP_WIDTH_CM/2.54*DPI)<=1 and abs(im.height-MAP_HEIGHT_CM/2.54*DPI)<=1,'Unexpected raster export dimensions')
        report.append(dict(case=j,parent_case=1 if j==4 else j,mask_source='Stage6 replay on frozen clean cache' if j==4 else 'FIX02 selected-date assets',unit=c['spec'][1],parcel=c['spec'][2],selected_time=c['spec'][3],core=c['spec'][4],boundary=c['spec'][5],counts=c['counts'],source_nc=c['source'],nc_sha256=c['nc_sha256'],asset_sha256=c['asset_sha256'],scores_sha256=c['scores_sha256'],full_observations=c['full_observations'],display_window=list(limits),crop_origin=c['crop_origin'],crop_native_shape=[c['height'],c['width']],map_width_cm=MAP_WIDTH_CM,map_height_cm=MAP_HEIGHT_CM,scale_bar_drawn=False));print('CASE',j,'PASS',c['counts'],'FULL_OBSERVATIONS',c['full_observations'],flush=True)
    # Metadata is data, not an image element. Keep it in a separate table.
    pd.DataFrame([dict(case=c['spec'][0],parent_case=1 if c['spec'][0]==4 else c['spec'][0],response_role='low-response' if c['spec'][0]==4 else 'high-response' if c['spec'][0]==1 else 'low-response',unit=c['spec'][1],parcel=c['spec'][2],selected_time=c['spec'][3],core=c['spec'][4],boundary=c['spec'][5],**{k+'_responses':v for k,v in c['counts'].items()},**{k+'_core_responses':int((v&c['core']).sum()) for k,v in c['masks'].items()},**{k+'_boundary_responses':int((v&~c['core']).sum()) for k,v in c['masks'].items()}) for c in cases]).to_csv(a.out/'case_metadata.csv',index=False)
    if not a.three_rows:
        pd.DataFrame(low['replay_checks']).to_csv(a.out/'case1_low_stage6_replay.csv',index=False)
        (a.out/'case1_low_selection.json').write_text(json.dumps(dict(case=1,row_id=4,selected=low['spec'][3],candidate_times=low['selection_candidates'],rule=low['selection_rule'],clean_cache_sha256=low['clean_cache_sha256']),indent=2))
    legend(a.out,not a.png_only);preview(a.out,[c['spec'][0] for c in cases])
    (a.out/'render_audit.json').write_text(json.dumps(dict(status='PASS',source_cases=str(d),source_step06_zip=str(z),calibration_cutoffs=cut,calibration_target=.20,display_window=list(limits),cases=report,limitations=['MedianMAD selected-time mask reconstructed from pinned formula and verified at whole-season summary level only.','BA-PRPAD/MeanSTD selected-time aggregate counts verified; no independently archived Stage6 pixel masks.','Additional low-response observation selected descriptively, not independent new validation.','No independent real damage labels.','Scores are plotted without smoothing or imputation; invalid observations are gaps.','Map colors and RGB stretch are visualization choices; NDVI color display clipped to [0.10,0.85] only.']),indent=2));print('EXPORT_PASS:',6*len(cases),'annotation-free maps (3.4 x 4 cm),',len(cases),'trajectories;',a.out,flush=True)
if __name__=='__main__': main()
