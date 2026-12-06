#!/usr/bin/env python3
"""Fig04: export individual real-parcel panels from frozen F01 and original Sen4AgriNet.
Default raster panels are 3.4 cm x 4.0 cm; Core_Response_Fraction is enlarged to 6.75 cm x 4.1 cm.
No detector execution. Default requires raw NC for verified RGB and contextual NDVI.
--frozen-only exports six panels/case, using parcel-only NDVI and omitting RGB.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import Normalize
from matplotlib.font_manager import fontManager
from scipy.ndimage import binary_erosion

F04REL='PAPER1_F04_UPLOAD_YAE5Zix7/PAPER1_F04_FREEZE_CANDIDATE_V1'
PIN='52126c2a3f62cecd4ae157dcb020f6a942e8293bbe69c7dca308267607a8f46e'
CASES=[('2019_TCG',1039730,13,'2019-07-25',150,107,43,11,14),('2020_TCG',1530037,11,'2020-02-15',443,264,179,152,171),('2020_TCF',1590591,12,'2020-01-16',177,104,73,15,15)]
METHODS=['BA_PRPAD','MeanSTD','MedianMAD']
BG=(231,239,244); CORE=(36,134,130); BOUND=(230,184,73); UNFLAG=(204,219,229); FLAG=(200,36,53); NODATA=(128,128,128)

def req(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def table(root,name,man):
    rel='tables/'+name; p=root/rel; r=man.loc[rel]
    req(p.stat().st_size==int(r['bytes']) and sha(p)==r.sha256,'Frozen table mismatch '+str(p))
    return pd.read_csv(p,float_precision='round_trip')
def dates(ds,band):
    from netCDF4 import num2date
    v=ds.groups[band].variables['time']; t=v[:]
    req(not np.ma.getmaskarray(t).any(),'Masked time '+band)
    return tuple(str(x) for x in num2date(np.asarray(t),v.units,getattr(v,'calendar','standard')))
def read_band(ds,band,stamp,shape):
    seq=dates(ds,band); idx=[i for i,s in enumerate(seq) if s==stamp]
    req(len(idx)==1,'Missing or ambiguous exact timestamp: '+band+' '+stamp)
    v=ds.groups[band].variables[band]; req(v.ndim==3 and v.shape[0]==len(seq),'Unexpected band dimensions '+band)
    arr=np.ma.asarray(v[idx[0]],dtype=np.float32).filled(np.nan)
    req(arr.shape==shape,'Band grid mismatch '+band)
    return arr,idx[0]
def bbox(x,y,shape,pad):
    # A 17:20 integer crop preserves native pixel aspect ratio, including slender fields.
    w=int(x.max()-x.min()+1); h=int(y.max()-y.min()+1)
    k=max(1,math.ceil(max((w+2*pad)/17,(h+2*pad)/20)))
    W,H=17*k,20*k; req(W<=shape[1] and H<=shape[0],'Crop exceeds tile')
    x0=min(max(0,(int(x.min())+int(x.max())+1-W)//2),shape[1]-W)
    y0=min(max(0,(int(y.min())+int(y.max())+1-H)//2),shape[0]-H)
    req(x0<=x.min() and x.max()<x0+W and y0<=y.min() and y.max()<y0+H,'Parcel clipped')
    return x0,y0,W,H

def crop(a,b):
    x,y,w,h=b;return a[y:y+h,x:x+w]
def stretch(a):
    z=a[np.isfinite(a)]; req(len(z)>0,'No valid RGB band pixels')
    lo,hi=np.percentile(z,[2,98]); req(hi>lo,'Constant RGB band in crop')
    return np.clip((a-lo)/(hi-lo),0,1)
def outline(im,mask):
    # Draw a subpixel-width white edge on the final canvas without changing raster colours.
    from PIL import ImageDraw
    d=ImageDraw.Draw(im); H,W=mask.shape; sx=im.width/W; sy=im.height/H; lw=max(1,round(im.width/400))
    for y,x in zip(*np.where(mask)):
        for dy,dx,seg in [(-1,0,(x,y,x+1,y)),(1,0,(x,y+1,x+1,y+1)),(0,-1,(x,y,x,y+1)),(0,1,(x+1,y,x+1,y+1))]:
            yy,xx=y+dy,x+dx
            if not (0<=yy<H and 0<=xx<W and mask[yy,xx]):
                a,b,c,e=seg;d.line((round(a*sx),round(b*sy),round(c*sx),round(e*sy)),fill=(255,255,255),width=lw)
    return im

def save_raster(a,path,size,dpi,mask=None):
    im=Image.fromarray(np.asarray(a,dtype=np.uint8),'RGB').resize(size,resample=Image.Resampling.NEAREST)
    if mask is not None: im=outline(im,mask)
    im.save(path,dpi=(dpi,dpi)); req(im.size==size,'Size mismatch')
def background(shape):
    a=np.empty((*shape,3),np.uint8);a[:]=BG;return a
def ndvi_rgb(a):
    # Same display range as original figure; outside this display range saturates only visually.
    valid=np.isfinite(a); result=background(a.shape); result[~valid]=NODATA
    result[valid]=np.round(plt.get_cmap('YlGn')(Normalize(.10,.85,clip=True)(a[valid]))[:,:3]*255).astype(np.uint8)
    return result

def trajectory(t,stamp,path,size,dpi):
    # Dedicated larger panel for the statistical trajectory only.
    # Full fixed-size canvas: never use bbox_inches='tight' (would change size).
    fig=plt.figure(figsize=(size[0]/dpi,size[1]/dpi),dpi=dpi,facecolor='white')
    ax=fig.add_axes([.235,.255,.73,.69]);d=pd.to_datetime(t.date);s=pd.Timestamp(stamp)
    ax.plot(d,t.core_rate,color='#21786C',lw=1.8,marker='o',ms=2.2)
    ax.axhline(.40,color='#C72B40',ls='--',lw=1.3)
    ax.axvline(s,color='#52647A',ls=':',lw=1.15)
    ax.scatter([s],t.loc[d==s,'core_rate'],color='#21786C',edgecolor='white',linewidth=.45,s=22,zorder=5)
    ax.set(xlim=(d.min()-pd.Timedelta(days=5),d.max()+pd.Timedelta(days=5)),ylim=(-.025,1.04),yticks=[0,.4,.8,1.],xlabel='Calendar date',ylabel='Core response\nfraction')
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,4,7,10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.tick_params(labelsize=10.5,length=3.2,width=1.25,pad=2,colors='black')
    for label in ax.get_xticklabels()+ax.get_yticklabels(): label.set_fontweight('bold')
    for label in (ax.xaxis.label,ax.yaxis.label):
        label.set_fontsize(10.5);label.set_fontweight('bold');label.set_color('black')
    ax.xaxis.labelpad=2;ax.yaxis.labelpad=2
    for k in ['left','bottom']: ax.spines[k].set_linewidth(1.4);ax.spines[k].set_color('black')
    for k in ['top','right']:ax.spines[k].set_visible(False)
    ax.text(.985,.435,'τ = 0.40',transform=ax.transAxes,ha='right',va='bottom',fontsize=10.5,fontweight='bold',color='#C72B40')
    fig.savefig(path,dpi=dpi,facecolor='white',pad_inches=0);plt.close(fig)
    # Matplotlib can round down by one pixel on a floating-point figsize.
    with Image.open(path) as im:
        if im.size!=size: fixed=im.convert('RGB').resize(size,Image.Resampling.LANCZOS)
        else: fixed=im.convert('RGB')
    fixed.save(path,dpi=(dpi,dpi))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=Path('/data/sy/BA-PRAD'));ap.add_argument('--f04',type=Path);ap.add_argument('--raw-root',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--dpi',type=int,default=600);ap.add_argument('--pad',type=int,default=4);ap.add_argument('--panel-width-cm',type=float,default=3.4);ap.add_argument('--panel-height-cm',type=float,default=4.0);ap.add_argument('--traj-width-cm',type=float,default=6.75);ap.add_argument('--traj-height-cm',type=float,default=4.1);ap.add_argument('--frozen-only',action='store_true');a=ap.parse_args()
    root=(a.f04 or a.base/F04REL).resolve();raw=(a.raw_root or a.base/'datasets/Sen4AgriNet/data').resolve();out=a.out.resolve()
    req(a.dpi>=150 and a.pad>=0,'Invalid DPI/pad');req(a.panel_width_cm>0 and a.panel_height_cm>0 and a.traj_width_cm>0 and a.traj_height_cm>0,'Invalid output size');req(not out.is_relative_to(root) and not out.is_relative_to(raw) and not out.is_relative_to((a.base/'baidu_download').resolve()),'Output must be outside frozen inputs');req(not out.exists() or (out.is_dir() and not any(out.iterdir())),'Use a fresh output directory')
    req(sha(root/'package_manifest.csv')==PIN,'F04 manifest mismatch');man=pd.read_csv(root/'package_manifest.csv').set_index('relative_path')
    pix=table(root,'F01_fixed_case_pixels.csv',man);tr=table(root,'F01_fixed_case_trajectories.csv',man)
    req(len(pix)==770 and len(tr)==96,'F01 frozen row counts');req(not pix.duplicated(['unit','file','parcel_id','x','y']).any(),'Duplicate pixel key');req(not tr.duplicated(['unit','file','parcel_id','raw_index']).any(),'Duplicate trajectory key')
    size=(round(a.panel_width_cm/2.54*a.dpi),round(a.panel_height_cm/2.54*a.dpi));traj_size=(round(a.traj_width_cm/2.54*a.dpi),round(a.traj_height_cm/2.54*a.dpi));out.mkdir(parents=True,exist_ok=True);reports=[]
    fonts={f.name for f in fontManager.ttflist};font=next((f for f in ['Arial','Liberation Sans','DejaVu Sans'] if f in fonts),'DejaVu Sans');plt.rcParams.update({'font.family':font,'axes.linewidth':.5})
    for i,(unit,pid,idx,day,n,nc,nb,nms,nmm) in enumerate(CASES,1):
        p=pix[(pix.unit==unit)&(pix.parcel_id==pid)].copy();t=tr[(tr.unit==unit)&(tr.parcel_id==pid)].sort_values(['date','raw_index']).copy(); req(len(p)==n and p.file.nunique()==1 and p.date.nunique()==1 and p.raw_index.eq(idx).all(),'Frozen case identity')
        file=p.file.iloc[0];stamp=p.date.iloc[0];req(stamp[:10]==day and t.file.eq(file).all(),'Frozen date/file mismatch');hit=t[t.raw_index==idx];req(len(hit)==1 and hit.date.iloc[0]==stamp,'Selected trajectory date mismatch');x=p.x.to_numpy(int);y=p.y.to_numpy(int);ce=p.pixel_type.eq('center').to_numpy();bd=p.pixel_type.eq('boundary').to_numpy();req(ce.sum()==nc and bd.sum()==nb and (ce|bd).all(),'Mask counts');req(p.ndvi.notna().all() and p.BA_reference_supported.eq(True).all(),'Unexpected invalid selected pixels');req(np.isclose(hit.core_rate.iloc[0],p.loc[ce,'BA_PRPAD'].mean()),'Selected core rate mismatch')
        for m,count in zip(METHODS,[0,nms,nmm]):req(p[m].isin([0,1]).all() and p[m].sum()==count,'Frozen response count '+m)
        req(t.core_rate.dropna().between(0,1).all(),'Core fraction range')
        src=None; raw_err=None; band_indices={}; raw_sha=None
        if not a.frozen_only:
            from netCDF4 import Dataset
            yr,reg=unit.split('_');src=raw/yr/('31'+reg)/file;req(src.is_file(),'Raw NC missing: '+str(src));raw_sha=sha(src)
            with Dataset(str(src),'r') as ds:
                pm=np.ma.asarray(ds.groups['parcels'].variables['parcels'][:]).filled(0);req(pm.ndim==2,'Parcel grid is not 2D');shape=pm.shape;parcel=pm==pid
                seq=dates(ds,'B04');req(seq==dates(ds,'B08') and seq==tuple(t.sort_values('raw_index').date),'Frozen full timestamps mismatch '+file);req(seq[idx]==stamp,'Frozen raw index mismatch')
                bands={}
                for band in ['B02','B03','B04','B08']:bands[band],band_indices[band]=read_band(ds,band,stamp,shape)
                req(band_indices['B04']==idx and band_indices['B08']==idx,'Raw NDVI index mismatch')
                with np.errstate(divide='ignore',invalid='ignore'): nd=(bands['B08']-bands['B04'])/(bands['B08']+bands['B04']+np.float32(1e-6))
                nd[(nd<-.1)|(nd>1)|~np.isfinite(nd)]=np.nan;req(np.allclose(nd[y,x],p.ndvi.to_numpy(float),rtol=0,atol=2e-6,equal_nan=True),'Raw NDVI differs from frozen selected pixels');raw_err=float(np.max(np.abs(nd[y,x]-p.ndvi.to_numpy(float))))
                frozen_mask=np.zeros(shape,bool);frozen_mask[y,x]=True;req(np.array_equal(parcel,frozen_mask),'Raw parcel geometry mismatch');core=binary_erosion(parcel,iterations=max(1,int(np.sqrt(n)/20)));req(np.array_equal(core[y,x],ce),'Raw erosion differs from frozen labels')
                b=bbox(x,y,shape,a.pad);rgb=np.stack([stretch(crop(bands[k],b)) for k in ['B04','B03','B02']],axis=-1);rgb=np.round(np.nan_to_num(rgb,nan=0.0)*255).astype(np.uint8);ndcrop=crop(nd,b).copy();raw_sha_after=sha(src);req(raw_sha_after==raw_sha,'Raw NC changed during read')
        else:
            # Crop in absolute coordinate space with adequate padding; outside is contextual background.
            shape=(int(y.max())+100,int(x.max())+100);b=bbox(x,y,shape,a.pad);ndcrop=np.full((b[3],b[2]),np.nan)
        x0,y0,W,H=b;xx=x-x0;yy=y-y0;mask=np.zeros((H,W),bool);mask[yy,xx]=True;ndcrop[yy,xx]=p.ndvi.to_numpy(float)
        case_out=out/f'Case{i}_{unit}_{pid}';case_out.mkdir();
        if not a.frozen_only:save_raster(rgb,case_out/'01_RGB.png',size,a.dpi,mask)
        ni=ndvi_rgb(ndcrop)
        if a.frozen_only:ni[~mask]=BG
        save_raster(ni,case_out/'02_NDVI.png',size,a.dpi,mask)
        cm=background(mask.shape);cm[yy[ce],xx[ce]]=CORE;cm[yy[bd],xx[bd]]=BOUND;save_raster(cm,case_out/'03_Core_Boundary.png',size,a.dpi)
        for j,m in enumerate(METHODS,4):
            r=background(mask.shape);r[yy,xx]=UNFLAG;flag=p[m].to_numpy()==1;r[yy[flag],xx[flag]]=FLAG;save_raster(r,case_out/f'{j:02d}_{m.replace("_","-")}.png',size,a.dpi)
        trajectory(t,stamp,case_out/'07_Core_Response_Fraction.png',traj_size,a.dpi)
        counts={m:{'core':int(p.loc[ce,m].sum()),'boundary':int(p.loc[bd,m].sum()),'total':int(p[m].sum())} for m in METHODS}
        rec=dict(case=i,unit=unit,parcel_id=pid,file=file,raw_index=idx,date=day,timestamp=stamp,pixels=n,core=nc,boundary=nb,boundary_fraction=nb/n,observations=len(t),BA_total=counts['BA_PRPAD']['total'],MeanSTD_total=nms,MedianMAD_total=nmm,crop_xywh=b,raw_nc=str(src) if src else None,raw_nc_sha256=raw_sha,raw_ndvi_max_abs_error=raw_err,band_indices=band_indices,counts=counts)
        reports.append(rec);(case_out/'panel_audit.json').write_text(json.dumps(rec,indent=2));print('CASE_COMPLETE',i,unit,pid,flush=True)
    pd.DataFrame(reports).drop(columns=['counts','band_indices']).to_csv(out/'case_metadata.csv',index=False)
    png=list(out.rglob('*.png'));req(len(png)==(18 if a.frozen_only else 21),'Panel count');
    for p in png:
        expected=traj_size if p.name=='07_Core_Response_Fraction.png' else size
        with Image.open(p) as im:req(im.size==expected,'Image size mismatch '+str(p))
    audit={'status':'FIG04_PANELS_COMPLETE','mode':'frozen_only' if a.frozen_only else 'raw_verified','panels':len(png),'panel_width_cm':a.panel_width_cm,'panel_height_cm':a.panel_height_cm,'panel_pixel_size':size,'trajectory_width_cm':a.traj_width_cm,'trajectory_height_cm':a.traj_height_cm,'trajectory_pixel_size':traj_size,'dpi':a.dpi,'font':font,'cases':reports,'inputs':{n:sha(root/'tables'/n) for n in ['F01_fixed_case_pixels.csv','F01_fixed_case_trajectories.csv']},'limits':['Raw files checked against frozen timestamps, selected NDVI and masks; no historical full-file hash claim.','RGB uses B04/B03/B02 with per-band 2–98 percentile stretch; no substitute for missing bands.','NDVI display saturates at 0.10/0.85; frozen numeric values unchanged.','Core response fraction uses F01 reference-supported observations, not BA/CS screening scores.','Non-statistic images have no text; outside mask is coloured background, not white padding.','Core_Response_Fraction uses an enlarged 6.75 cm × 4.1 cm canvas and 10.5 pt bold sans-serif axis labels, ticks and threshold annotation, with heavier axes and lines.']}
    (out/'plot_audit.json').write_text(json.dumps(audit,indent=2));print('FIG04_PANELS_COMPLETE',len(png),out,flush=True)
if __name__=='__main__':main()
