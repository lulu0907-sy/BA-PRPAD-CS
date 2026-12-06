#!/usr/bin/env python3
"""Fig. 4 reselection (F01 T2 spatial diagnosis only). Read-only frozen inputs.
Default four rows: 3 original examples plus 1 new positive-response parcel.
Alternative replace-first: 3 rows; reselect3: 3 new positive-response parcels.
No tuning, training, or changes to archived metrics. All output is illustrative.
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


# Byte anchors from the actual uploaded F01 archive and F04 package.
F01REL='PAPER1_TEMPORAL_FINAL_F01_pOr3XjjV'
ROOTREL='baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1'
MAPREL='PAPER1_TEMPORAL_STAGEA_GRdDyHFC/source_date_mapping.csv.gz'
PINS={'input_sha256.csv':'295368c4f7b676cb86e13f3101d84b113eba755ab88dafdb26f19ebe4405d8f1',
      'parcel_metrics.csv.gz':'1f3b37e5c485d9b339f7666ddef24e069240993c69e07e57c3a97eafe54a44a5',
      'status.json':'04d4c655d4364808b3f7df5aa07d682da0934f6183c7639c02aad121b6952d00'}
UNITS=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
ORIGINAL_BASE=Path('/data/sy/BA-PRAD')
EPS=1e-6

def filename(x): return str(x).replace('\\','/').rsplit('/',1)[-1]
def tcols(a):
    import re
    cs=sorted([n for n in a.dtype.names if re.fullmatch(r't\d+',n)],key=lambda x:int(x[1:]))
    req(cs==[f't{i+1}' for i in range(len(cs))],'Time column schema');return cs

def values(a,cols,clip=False):
    raw=np.column_stack([a[c] for c in cols]);x=raw.astype(float);bad=~np.isfinite(raw)
    if clip:bad|=(raw<np.asarray(-.1,dtype=raw.dtype))|(raw>np.asarray(1.,dtype=raw.dtype))
    x[bad]=np.nan;return x

def floor_scale(x): return np.where(~np.isfinite(x)|(x==0),EPS,x)
def rate(a,v):
    n=v.sum(axis=0);return np.divide((a&v).sum(axis=0),n,out=np.full(n.shape,np.nan),where=n>0)

def score_maps(x,ce,loc,scale):
    """Identical F01 local float32 mean/std, float64 MAD and BA thresholds."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        core=pd.DataFrame(x[ce].astype(np.float32));mu=core.mean().to_numpy();sd=core.std().fillna(0).replace(0,EPS).to_numpy()
        med=np.nanmedian(x[ce],axis=0);ms=floor_scale(1.4826*np.nanmedian(abs(x[ce]-med),axis=0))
    valid=np.isfinite(x);support=valid&np.isfinite(loc)
    ba=(abs(x-loc)>2*scale*np.where(ce,1.,1.5)[:,None])&support
    mean=(abs(x-mu)>2*sd)&valid
    mad=(abs(x-med)>2*ms)&valid
    return ba,mean,mad,support

class FrozenInputs:
    def __init__(self,base,f01):
        self.base=base;self.f01=f01;self.checked={}
        for name,h in PINS.items(): self.pin(f01/name,h)
        req(json.loads((f01/'status.json').read_text())['status']=='F01_COMPLETE','F01 not complete')
        m=pd.read_csv(f01/'input_sha256.csv');req(m.path.is_unique,'Duplicate F01 input pin')
        self.pins={str(base/Path(r.path).relative_to(ORIGINAL_BASE)):r.sha256 for r in m.itertuples() if Path(r.path).is_relative_to(ORIGINAL_BASE)}
    def pin(self,p,expected=None):
        p=Path(p);key=str(p)
        if expected is None:
            req(key in self.pins,'No F01 input pin: '+key);expected=self.pins[key]
        if key in self.checked:
            req(self.checked[key]['sha256']==expected,'Conflicting SHA: '+key);return p
        req(p.is_file() and sha(p)==expected,'SHA mismatch/missing: '+key)
        st=p.stat();self.checked[key]=dict(path=key,sha256=expected,bytes=st.st_size,mtime_ns=st.st_mtime_ns);return p
    def check_unchanged(self):
        for key,r in self.checked.items():
            s=Path(key).stat();req(s.st_size==r['bytes'] and s.st_mtime_ns==r['mtime_ns'],'Input changed: '+key)

class Unit:
    def __init__(self,unit,frozen,dates):
        self.unit=unit;self.frozen=frozen;self.root=frozen.base/ROOTREL/unit;self.r3=self.root/'03_pixel_timeseries'
        a=np.load(frozen.pin(self.root/'04_parcel_timeseries/parcel_center_timeseries_median.npy'),allow_pickle=False,mmap_mode='r')
        self.cols=tcols(a);self.keys=pd.DataFrame({k:a[k] for k in ['year','region','file','parcel_id','crop_label']})
        self.keys.file=self.keys.file.map(filename);self.keys.parcel_id=self.keys.parcel_id.astype(int)
        req(set(self.keys.year.astype(str)+'_'+self.keys.region.astype(str).str.upper())=={unit},'Wrong unit')
        req(not self.keys.duplicated(['file','parcel_id']).any(),'Duplicate Stage4 key')
        self.medraw=values(a,self.cols);self.med=self.medraw.copy();self.med[(self.med<float(np.float32(-.1)))|(self.med>1.)]=np.nan
        dd=dates[dates.unit==unit];req(dd.file.is_unique,'Duplicate date map')
        self.mapping={filename(r.file):str(r.dates).split('|') for r in dd.itertuples()}
        req(set(self.mapping)==set(self.keys.file),'Date/Stage4 file mismatch')
        self.day=np.full(self.med.shape,'',dtype='U10')
        for file,ii in self.keys.groupby('file',sort=False).indices.items():
            ds=self.mapping[file];days=[d[:10] for d in ds]
            req(len(days)<=len(self.cols) and len(set(days))==len(days),'Duplicate date/too many slots '+file)
            req(not np.isfinite(self.med[ii,len(days):]).any(),'Finite value beyond timestamps '+file)
            self.day[ii,:len(days)]=days
        self.bykey={(f,int(p)):i for i,(f,p) in enumerate(zip(self.keys.file,self.keys.parcel_id))}
        self.groups=self.keys.groupby('crop_label',sort=False).indices
        self.crop=self.keys.crop_label.to_numpy()
        ma=np.load(frozen.pin(self.r3/'chunk_manifest.npy'),allow_pickle=False)
        self.chunks={filename(r['source_file']):r for r in ma};req(len(self.chunks)==len(ma) and set(self.chunks)==set(self.mapping),'Chunk/date map mismatch')
        self.cache_file=None;self.cache=None
    def chunk(self,file):
        if file!=self.cache_file:
            r=self.chunks[file];rel=Path(str(r['chunk_file']).replace('\\','/'));req(not rel.is_absolute() and '..' not in rel.parts,'Unsafe chunk path')
            ar=np.load(self.frozen.pin(self.r3/rel),allow_pickle=False,mmap_mode='r')
            req(tcols(ar)==self.cols and len(ar)==int(r['row_count']),'Chunk schema mismatch '+file)
            req(set(map(filename,np.unique(ar['file'])))=={file},'Chunk identity mismatch')
            self.cache_file=file;self.cache=ar
        return self.cache
    def parcel(self,file,pid):
        h=self.bykey[(file,pid)];ar=self.chunk(file);q=ar[ar['parcel_id']==pid];req(len(q)>0,'Parcel absent '+file)
        req(set(q['crop_label'].astype(int))=={int(self.crop[h])},'Crop mismatch')
        typ=q['pixel_type'].astype(str);ce=typ=='center';bd=typ=='boundary';req(ce.any() and bd.any() and (ce|bd).all(),'Invalid masks')
        req(len(set(zip(q['x'],q['y'])))==len(q),'Duplicate coordinates')
        x=values(q,self.cols,clip=True);ds=self.mapping[file];T=len(ds)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            v=np.nanmedian(x[ce],axis=0);mean=np.nanmean(x[ce],axis=0)
        req(np.allclose(v,self.medraw[h],rtol=2e-5,atol=2e-5,equal_nan=True),'Stage4 aggregate replay mismatch')
        req(not np.isfinite(x[:,T:]).any(),'Finite pixels beyond timestamps')
        group=self.groups[self.crop[h]];req(len(group)>=4,'Ineligible crop group')
        group=group[group!=h];loc=np.full(len(self.cols),np.nan);sc=np.full(len(self.cols),EPS);nr=np.zeros(len(self.cols),int)
        # Exactly one value per reference parcel per day, excluding full target identity.
        days=self.day[group];ref=self.med[group]
        for j,stamp in enumerate(ds):
            a=ref[days==stamp[:10]];a=a[np.isfinite(a)];nr[j]=len(a)
            if len(a):
                loc[j]=np.median(a);sc[j]=float(floor_scale(1.4826*np.median(abs(a-loc[j]))))
        ba,ms,mm,support=score_maps(x,ce,loc,sc)
        tr=pd.DataFrame(dict(unit=self.unit,file=file,parcel_id=pid,raw_index=np.arange(T),date=ds,core_mean=mean[:T],core_median=self.med[h,:T],reference_median=loc[:T],reference_sigma=sc[:T],n_reference=nr[:T],core_rate=rate(ba[ce],support[ce])[:T],boundary_rate=rate(ba[bd],support[bd])[:T],all_rate=rate(ba,support)[:T]))
        return dict(unit=self.unit,file=file,pid=pid,q=q,x=x,ce=ce,bd=bd,ba=ba,ms=ms,mm=mm,support=support,tr=tr)

def pixel_table(p,j):
    q=p['q'];t=p['tr'].iloc[j]
    return pd.DataFrame(dict(unit=p['unit'],file=p['file'],parcel_id=p['pid'],raw_index=j,date=t.date,x=q['x'].astype(int),y=q['y'].astype(int),pixel_type=q['pixel_type'].astype(str),ndvi=p['x'][:,j],BA_PRPAD=p['ba'][:,j].astype(int),MeanSTD=p['ms'][:,j].astype(int),MedianMAD=p['mm'][:,j].astype(int),BA_reference_supported=p['support'][:,j]))

def counts_by_date(p):
    t=p['tr'].copy();T=len(t);ce=p['ce'];bd=p['bd'];t['pixels']=len(ce);t['core_pixels']=int(ce.sum());t['boundary_pixels']=int(bd.sum());t['boundary_fraction']=bd.mean();t['valid_pixels']=np.isfinite(p['x'][:,:T]).sum(axis=0);t['supported_pixels']=p['support'][:,:T].sum(axis=0)
    for name,arr in [('BA',p['ba']),('MeanSTD',p['ms']),('MedianMAD',p['mm'])]:
        t[name+'_total']=arr[:,:T].sum(axis=0);t[name+'_core']=arr[ce,:T].sum(axis=0);t[name+'_boundary']=arr[bd,:T].sum(axis=0)
    t['eligible']=(t.valid_pixels==t.pixels)&(t.supported_pixels==t.pixels)&(t.BA_total>0)&(t.BA_total<=t.MeanSTD_total)&(t.BA_total<=t.MedianMAD_total)&(t.BA_core>0)&(t.core_rate>t.boundary_rate)
    t['vote_pass']=t.core_rate>=.4;t['both_strict']=(t.BA_total<t.MeanSTD_total)&(t.BA_total<t.MedianMAD_total);t['zero_boundary']=t.BA_boundary==0
    t['core_boundary_gap']=t.core_rate-t.boundary_rate
    t['min_count_margin']=np.minimum(t.MeanSTD_total,t.MedianMAD_total)-t.BA_total
    return t

def shortlist(f01,units,n):
    # Use frozen parcel-level metrics only to order a bounded display-candidate scan.
    # Do not mistake aggregate rates for per-date responses.
    parts=[];methods=['BA-PRPAD','MeanSTD','MedianMAD']
    for x in pd.read_csv(f01/'parcel_metrics.csv.gz',usecols=['parcel_uid','center','boundary','all_pixel','unit','method','track','population'],chunksize=150000,float_precision='round_trip'):
        z=x[(x.track=='T2_LEGACY')&(x.population=='paired_old_new')&x.method.isin(methods)&x.unit.isin(units)]
        if len(z):parts.append(z)
    req(parts,'No common candidate records');d=pd.concat(parts,ignore_index=True)
    req(not d.duplicated(['parcel_uid','method']).any(),'Duplicate metric identity')
    q=d.pivot(index=['unit','parcel_uid'],columns='method',values=['center','boundary','all_pixel']).dropna().reset_index();q.columns=['_'.join(filter(None,c)) if isinstance(c,tuple) else c for c in q.columns]
    q['file']=q.parcel_uid.str.split('|').str[2];q['parcel_id']=q.parcel_uid.str.split('|').str[3].astype(int)
    q=q[~q.parcel_id.isin([c[1] for c in CASES])].copy()
    q=q[(q['center_BA-PRPAD']>0)&(q['all_pixel_MeanSTD']>0)&(q['all_pixel_MedianMAD']>0)].copy()
    q['priority']=q['center_BA-PRPAD']-q['boundary_BA-PRPAD']
    q['agg_both_lower']=(q['all_pixel_BA-PRPAD']<=q['all_pixel_MeanSTD'])&(q['all_pixel_BA-PRPAD']<=q['all_pixel_MedianMAD'])
    # Include both aggregate-low and other candidates, because date-level ordering can differ.
    chosen=[]
    for unit in units:
        z=q[q.unit==unit].sort_values(['agg_both_lower','priority','center_BA-PRPAD','parcel_uid'],ascending=[False,False,False,True])
        # At most 4 parcels per patch, so a few unusual patches cannot dominate.
        z=z[z.groupby('file',sort=False).cumcount()<4].head(n)
        chosen.append(z)
    return pd.concat(chosen,ignore_index=True)

def rank_candidates(t):
    return t[t.eligible].sort_values(['vote_pass','zero_boundary','both_strict','core_boundary_gap','core_rate','min_count_margin','n_reference','unit','file','parcel_id','raw_index'],ascending=[False,False,False,False,False,False,False,True,True,True,True])

def render(p,t,raw,out,i,a,size,traj_size,original=False):
    t=t.sort_values(['date','raw_index']).copy();j=int(p.raw_index.iloc[0]);unit=p.unit.iloc[0];pid=int(p.parcel_id.iloc[0]);file=p.file.iloc[0];stamp=p.date.iloc[0]
    x=p.x.to_numpy(int);y=p.y.to_numpy(int);ce=p.pixel_type.eq('center').to_numpy();bd=p.pixel_type.eq('boundary').to_numpy();n=len(p);nc=int(ce.sum());nb=int(bd.sum())
    req(nc+nb==n and nc>0 and nb>0 and p.ndvi.notna().all() and p.BA_reference_supported.eq(True).all(),'Selected pixels invalid')
    hit=t[t.raw_index==j];req(len(hit)==1 and hit.date.iloc[0]==stamp,'Selected timestamp mismatch');req(np.isclose(hit.core_rate.iloc[0],p.loc[ce,'BA_PRPAD'].mean(),atol=1e-12,rtol=0),'Core response mismatch')
    counts={m:{'core':int(p.loc[ce,m].sum()),'boundary':int(p.loc[bd,m].sum()),'total':int(p[m].sum())} for m in METHODS}
    ba=counts['BA_PRPAD']['total'];nms=counts['MeanSTD']['total'];nmm=counts['MedianMAD']['total'];req(ba<=min(nms,nmm) and (original or ba>0),'Selection count violation')
    from netCDF4 import Dataset
    yr,reg=unit.split('_');src=raw/yr/('31'+reg)/file;req(src.is_file(),'Raw NC missing: '+str(src));raw_sha=sha(src)
    with Dataset(str(src),'r') as ds:
        pm=np.ma.asarray(ds.groups['parcels'].variables['parcels'][:]).filled(0);req(pm.ndim==2,'Parcel grid is not 2D');shape=pm.shape;parcel=pm==pid
        seq=dates(ds,'B04');req(seq==dates(ds,'B08') and seq==tuple(t.sort_values('raw_index').date) and seq[j]==stamp,'Frozen full timestamp mismatch '+file)
        bands={};band_indices={}
        for band in ['B02','B03','B04','B08']:bands[band],band_indices[band]=read_band(ds,band,stamp,shape)
        req(band_indices['B04']==j and band_indices['B08']==j,'Raw NDVI index mismatch')
        with np.errstate(divide='ignore',invalid='ignore'): nd=(bands['B08']-bands['B04'])/(bands['B08']+bands['B04']+np.float32(1e-6))
        nd[(nd<-.1)|(nd>1)|~np.isfinite(nd)]=np.nan;req(np.allclose(nd[y,x],p.ndvi.to_numpy(float),rtol=0,atol=2e-6,equal_nan=True),'Raw NDVI differs from Stage3 selected pixels')
        raw_err=float(np.max(np.abs(nd[y,x]-p.ndvi.to_numpy(float))))
        fm=np.zeros(shape,bool);fm[y,x]=True;req(np.array_equal(parcel,fm),'Raw parcel geometry mismatch');core=binary_erosion(parcel,iterations=max(1,int(np.sqrt(n)/20)));req(np.array_equal(core[y,x],ce),'Raw erosion differs from Stage3 labels')
        b=bbox(x,y,shape,a.pad);rgb=np.stack([stretch(crop(bands[k],b)) for k in ['B04','B03','B02']],axis=-1);rgb=np.round(np.nan_to_num(rgb,nan=0.0)*255).astype(np.uint8);ndcrop=crop(nd,b).copy()
    req(sha(src)==raw_sha,'Raw NC changed during read')
    x0,y0,W,H=b;xx=x-x0;yy=y-y0;mask=np.zeros((H,W),bool);mask[yy,xx]=True;ndcrop[yy,xx]=p.ndvi.to_numpy(float)
    case_out=out/f'Case{i:02d}_{unit}_{pid}_{stamp[:10]}';case_out.mkdir()
    save_raster(rgb,case_out/'01_RGB.png',size,a.dpi,mask);save_raster(ndvi_rgb(ndcrop),case_out/'02_NDVI.png',size,a.dpi,mask)
    cm=background(mask.shape);cm[yy[ce],xx[ce]]=CORE;cm[yy[bd],xx[bd]]=BOUND;save_raster(cm,case_out/'03_Core_Boundary.png',size,a.dpi)
    for k,m in enumerate(METHODS,4):
        r=background(mask.shape);r[yy,xx]=UNFLAG;flag=p[m].to_numpy()==1;r[yy[flag],xx[flag]]=FLAG;save_raster(r,case_out/f'{k:02d}_{m.replace("_","-")}.png',size,a.dpi)
    trajectory(t,stamp,case_out/'07_Core_Response_Fraction.png',traj_size,a.dpi)
    p.to_csv(case_out/'pixel_responses.csv',index=False);t.to_csv(case_out/'trajectory.csv',index=False)
    rec=dict(case=i,unit=unit,parcel_id=pid,file=file,raw_index=j,date=stamp[:10],timestamp=stamp,pixels=n,core=nc,boundary=nb,boundary_fraction=nb/n,core_response_fraction=float(hit.core_rate.iloc[0]),boundary_response_fraction=float(hit.boundary_rate.iloc[0]),reference_count=int(hit.n_reference.iloc[0]),reference_median=float(hit.reference_median.iloc[0]),reference_sigma=float(hit.reference_sigma.iloc[0]),target_core_median=float(hit.core_median.iloc[0]),BA_total=ba,MeanSTD_total=nms,MedianMAD_total=nmm,original_example=original,crop_xywh=b,raw_nc=str(src),raw_nc_sha256=raw_sha,raw_ndvi_max_abs_error=raw_err,band_indices=band_indices,counts=counts)
    (case_out/'panel_audit.json').write_text(json.dumps(rec,indent=2));print('CASE_COMPLETE',i,unit,pid,stamp[:10],ba,nms,nmm,flush=True);return rec


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=ORIGINAL_BASE);ap.add_argument('--f04',type=Path);ap.add_argument('--f01',type=Path);ap.add_argument('--raw-root',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--layout',choices=['four','replace-first','reselect3'],default='four');ap.add_argument('--per-unit',type=int,default=60,help='Max new parcels per selected unit');ap.add_argument('--units',nargs='+',choices=UNITS,default=['2019_TCG','2020_TCG','2020_TCF']);ap.add_argument('--allow-subthreshold',action='store_true',help='Allow positive core response below 0.40 only if insufficient vote-pass candidates');ap.add_argument('--dpi',type=int,default=600);ap.add_argument('--pad',type=int,default=4);a=ap.parse_args()
    base=a.base.resolve();f04=(a.f04 or base/F04REL).resolve();f01=(a.f01 or base/F01REL).resolve();raw=(a.raw_root or base/'datasets/Sen4AgriNet/data').resolve();out=a.out.resolve()
    req(a.dpi>=150 and a.pad>=0 and a.per_unit>0 and len(set(a.units))==len(a.units),'Invalid options');req(not any(out.is_relative_to(x) for x in [f04,f01,raw,base/'baidu_download']),'Output must be outside frozen data');req(not out.exists() or (out.is_dir() and not any(out.iterdir())),'Use fresh output');out.mkdir(parents=True,exist_ok=True)
    req(sha(f04/'package_manifest.csv')==PIN,'F04 manifest mismatch');man=pd.read_csv(f04/'package_manifest.csv').set_index('relative_path');pix=table(f04,'F01_fixed_case_pixels.csv',man);tr=table(f04,'F01_fixed_case_trajectories.csv',man);req(len(pix)==770 and len(tr)==96,'Frozen examples count')
    fr=FrozenInputs(base,f01);dt=pd.read_csv(fr.pin(base/MAPREL),float_precision='round_trip');req(len(dt)==1810 and not dt.duplicated(['unit','file']).any(),'Date map shape')
    sl=shortlist(f01,a.units,a.per_unit);req(len(sl)>0,'Empty shortlist');sl.to_csv(out/'shortlisted_parcels.csv',index=False);print('SHORTLIST',len(sl),flush=True)
    originals={};results=[]
    # Always replay existing cases if their unit is processed. This validates the new-date scorer.
    all_units=list(dict.fromkeys(a.units+[c[0] for c in CASES]))
    for u in all_units:
        print('UNIT_START',u,flush=True);z=Unit(u,fr,dt)
        for unit,pid,j,day,n,nc,nb,nms,nmm in CASES:
            if unit!=u:continue
            old=pix[(pix.unit==u)&(pix.parcel_id==pid)].copy();oldtr=tr[(tr.unit==u)&(tr.parcel_id==pid)].sort_values('raw_index').reset_index(drop=True);file=old.file.iloc[0];r=z.parcel(file,pid);new=pixel_table(r,j)
            key=['x','y'];old=old.sort_values(key).reset_index(drop=True);new=new.sort_values(key).reset_index(drop=True)
            for k in key+['pixel_type','BA_PRPAD','MeanSTD','MedianMAD','BA_reference_supported']:req(np.array_equal(old[k].to_numpy(),new[k].to_numpy()),'Original pixel replay mismatch '+u+' '+k)
            req(np.allclose(old.ndvi,new.ndvi,rtol=0,atol=1e-12,equal_nan=True),'Original NDVI mismatch')
            nt=r['tr'];req(np.array_equal(nt.date.to_numpy(),oldtr.date.to_numpy()) and np.array_equal(nt.n_reference.to_numpy(),oldtr.n_reference.to_numpy()),'Original trajectory key/count mismatch')
            for k in ['core_median','reference_median','reference_sigma','core_rate','boundary_rate','all_rate']:req(np.allclose(nt[k],oldtr[k],rtol=0,atol=1e-12,equal_nan=True),'Original trajectory replay mismatch '+u+' '+k)
            originals[(u,pid)]=(old,oldtr);print('ORIGINAL_REPLAY_PASS',u,pid,flush=True)
        us=sl[sl.unit==u].sort_values(['file','parcel_id'])
        for k,row in enumerate(us.itertuples(),1):
            r=z.parcel(row.file,int(row.parcel_id));results.append(counts_by_date(r))
            if k%20==0:print('SCAN',u,k,len(us),flush=True)
        del z
    all_dates=pd.concat(results,ignore_index=True);all_dates.to_csv(out/'all_scanned_parcel_dates.csv',index=False)
    ranked=rank_candidates(all_dates);ranked.to_csv(out/'eligible_positive_dates.csv',index=False)
    pool=ranked[ranked.vote_pass];need=3 if a.layout=='reselect3' else 1
    def unique_ids(q): return q.drop_duplicates('parcel_id')
    if len(unique_ids(pool))<need and a.allow_subthreshold:pool=ranked
    # Select distinct parcel IDs, preferring >=0.40; for 3 new examples prefer distinct units.
    pool=unique_ids(pool);req(len(pool)>=need,'Insufficient qualifying positive parcels. Inspect eligible_positive_dates.csv; expand --per-unit/--units; no condition silently relaxed.')
    selected=[]
    if need==3:
        for row in pool.drop_duplicates('unit').head(need).itertuples():selected.append(row)
        ids={r.parcel_id for r in selected}
        for row in pool.itertuples():
            if len(selected)==need:break
            if row.parcel_id not in ids:selected.append(row);ids.add(row.parcel_id)
    else:selected=[next(pool.itertuples())]
    chosen=pd.DataFrame([r._asdict() for r in selected]);chosen.to_csv(out/'selected_positive_dates.csv',index=False)
    print('SELECTED_POSITIVE',chosen[['unit','parcel_id','date','BA_total','MeanSTD_total','MedianMAD_total','core_rate','boundary_rate']].to_string(index=False),flush=True)
    fresh=[]
    for u in dict.fromkeys(r.unit for r in selected):
        z=Unit(u,fr,dt)
        for row in selected:
            if row.unit!=u:continue
            r=z.parcel(row.file,int(row.parcel_id));j=int(row.raw_index);p=pixel_table(r,j)
            req(int(p.BA_PRPAD.sum())==int(row.BA_total) and int(p.MeanSTD.sum())==int(row.MeanSTD_total) and int(p.MedianMAD.sum())==int(row.MedianMAD_total),'Final candidate replay mismatch')
            fresh.append((p,r['tr'],False))
        del z
    old=[(*originals[(c[0],c[1])],True) for c in CASES]
    if a.layout=='four':cases=old+fresh
    elif a.layout=='replace-first':cases=fresh+old[1:]
    else:cases=fresh
    fonts={f.name for f in fontManager.ttflist};font=next((f for f in ['Arial','Liberation Sans','DejaVu Sans'] if f in fonts),'DejaVu Sans');plt.rcParams.update({'font.family':font,'axes.linewidth':.5})
    size=(round(3.4/2.54*a.dpi),round(4.0/2.54*a.dpi));tsize=(round(6.75/2.54*a.dpi),round(4.1/2.54*a.dpi))
    reports=[render(p,t,raw,out,i,a,size,tsize,orig) for i,(p,t,orig) in enumerate(cases,1)]
    rows=[]
    for r in reports:
        rr={k:v for k,v in r.items() if k not in ['counts','band_indices']}
        for m,c in r['counts'].items():
            for zone,v in c.items():rr[m+'_'+zone]=v
        rows.append(rr)
    pd.DataFrame(rows).to_csv(out/'case_metadata.csv',index=False)
    req(any(r['BA_total']>0 for r in reports),'All-zero output');req(all(r['BA_total']<=min(r['MeanSTD_total'],r['MedianMAD_total']) for r in reports),'Count dominance violation')
    png=list(out.rglob('*.png'));req(len(png)==7*len(cases),'Unexpected panel count')
    for p in png:
        with Image.open(p) as im:req(im.size==(tsize if p.name=='07_Core_Response_Fraction.png' else size),'Output dimension mismatch')
    fr.check_unchanged();pd.DataFrame(fr.checked.values()).to_csv(out/'verified_inputs.csv',index=False)
    audit=dict(status='FIG04_RESELECT_COMPLETE',layout=a.layout,shortlisted=len(sl),dates_examined=len(all_dates),positive_eligible=len(ranked),vote_pass_eligible=int(ranked.vote_pass.sum()),panels=len(png),dpi=a.dpi,panel_cm=[3.4,4.0],trajectory_cm=[6.75,4.1],font=font,cases=reports,limits=['Purposively selected illustrations, not independent damage labels or an unbiased performance sample.','BA-PRPAD response counts must be positive for new examples and no greater than either baseline; all selected dates have full valid and supported pixel coverage.','Original examples replayed against frozen pixel maps and trajectories; new dates computed using unchanged F01 formulas, not historical per-date archived maps.','No screening scores, no parameter changes, no edits to frozen inputs.','Raw NC verified against Stage3 selected NDVI, timestamp and geometry; no historical full-file SHA claim.','Bounded candidate search, not exhaustive over the full cohort.'])
    (out/'plot_audit.json').write_text(json.dumps(audit,indent=2));print('FIG04_RESELECT_COMPLETE',len(png),out,flush=True)

if __name__=='__main__':main()
