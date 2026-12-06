#!/usr/bin/env python3
"""Read-only publication renderer for the three frozen STEP07-F FIX02 cases.
No scores or response masks are fitted/recomputed. Original NC context is read
only for RGB/NDVI display, and checked against frozen parcel vectors.
V2: six spatial elements per case, borderless and annotation-free, 3.4 x 4 cm.
Trajectory plots and shared legend retain their original formatting.
"""
import argparse, hashlib, io, json, math, re, zipfile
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
    q=t[(t.method=='BA-PRPAD-CS')&np.isclose(t.target.astype(float),.20,atol=1e-12,rtol=0)]
    require(len(q)==1,'No unique CS 20% calibration cutoff')
    v=float(q.threshold.iloc[0]); require(np.isfinite(v),'Invalid cutoff'); return v

def verify_audits(d):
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
    return dict(spec=c,height=h,width=w,crop_origin=[r0,c0],rr=rr,cc=cc,inside=inside,outline=seg,rgb=rgb,ndvi=ndgrid,core=core,masks=masks,counts=counts,ticks=ticks,vals=vals,time_index=ti,source=str(raw),nc_sha256=rgbmeta['sha256'],asset_sha256=sha(asset),scores_sha256=sha(scorefile),full_observations=len(scores))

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
    if i==1: raster(ax,c,c['rgb']); outline(ax,c) # no scale bar or text
    elif i==2: raster(ax,c,c['ndvi'],CMAP,NORM);outline(ax,c)
    elif i==3: raster(ax,c,categorical(c,c['core'],[BOUNDARY,CORE]))
    elif 4<=i<=6:
        k=METHODS[i-4]; raster(ax,c,categorical(c,c['masks'][k],[NORMAL,ANOM])); outline(ax,c,EDGE,.8)
    else:
        t=c['ticks']; keep=(t>=limits[0])&(t<=limits[1]); v=c['vals']; ax.plot(t[keep],v[keep,0],color=BA,ls='--',lw=1.9,label='BA-PRPAD');ax.plot(t[keep],v[keep,1],color=CS,lw=2.0,label='BA-PRPAD-CS');ax.axhline(cut,color=CUT,ls='--',lw=1.35,label='20% cal. threshold'); mark=int(tc[1:]); ax.axvline(mark,color='#777777',ls=':',lw=1.1);ax.text(mark,.97*ymax,tc,ha='left',va='top',fontsize=11)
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
def preview(out):
    # Assemble ONLY independently rendered panels, not the supplied illustration.
    thumbs=[]; scale=.34
    for j in (1,2,3):
        row=[]
        for i,n in enumerate(NAMES[1:],start=1):
            with Image.open(out/f'case{j}'/f'{i+1:02d}_{n}.png') as im:
                im=im.convert('RGB'); target_h=round(MAP_HEIGHT_CM/2.54*DPI*scale); row.append(im.resize((round(im.width*target_h/im.height),target_h),Image.Resampling.LANCZOS))
        thumbs.append(row)
    widths=[x.width for x in thumbs[0]]; h=thumbs[0][0].height; gap=12; margin=20; header=55; footer=110
    w=sum(widths)+gap*(len(widths)-1)+margin*2; H=header+3*h+gap*2+footer+margin; canvas=Image.new('RGB',(w,H),'white'); dr=ImageDraw.Draw(canvas)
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
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,default=BASE);p.add_argument('--cases',type=Path,help='Exact verified FIX02 directory');p.add_argument('--step06-zip',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--time-window',default='t1:t17',help='t1:t17 to match reference, or full for complete archived series');p.add_argument('--dpi',type=int,default=600);p.add_argument('--png-only',action='store_true');a=p.parse_args()
    global DPI;DPI=a.dpi; require(100<=DPI<=1200,'DPI must be 100–1200');d=locate(a.base,a.cases);z=a.step06_zip or a.base/STEP06_REL;require(not a.out.exists(),'Output exists; choose new directory')
    stage,_=verify_audits(d);cut=read_threshold(z);print('SOURCE_CASES=',d,'FROZEN_CS_CUT=',cut,flush=True)
    cases=[load_case(d,a.base,c,stage) for c in CASES]
    if a.time_window=='full': limits=(min(int(c['ticks'].min()) for c in cases),max(int(c['ticks'].max()) for c in cases))
    else:
        mt=re.fullmatch(r't(\d+):t(\d+)',a.time_window);require(mt is not None,'Use t1:t17 or full');limits=tuple(map(int,mt.groups())); require(limits[0]<limits[1],'Bad time window')
        for c in cases:
            require(limits[0] in c['ticks'] and limits[1] in c['ticks'],'Requested window endpoints absent from frozen series; use --time-window full')
            require(limits[0]<=int(c['spec'][3][1:])<=limits[1],'Selected date outside requested window')
    vv=[c['vals'][(c['ticks']>=limits[0])&(c['ticks']<=limits[1])] for c in cases]; allv=np.concatenate(vv).ravel();finite=allv[np.isfinite(allv)];require(finite.size and min(finite.min(),cut)>=0,'Scores outside supported nonnegative display; inspect archive')
    mx=max(float(finite.max()),cut);ymax=max(1.,math.ceil(mx*5)/5);print('TIME_WINDOW=',limits,'YMAX=',ymax,flush=True)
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
        report.append(dict(case=j,unit=c['spec'][1],parcel=c['spec'][2],selected_time=c['spec'][3],core=c['spec'][4],boundary=c['spec'][5],counts=c['counts'],source_nc=c['source'],nc_sha256=c['nc_sha256'],asset_sha256=c['asset_sha256'],scores_sha256=c['scores_sha256'],full_observations=c['full_observations'],display_window=list(limits),crop_origin=c['crop_origin'],crop_native_shape=[c['height'],c['width']],map_width_cm=MAP_WIDTH_CM,map_height_cm=MAP_HEIGHT_CM,scale_bar_drawn=False));print('CASE',j,'PASS',c['counts'],'FULL_OBSERVATIONS',c['full_observations'],flush=True)
    # Metadata is data, not an image element. Keep it in a separate table.
    pd.DataFrame([dict(case=c['spec'][0],unit=c['spec'][1],parcel=c['spec'][2],selected_time=c['spec'][3],core=c['spec'][4],boundary=c['spec'][5],**{k+'_responses':v for k,v in c['counts'].items()}) for c in cases]).to_csv(a.out/'case_metadata.csv',index=False)
    legend(a.out,not a.png_only);preview(a.out)
    (a.out/'render_audit.json').write_text(json.dumps(dict(status='PASS',source_cases=str(d),source_step06_zip=str(z),calibration_cutoff=cut,calibration_target=.20,display_window=list(limits),cases=report,limitations=['MedianMAD selected-time mask reconstructed from pinned formula and verified at whole-season summary level only.','BA-PRPAD/MeanSTD selected-time aggregate counts verified; no archived pixel-level replay.','No independent real damage labels.','Scores are plotted without smoothing or imputation; invalid observations are gaps.','Map colors and RGB stretch are visualization choices; NDVI color display clipped to [0.10,0.85] only.']),indent=2));print('EXPORT_PASS: 18 annotation-free maps (3.4 x 4 cm) + 3 trajectories + metadata CSV + legend + preview;',a.out,flush=True)
if __name__=='__main__': main()
