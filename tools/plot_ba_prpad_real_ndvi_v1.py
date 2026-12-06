#!/usr/bin/env python3
"""Export real Stage-4 core-median NDVI curves, without fitting or interpolation."""
import argparse
import csv
import json
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

ROOT = Path('/data/sy/BA-PRAD/baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1')
UNITS = [f'{y}_{r}' for y in (2019, 2020) for r in ('TCF','TCG','TDG')]
RED, BLUE, PALE = '#C51C29', '#1765A8', '#A9C8E3'
K, MAD_FACTOR, EPS, MIN_REF = 2.0, 1.4826, 1e-6, 3

def scalar(v):
    if isinstance(v, np.generic): v = v.item()
    if isinstance(v, bytes): v = v.decode('utf-8')
    return v

def load_table(path):
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    names = a.dtype.names or ()
    print('INPUT:', path, '\nSHAPE:', a.shape, '\nDTYPE:', a.dtype)
    if a.ndim != 1 or not {'parcel_id','crop_label'}.issubset(names):
        raise ValueError('Expected 1-D structured array with parcel_id and crop_label.')
    cols = []
    for n in names:
        m = re.fullmatch(r'(?:ndvi[_-]?)?t[_-]?(\d+)', n, re.I)
        if m: cols.append((int(m.group(1)), n))
    cols.sort()
    if len(cols) < 3 or len({i for i,n in cols}) != len(cols):
        raise ValueError('Cannot unambiguously identify time columns t1, t2, ...; inspect DTYPE above.')
    return a, cols

def values(a, cols, idx):
    v = np.column_stack([np.asarray(a[n][idx], dtype=np.float64) for _, n in cols])
    # Physical NDVI range: do not clip, impute, smooth, or include fill values.
    v[~np.isfinite(v) | (v < -1) | (v > 1)] = np.nan
    return v

def setup():
    plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Arial','Helvetica','Liberation Sans','DejaVu Sans'],
        'font.size':10, 'axes.labelsize':11, 'xtick.labelsize':10, 'ytick.labelsize':10,
        'axes.linewidth':0.9, 'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
        'mathtext.fontset':'stixsans'})

def axes_for(t, ymin, title):
    fig, ax = plt.subplots(figsize=(3.65,2.65))
    fig.subplots_adjust(left=.17, right=.965, bottom=.22, top=.94 if not title else .86)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlim(t[0]-.025*(t[-1]-t[0]), t[-1]+.025*(t[-1]-t[0]))
    ax.set_ylim(ymin,1.0)
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    # Symbolic time indices from actual Stage-4 columns; no invented dates.
    mid = len(t)//2
    ids = sorted(set([0,1,mid,len(t)-2,len(t)-1]))
    if len(t) >= 5:
        labels = {0:r'$t_1$',1:r'$t_2$',mid:r'$\cdots$',len(t)-2:r'$t_{T-1}$',len(t)-1:r'$t_T$'}
        # On long series the two edge ticks would overlap. Use representative positions,
        # and label their TRUE indices instead of falsely labeling them t2 / t(T-1).
        if len(t)>12:
            ids = sorted(set([0,round((len(t)-1)*.25),mid,round((len(t)-1)*.75),len(t)-1]))
            labels = {i: rf'$t_{{{t[i]}}}$' for i in ids}
            labels[mid] = r'$\cdots$'
            if t[0] == 1: labels[0] = r'$t_1$'
            labels[len(t)-1] = r'$t_T$'
        else:
            labels[0] = rf'$t_{{{t[0]}}}$'
            labels[1] = rf'$t_{{{t[1]}}}$'
            labels[len(t)-2] = rf'$t_{{{t[-2]}}}$' if t[-2] != t[-1]-1 else r'$t_{T-1}$'
        ax.set_xticks(t[ids], [labels[i] for i in ids])
    else:
        ax.set_xticks(t, [rf'$t_{{{i}}}$' for i in t])
    ax.set_xlabel('Time (t)', labelpad=3)
    ax.set_ylabel('NDVI', labelpad=4)
    ax.tick_params(direction='out',length=3.5,width=.8,pad=2.5)
    if title: ax.set_title(title, fontsize=11, fontweight='semibold', pad=5)
    return fig, ax

def save(fig, out, stem):
    for ext in ('png','pdf','svg'):
        fig.savefig(out/f'{stem}.{ext}', dpi=600 if ext=='png' else 300)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--unit',choices=UNITS,default='2019_TCG')
    p.add_argument('--input',type=Path,help='Explicit Stage-4 center median NPY path')
    p.add_argument('--parcel-id',help='Exact target ID; otherwise select deterministically by valid coverage')
    p.add_argument('--crop-label',help='Optional exact crop label for automatic selection')
    p.add_argument('--max-curves',type=int,default=24,help='Maximum displayed background curves; all references used for statistics')
    p.add_argument('--seed',type=int,default=3407)
    p.add_argument('--outdir',type=Path,required=True)
    p.add_argument('--titles',action='store_true',help='Add titles above individual plots')
    p.add_argument('--reference-legend',action='store_true',help='Add reference legend below plot (inside axes)')
    args=p.parse_args()
    if args.max_curves<1: p.error('--max-curves must be >=1')
    path=args.input or args.root/args.unit/'04_parcel_timeseries'/'parcel_center_timeseries_median.npy'
    a, cols=load_table(path)
    t=np.array([i for i,n in cols]); ids=a['parcel_id']; crops=a['crop_label']
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Duplicate parcel_id rows within unit; cannot safely construct leave-one-out reference.')
    if args.parcel_id is not None:
        found=np.array([i for i,v in enumerate(ids) if str(scalar(v))==args.parcel_id],dtype=int)
        if len(found)!=1: raise ValueError(f'Target parcel_id={args.parcel_id!r} not found uniquely.')
        target=int(found[0]); crop=crops[target]
        if args.crop_label is not None and str(scalar(crop))!=args.crop_label:
            raise ValueError('Target crop_label does not match requested crop.')
    else:
        # Choose the best-covered real parcel without selecting on curve shape or anomaly response.
        # Compare counts in chunks to avoid materializing the whole unit in RAM.
        best=None
        unique, counts=np.unique(crops,return_counts=True)
        for c,n in zip(unique,counts):
            if n < MIN_REF+1 or (args.crop_label is not None and str(scalar(c))!=args.crop_label): continue
            if scalar(c) is None or str(scalar(c)).strip().lower() in ('','nan','none'): continue
            ii=np.flatnonzero(crops==c)
            valid_count=np.zeros(len(t),dtype=np.int64)
            for start in range(0,len(ii),4096):
                valid_count += np.isfinite(values(a,cols,ii[start:start+4096])).sum(axis=0)
            for start in range(0,len(ii),4096):
                block=ii[start:start+4096]; ok=np.isfinite(values(a,cols,block))
                # At each plotted target date, subtract target itself from the reference count.
                overlap=(ok & (valid_count[None,:]>=MIN_REF+1)).sum(axis=1)
                total=ok.sum(axis=1)
                for j,ov,tot in zip(block,overlap,total):
                    if ov<3: continue
                    key=(-int(ov),-int(tot),str(scalar(ids[j])))
                    if best is None or key<best[0]: best=(key,int(j))
        if best is None: raise ValueError('No parcel has at least 3 target dates with >=3 valid other same-crop parcels.')
        target=best[1]; crop=crops[target]
    ref_idx=np.flatnonzero((crops==crop) & (ids!=ids[target]))
    if len(ref_idx)<MIN_REF: raise ValueError('Fewer than three other same-crop parcels.')
    q=values(a,cols,np.array([target]))[0]
    ref=values(a,cols,ref_idx)
    count=np.isfinite(ref).sum(axis=0)
    med=np.full(len(t),np.nan); sig=med.copy()
    for j in np.flatnonzero(count>=MIN_REF):
        v=ref[:,j]; v=v[np.isfinite(v)]; med[j]=np.median(v)
        sig[j]=max(MAD_FACTOR*np.median(np.abs(v-med[j])),EPS)
    low,high=med-K*sig,med+K*sig
    if np.sum(np.isfinite(q)&np.isfinite(med))<3: raise ValueError('Insufficient jointly valid target/reference dates.')
    # Choose a fixed display sample, independent of NDVI or anomaly score.
    eligible=np.flatnonzero(np.isfinite(ref).sum(axis=1)>=2)
    rng=np.random.default_rng(args.seed)
    shown=np.sort(rng.choice(eligible,size=min(args.max_curves,len(eligible)),replace=False))
    out=args.outdir; out.mkdir(parents=True,exist_ok=True)
    # Use a common axis range, retaining any real negative observations or visible reference band.
    visible=np.concatenate([q,ref[shown].ravel(),low,high]); visible=visible[np.isfinite(visible)]
    ymin=max(-1.0,min(0.0,np.floor(visible.min()*5)/5))
    # Marker locations are representative real observations; all valid observations are connected.
    markers=np.unique(np.linspace(0,len(t)-1,min(8,len(t))).round().astype(int)).tolist()
    setup()
    fig,ax=axes_for(t,ymin,'Target parcel NDVI time series' if args.titles else None)
    ax.plot(t,q,color=RED,lw=1.85,marker='o',ms=5,mfc='white',mec=RED,mew=1.5,markevery=markers,label=r'Target parcel ($p$)')
    ax.legend(loc='upper center',fontsize=9,frameon=True,facecolor='white',edgecolor='#E1E5EA',framealpha=.95,borderpad=.35,handlelength=2.0)
    save(fig,out,'01_Target_parcel_NDVI')
    fig,ax=axes_for(t,ymin,'Same-crop reference ensemble' if args.titles else None)
    ax.fill_between(t,low,high,where=np.isfinite(med),color=PALE,alpha=.42,lw=0,zorder=1)
    for j in shown: ax.plot(t,ref[j],color='#A9BFD3',lw=.65,alpha=.42,zorder=2)
    ax.plot(t,med,color=BLUE,lw=1.9,marker='o',ms=5,mfc='white',mec=BLUE,mew=1.5,markevery=markers,zorder=3)
    if args.reference_legend:
        ax.legend(handles=[Line2D([0],[0],color=BLUE,lw=1.9,marker='o',mfc='white',label=r'Median $m_{p,t}$'),Patch(facecolor=PALE,alpha=.42,label=r'$m_{p,t}\pm K\sigma_{p,t}$')],loc='best',fontsize=8,frameon=True)
    save(fig,out,'02_Same_crop_reference_ensemble')
    with (out/'03_real_ndvi_curves.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['time_index','target_ndvi','reference_median','reference_scaled_mad','lower_band','upper_band','valid_reference_count'])
        w.writerows(zip(t,q,med,sig,low,high,count))
    with (out/'04_reference_parcels.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['parcel_id','crop_label','displayed']); display=set(shown.tolist())
        w.writerows((scalar(ids[i]),scalar(crop),int(j in display)) for j,i in enumerate(ref_idx))
    meta={'unit':args.unit,'input':str(path.resolve()),'target_parcel_id':scalar(ids[target]),'crop_label':scalar(crop),
          'selection':'explicit parcel ID' if args.parcel_id is not None else 'maximum jointly valid dates; total valid dates; lexicographic parcel ID',
          'n_time_columns':len(t),'target_valid_dates':int(np.isfinite(q).sum()),'joint_valid_dates':int((np.isfinite(q)&np.isfinite(med)).sum()),
          'n_reference_parcels':len(ref_idx),'n_displayed_curves':len(shown),'display_seed':args.seed,'target_excluded':True,'K':K,'MAD_factor':MAD_FACTOR,'scale_floor':EPS,'minimum_valid_reference_count':MIN_REF,
          'note':'Real Stage-4 values. No interpolation or smoothing. NDVI outside [-1,1] treated as missing. Band is not a confidence interval; plot is limited to physical NDVI range.'}
    (out/'05_plot_metadata.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(meta,indent=2,ensure_ascii=False)); print('PLOT_EXPORT_COMPLETE:',out)

if __name__=='__main__': main()
