#!/usr/bin/env python3
"""Fig. 6 from archived STEP04–06 results; read-only, no experiment rerun.
Requires numpy, pandas, matplotlib, Pillow. Use the bundled source directory.
The five plotted series represent six methods: MeanSTD and ParcelMeanSTD
are combined only after checking equality in every displayed comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

# Exact colors requested for Fig. 6 (two baseline colors differ from Fig. 4 V3).
COLORS={'IForestTime':'#7C65A8','MeanSTD':'#5B8E7D','ParcelMeanSTD':'#5B8E7D',
        'MedianMAD':'#D9822B','BA-PRPAD-CS':'#1F7A6E','BA-PRPAD':'#3B6E9C'}
NAMES={'A4_Combined':'BA-PRPAD-CS'}
METHODS=['IForestTime','MeanSTD','MedianMAD','BA-PRPAD-CS','BA-PRPAD']
ALL=METHODS+['ParcelMeanSTD']
LABELS={m:m for m in ALL}; LABELS['MeanSTD']='MeanSTD / ParcelMeanSTD'
MARKERS={'IForestTime':'s','MeanSTD':'^','MedianMAD':'D','BA-PRPAD-CS':'o','BA-PRPAD':'o'}
INK='#1E293B'; GRID='#E2E8F0'; SLATE='#475569'; GRAY='#94A3B8'; CORAL='#D64550'
CS='BA-PRPAD-CS'; BA='BA-PRPAD'; COMMON='common_5doses'; DOSES=[.05,.10,.15,.20,.25]
TRACKS=['all_cases','per_dose_clip',COMMON]
S6='s6/B_formal_summary_FIX01_20261129_180441_62119/'

def req(ok,msg):
    if not ok: raise RuntimeError(msg)

def style():
    fs={f.name for f in font_manager.fontManager.ttflist}
    font=next(f for f in ['Arial','Helvetica','Liberation Sans','DejaVu Sans'] if f in fs)
    plt.rcParams.update({'font.family':font,'font.size':7.5,'axes.labelsize':8,'axes.titlesize':8,
        'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':8,'axes.spines.top':False,
        'axes.spines.right':False,'axes.edgecolor':INK,'axes.labelcolor':INK,'axes.linewidth':.65,
        'text.color':INK,'xtick.color':INK,'ytick.color':INK,'xtick.major.size':3,'ytick.major.size':3,
        'xtick.major.width':.65,'ytick.major.width':.65,'axes.axisbelow':True,'figure.facecolor':'white',
        'axes.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
    return font

def load(src):
    manifest=json.loads((src/'source_manifest.json').read_text())
    for r in manifest['files']:
        f=src/r['path']; req(f.is_file() and f.stat().st_size==r['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256'],'Source SHA mismatch: '+str(f))
    req(json.loads((src/'s4/five_doses/STEP04_audit.json').read_text())['status']=='STEP04_PASS','STEP04 failed')
    audit=json.loads((src/'s5/results/STEP05_audit.json').read_text())
    req(audit['status']=='STEP05_PASS' and audit['gate']['selected']=='A4_Combined' and audit['case_count']==576,'STEP05 lock failed')
    req(json.loads((src/(S6+'audit.json')).read_text())['status']=='PASS','STEP06 summary failed')
    def read(name):
        d=pd.read_csv(src/('s5/results/STEP05_'+name+'.csv'));d.method=d.method.replace(NAMES)
        d['dose']=pd.to_numeric(d.dose,errors='coerce');return d[d.method.isin(ALL)&d.dose.notna()].copy()
    p=read('pauc'); c=read('curves'); o=read('calibrated'); d=read('actual_burden_descriptive')
    # Verify all 25 original baseline/dose pAUC values against STEP04.
    old=pd.read_csv(src/'s4/five_doses/STEP04_partial_area_descriptive.csv');old['dose']=old.delta_ndvi.abs()
    z=p[(p.track==COMMON)&(p.method!=CS)].merge(old,on=['method','dose'],validate='one_to_one')
    req(len(z)==25 and np.allclose(z.pauc_0_30,z.normalized_partial_area_0_30,atol=1e-12,rtol=0),'STEP04 pAUC mismatch')
    common=p[p.track==COMMON];req(len(common)==30 and (common.positive_cases==146).all() and (common.positive_times==438).all() and (common.background_times==2810).all(),'Common denominator mismatch')
    op=o[(o.track==COMMON)&np.isclose(o.dose,.25)&np.isclose(o.target_calibration_burden,.2)].copy()
    req(len(op)==6 and (op.positive_times==438).all() and (op.background_times==2810).all(),'Operating point denominator mismatch')
    th=pd.read_csv(src/(S6+'thresholds.csv'))
    for m in [BA,CS]:
        a=op[op.method==m].iloc[0]; b=th[(th.method==m)&np.isclose(th.target,.2)].iloc[0]
        req(np.allclose([a.threshold,a.calibration_burden,a.actual_burden],[b.threshold,b.calibration_burden,b.heldout_burden],rtol=0,atol=1e-12),'STEP06 threshold mismatch '+m)
    # Verify identical MeanSTD/ParcelMeanSTD plotted values and curve rows.
    for frame,keys,cols in [(common,['dose'],['pauc_0_30']),
        (c[(c.track==COMMON)&np.isclose(c.dose,.25)],['target_calibration_burden'],['actual_burden','detection']),
        (op,['dose'],['actual_burden','detection'])]:
        a=frame[frame.method=='MeanSTD'].sort_values(keys);b=frame[frame.method=='ParcelMeanSTD'].sort_values(keys)
        req(len(a)==len(b)>0 and np.allclose(a[keys+cols],b[keys+cols],rtol=0,atol=1e-12),'Merged baselines not equivalent')
    return manifest,p,c,op,d

def curve_from_archive(rows):
    # Exact STEP05 convention: explicit no-alert endpoint, duplicate actual
    # burdens resolved by maximum detection; piecewise linear interpolation.
    by={0.:0.}
    for r in rows.itertuples(): by[r.actual_burden]=max(by.get(r.actual_burden,0.),r.detection)
    x=np.array(sorted(by)); y=np.array([by[v] for v in x]);req(x[-1]>=.30 and np.all(np.diff(y)>=-1e-12),'Invalid curve support')
    xx=np.r_[0.,x[(x>0)&(x<.30)],.30]; yy=np.interp(xx,x,y)
    trap=getattr(np,'trapezoid',None) or np.trapz
    return x,y,xx,yy,float(trap(yy,xx)/.30)

def title(ax,tag,name):
    ax.text(0,1.045,tag,transform=ax.transAxes,ha='left',va='bottom',fontsize=9,fontweight='bold')
    ax.annotate(name,(0,1.045),xycoords='axes fraction',xytext=(19,0),textcoords='offset points',ha='left',va='bottom',fontsize=8,fontweight='normal')

def grid(ax,axis='y'):
    ax.grid(axis=axis,ls='--',lw=.5,color=GRID);ax.tick_params(pad=2.5)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--source-dir',type=Path,default=Path(__file__).resolve().parent/'source');ap.add_argument('--outdir',type=Path,default=Path('fig06_output'));args=ap.parse_args()
    manifest,p,c,op,d=load(args.source_dir);out=args.outdir;out.mkdir(parents=True,exist_ok=True);font=style()
    # Exact page dimensions. Panel B reserves an independent right margin for leader labels.
    fig=plt.figure(figsize=(18.2/2.54,11.4/2.54),dpi=180)
    axa=fig.add_axes([.105,.625,.378,.30]); axb=fig.add_axes([.603,.625,.222,.30]);
    axc=fig.add_axes([.167,.125,.275,.30]); cax=fig.add_axes([.453,.125,.014,.30]); axd=fig.add_axes([.603,.125,.365,.30]);
    cp=p[p.track==COMMON].pivot(index='dose',columns='method',values='pauc_0_30')
    # (a) grouped bars, omit only the weakest dose from display, not the cohort.
    title(axa,'(a)','Fixed-dose screening performance');grid(axa)
    xx=np.arange(4);w=.158
    for i,m in enumerate(METHODS):
        axa.bar(xx+(i-2)*w,cp.loc[DOSES[1:],m],width=w*.91,color=COLORS[m],label=LABELS[m],linewidth=0)
    axa.set(xlim=(-.48,3.48),ylim=(0,.75),ylabel=r'Normalized pAUC$_{0–30}$',xlabel=r'Fixed $\Delta$NDVI')
    axa.set_xticks(xx,[f'−{v:.2f}' for v in DOSES[1:]]);axa.set_yticks([0,.15,.30,.45,.60,.75]);axa.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    axa.legend(loc='upper left',bbox_to_anchor=(.005,.995),frameon=False,fontsize=7.5,handlelength=1.05,labelspacing=.24,handletextpad=.4,borderaxespad=.15)
    # Place the low-dose note above the axes, not over bars or legend.
    fig.text(.105,.505,f'At −0.05: maximum pAUC = {cp.loc[.05,ALL].max():.4f}.',ha='left',va='bottom',fontsize=7.5,color=SLATE)
    # (b) actual archived knots; no spline, fitted ROC, or guessed points.
    title(axb,'(b)','Sensitivity–burden trade-off');grid(axb,'both')
    plotcurves={};curve_rows=[];actual20={}
    for m in METHODS:
        rows=c[(c.track==COMMON)&(c.method==m)&np.isclose(c.dose,.25)]
        x,y,xx,yy,area=curve_from_archive(rows)
        req(abs(area-cp.loc[.25,m])<1e-12,'Curve pAUC replay mismatch '+m)
        value=float(np.interp(.2,x,y)); reference=d[(d.track==COMMON)&(d.method==m)&np.isclose(d.dose,.25)&np.isclose(d.actual_burden,.2)]
        req(len(reference)==1 and abs(value-reference.interpolated_detection.iloc[0])<1e-12,'20% interpolation replay mismatch '+m)
        plotcurves[m]=(x,y);actual20[m]=value
        curve_rows.extend(dict(method=m,actual_burden=v,detection=z) for v,z in zip(xx,yy))
        axb.plot(xx*100,yy*100,color=COLORS[m],lw=1.65 if m==CS else 1.15,ls='--' if m==BA else '-',zorder=3)
    a,b=plotcurves[BA],plotcurves[CS];knots=np.unique(np.r_[0.,.3,a[0][(a[0]>0)&(a[0]<.3)],b[0][(b[0]>0)&(b[0]<.3)]])
    axb.fill_between(knots*100,np.interp(knots,*a)*100,np.interp(knots,*b)*100,color=COLORS[CS],alpha=.14,lw=0,zorder=1)
    axb.plot([0,30],[0,30],ls=':',lw=.85,color=GRAY,zorder=1)
    axb.axvline(20,color=SLATE,ls='--',lw=.9,zorder=2);axb.text(19.6,96,'20% burden',ha='right',va='top',fontsize=7.5,color=SLATE)
    axb.set(xlim=(0,30),ylim=(0,100),xlabel='Actual background burden (%)',ylabel='Event-time detection (%)');axb.set_xticks([0,10,20,30]);axb.set_yticks([0,20,40,60,80,100])
    # Shared right margin: one set of callouts, no second legend.
    yslots=[94,78,62,46,30]
    for m,slot in zip(METHODS,yslots):
        v=100*actual20[m]; color=COLORS[m];axb.plot(20,v,marker=MARKERS[m],ms=4,mfc='white' if m==BA else color,mec=color,mew=.85,zorder=5)
        axb.annotate(f'{m}: {v:.1f}%' ,xy=(20,v),xytext=(1.025,slot/100),textcoords='axes fraction',ha='left',va='center',fontsize=7.5,color=color,annotation_clip=False,clip_on=False,bbox=dict(boxstyle='round,pad=.12',facecolor='white',edgecolor=color,linewidth=.45),arrowprops=dict(arrowstyle='-',color=color,lw=.6,shrinkA=1,shrinkB=3,relpos=(0,.5)))
    # (c) all three tracks; differences computed before rounding.
    title(axc,'(c)','Gain from combined scale')
    gain=np.empty((3,2));scores=np.empty_like(gain);gain_rows=[];tracks_labels=[]
    for i,track in enumerate(TRACKS):
        times=[]
        for j,dose in enumerate([.15,.25]):
            z=p[(p.track==track)&np.isclose(p.dose,dose)].set_index('method');req(len(z)==6,'Track missing')
            req(z.loc[BA,'positive_times']==z.loc[CS,'positive_times'],'Track denominator differs')
            base=z.loc[BA,'pauc_0_30'];new=z.loc[CS,'pauc_0_30'];gain[i,j]=new-base;scores[i,j]=new;times.append(int(z.loc[BA,'positive_times']))
            gain_rows.append(dict(track=track,dose=-dose,positive_times=times[-1],ba_pauc=base,cs_pauc=new,delta_pauc=new-base))
        tracks_labels.append(['All cases\n(576 times)','Per-dose clip\n(573 / 438 times)','Common 5-dose\n(438 times)'][i]); req(times==[[576,576],[573,438],[438,438]][i],'Track count mismatch')
    norm=Normalize(0,.07);cmap=plt.get_cmap('YlGnBu');im=axc.imshow(gain,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest')
    axc.set_xticks([0,1],['−0.15','−0.25']);axc.set_yticks(range(3),tracks_labels);axc.set_xlabel(r'Fixed $\Delta$NDVI');axc.tick_params(length=0,pad=4)
    for sp in axc.spines.values():sp.set_visible(False)
    axc.set_xticks([-.5,.5,1.5],minor=True);axc.set_yticks([-.5,.5,1.5,2.5],minor=True);axc.grid(which='minor',color='white',linewidth=.8);axc.tick_params(which='minor',bottom=False,left=False)
    for i in range(3):
        for j in range(2):
            rgb=cmap(norm(gain[i,j]))[:3];fg='white' if np.dot(rgb,[.299,.587,.114])<.53 else INK
            axc.text(j,i-.12,f'{gain[i,j]:+.4f}',ha='center',va='center',fontsize=8,fontweight='bold',color=fg)
            axc.text(j,i+.20,f'({scores[i,j]:.4f})',ha='center',va='center',fontsize=7.5,color=fg)
    cb=fig.colorbar(im,cax=cax,ticks=[0,.02,.04,.06]);cb.ax.tick_params(labelsize=7.5,length=2,pad=2);cb.outline.set_linewidth(.5);cb.set_label(r'Net gain $\Delta$pAUC$_{0–30}$',fontsize=8,labelpad=3)
    # (d) distinct 2D coordinates: burden and sensitivity are NOT interchangeable.
    title(axd,'(d)','Frozen 20% calibration target');grid(axd,'both');axd.axvspan(13.5,20,color='#F8FAFC',zorder=0);axd.axvline(20,color=CORAL,ls='--',lw=1.0,zorder=2)
    axd.text(19.87,39.2,'20% cal. target',color=CORAL,ha='right',va='bottom',fontsize=7.5)
    axd.set(xlim=(13.5,21.5),ylim=(38,84),xlabel='Actual held-out background burden (%)',ylabel='Event-time detection (%)');axd.set_xticks([14,16,18,20]);axd.set_yticks([40,50,60,70,80]);
    q=op.set_index('method'); pos={m:(100*q.loc[m,'actual_burden'],100*q.loc[m,'detection']) for m in METHODS}
    # Independent fixed offsets in points, with short method labels to avoid overlap.
    offsets={'IForestTime':(-6,1,'right','center'),'MeanSTD':(7,2,'left','center'),'MedianMAD':(8,2,'left','bottom'),CS:(8,-3,'left','top'),BA:(9,-2,'left','center')}
    for m,(x,y) in pos.items():
        color=COLORS[m];axd.plot(x,y,marker=MARKERS[m],ls='none',ms=6 if m in [BA,CS] else 5,mfc='white' if m==BA else color,mec=color if m==BA else 'white',mew=1.1 if m==BA else .55,zorder=5)
        dx,dy,ha,va=offsets[m];label='MeanSTD*' if m=='MeanSTD' else m
        axd.annotate(f'{label}\n({x:.2f}, {y:.2f})',(x,y),xytext=(dx,dy),textcoords='offset points',ha=ha,va=va,fontsize=7.5,linespacing=1.05)
    axd.annotate('',xy=pos[CS],xytext=pos[BA],arrowprops=dict(arrowstyle='-|>',lw=1.15,ls='--',color=COLORS[CS],shrinkA=5,shrinkB=5),zorder=3)
    delta=pos[CS][1]-pos[BA][1]; axd.text(14.0,59.1,f'+{delta:.1f} pp\ndetection',color=COLORS[CS],fontsize=7.5,ha='left',va='center')
    # Note outside canvas axes but within physical figure; avoids duplicate long baseline label.
    fig.text(.603,.018,'* MeanSTD and ParcelMeanSTD coincide.',fontsize=7.0,ha='left',va='bottom',color=SLATE)
    # Record underlying exact values, not values transcribed from generated image.
    cp.reset_index().to_csv(out/'fig06_dose_pauc.csv',index=False);pd.DataFrame(curve_rows).to_csv(out/'fig06_curve_knots.csv',index=False)
    pd.DataFrame(gain_rows).to_csv(out/'fig06_track_gain.csv',index=False);op.to_csv(out/'fig06_operating_points.csv',index=False)
    pd.DataFrame([dict(method=m,actual_burden=.2,detection=v) for m,v in actual20.items()]).to_csv(out/'fig06_actual20.csv',index=False)
    for ext in ['pdf','svg','png','tiff']:
        opts={'dpi':600} if ext=='tiff' else {'dpi':300} if ext=='png' else {}
        if ext=='tiff':opts['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(out/f'fig06_fixed_dose.{ext}',**opts)
    plt.close(fig)
    prov=dict(status='FIG06_PASS',font=font,dimensions_cm=[18.2,11.4],source=manifest,method_palette=COLORS,cohort='development benchmark; 146 core cases / 438 common eligible positive event times; 96 heldout clean cases / 2810 valid times',calibration='96 calibration clean cases; 3137 valid times; strict score > threshold; frozen 20% target distinct from actual burden',pauc='normalized partial area under descriptive sensitivity–background burden curve, not AUROC',curve='archived threshold-grid knots, duplicate burden maximum, explicit no-alert endpoint, piecewise linear interpolation; no smoothing or extrapolation',delta_detection_pp=delta,delta_actual_burden_pp=pos[CS][0]-pos[BA][0],note='MeanSTD and ParcelMeanSTD coincide in plotted comparisons only; latest requested baseline palette differs from Fig.4 V3')
    (out/'fig06_provenance.json').write_text(json.dumps(prov,indent=2,ensure_ascii=False)+'\n');print('FIG06_PASS',str(out));print('20% actual burden:',{m:round(100*v,3) for m,v in actual20.items()});print('Calibrated gain pp:',delta,'burden change pp:',prov['delta_actual_burden_pp']);print('Track gains:',gain.tolist())

if __name__=='__main__':main()
