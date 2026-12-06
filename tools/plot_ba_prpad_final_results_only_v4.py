#!/usr/bin/env python3
"""BA-PRPAD Paper 1: publication revisions: Fig. 5–7 (Fig. 3 optional).
Read-only frozen inputs. Never opens or modifies Fig04 real-parcel images.
Each figure and each panel are exported as PNG/PDF/SVG.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.font_manager import fontManager

BA='BA-PRPAD'; CS='BA-PRPAD-CS'; MS='MeanSTD'; PM='ParcelMeanSTD'; MM='MedianMAD'; IF='IForestTime'
M=[IF,MS,PM,CS,MM,BA]; SHORT=[IF,MS,MM,CS,BA]; PIX=[MS,MM,BA]
C={BA:'#386A93',CS:'#21786C',MS:'#608E7C',PM:'#8EB2B9',MM:'#D9842B',IF:'#8065A8'}
CORE='#269C90'; EDGE='#EBC364'; RED='#C72B40'; INK='#203047'; GRID='#DFE7EF'
TRACKS=['all_cases','new_per_dose','new_common_five']; TN=['All cases','Per-dose clip','Common five-dose']
DOSES=[.05,.10,.15,.20,.25]; COMMON=TRACKS[-1]
F04REL='PAPER1_F04_UPLOAD_YAE5Zix7/PAPER1_F04_FREEZE_CANDIDATE_V1'
PROJ='baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1'
PIN='52126c2a3f62cecd4ae157dcb020f6a942e8293bbe69c7dca308267607a8f46e'

def req(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def close(x,y,msg,atol=1e-10):req(np.allclose(x,y,rtol=0,atol=atol,equal_nan=True),msg)
def one(a):
    req(len(a)==1,'Expected one row, got '+str(len(a)));return a.iloc[0]
def dose(d):return f'−{d:.2f}'
def lookup(a,m,d=None):
    z=a[a.method==m]
    if d is not None:z=z[np.isclose(z.delta,d)]
    return one(z)
def plot_init():
    names={x.name for x in fontManager.ttflist}; font=next((x for x in ['Arial','Liberation Sans','DejaVu Sans'] if x in names),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'font.size':10,'axes.labelsize':10,'axes.titlesize':11.5,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'text.color':INK,'axes.linewidth':.9,'grid.color':GRID,'grid.linestyle':'--','grid.linewidth':.65,'axes.axisbelow':True,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans','legend.fontsize':8.5})
    return font
class Data:
    def __init__(self,base,root,geometry,out,dpi):
        self.base=base;self.root=root;self.geometry=geometry;self.out=out;self.dpi=dpi;self.inputs={};self.cache={};self.figures=[]
        req(sha(root/'package_manifest.csv')==PIN,'F04 package manifest hash mismatch')
        self.man=pd.read_csv(root/'package_manifest.csv').set_index('relative_path');self.record(root/'package_manifest.csv','F04 pinned manifest')
    def record(self,p,kind):
        p=Path(p);self.inputs[str(p)]={'sha256':sha(p),'bytes':p.stat().st_size,'kind':kind}
    def table(self,name):
        if name not in self.cache:
            rel='tables/'+name;p=self.root/rel; r=self.man.loc[rel]
            req(p.stat().st_size==int(r['bytes']) and sha(p)==r.sha256,'F04 table hash mismatch: '+name)
            self.record(p,'F04 frozen');self.cache[name]=pd.read_csv(p,float_precision='round_trip')
        return self.cache[name].copy()
    def geo(self,name):
        p=self.geometry/name;self.record(p,'historical AI4B table; current hash recorded');return pd.read_csv(p,float_precision='round_trip')
    def export(self,name,df):df.to_csv(self.out/(name+'.csv'),index=False)
    def save(self,fig,name):
        # Render all subplots, then isolate each panel including its own colorbar.
        for ext in ['png','pdf','svg']:
            p=self.out/f'{name}.{ext}';fig.savefig(p,dpi=self.dpi,facecolor='white',bbox_inches='tight',pad_inches=.12);req(p.stat().st_size>0,'Empty figure')
        main=[ax for ax in fig.axes if not hasattr(ax,'_colorbar')]
        req(len(main)==4,'Expected four main panels')
        single=self.out/'individual_panels';single.mkdir(exist_ok=True)
        original={ax:ax.get_visible() for ax in fig.axes}
        for i,ax in enumerate(main):
            keep=[ax]+[cb for cb in fig.axes if ax in getattr(cb,'_colorbar_info',{}).get('parents',[])]
            for other in fig.axes:other.set_visible(other in keep)
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
            bbox=Bbox.union([a.get_tightbbox(renderer) for a in keep]).transformed(fig.dpi_scale_trans.inverted()).padded(.12)
            for ext in ['png','pdf','svg']:
                p=single/f'{name}_{chr(97+i)}.{ext}';fig.savefig(p,dpi=self.dpi,facecolor='white',bbox_inches=bbox);req(p.stat().st_size>0,'Empty panel')
        for ax,v in original.items():ax.set_visible(v)
        plt.close(fig);self.figures.append(name);print('FIGURE_DONE',name,flush=True)

def panel(ax,s):ax.set_title(s,loc='left',pad=10)
def grid(ax,axis='y'):ax.grid(True,axis=axis)
def four():
    f,a=plt.subplots(2,2,figsize=(12,7.5));f.subplots_adjust(left=.12,right=.95,bottom=.10,top=.92,wspace=.42,hspace=.78);return f,a.ravel()

def spatial(d):
    b=d.geo('ai4b_boundary_ratio_area_bin_summary.csv');g=d.geo('ai4b_boundary_ratio_overall_summary.csv')
    order=['0.05-0.10','0.10-0.20','0.20-0.50','0.50-1.0','1.0-2.0','2.0-5.0','5.0-10.0','>=10.0'];b=b.set_index('area_bin_ha').loc[order].reset_index()
    r=one(g[g.metric=='boundary_ratio_10m']);rc=one(g[g.metric=='core_ratio_10m']);req(int(b.parcel_count.sum())==int(r['count'])==2306923,'AI4B count mismatch');close(np.average(b.mean_boundary_ratio_10m,weights=b.parcel_count),r['mean'],'AI4B weighted-bin consistency');close(r['mean']+rc['mean'],1.,'AI4B core/boundary sum');close(r['mean'],.5600218227222066,'AI4B frozen historical mean');close(b.mean_boundary_ratio_10m.to_numpy()*100,np.array([99.03,92.86,76.95,57.49,42.93,30.36,21.04,14.62]),'AI4B historical bin means',atol=.011)
    a=d.table('F01_overall_macro_summary.csv').query("track=='T2_LEGACY' and population=='new_common'").set_index('method').loc[PIX].reset_index();req((a.n_parcels==131401).all(),'F01 population');close(a.BBI,a.boundary-a.center,'BBI identity');a['boundary_core_ratio']=a.boundary/a.center
    d.export('Fig03_geometry_values',b);d.export('Fig03_spatial_values',a)
    f,axs=four();ax=axs[0];v=b.mean_boundary_ratio_10m.to_numpy()*100;x=np.arange(len(v));ax.fill_between(x,0,v,color=C[BA],alpha=.13);ax.plot(x,v,'o-',color=C[BA],lw=1.8,ms=5,mec='white',mew=.6)
    for i,y in enumerate(v):ax.annotate(f'{y:.1f}',(i,y),xytext=(0,5),textcoords='offset points',ha='center',fontsize=9)
    ax.set_xticks(x,[s.replace('-', '–').replace('>=','≥') for s in order],rotation=28,ha='right');ax.set(ylim=(0,112),xlabel='Parcel area (ha)',ylabel='Mean 10 m boundary-area fraction (%)');grid(ax);panel(ax,'(a) Boundary prevalence (AI4Boundaries)')
    ins=ax.inset_axes([.60,.49,.38,.49]);ins.pie([r['mean'],rc['mean']],colors=[EDGE,CORE],startangle=90,counterclock=False,wedgeprops={'width':.46,'edgecolor':'white'},autopct='%.1f%%',pctdistance=1.22,textprops={'fontsize':9});ins.text(0,0,'10 m',ha='center',va='center',fontsize=9);ins.legend(handles=[Patch(color=EDGE,label='Boundary'),Patch(color=CORE,label='Core')],loc='lower center',bbox_to_anchor=(.5,-.20),ncol=2,frameon=False,fontsize=8)
    ax=axs[1];yy=np.arange(3)
    for i,z in a.iterrows():
        x1,x2=z.center*100,z.boundary*100;ax.plot([x1,x2],[i,i],color='#95A5B9',lw=3.5,zorder=1);ax.scatter(x1,i,c=CORE,s=50,edgecolor='white',zorder=3);ax.scatter(x2,i,c=EDGE,s=60,marker='D',edgecolor='white',zorder=3)
        for val,ha in [(x1,'left' if i==2 else 'center'),(x2,'right' if i==2 else 'center')]:ax.annotate(f'{val:.2f}%',(val,i),xytext=(3 if ha=='left' else -3 if ha=='right' else 0,8),textcoords='offset points',ha=ha,fontsize=9)
    ax.set_yticks(yy,PIX);ax.set_ylim(2.6,-.55);ax.set(xlim=(0,44),xlabel='Pixel anomaly-response rate (%)');grid(ax,'x');ax.legend(handles=[Line2D([],[],marker='o',ls='',color=CORE,label='Core'),Line2D([],[],marker='D',ls='',color=EDGE,label='Boundary')],loc='lower right',frameon=False);panel(ax,'(b) Spatial anomaly response')
    ax=axs[2];bb=a.BBI*100;ax.axvline(0,color='#52647A',ls='--',lw=1.2)
    for i,(m,v) in enumerate(zip(PIX,bb)):
        ax.hlines(i,0,v,color=C[m],lw=2.5);ax.scatter(v,i,color=C[m],s=55,zorder=3,edgecolor='white');ax.annotate(f'{v:+.2f}',(v,i),xytext=(5 if v>=0 else -5,7 if v<0 else 0),textcoords='offset points',va='center',ha='left' if v>=0 else 'right',fontsize=9)
    ax.text(2,2,f'|BBI| reduction: {abs(bb.iloc[0])-abs(bb.iloc[2]):.2f} pp\nvs. MeanSTD',color=C[BA],va='center',fontsize=9);ax.set_yticks(yy,PIX);ax.set_ylim(2.55,-.55);ax.set(xlim=(-11,40),xlabel='BBI = Boundary − Core (pp)');grid(ax,'x');panel(ax,'(c) Signed boundary bias index')
    ax=axs[3];bars=ax.bar(PIX,a.boundary_core_ratio,color=[C[m] for m in PIX],width=.59);ax.bar_label(bars,labels=[f'{v:.2f}×' for v in a.boundary_core_ratio],padding=5,fontsize=10,fontweight='bold');ax.axhline(1,color=RED,ls='--',label='Parity (1.0×)');ax.set(ylim=(0,8.4),ylabel='Boundary / core (×)');grid(ax);ax.legend(frameon=False,loc='upper right');panel(ax,'(d) Boundary-to-core response ratio')
    d.save(f,'Fig03_geometry_spatial_response')

def envelope(z):
    # Exact F02 integration convention: origin, duplicate burden maximum,
    # monotone envelope and linear interpolation at the 30% endpoint.
    req(len(z)==101 and z.q.nunique()==101,'Expected frozen 101-point curve')
    x=np.r_[0.,z.burden.to_numpy()];y=np.r_[0.,z.detection.to_numpy()];i=np.argsort(x,kind='stable');x=x[i];y=y[i];xx,idx=np.unique(x,return_index=True);yy=np.maximum.accumulate(np.maximum.reduceat(y,idx));req(xx[-1]>=.30,'Curve does not support 30% burden');k=xx<.30;return np.r_[xx[k],.30],np.r_[yy[k],np.interp(.30,xx,yy)]
def coincide(a,cols):
    x=a[a.method==MS].drop(columns='method').sort_values(cols).reset_index(drop=True);y=a[a.method==PM].drop(columns='method').sort_values(cols).reset_index(drop=True)
    req(x.equals(y),'MeanSTD/ParcelMeanSTD are not identical; do not merge')
def development(d):
    p=d.table('F02_six_method_pauc.csv').query("cohort=='DEV' and unit=='ALL'");c=d.table('F02_curves.csv.gz').query("cohort=='DEV' and unit=='ALL' and track==@COMMON and delta==0.25");o=d.table('F02_calibrated_operating_points.csv').query("cohort=='DEV' and unit=='ALL' and track==@COMMON and delta==0.25 and calibration_target==0.20")
    a=p[p.track==COMMON];req(len(a)==30 and (a.planned==426).all() and (a.common_event==417).all(),'DEV support mismatch');coincide(a,['delta']);coincide(c,['q']);coincide(o,['delta']);f,axs=four()
    ax=axs[0];xx=np.arange(5);w=.15
    for j,m in enumerate(SHORT):
        vals=[lookup(a,m,q).pauc for q in DOSES];ax.bar(xx+(j-2)*w,vals,width=w*.94,color=C[m],label='MeanSTD / ParcelMeanSTD' if m==MS else m)
    ax.set_xticks(xx,[dose(q) for q in DOSES]);ax.set(xlabel='Fixed ΔNDVI',ylabel=r'Normalized pAUC$_{0–30}$',ylim=(0,.74));grid(ax);ax.legend(frameon=False,loc='upper left',fontsize=8);panel(ax,'(a) Fixed-dose screening performance')
    ax=axs[1];r=[];labs=[]
    for m in SHORT:
        x,y=envelope(c[c.method==m]);auc=float(np.sum(np.diff(x)*(y[1:]+y[:-1])*.5)/.30);close(auc,lookup(a,m,.25).pauc,'F02 curve pAUC replay '+m);v=np.interp(.20,x,y);r.append({'method':m,'pauc_replay':auc,'detection_at_actual_20pct_burden':v});ax.plot(x*100,y*100,color=C[m],lw=1.9,ls='--' if m==BA else '-');ax.scatter(20,v*100,s=27,color=C[m],zorder=4);labs.append(Line2D([],[],color=C[m],lw=1.8,ls='--' if m==BA else '-',label=f'{m}{"*" if m==MS else ""}: {100*v:.1f}%'))
    ax.axvline(20,color='#637188',ls='--',lw=1);ax.set(xlim=(0,30),ylim=(0,101),xlabel='Actual background burden (%)',ylabel='Event-time detection (%)');grid(ax);ax.legend(handles=labs,loc='lower right',fontsize=8,framealpha=.93,title='Detection at 20% actual burden',title_fontsize=8);panel(ax,'(b) Sensitivity–burden trade-off (−0.25)');d.export('Fig05_equal_burden_values',pd.DataFrame(r))
    ax=axs[2];heat=[];cs=[];labels=[];rows=[]
    for tr,n in zip(TRACKS,TN):
        z=p[p.track==tr];b=[lookup(z,BA,q) for q in [.15,.25]];s=[lookup(z,CS,q) for q in [.15,.25]];heat.append([t.pauc-u.pauc for t,u in zip(s,b)]);cs.append([t.pauc for t in s]);counts=[int(t.planned) for t in s];labels.append(n+'\n('+(' / '.join(map(str,counts)) if counts[0]!=counts[1] else str(counts[0]))+' planned\nevent slots)');rows.extend([dict(track=tr,delta=q,BA=u.pauc,CS=t.pauc,gain=t.pauc-u.pauc,planned=t.planned) for q,u,t in zip([.15,.25],b,s)])
    h=np.array(heat);im=ax.imshow(h,cmap='YlGnBu',vmin=0,vmax=max(.06,h.max()),aspect='auto');ax.set_xticks([0,1],['−0.15','−0.25']);ax.set_yticks(range(3),labels);ax.set_xlabel('Fixed ΔNDVI');ax.set_xticks([-.5,.5,1.5],minor=True);ax.set_yticks(np.arange(4)-.5,minor=True);ax.grid(which='minor',color='white',lw=1.2,ls='-');ax.tick_params(which='minor',bottom=False,left=False)
    for i in range(3):
        for j in range(2):ax.text(j,i,f'{h[i,j]:+.4f}\n({cs[i][j]:.4f})',ha='center',va='center',color='white' if h[i,j]>.038 else INK,fontsize=11)
    f.colorbar(im,ax=ax,fraction=.043,pad=.04,label=r'Net gain ΔpAUC$_{0–30}$');panel(ax,'(c) Gain from combined scale');d.export('Fig05_gain_values',pd.DataFrame(rows))
    ax=axs[3];mk={IF:'s',MS:'^',MM:'D',CS:'o',BA:'o'};offset={IF:(-10,9),MS:(10,6),MM:(-10,9),CS:(10,-1),BA:(10,-13)}
    for m in SHORT:
        z=lookup(o,m);x=z.actual_burden*100;y=z.detection*100;ax.scatter(x,y,marker=mk[m],s=55,facecolors='white' if m==BA else C[m],edgecolors=C[m],linewidth=1.4,zorder=4);dx,dy=offset[m];ax.annotate(('MeanSTD*' if m==MS else m)+f'\n({x:.2f}, {y:.2f})',(x,y),xytext=(dx,dy),textcoords='offset points',ha='right' if dx<0 else 'left',va='center',fontsize=8.5)
    b,s=lookup(o,BA),lookup(o,CS);ax.annotate('',xy=(s.actual_burden*100,s.detection*100),xytext=(b.actual_burden*100,b.detection*100),arrowprops=dict(arrowstyle='->',color=C[CS],lw=1.5,linestyle='--',shrinkA=5,shrinkB=5));ax.text(.03,.30,f'{(s.detection-b.detection)*100:+.2f} pp detection\n{(s.actual_burden-b.actual_burden)*100:+.2f} pp burden',transform=ax.transAxes,color=C[CS],fontsize=9);ax.axvline(20,color=RED,ls='--');ax.text(19.95,40,'20% cal. target',ha='right',color=RED,fontsize=8);ax.set(xlim=(12.8,21.7),ylim=(37,80),xlabel='Actual evaluation-background burden (%)',ylabel='Event-time detection (%)');grid(ax);panel(ax,'(d) Frozen 20% calibration target');ax.text(0,-.31,'* MeanSTD and ParcelMeanSTD coincide.',transform=ax.transAxes,fontsize=8)
    d.export('Fig05_fixed_dose_values',a);d.export('Fig05_operating_points',o);d.save(f,'Fig05_fixed_dose_screening')

def robustness(d):
    a=d.table('F03_ablation_pauc.csv').query('track==@COMMON');o=d.table('F03_ablation_operating_points.csv').query("track=='all_cases' and delta==0.25 and target==0.25");r=d.table('F03_robust_summary.csv').query("track=='all_cases'");s=d.table('F03_scale_summary.csv');rep=d.table('F03_replicate_mean.csv');req(len(a)==8 and (a.planned==426).all(),'F03 ablation support');req(len(r)==264 and r.scenario.nunique()==22,'F03 robust scope');req(not r.duplicated(['scenario','delta','target','method']).any(),'F03 duplicate key')
    f,axs=four();ax=axs[0];methods=[BA,'BA-all-vote',CS,'CS-all-vote'];h=np.array([[lookup(a,m,q).pauc for q in [.15,.25]] for m in methods]);im=ax.imshow(h,cmap='YlGnBu',vmin=0,vmax=.55,aspect='auto');ax.set_yticks(range(4),['Orig. scale\nCore vote','Orig. scale\nAll vote','Comb. scale\nCore vote','Comb. scale\nAll vote']);ax.set_xticks([0,1],['−0.15','−0.25']);ax.set_xticks([-.5,.5,1.5],minor=True);ax.set_yticks(np.arange(5)-.5,minor=True);ax.grid(which='minor',color='white',lw=1.2,ls='-');ax.tick_params(which='minor',bottom=False,left=False)
    for i,m in enumerate(methods):
        for j in range(2):ax.text(j,i,f'{h[i,j]:.4f}',ha='center',va='center',color='white' if h[i,j]>.31 else INK,fontsize=11)
        n=int(lookup(o,m).boundary_new_trigger);ax.text(1.13,i,str(n),transform=ax.get_yaxis_transform(),ha='center',va='center',color='white',fontsize=10,fontweight='bold',bbox=dict(boxstyle='round,pad=.35',facecolor=CORE if n==0 else RED,edgecolor='none'),clip_on=False)
    ax.text(1.13,1.03,'Bnd. 0→1',transform=ax.transAxes,ha='center',fontsize=9);panel(ax,'(a) Scale and voting ablation');ax.set_xlabel('Fixed ΔNDVI');cb=f.colorbar(im,ax=ax,orientation='horizontal',fraction=.06,pad=.19);cb.set_label(r'Normalized pAUC$_{0–30}$',fontsize=9);cb.ax.text(0,-3.6,'426 planned event observations; triggers:\n192 boundary cases, −0.25, 25% target.',transform=cb.ax.transAxes,fontsize=8,va='top')
    ax=axs[1];w=r.pivot(index=['scenario','delta','target'],columns='method',values=['event_time_end_to_end','actual_background_burden']);v=pd.DataFrame({'gain':(w['event_time_end_to_end'][CS]-w['event_time_end_to_end'][BA])*100,'burden':(w['actual_background_burden'][CS]-w['actual_background_burden'][BA])*100}).reset_index();req(len(v)==132,'F03 132 combinations');v['family']=v.scenario.str.split('_').str[0];v['kind']=v.family.map(lambda x:'Baseline' if x=='R00' else 'Combined' if x.startswith('DC') else 'Missing observations' if x.startswith('D') else 'Pixel occlusion');pal={'Baseline':'#454545','Combined':'#9C65B8','Missing observations':C[BA],'Pixel occlusion':C[CS]}
    for kind,col in pal.items():
        for q,mk in [(.15,'o'),(.25,'^')]:
            z=v[(v.kind==kind)&np.isclose(v.delta,q)];ax.scatter(z.burden,z.gain,s=31,marker=mk,c=col,alpha=.77,edgecolors='white',linewidths=.3)
    ax.set(xlabel='Additional background burden (pp)',ylabel='End-to-end detection gain (pp)',xlim=(0,2.1),ylim=(0,15.6));grid(ax);ax.legend(handles=[Line2D([],[],marker='o',ls='',color=c,label=k) for k,c in pal.items()]+[Line2D([],[],marker='o',ls='',color=INK,label='−0.15'),Line2D([],[],marker='^',ls='',color=INK,label='−0.25')],ncol=1,loc='upper left',fontsize=7.5,frameon=False);ax.text(.025,.035,f'{int((v.gain>0).sum())}/{len(v)} positive gains; increased burden.',transform=ax.transAxes,color=C[CS],fontsize=9);panel(ax,'(b) Detection gain vs. additional burden');d.export('Fig06_robust_gain_burden',v)
    ax=axs[2];s=s[s.scenario.str.match(r'^C(10|20|30)_R')].copy();s['family']=s.scenario.str[:3];z=s.groupby('family').agg(median_abs_drift=('median_abs_drift','mean'),median_p95_drift=('median_p95_drift','mean'),replicates=('scenario','count')).loc[['C10','C20','C30']].reset_index();req((z.replicates==3).all(),'Scale replicate mismatch');x=np.arange(3)
    for j,(col,l,c) in enumerate([('median_abs_drift','Median absolute drift',C[BA]),('median_p95_drift','Median P95 drift',EDGE)]):
        bar=ax.bar(x+(j-.5)*.30,z[col],width=.28,label=l,color=c);ax.bar_label(bar,fmt='%.5f',padding=3,fontsize=9)
    ax.set_xticks(x,z.family);ax.set(xlabel='Valid-pixel occlusion',ylabel='Absolute NDVI scale drift',ylim=(0,.0078));grid(ax);ax.legend(frameon=False,loc='upper left');ax.text(.02,.68,'Means across three fixed replicates',transform=ax.transAxes,fontsize=8,color=C[CS]);panel(ax,'(c) Intra-parcel MAD stability');d.export('Fig06_scale_drift_values',z)
    ax=axs[3];fam=['R00_BASELINE','C10','C20','C30','D10','D20','D30','DC20C20'];z=rep.query('delta==0.25 and target==0.20');x=np.arange(len(fam));b=z[z.method==BA].set_index('family').loc[fam];c=z[z.method==CS].set_index('family').loc[fam];b=b.event_time_end_to_end.to_numpy()*100;c=c.event_time_end_to_end.to_numpy()*100;
    # Independent degradation families: never connect across categorical boundaries.
    for boundary in (.5,3.5,6.5):
        ax.axvline(boundary,color='#C9CED4',ls='--',lw=.9,zorder=0)
    for gi,ix in enumerate((np.array([0]),np.arange(1,4),np.arange(4,7),np.array([7]))):
        if len(ix)>1: ax.fill_between(x[ix],b[ix],c[ix],color=C[CS],alpha=.13)
        else: ax.vlines(x[ix],b[ix],c[ix],color=C[CS],alpha=.22,lw=1.3)
        ax.plot(x[ix],c[ix],'o-',color=C[CS],label=CS if gi==0 else '_nolegend_',lw=1.8)
        ax.plot(x[ix],b[ix],'o--',color=C[BA],label=BA if gi==0 else '_nolegend_',mfc='white',lw=1.6)
    for j in range(len(x)):
        ax.annotate(f'{c[j]:.2f}',(j,c[j]),xytext=(0,6),textcoords='offset points',ha='center',fontsize=8,color=C[CS]);ax.annotate(f'{b[j]:.2f}',(j,b[j]),xytext=(0,-12),textcoords='offset points',ha='center',fontsize=8,color=C[BA])
    ax.set_xticks(x,['R00',*fam[1:]],rotation=27,ha='right');ax.set(ylim=(29,72),ylabel='End-to-end event-time detection (%)');ax.legend(frameon=False,loc='upper right',ncol=2,fontsize=8);grid(ax);ax.text(.02,.06,f'+{(c-b).min():.2f} to +{(c-b).max():.2f} pp (group means)',transform=ax.transAxes,fontsize=9,color=C[CS]);panel(ax,'(d) Detection at 20% calibration target (−0.25)');d.export('Fig06_detection_values',pd.DataFrame({'family':fam,'BA_detection_pct':b,'CS_detection_pct':c,'gain_pp':c-b}));d.export('Fig06_ablation_values',a);d.export('Fig06_boundary_triggers',o);d.save(f,'Fig06_ablation_robustness')

def heldout(d):
    fm=d.table('F02_five_dose_mean.csv').query("cohort=='HOLD'");p=d.table('F02_six_method_pauc.csv').query("cohort=='HOLD' and unit=='ALL' and track==@COMMON");req(len(p)==30 and (p.planned==339).all() and (p.cases==113).all() and (p.common_event==339).all(),'HOLD support mismatch');a=fm.query('unit=="ALL" and track==@COMMON').set_index('method').loc[M].reset_index();req(len(a)==6,'HOLD ranking')
    for m in M:close(lookup(a,m).mean_pauc,p[p.method==m].pauc.mean(),'Five-dose mean mismatch '+m)
    f,axs=four();ax=axs[0];a=a.sort_values('mean_pauc',ascending=False,kind='stable');bars=ax.barh(a.method,a.mean_pauc,color=[C[m] for m in a.method],height=.72);ax.bar_label(bars,fmt='%.4f',padding=4,fontsize=10);ax.invert_yaxis();bv=lookup(a,BA).mean_pauc;cv=lookup(a,CS).mean_pauc;ax.axvline(bv,color=C[BA],ls='--',lw=1.3);ax.set(xlim=(0,.56),xlabel=r'Five-dose mean pAUC$_{0–30}$');grid(ax,'x');ax.text(.98,.035,f'{cv-bv:+.4f}\n(+{(cv/bv-1)*100:.2f}%)',transform=ax.transAxes,ha='right',va='bottom',color=C[CS],fontsize=9.5);panel(ax,'(a) Held-out method ranking')
    ax=axs[1];b=d.table('F02_bootstrap.csv').query("cohort=='HOLD' and track==@COMMON and contrast=='CS_minus_BA-PRPAD'").copy();b['order']=b.dose.map(lambda x:6 if str(x)=='mean' else DOSES.index(float(x)));b=b.sort_values('order');req(len(b)==6 and (b.replicates==10000).all(),'Bootstrap rows');close(b.estimate.iloc[-1],cv-bv,'Bootstrap mean point mismatch');x=np.arange(6);ax.bar(x[:5],b.estimate.iloc[:5],color='#B7D9CF',width=.62);ax.scatter(5,b.estimate.iloc[-1],marker='D',s=56,color=C[CS],zorder=4);ax.errorbar(x,b.estimate,yerr=np.vstack([b.estimate-b.ci_low,b.ci_high-b.estimate]),fmt='none',ecolor='#315A70',elinewidth=1.7,capsize=4);ax.axhline(0,color=RED,ls='--');ax.axvline(4.5,color=INK,ls=':',lw=1);ax.set_xticks(x,[dose(q) for q in DOSES]+['Mean']);ax.set(xlabel='Fixed ΔNDVI',ylabel=r'ΔpAUC$_{0–30}$ (CS − BA)',ylim=(min(-.016,b.ci_low.min()-.005),max(.09,b.ci_high.max()+.012)));grid(ax);t=b.iloc[-1];ax.set_xlim(-.55,5.98);ax.text(.975,.965,f'{t.estimate:+.4f}\n[{t.ci_low:.4f},\n {t.ci_high:.4f}]',transform=ax.transAxes,fontsize=9,va='top',ha='right');panel(ax,'(b) Paired bootstrap gain (95% CI)')
    ax=axs[2];u=fm.query('unit!="ALL" and track==@COMMON').pivot(index='unit',columns='method',values='mean_pauc');g=(u[CS]-u[BA]);req(len(g)==6,'Unit gain count');x=np.arange(3)
    for j,yr in enumerate([2019,2020]):
        ys=np.array([g[f'{yr}_{z}'] for z in ['TCF','TCG','TDG']]);xx=x+(j-.5)*.34;c=[C[BA],C[CS]][j];ax.vlines(xx,0,ys,color=c,lw=2);ax.scatter(xx,ys,color=c,marker=['o','D'][j],s=53,label=str(yr),zorder=4)
        for k,v in enumerate(ys):ax.annotate(f'{v:+.4f}',(xx[k],v),xytext=(-3 if j==0 else 3,(7 if j==0 else 11) if v>=0 else -14),textcoords='offset points',ha='center',fontsize=8.7)
    ax.axhline(0,color=RED,ls='--');ax.set_xticks(x,['31TCF','31TCG','31TDG']);ax.set(xlim=(-.53,2.53),ylim=(-.026,.090),ylabel=r'Mean ΔpAUC$_{0–30}$');grid(ax);ax.legend(loc='upper left',ncol=2,frameon=False);ax.text(.98,.97,f'{int((g>0).sum())}/6 units positive',transform=ax.transAxes,ha='right',va='top',color=C[CS],fontsize=9.5);panel(ax,'(c) Year–region consistency')
    ax=axs[3];z=fm.query('unit=="ALL"').pivot(index='track',columns='method',values='mean_pauc').loc[TRACKS]
    for i,(tr,n) in enumerate(zip(TRACKS,TN)):
        v=z.loc[tr];cc=[C[CS],'#279F93',C[BA]][i];ax.plot([0,1],[v[BA],v[CS]],'-',color=cc,lw=2);ax.scatter(0,v[BA],facecolor='white',edgecolor=cc,s=46,zorder=3,linewidth=1.5);ax.scatter(1,v[CS],color=cc,s=46,zorder=3);ax.annotate(f'{n}: {v[BA]:.4f}',(0,v[BA]),xytext=(-7,0),textcoords='offset points',ha='right',va='center',fontsize=9);ax.annotate(f'{v[CS]:.4f}\n(+{v[CS]-v[BA]:.4f})',(1,v[CS]),xytext=(7,0),textcoords='offset points',ha='left',va='center',fontsize=9)
    ax.set_xticks([0,1],[BA,CS]);ax.set(xlim=(-.75,1.58),ylim=(.34,.55),ylabel=r'pAUC$_{0–30}$');grid(ax);panel(ax,'(d) Track-wise held-out improvement');d.export('Fig07_heldout_ranking',a);d.export('Fig07_bootstrap_values',b);d.export('Fig07_unit_gains',g.rename('CS_minus_BA').reset_index());d.export('Fig07_track_values',z.reset_index());d.save(f,'Fig07_heldout_comparison')

CAPTIONS = {
'03': 'Fig. 3. Boundary prevalence and spatial anomaly responses. (a) Boundary-area fractions by parcel-area bin for 2,306,923 eligible AI4Boundaries polygons using a 10 m inward vector buffer. The donut shows the arithmetic mean of individual parcel boundary-area fractions (56.0%) and complementary core-area fractions (44.0%), not an area-weighted land fraction. (b–d) Six year–region macro-averages over 131,401 common-valid parcel-year records; BBI is boundary minus core response rate, and the ratio is calculated from the two macro-averaged rates. Responses are not verified damage labels.',
'05': 'Fig. 5. Development-set fixed-dose screening. (a,b,d) The five-dose common subset comprises 142 core-shift cases, with 426 planned event slots per dose and 417 six-method common-valid slots; invalid slots count as misses. (b) Legend values are detection rates interpolated at 20% actual evaluation-background burden from the frozen monotone curve envelope at ΔNDVI = −0.25. (c) Counts are planned event slots: 576 for all cases, 552/426 for per-dose clipping at −0.15/−0.25, and 426 for the common subset; parentheses inside cells show absolute CS pAUC, with CS−BA gain above. (d) Fixed 20% calibration target at ΔNDVI = −0.25, not matched actual burden. MeanSTD and ParcelMeanSTD coincide.',
'06': 'Fig. 6. Component ablation and simulated observation degradation. (a) The pAUC heatmap uses 426 planned event slots per dose; new boundary alerts are counted across 192 boundary-only perturbation cases at ΔNDVI = −0.25 and the 25% calibration target. (b) Each point is one of 22 scenarios × 2 doses (−0.15, −0.25) × 3 calibration targets (15%, 20%, 25%); 22 scenarios comprise one undegraded baseline and seven degradation settings with three fixed replicates each. Positive gains accompany increased actual background burden; these are not independent significance tests. (c) Across-replicate means of the across-case median absolute and median P95 intra-parcel scale drift. (d) End-to-end event-time detection at ΔNDVI = −0.25 and the 20% calibration target, over 192 development core-shift cases. R00 denotes no degradation, D denotes missing whole observations, C denotes random valid-pixel occlusion, and DC20C20 denotes their combination; degraded group means use three fixed replicates. Lines and shaded bands are restricted to each degradation family; vertical dashed separators mark distinct families.',
'07': 'Fig. 7. Independent held-out comparison. (a–c) Primary five-dose common subset: 113 held-out core-shift cases, 339 planned and six-method common-valid event slots per dose. (b) 95% percentile intervals from 10,000 paired case-level bootstrap replicates, resampling event and evaluation-background cases within year–region units, sharing draws across methods and doses, conditional on the fixed calibration thresholds. Dose-specific intervals are unadjusted for multiplicity. (c) Five-dose mean CS−BA by year–region unit. (d) Five-dose means for three clipping tracks with different case membership. Held-out identity separation does not constitute external geographic validation.'
}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=Path('/data/sy/BA-PRAD'))
    ap.add_argument('--f04',type=Path)
    ap.add_argument('--geometry-dir',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--dpi',type=int,default=600)
    ap.add_argument('--figures',nargs='+',choices=['03','05','06','07'],default=['05','06','07'])
    a=ap.parse_args();base=a.base.resolve();root=(a.f04 or base/F04REL).resolve();geo=(a.geometry_dir or base/PROJ/'11_ai4boundaries_filtered_min0p05ha').resolve();out=a.out.resolve()
    req(a.dpi>=100,'DPI too low')
    req(not out.exists() or (out.is_dir() and not any(out.iterdir())),'Output must be fresh/empty')
    req(not out.is_relative_to(root) and not out.is_relative_to(base/PROJ) and not out.is_relative_to(geo),'Do not write into frozen source directories')
    out.mkdir(parents=True,exist_ok=True);font=plot_init();d=Data(base,root,geo,out,a.dpi)
    for num,fn in [('03',spatial),('05',development),('06',robustness),('07',heldout)]:
        if num in a.figures:print('FIGURE_START',num,flush=True);fn(d)
    result={'status':'FINAL_RESULT_FIGURES_COMPLETE','figures':d.figures,'individual_panels':4*len(d.figures),'dpi':a.dpi,'font':font,'inputs':d.inputs,'real_parcel_figure':'NOT READ OR MODIFIED','limits':['F04 tables checked against pinned package manifest','AI4Boundaries current hashes and summary consistency; not a historical full-data rehash','No detector fitting, parameter changes or new experiments','F02 equal-burden values use frozen curve envelope and linear interpolation','F03 fixed calibration target is not equal actual burden','F01 real-data responses are not ground-truth damage labels']}
    (out/'figure_captions.md').write_text('\n\n'.join(CAPTIONS[k] for k in ['03','05','06','07'] if k in a.figures)+'\n',encoding='utf8')
    (out/'plot_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
    print('FINAL_RESULT_FIGURES_COMPLETE',len(d.figures),'OUT',out,flush=True)
if __name__=='__main__':main()
