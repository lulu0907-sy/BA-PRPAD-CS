#!/usr/bin/env python3
"""Fig. 9: frozen S03 local-core perturbation experiment, common clipping cohort."""
from common import *

def main():
    d=Data(parser(__doc__).parse_args());plt=init_plot(d);s=d.status('S03/status.json');require(s['status']=='S03_COMPLETE' and s['cases']==192 and s['event_rows']==13824 and s['joint_clip_cases']==107,'S03 status')
    p=d.read('S03/partial_pauc.csv');o=d.read('S03/operating_points.csv');r=d.read('S03/F02_endpoint_replay.csv');require(len(r)==168 and np.allclose(r.pauc_new,r.pauc_old,atol=1e-12,rtol=0,equal_nan=True),'F02 replay mismatch');require(len(p)==3024 and len(o)==9072,'S03 count')
    key=['shape','fraction','delta','track','unit','method'];require(not p.duplicated(key).any() and not o.duplicated(key+['target']).any(),'S03 duplicate keys')
    a=p[(p.track=='new_joint_clip')&(p.unit=='ALL')].copy();require(len(a)==144 and (a.cases==107).all() and (a.planned==321).all() and (a.valid==321).all() and (a.background==7219).all() and np.isfinite(a.pauc).all(),'S03 common support')
    piv=a.pivot(index=['shape','delta','fraction'],columns='method',values='pauc');require(np.allclose(piv.MeanSTD,piv.ParcelMeanSTD,rtol=0,atol=1e-12),'Coincident baseline mismatch');require(np.allclose(piv.loc['compact'].xs(1.,level='fraction'),piv.loc['dispersed'].xs(1.,level='fraction'),rtol=0,atol=1e-12),'100% duplicate endpoint mismatch');piv['CS_minus_BA']=piv[CS]-piv[BA];g=piv.reset_index();d.csv('Fig09ab_pauc_all_shapes.csv',a);d.csv('Fig09c_gain.csv',g);d.csv('Fig09_all_tracks_pauc.csv',p)
    op=o[(o.track=='new_joint_clip')&(o.unit=='ALL')].copy();d.csv('Fig09_operating_points_all.csv',op);d.csv('Fig09_spatial_summary.csv',d.read('S03/spatial_summary.csv'));d.csv('Fig09_endpoint_replay.csv',r)
    e=op[(op['shape']=='compact')&(op.delta==.25)&(op.target==.20)&op.method.isin([BA,CS])&op.fraction.isin([.4,.6,1.])].copy();require(len(e)==6 and (e.cases==107).all() and (e.planned==321).all(),'S03 operating points');d.csv('Fig09d_event_metrics.csv',e)
    f=np.array([.1,.2,.4,.6,.8,1.]); methods=[BA,CS,'MeanSTD','MedianMAD','IForestTime'];markers=['o','s','^','D','v'];ls=['--','-','-.',':','-'];
    def curve(ax,dose,letter):
        x=g[(g['shape']=='compact')&(g.delta==dose)].sort_values('fraction');require(np.array_equal(x.fraction.to_numpy(),f),'Missing fraction')
        ax.axvspan(40,60,color='#EDF2F6',zorder=0)
        for j,m in enumerate(methods):ax.plot(100*f,x[m],label='MeanSTD*' if m=='MeanSTD' else m,color=C[m],marker=markers[j],ms=3.4,lw=1.6 if j<2 else 1.15,ls=ls[j],mfc='white' if m==BA else C[m],mew=.8)
        ax.set(xlim=(7,103),ylim=(0,.80),xticks=100*f,yticks=[0,.2,.4,.6,.8],xlabel='Core perturbation coverage (%)',ylabel=r'Normalized pAUC$_{0–30}$');grid(ax);title(ax,letter,f'Compact perturbation: −{dose:.2f}');ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=6.5,columnspacing=.65,handlelength=1.6,handletextpad=.4,labelspacing=.3)
    def heat(ax):
        from matplotlib.colors import TwoSlopeNorm
        order=[('compact',.15),('compact',.25),('dispersed',.15),('dispersed',.25)];h=np.array([g[(g['shape']==sh)&(g.delta==dose)].sort_values('fraction').CS_minus_BA.to_numpy() for sh,dose in order]);bound=np.ceil(np.max(abs(h))*100)/100;im=ax.imshow(h,cmap='RdBu',norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound),aspect='auto');ax.set_xticks(range(6),[f'{100*x:g}' for x in f]);ax.set_yticks(range(4),['C −0.15','C −0.25','D −0.15','D −0.25']);ax.set_xlabel('Core perturbation coverage (%)');title(ax,'c','Combined-scale gain (CS − BA)')
        for i in range(4):
            for j in range(6):ax.text(j,i,f'{h[i,j]:+.3f}',ha='center',va='center',fontsize=6.4,color='white' if abs(h[i,j])>.62*bound else '#26323A')
        for spine in ax.spines.values():spine.set_visible(False)
        cb=ax.figure.colorbar(im,ax=ax,fraction=.045,pad=.025);cb.set_ticks([-bound,0,bound]);cb.ax.tick_params(labelsize=6.5);cb.set_label(r'$\Delta$pAUC',fontsize=7)
    def events(ax):
        metric=['event_time','event_any','event_majority','event_complete'];x=np.arange(4);w=.19
        for i,(cov,m) in enumerate([(.4,BA),(.4,CS),(1.,BA),(1.,CS)]):
            row=e[(e.fraction==cov)&(e.method==m)].iloc[0];ax.bar(x+(i-1.5)*w,100*row[metric].to_numpy(float),width=w*.92,color=C[m],edgecolor=C[m],hatch='///' if cov==1 else None,alpha=.58 if cov==1 else 1.,label=m if cov==.4 else '_nolegend_',linewidth=.65)
        ax.set_xticks(x,['Time','Any','Majority','Complete']);ax.set(ylim=(0,84),ylabel='Detection (%)',xlabel='Solid: 40%   /   Hatched: 100%');grid(ax);ax.legend(loc='upper left',ncol=2,frameon=False,fontsize=6.7,columnspacing=.7,handlelength=1.4);title(ax,'d','Events at 20% calibration target')
    export(d,'Fig09_partial_core_perturbation',[lambda ax:curve(ax,.15,'a'),lambda ax:curve(ax,.25,'b'),heat,events])
    cap='Fig. 9. Partial-core perturbation sensitivity in the new joint-clipping subset (107 previously held-out core-shift parcels, 321 planned and valid event slots per condition, 7,219 evaluation-background slots). (a,b) Six-method pAUC curves for compact perturbations at delta NDVI = -0.15 and -0.25; MeanSTD and ParcelMeanSTD coincide (*); shading marks 40–60% coverage. (c) CS-minus-BA gain for compact (C) and dispersed (D) perturbations; 100% masks are identical across shapes and not independent replicates. Positive values favor CS. (d) Compact perturbations at -0.25 and 40% or 100% coverage, using the frozen 20% calibration target; actual evaluation-background burdens are '+f"{100*e[e.method==BA].actual_burden.iloc[0]:.2f}% (BA) and {100*e[e.method==CS].actual_burden.iloc[0]:.2f}% (CS)."+' Event-any, majority and complete denote at least one, at least two and all three planned observations detected, respectively. Compact masks are distance-ranked, not necessarily connected. This is exploratory reuse of the held-out parcels, not external damage validation.'
    (d.out/'Fig09_caption.txt').write_text(cap,encoding='utf8');d.finish(dict(status='FIG09_COMPLETE',track='new_joint_clip',cases=107,planned_per_condition=321,endpoint_replay_rows=len(r),max_endpoint_error=float(abs(r.pauc_new-r.pauc_old).max()),limits=['Compact curves only in panels a and b; both shapes in c and CSV.','100% shapes duplicate.','Event comparison at fixed calibration target, not equal actual burden.','No new detector execution or threshold tuning.']))
if __name__=='__main__':main()
