#!/usr/bin/env python3
"""Fig. 8: exact frozen S02 score shrinkage and descriptive heterogeneity strata."""
from common import *

def main():
    d=Data(parser(__doc__).parse_args());plt=init_plot(d)
    z=d.read('S02/scale_rows.csv.gz');s=d.status('S02/status.json');require(s['status']=='S02_COMPLETE' and len(z)==s['rows']==20577,'S02 cardinality')
    v=z.dropna(subset=['rho','lambda_','BA','CS']).copy();require(len(v)==19775 and (v.BA>0).all() and (v.rho>=0).all(),'Valid scale rows');v['observed_ratio']=v.CS/v.BA;v['theoretical_lambda']=1/np.hypot(1,v.rho)
    require(np.allclose(v.lambda_,v.theoretical_lambda,rtol=1e-12,atol=1e-12),'Lambda identity');require(np.allclose(v.CS,v.BA*v.lambda_,rtol=2e-7,atol=2e-7) and (v.CS<=v.BA).all(),'Score shrinkage gate')
    err=float(abs(v.CS-v.BA*v.lambda_).max());v.to_csv(d.out/'Fig08a_score_shrinkage.csv.gz',index=False,compression='gzip')
    dist=d.read('S02/scale_distribution.csv');allr=dist[dist.unit=='ALL'];b=pd.concat([allr[(allr.source=='background')&allr.split.eq(k)] for k in ['CAL','DEV_BG','HOLD_BG']]+[allr[(allr.source=='injection')&allr.cohort.eq(k)&allr.delta.eq(.25)] for k in ['DEV','HOLD']],ignore_index=True)
    require(len(b)==5 and b.rows.tolist()==[3051,2647,7219,426,339] and b.valid.tolist()==[3051,2647,7219,417,339],'S02 distribution cohort counts');b['label']=['Cal. background','Dev. background','Held-out background','Dev. event','Held-out event'];d.csv('Fig08b_scale_distribution.csv',b)
    h=d.read('S02/heterogeneity_strata_pauc.csv');edges=d.read('S02/calibration_rho_cutpoints.csv');require(len(h)==280 and not h.duplicated(['cohort','unit','delta','quartile']).any() and len(edges)==3,'S02 strata keys');require(np.allclose(h.CS_pauc-h.BA_pauc,h.gain,rtol=0,atol=1e-12,equal_nan=True),'Stratum gain mismatch');d.csv('Fig08_quartile_cutpoints.csv',edges);d.csv('Fig08_all_strata_by_dose.csv',h)
    g=h.groupby(['cohort','unit','quartile'],as_index=False).agg(BA_pauc=('BA_pauc',lambda x:x.mean() if x.notna().all() else np.nan),CS_pauc=('CS_pauc',lambda x:x.mean() if x.notna().all() else np.nan),gain=('gain',lambda x:x.mean() if x.notna().all() else np.nan),doses=('delta','nunique'),event_slots=('event_slots','min'),background_slots=('background_slots','min'),event_cases=('event_cases','min'),background_cases=('background_cases','min'))
    c=g[g.unit=='ALL'].copy();e=g[(g.cohort=='HOLD')&(g.unit=='2019_TCG')].sort_values('quartile').copy();require(len(c)==8 and len(e)==4 and (c.doses==5).all() and (e.doses==5).all() and np.isfinite(c.gain).all() and np.isfinite(e.gain).all(),'S02 five-dose support');d.csv('Fig08c_quartile_gain.csv',c);d.csv('Fig08d_2019_TCG.csv',e);d.csv('Fig08_all_strata_mean.csv',g)
    def a_plot(ax):
        x=np.log1p(v.rho);xx=np.linspace(0,float(x.max()),500);ax.scatter(x,v.observed_ratio,s=5,c=C[BA],alpha=.20,linewidths=0,rasterized=True,label='Observed CS/BA');ax.plot(xx,1/np.hypot(1,np.expm1(xx)),color='#222222',lw=1.2,ls='--',label=r'Theory: $(1+\rho^2)^{-1/2}$');ticks=np.array([0,.3,1,3,10,30]);ax.set_xticks(np.log1p(ticks),[f'{t:g}' for t in ticks]);ax.set(xlim=(-.04,float(x.max())+.08),ylim=(0,1.06),xlabel=r'Scale ratio $\rho$ (log-spaced)',ylabel='Score ratio / shrinkage');grid(ax);ax.legend(loc='upper right',frameon=False);ax.text(.04,.07,f'n = {len(v):,} valid records',transform=ax.transAxes,fontsize=7);title(ax,'a','Score shrinkage identity')
    def b_plot(ax):
        y=np.arange(len(b));m=b.lambda__median.to_numpy();lo=b.lambda__q25.to_numpy();hi=b.lambda__q75.to_numpy()
        for i in y:
            color='#697D90' if i<3 else C[CS];ax.errorbar(m[i],i,xerr=[[m[i]-lo[i]],[hi[i]-m[i]]],fmt='o' if i<3 else 'D',color=color,ms=3.8,lw=1.15,capsize=2)
        ax.set_yticks(y,['Cal. bg.','Dev. bg.','Hold. bg.','Dev. event','Hold. event']);ax.invert_yaxis();ax.set(xlim=(.80,1.045),xticks=[.8,.85,.9,.95,1.],xlabel=r'Shrinkage factor $\lambda$ (median, IQR)');grid(ax,'x');title(ax,'b','Background vs. event shrinkage')
    def c_plot(ax):
        x=np.arange(4);w=.34
        for j,(co,col,label) in enumerate([('DEV',C[BA],'Development'),('HOLD',C[CS],'Held-out')]):
            t=c[c.cohort==co].sort_values('quartile');ax.bar(x+(j-.5)*w,t.gain,w*.9,color=col,label=label)
        ax.axhline(0,color='#333333',lw=.65);ax.set_xticks(x,['Q1','Q2','Q3','Q4']);ax.set(xlabel='Pre-injection scale-ratio quartile',ylabel=r'Mean $\Delta$pAUC$_{0–30}$',ylim=(-.013,.113));grid(ax);ax.legend(loc='upper left',frameon=False);title(ax,'c','Gain by heterogeneity stratum')
        for j,co in enumerate(['DEV','HOLD']):
            val=c[(c.cohort==co)&(c.quartile==4)].gain.iloc[0];ax.text(3+(j-.5)*w,val+.004,f'{val:+.3f}',ha='center',fontsize=6.8)
    def d_plot(ax):
        x=np.arange(4);vals=e.gain.to_numpy();ax.bar(x,vals,width=.58,color=[C[CS] if a>=0 else '#C85B59' for a in vals]);ax.axhline(0,color='#333333',lw=.65);ax.set_xticks(x,[f'Q{q}\n(n={n})' for q,n in zip(e.quartile,e.event_slots)]);ax.set(ylim=(-.026,.067),xlabel='Pre-injection quartile (event slots)',ylabel=r'Mean $\Delta$pAUC$_{0–30}$');grid(ax)
        for i,val in enumerate(vals):ax.text(i,val+(.002 if val>=0 else -.002),f'{val:+.4f}',ha='center',va='bottom' if val>=0 else 'top',fontsize=7)
        title(ax,'d','2019 TCG held-out diagnosis')
    export(d,'Fig08_combined_scale_mechanism',[a_plot,b_plot,c_plot,d_plot]);
    cap='Fig. 8. Combined-scale normalization diagnostics. (a) Observed CS-to-BA score ratio and theoretical shrinkage for 19,775 valid records (including repeated event doses and pre-injection observations; not independent samples). The x-axis uses log(1+rho) spacing. (b) Median and interquartile range of lambda in calibration and evaluation backgrounds and common-five core events at delta NDVI = -0.25; planned/valid event slots: DEV 426/417, HOLD 339/339. (c) Five-dose mean CS-minus-BA normalized pAUC over 0–30% actual background burden, stratified by pre-injection rho using calibration-only quartile cutpoints; original frozen thresholds, no stratum-specific calibration. (d) Corresponding held-out estimates for 2019 TCG; n denotes event slots per dose. All subgroup comparisons are descriptive, not significance or causal tests.'
    (d.out/'Fig08_caption.txt').write_text(cap,encoding='utf8');d.finish(dict(status='FIG08_COMPLETE',valid_records=len(v),max_shrinkage_error=err,limits=['Subgroup estimates descriptive; no subgroup bootstrap intervals.','Events in panel b are common-five at dose -0.25.','Repeated records are not independent. Scatter rasterized in vector PDF; all other elements vector.']))
if __name__=='__main__':main()
