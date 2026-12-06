#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig. 8: frozen STEP07 A-E holdout. Standalone; no experiment rerun.
Source archive: STEP07_RESULTS_TO_UPLOAD.zip (70 manifest entries verified at packaging).
"""
import argparse, base64, zlib, hashlib, json, io
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

PAYLOAD = {'pauc.csv': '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', 'bootstrap.csv': 'eNpdkMtqw0AMRff9lmnR+/E1wdimCaSJiR36+5XH3SSz0MBFOle6032d2zRft+G0DM+xjZfT9f67f+fL97ndTutzWe6PbZ7aY16ul3HY5vUDvkBbFfDQYM/wAHdIa59dBXLcn0mAKsveS8QeQiSI4RzaEOodtYDYezScRMgDGbPmDxNFR+EahkTiw1o0mQSYjVUB/R3Xm1iBksWSU1XMdw3JPIsSqkig2UVNTHctoqknmr3hqNO8/CzCdmZC3xghIcAgLMiNuIvF4BSL4kvUGe+w/93KqRqDyCoO6SHVKKtkBtW6KWkHzhKlQjZmUno99Wcebj26YKklTBAqX4sDV/i6TMqoMs/uq1AGGJFRtwLQC+0PuyNyXA==', 'unit_direction.csv': 'eNpFzL0OwjAMRtGdZ4mQHTv+GREIlo7sVaVmQIK2ou37kwZRFi/H312HxxJeuRvaPj+XLszrNI3vJfdtP855PkRAb+/na4AjRABBQgZEUE4gIf38tjm4gSRi1iQpItPul+oxoQKQehTRhFg5wp53sXKiM0t5Uvl7nSN5iSugqqGYpd2/eVJzJcbSIWff5qemqWUjNjFhBDQV40IfwLE5hw==', 'science_decision.json': 'eNqNkstu2zAQRff+CkJrKeD70a7SF9BFACP2rggIRqIdApKoklSDIsi/dyTHbp1VtZF079GdGWpeNghVUwqDS7+rD6hq4zDE0YrO98Vl2/ZhskdXfI382DUlNnCrkWi6mD3yP2fXo8G7saqXnOXJTm5uIekFBJA+3Tbb++3tF1DwDSPGKCmVNMIwo3R9zTSfdyeMa0YFk4wBqIVgb9wdxO/2b1EKS6wZZoIzQxlVF6YLbrw7F2SGc2wIkRBl8BnautT6/n/ivn+LyeeyD4NfOc4UpTCB0oppahQH7HWdvc12COOc7aNbSUw1zCG15AQTrRS7poa1z8F1JxhrrTkXRMHgBsbn13Q4rG0A2wCstcGEES4wp5xTsrKPMZZckpvs+hfaAPCPdYglHro1xHAF56mYEfXZEFhwQyBQcykwpqA/vIvL8zTFVPzSKcFwrf4Ucyjhl7fzGEoGS67yBX6nL2+2C8m3JcB6LRsFXkmz/7s4RxdGiyfMwDm4Pp+s51CeQL+c10LQf7/tfBsyhC7be++X6ijOBfbYo+SPLnW9zxnFA7qU/4jGiEb/jOBUh7l3KHtYiCcUE9rtv26xvqk2r5s/HKvaww==', 'audit.json': 'eNpNkcFqw0AMRO/5CuFzWnorNKdQ0mMIuD2VEtZe2RHdXRlJdkJL/72yS0NuRjPSmx1/rwAqtWCjVk9Q1a+7w8PjcXvcHQ/buq7Ws5wokzuIy+x595EP93iGNigCRSxGRqiAlzaNESN0whlCSiDYoWBpETqyDWjICEoXGAuZrqGw+ZKhlDB7e0f4xxQSxYV3vwRw2ovwFxYHJmpkkcBOgnriFJ2rRjnYP9hnN+CBhzEtKxswd0IzikeGKNSZ+wYW37yS9gwTukR+rbBkz8MCMeTQ+ySFBpNuYNi+PUNEbYUGowmv67vJ2wBNbApnshNkUqXS3wTyc2cqkb0/HsucOuhiQz/ccs5c7pYKoAntZy9uis4qnKkEY7mNWvwvdJ7SXwiKCdu/1lz/WP2sfgEATKMo'}
SHA256 = {'pauc.csv': '46413b94ef86eb6cac31d15dddf6cb16e8e9d5dd11fe55a4ab368c0c176c0273', 'bootstrap.csv': 'aaa056cea82ebc90cafb51f4016459a2e5a427f85433d671e8345fa6c0681aef', 'unit_direction.csv': '108d3fed2549611d8a81e82f8f6b55e880be7fa02e73d094839ce8a514c3ad1f', 'science_decision.json': '9f4f6da373ac1ee34ac57f0edba3dd981c87a80821f0d2cabd6794ec226b3902', 'audit.json': '4bdbe94e707a760be4d8714ddb57e70d40808b469300cb35825b478a5402bb7d'}
ARCHIVE_SHA256 = '4f4fe14575f714167aabb85272be4c6b7c367b0247315673e17245a5e5076a46'
 
C={'BA-PRPAD':'#3B6E9C','BA-PRPAD-CS':'#1F7A6E','MeanSTD':'#5B8E7D','ParcelMeanSTD':'#8CB0B8','MedianMAD':'#D9822B','IForestTime':'#7C65A8'}
INK='#1E293B'; GRID='#E2E8F0'; RED='#D64550'; BA=C['BA-PRPAD']; CS=C['BA-PRPAD-CS']
PAUC=r'$\mathrm{pAUC}_{0-30}$'; DELTA=r'$\Delta\mathrm{pAUC}_{0-30}$'
DOSES=np.array([.05,.10,.15,.20,.25]); PRIMARY='common_5deltas_clip_gate'
TRACKS=['all_cases_descriptive','per_dose_clip_gate',PRIMARY]
METHODS=['IForestTime','MeanSTD','ParcelMeanSTD','BA-PRPAD-CS','MedianMAD','BA-PRPAD']

def load():
    raw={k:zlib.decompress(base64.b64decode(v)) for k,v in PAYLOAD.items()}
    for k,v in raw.items():
        if hashlib.sha256(v).hexdigest()!=SHA256[k]: raise RuntimeError('SHA256 mismatch: '+k)
    p=pd.read_csv(io.BytesIO(raw['pauc.csv'])); b=pd.read_csv(io.BytesIO(raw['bootstrap.csv'])); u=pd.read_csv(io.BytesIO(raw['unit_direction.csv'])); d=json.loads(raw['science_decision.json']); a=json.loads(raw['audit.json'])
    assert a['status']=='STEP07_A_E_PASS'
    p=p[p.unit.eq('ALL')].copy()
    assert len(p)==90 and not p.duplicated(['track','method','dose']).any()
    for _,g in p.groupby(['track','method']): assert np.allclose(sorted(g.dose),DOSES)
    assert np.isfinite(p.pauc).all() and p.pauc.between(0,1).all()
    assert p[p.track.eq(PRIMARY)].positive_slots.eq(309).all() and p[p.track.eq(PRIMARY)].positive_cases.eq(103).all()
    means=p.groupby(['track','method']).pauc.mean().unstack()
    rank=means.loc[PRIMARY,METHODS].rename('score').rename_axis('method').reset_index()
    for _,r in rank.iterrows(): assert abs(r.score-d['mean_pauc'][r.method])<1e-12
    track=means.loc[TRACKS,['BA-PRPAD','BA-PRPAD-CS']].rename(columns={'BA-PRPAD':'ba_prpad','BA-PRPAD-CS':'ba_prpad_cs'}).rename_axis('track').reset_index()
    track['delta']=track.ba_prpad_cs-track.ba_prpad
    assert len(b)==6 and b.n_supported.eq(10000).all() and b.replicates.eq(10000).all()
    assert (b.ci_low<=b.delta_pauc).all() and (b.delta_pauc<=b.ci_high).all()
    bm=b[b.dose.eq('mean')].iloc[0]; base=means.loc[PRIMARY,'BA-PRPAD']; cs=means.loc[PRIMARY,'BA-PRPAD-CS']
    assert abs(bm.delta_pauc-(cs-base))<1e-12 and np.allclose([bm.ci_low,bm.ci_high],d['bootstrap_mean_ci'],atol=1e-12,rtol=0)
    for _,r in b[~b.dose.eq('mean')].iterrows():
        pp=p[(p.track==PRIMARY)&np.isclose(p.dose,float(r.dose))].set_index('method').pauc
        assert abs(pp['BA-PRPAD-CS']-pp['BA-PRPAD']-r.delta_pauc)<1e-12
    u=u[u.unit.ne('ALL')].copy(); assert set(u.unit)=={f'{y}_{t}' for y in [2019,2020] for t in ['TCF','TCG','TDG']} and len(u)==6 and u.supported_doses.eq(5).all()
    assert int((u.mean_delta>0).sum())==d['positive_units']
    return raw, rank,b,u,track,d

def style(ax):
    for s in ['top','right']: ax.spines[s].set_visible(False)
    for s in ['left','bottom']: ax.spines[s].set_color(INK); ax.spines[s].set_linewidth(.7)
    ax.tick_params(length=2.5,width=.65,pad=2,colors=INK)
    ax.set_axisbelow(True)

def title(ax,tag,label):
    ax.set_title(tag+'  '+label,loc='left',fontsize=9,fontweight='bold',pad=7)

def draw(rank,b,u,t,out):
    fonts={f.name for f in font_manager.fontManager.ttflist}; font=next((f for f in ['Arial','Helvetica','Liberation Sans','DejaVu Sans'] if f in fonts),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'font.size':7.5,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'text.color':INK,'axes.labelcolor':INK,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans','axes.unicode_minus':True,'savefig.facecolor':'white'})
    fig=plt.figure(figsize=(18.2/2.54,11.4/2.54),facecolor='white')
    a=fig.add_axes([.148,.59,.345,.32]); bb=fig.add_axes([.624,.59,.344,.32]); c=fig.add_axes([.148,.12,.345,.32]); dd=fig.add_axes([.624,.12,.344,.32]);
    for ax in [a,bb,c,dd]: style(ax)
    # (a) six-method ranking: exact baseline reference coordinate.
    r=rank.set_index('method').loc[METHODS]; y=np.arange(6); base=r.loc['BA-PRPAD','score']; cs=r.loc['BA-PRPAD-CS','score']; rel=(cs/base-1)*100
    bars=a.barh(y,r.score,color=[C[m] for m in METHODS],height=.72,zorder=2)
    bars[3].set_edgecolor(INK); bars[3].set_linewidth(.65)
    ref=a.axvline(base,color=BA,ls='--',lw=1.05,zorder=3); assert np.allclose(ref.get_xdata(),base,rtol=0,atol=0)
    for i,m in enumerate(METHODS):
        s=r.loc[m,'score']; a.text(s+.009,i,f'{s:.4f}',va='center',fontsize=7.5)
    a.set(yticks=y,yticklabels=METHODS,xlim=(0,.55),ylim=(5.65,-.65)); a.set_xticks([0,.1,.2,.3,.4,.5]); a.set_xlabel('Five-dose mean '+PAUC)
    a.text(.533,5.03,f'+{cs-base:.5f}\n(+{rel:.2f}%)',ha='right',va='center',fontsize=7,color=CS)
    title(a,'(a)','Held-out method ranking')
    # (b) exact paired bootstrap CIs
    ds=b[b.dose.ne('mean')].copy(); ds['num']=ds.dose.astype(float); ds=ds.sort_values('num'); m=b[b.dose.eq('mean')].iloc[0]; x=np.arange(5); v=ds.delta_pauc.to_numpy()
    bb.bar(x,v,width=.64,color='#BFDCD3',zorder=2)
    bb.errorbar(x,v,yerr=[v-ds.ci_low.to_numpy(),ds.ci_high.to_numpy()-v],fmt='none',ecolor='#24566A',elinewidth=1.1,capsize=2.5,zorder=3)
    bb.axhline(0,color=RED,ls='--',lw=.9); bb.axvline(4.5,color=INK,ls=':',lw=.8)
    bb.errorbar(5,m.delta_pauc,yerr=[[m.delta_pauc-m.ci_low],[m.ci_high-m.delta_pauc]],fmt='D',color=CS,ecolor='#24566A',markersize=5,capsize=2.5,elinewidth=1.1,zorder=4)
    bb.text(5.07,.083,f'+{m.delta_pauc:.5f}\n[{m.ci_low:.4f},\n{m.ci_high:.4f}]',ha='center',va='top',fontsize=7)
    bb.set(xlim=(-.55,5.65),ylim=(-.012,.087),xticks=np.arange(6),xticklabels=[f'−{v:.2f}' for v in DOSES]+['Mean']); bb.set_yticks([-.01,0,.02,.04,.06,.08]); bb.set_ylabel(DELTA+' (CS − BA)'); bb.set_xlabel(r'Fixed $\Delta\mathrm{NDVI}$'); title(bb,'(b)','Paired bootstrap gain (95% CI)')
    # (c) six year-region units, same study region, new cases
    c.axhspan(0,.047,color=CS,alpha=.055); c.axhline(0,color=RED,ls='--',lw=.9)
    for j,year in enumerate([2019,2020]):
        col=[BA,CS][j]; mark=['o','D'][j]
        for i,unit in enumerate(['TCF','TCG','TDG']):
            v=float(u.loc[u.unit.eq(f'{year}_{unit}'),'mean_delta'].iloc[0]); x=i+[-.18,.18][j]
            c.vlines(x,0,v,color=col,lw=1.4); c.scatter(x,v,s=24,marker=mark,color=col,zorder=3)
            c.annotate(f'+{v:.4f}',(x,v),xytext=(0,4),textcoords='offset points',ha='center',fontsize=7)
    c.legend(handles=[Line2D([],[],marker='o',color=BA,ls='none',label='2019',markersize=4.5),Line2D([],[],marker='D',color=CS,ls='none',label='2020',markersize=4.5)],loc='upper left',frameon=False,ncol=2,handletextpad=.3,columnspacing=.8,borderaxespad=.3)
    c.text(.98,.94,'6/6 units positive',transform=c.transAxes,ha='right',va='top',color=CS,fontsize=7.5)
    c.set(xlim=(-.58,2.58),ylim=(-.004,.053),xticks=range(3),xticklabels=['31TCF','31TCG','31TDG']); c.set_yticks([0,.01,.02,.03,.04,.05]); c.set_ylabel('Mean '+DELTA); title(c,'(c)','Year–region consistency')
    # (d) paired tracks, method scores not new experiments
    labs=['All cases','Per-dose','Common 5-dose']; cols=[CS,'#22A699',BA]; x0,x1=.27,.72
    for i,row in t.iterrows():
        v0,v1=row.ba_prpad,row.ba_prpad_cs; color=cols[i]
        dd.plot([x0,x1],[v0,v1],color=color,lw=1.35,zorder=2)
        dd.scatter(x0,v0,s=24,facecolor='white',edgecolor=color,lw=1.1,zorder=3); dd.scatter(x1,v1,s=24,color=color,zorder=3)
        dd.annotate((f'{labs[i]}: {v0:.4f}' if i<2 else f'{labs[i]}\n{v0:.4f}'),(x0,v0),xytext=(-4,0),textcoords='offset points',ha='right',va='center',fontsize=7)
        dd.annotate(f'{v1:.4f} (+{v1-v0:.4f})',(x1,v1),xytext=(4,0),textcoords='offset points',ha='left',va='center',fontsize=7)
    dd.set(xlim=(-.14,1.18),ylim=(.28,.50),xticks=[x0,x1],xticklabels=['BA-PRPAD','BA-PRPAD-CS']); dd.set_yticks([.30,.35,.40,.45,.50]); dd.set_ylabel(PAUC); title(dd,'(d)','Track-wise held-out improvement')
    for ax in [a,bb,c,dd]: ax.grid(axis='x' if ax is a else 'y',color=GRID,ls='--',lw=.45,zorder=0)
    fig.canvas.draw()
    for ext in ['png','pdf','tiff','svg']:
        kw={'dpi':600,'facecolor':'white'}
        if ext=='tiff': kw['pil_kwargs']={'compression':'tiff_lzw'}
        fig.savefig(out/f'fig08_holdout_validation.{ext}',**kw)
    plt.close(fig)
    return font

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--outdir',type=Path,required=True); args=ap.parse_args(); out=args.outdir
    out.mkdir(parents=True,exist_ok=True)
    if any(out.glob('fig08_*')): raise FileExistsError('Use a new output directory; no overwrite')
    raw,r,b,u,t,d=load()
    font=draw(r,b,u,t,out)
    r.to_csv(out/'fig08_ranking.csv',index=False); b.to_csv(out/'fig08_bootstrap_by_dose.csv',index=False); u.to_csv(out/'fig08_unit_gain.csv',index=False); t.to_csv(out/'fig08_trackwise.csv',index=False)
    (out/'fig08_provenance.json').write_text(json.dumps({'archive':'STEP07_RESULTS_TO_UPLOAD.zip','archive_sha256':ARCHIVE_SHA256,'archive_manifest_entries_verified_at_packaging':70,'embedded_sha256':SHA256,'primary_positive_cases':103,'primary_positive_event_times':309,'bootstrap_replicates':10000,'decision':d,'font':font,'baseline_reference':float(r.loc[r.method.eq('BA-PRPAD'),'score'].iloc[0]),'limits':json.loads(raw['audit.json'])['limitations']},indent=2),encoding='utf-8')
    print('FIG08_V2_PASS',out); print(r.to_string(index=False)); print(t.to_string(index=False))
if __name__=='__main__': main()
