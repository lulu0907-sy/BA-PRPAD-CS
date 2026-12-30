"""Rebuild the scientific panels from the supplied aggregate tables.
Python 3.11+ with numpy, pandas and matplotlib. Run from any directory.
Figures are original statistical drawings, not digitized renderings."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import FormatStrFormatter
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'
DATA = ROOT / 'data'
AUDIT = False
INK='#17334A'; BLUE='#235D90'; CS='#B75322'; TEAL='#007C79'; GOLD='#E6B454'
MUTED='#496276'; GRID='#D7E1E7'; PALE='#F0F5F7'; LIGHT='#B5C6CE'; RED='#A64226'
STYLE = {'font.family':'DejaVu Sans','font.size':8.2,'text.color':INK,'axes.labelcolor':INK,'axes.titlecolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.unicode_minus':True,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.linewidth':.6,'axes.labelpad':4,'lines.solid_capstyle':'round','xtick.major.size':0,'ytick.major.size':0,'svg.hashsalt':'IJDE_coverage'}
cmap=LinearSegmentedColormap.from_list('effect',['#17578A','#74A4C7','#D4E5F0','#F8F9F6','#F3DBCA','#DE926C','#A5401B'],N=257)
def read(n):return pd.read_csv(DATA/(n+'.csv'))
def save(fig,n):
    for folder in ('figures', 'svg', 'preview'):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    if AUDIT and n != 'Fig3':
        from audit_panel_alignment import require_matplotlib_panel_alignment
        qa = OUT / 'alignment'
        qa.mkdir(exist_ok=True)
        fig.canvas.draw()
        # S1 and S3 combine heterogeneous analyses. Compare only axes sharing a row.
        pairs = {'Fig4': [['a','b'], ['c','d']], 'FigS1': [['b','c']],
                 'FigS2': [['a','b','c']], 'FigS3': [['c1','c2']]}
        axes = {'Fig4': fig.axes, 'FigS1': fig.axes[1:], 'FigS2': fig.axes,
                'FigS3': fig.axes[2:]}[n]
        ids = [label for group in pairs[n] for label in group]
        require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=ids,
            row_groups=pairs[n], json_out=qa / f'{n}.json', strict=True)
    fig.savefig(OUT/'figures'/(n+'.pdf'),metadata={'Title':n+' | Sentinel-2 NDVI parcel screening','CreationDate':None})
    fig.savefig(OUT/'svg'/(n+'.svg'),metadata={'Date':None})
    fig.savefig(OUT/'preview'/(n+'.png'),dpi=600,facecolor='white')
    plt.close(fig)
def txt(f,x,y,t,s=8.25,col=INK,w='normal',ha='left',**kw):
    return f.text(x,y,t,fontsize=s,color=col,weight=w,va='center',ha=ha,**kw)
def title(f,x,y,t):txt(f,x,y,t,9.65,INK,'bold')
def setup(ax,g='x'):
    ax.tick_params(pad=4,labelsize=7.8)
    ax.set_axisbelow(True); ax.grid(axis=g,lw=.55,color=GRID)
    ax.spines['bottom'].set_visible(True); ax.spines['bottom'].set_color(LIGHT)
def err(ax,y,x,lo,hi,c,m='o',ms=4.8):
    ax.plot([lo,hi],[y,y],lw=1.45,c=c,zorder=3)
    ax.plot(x,y,m,markersize=ms,color=c,markeredgewidth=.45,markeredgecolor='white',zorder=4)
def mark(c,m,label,ls='None'):
    return Line2D([],[],marker=m,markersize=5,color=c,ls=ls,lw=1.4,label=label)
def leg(f,x,y,handles,n=2,sz=8):
    return f.legend(handles=handles,loc='center left',bbox_to_anchor=(x,y),borderaxespad=0,frameon=False,fontsize=sz,handlelength=1.15,handletextpad=.5,ncol=n,columnspacing=1.4)
def signed(v,n=3):
    return ('{:+.'+str(n)+'f}').format(v).replace('-','−')
def F3():
    f=plt.figure(figsize=(7.1,4.56))
    d=read('coverage')
    title(f,.015,.96,'(a)  Change in normalized pAUC by disturbance coverage')
    txt(f,.016,.899,'Mask',8,MUTED,'bold');txt(f,.250,.899,'|ΔNDVI|',8,MUTED,'bold','right')
    a=f.add_axes([.27,.548,.59,.311]);a.axis('off');a.set(xlim=(0,6),ylim=(4.18,0))
    norm=Normalize(-.2,.2)
    rows=[]
    for i,(shape,dose) in enumerate([('compact',.15),('compact',.25),('dispersed',.15),('dispersed',.25)]):
        y=i+(.18 if i>=2 else 0)
        yy=.548+.311*(1-(y+.5)/4.18)
        txt(f,.25,yy,f'{dose:.2f}',8.4,INK,ha='right')
        if i%2==0:txt(f,.016,yy-.311/(4.18*2),shape.capitalize(),8.5,INK,'bold')
        for j,c in enumerate([.10,.20,.40,.60,.80,1.]):
            g=d[(d.fraction==c)&(d.dose==dose)&(d['shape']==(shape if c<1 else 'compact'))]
            assert len(g)==1
            v=g.CS_BA.item()
            a.add_patch(Rectangle((j+.01,y+.025),.98,.95,fc=cmap(norm(v)),ec='none'))
            a.text(j+.5,y+.5,signed(v),ha='center',va='center',weight='bold' if c in [.4,.6,1.] else 'normal',fontsize=8.6,color='white' if v<-.122 else INK)
            if i==0:txt(f,.27+.59*((j+.5)/6),.899,f'{c:.0%}',8.2,INK,'bold','center')
    ca=f.add_axes([.89,.55,.019,.306])
    cb=f.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=ca,ticks=[-.2,-.1,0,.1,.2])
    cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.2,pad=2)
    txt(f,.889,.899,'CS − BA',7.8,MUTED,'bold')
    title(f,.015,.474,'(b)  Effect of holding within-core dispersion at its pre-injection value')
    leg(f,.01,.411,[mark(CS,'o','Contemporaneous CS − BA'),mark(TEAL,'D','Fixed-scale CS − BA')])
    txt(f,.722,.411,'Estimate  [95% CI]',8,INK,'bold')
    ax=f.add_axes([.237,.101,.457,.269]);setup(ax)
    ax.set_xlim(-.215,.226);ax.set_ylim(2.48,-.48)
    ax.set_xticks([-.2,-.1,0,.1,.2]);ax.set_xlabel('Difference in normalized pAUC',fontsize=8)
    ax.set_yticks([0,1,2],['40% and 60%','100%','Interaction'])
    ax.axvline(0,lw=.95,ls='--',color='#536675')
    support=read('supports').query('cases==107')
    bs=read('scale_diagnostic')
    for i,key in enumerate(['mid','full','interaction']):
        for k,cl in enumerate(['CS_BA','fixed_BA']):
            r=bs[(bs.condition==key)&(bs.contrast==cl)].iloc[0]
            v,lo,hi=r.estimate,r.lower,r.upper
            if k==0 and i!=1:
                label = 'CS vs. BA' if i == 0 else 'Coverage interaction'
                s = support.loc[support.comparison.eq(label)].iloc[0]
                assert abs(s.mean_delta_pauc-v)<1e-8
                lo,hi=s.ci_lower,s.ci_upper
            y=i+(-.18 if k==0 else .18)
            color=(CS,TEAL)[k]
            err(ax,y,v,lo,hi,color,['o','D'][k])
            txt(f,.721,.101+.269*(2.48-y)/2.96,f'{signed(v,4)}  [{signed(lo,4)}, {signed(hi,4)}]',7.45,color)
    save(f,'Fig3')

def F4():
    f=plt.figure(figsize=(7.1,5.05))
    title(f,.014,.965,'(a)  Uniform shifts on 113 held-out cases')
    title(f,.533,.965,'(b)  Transfer of frozen CS thresholds')
    u=read('uniform_actual20').query("cohort=='HOLD'")
    a=f.add_axes([.125,.602,.342,.273]);setup(a,'y')
    a.set(xlim=(.037,.263),ylim=(0,.82),xticks=[.05,.10,.15,.20,.25],yticks=np.arange(0,1,.2),xlabel='NDVI decrement magnitude',ylabel='Normalized pAUC')
    a.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    for method,c,mm,ls in [('IForestTime',INK,'v','-.'),('BA-PRPAD',BLUE,'o','-'),('BA-PRPAD-CS',CS,'s','--')]:
        g=u[u.method==method].sort_values('dose')
        a.plot(g.dose,g.pauc,ls=ls,marker=mm,c=c,lw=1.55,ms=4)
    leg(f,.075,.92,[mark(BLUE,'o','BA','-'),mark(CS,'s','CS','--'),mark(INK,'v','IForestTime','-.')],3,7.9)
    b=f.add_axes([.625,.602,.342,.273]);setup(b,'y')
    t = read('cs_transfer').sort_values('calibration_target_pct')
    at20 = t.loc[np.isclose(t.calibration_target_pct, 20)].iloc[0]
    b.set(xlim=(-.7,31),ylim=(-1,31.5),xticks=[0,10,20,30],yticks=[0,10,20,30],xlabel='Nominal calibration target (%)',ylabel='Realized burden (%)')
    b.plot(t.calibration_target_pct,t.cal_pct,c=INK,ls='--',lw=1.45)
    b.plot(t.calibration_target_pct,t.hold_pct,c=TEAL,lw=1.65)
    b.vlines(20,at20.hold_pct,at20.cal_pct,ls=':',lw=1.25,color=MUTED)
    for j,(col,mkr,c) in enumerate([('cal_pct','s',INK),('hold_pct','o',TEAL)]):
        v=at20[col]
        b.plot(20,v,mkr,ms=5,c=c)
        b.annotate(f'{v:.2f}%',(20,v),xytext=([(-5,3),(3,-12)][j]),textcoords='offset points',c=c,ha=('right','left')[j],weight='bold',fontsize=8)
    leg(f,.568,.92,[mark(INK,'s','Calibration','--'),mark(TEAL,'o','Held-out background','-')],2,7.7)
    title(f,.014,.471,'(c)  Boundary response')
    title(f,.533,.471,'(d)  Absolute boundary–core imbalance')
    leg(f,.133,.411,[mark(MUTED,'o','Edge weight 1.0'),mark(TEAL,'D','Edge weight 1.5')],2,7.95)
    p = read('boundary_units').sort_values('unit').reset_index(drop=True)
    y=np.arange(6)
    for j,(cols,l,xpos,xticks,xlab) in enumerate([(['bound_1','bound_15'],27,.125,[0,5,10,15,20,25],'Boundary response (%)'),(['abs_1','abs_15'],11.4,.625,[0,2,4,6,8,10],'Absolute BBI (percentage points)')]):
        ax=f.add_axes([xpos,.103,.342,.273]);setup(ax)
        ax.set_ylim(5.48,-.48);ax.set_xlim(-.035*l,l)
        ax.set_xticks(xticks);ax.set_xlabel(xlab)
        a1,a2=(p[k] for k in cols)
        ax.set_yticks(y,[n.replace('_','  31') for n in p.unit] if j==0 else [n[-3:]+' / '+n[:4] for n in p.unit],fontsize=7.7)
        if j==1:ax.set_yticklabels([n.replace('_','  31') for n in p.unit])
        ax.axhline(2.5,c=GRID,lw=.75)
        if j == 1:
            ax.grid(False)
            ax.axhspan(2.6, 3.4, fc='#FFF0E5', lw=0, zorder=-2)
        ax.hlines(y,a1,a2,lw=1.6,color='#9DB1BE')
        ax.plot(a1,y,'o',color=MUTED,ms=4.8)
        ax.plot(a2,y,'D',color=TEAL,ms=4.2)
        if j:
            ax.text(5.25,3,'3.75 → 4.45',color=RED,va='center',weight='bold',fontsize=7.65)
            ax.get_yticklabels()[3].set_color(RED);ax.get_yticklabels()[3].set_fontweight('bold')
    save(f,'Fig4')

def S1():
    f=plt.figure(figsize=(7.1,4.72))
    title(f,.013,.956,'(a)  Five-dose mean pAUC differences by comparator')
    a=f.add_axes([.214,.58,.503,.294]);setup(a)
    a.axvline(0,ls='--',lw=.95,c=MUTED)
    a.set_yticks(range(5),['BA','IForestTime','MeanSTD','ParcelMeanSTD','MedianMAD'])
    a.set_xlim(-.17,.071);a.set_ylim(4.5,-.5);a.set_xticks([-.15,-.1,-.05,0,.05])
    a.set_xlabel('CS − comparator')
    d=read('method_ci')
    for i,name in enumerate(['BA-PRPAD','IForestTime','MeanSTD','ParcelMeanSTD','MedianMAD']):
        for j,(c,tag,m) in enumerate([(MUTED,'DEV','o'),(TEAL,'HOLD','D')]):
            row=d[(d.contrast=='CS_minus_'+name)&(d.cohort==tag)].iloc[0]
            y=i+(-.16 if j==0 else .16)
            err(a,y,row.estimate,row.ci_low,row.ci_high,c,m)
    for i,(c,tag,m) in enumerate([(MUTED,'Development','o'),(TEAL,'Held-out','D')]):
        leg(f,.745,.826-.11*i,[mark(c,m,tag)],1)
        txt(f,.791,.777-.11*i,['142 cases','113 cases'][i],7.9,MUTED)
    txt(f,.756,.620,'95% paired CIs',7.9,MUTED)
    title(f,.013,.422,'(b)  Held-out differences by dose')
    title(f,.522,.422,'(c)  Held-out differences by year and tile')
    b=f.add_axes([.122,.119,.321,.247]);setup(b)
    b.axvline(0,ls='--',lw=.95,c=MUTED)
    g = read('uniform_doses')
    g = g.loc[pd.to_numeric(g.dose, errors='coerce').notna()].copy()
    g['dose'] = g.dose.astype(float)
    g = g.sort_values('dose')
    b.set_yticks(np.arange(5),[f'−{float(v):.2f}' for v in g.dose]);b.set_ylim(4.48,-.48)
    b.set(xlim=(-.023,.084),xticks=[-.02,0,.02,.04,.06,.08],xlabel='CS − BA with 95% CI',ylabel='ΔNDVI')
    for i,r in enumerate(g.itertuples()):err(b,i,r.estimate,r.ci_low,r.ci_high,TEAL,'D')
    h=read('uniform_units').query("unit!='ALL'")
    c=f.add_axes([.652,.119,.321,.247]);setup(c)
    c.axvline(0,ls='--',lw=.95,c=MUTED)
    c.set_yticks(range(6),[n.replace('_','  31') for n in h.unit])
    c.set(ylim=(5.48,-.48),xlim=(-.023,.084),xticks=[-.02,0,.02,.04,.06,.08],xlabel='CS − BA, point estimates')
    for k,v in enumerate(h.CS_BA):
        c.plot([0,v],[k,k],c=LIGHT,lw=1.25)
        c.plot(v,k,'o',c=TEAL if v>0 else RED,ms=4.8)
    save(f,'FigS1')

def S2():
    f=plt.figure(figsize=(7.1,3.02))
    g=read('F03_group_means').query('target==.2')
    order=['R00','C10','C20','C30','D10','D20','D30','DC20C20']
    labels=['No degradation','Occlusion 10%','Occlusion 20%','Occlusion 30%','Missing dates 10%','Missing dates 20%','Missing dates 30%','Both 20%']
    txt(f,.013,.947,'Development set   /   192 cases   /   20% calibration target',9.25,INK,'bold')
    leg(f,.758,.947,[mark(BLUE,'o','BA'),mark(CS,'s','CS')],2,8)
    for j,(d,col,ttl) in enumerate([(.15,'detection_pct','(a)  ΔNDVI = −0.15'),(.25,'detection_pct','(b)  ΔNDVI = −0.25'),(.25,'burden_pct','(c)  Background')]):
        x=.18+j*.278
        txt(f,x,.825,ttl,8.9,INK,'bold')
        ax=f.add_axes([x,.195,.235,.563]);setup(ax)
        z=g[g.delta.eq(d)].pivot(index='family',columns='method',values=col).loc[order]
        v,w=z['BA-PRPAD'].to_numpy(),z['BA-PRPAD-CS'].to_numpy()
        ticks=[[15,20,25,30,35],[35,45,55,65],[14,15,16,17]][j]
        margin=(ticks[-1]-ticks[0])*.06
        ax.set_xlim(ticks[0]-margin,ticks[-1]+margin)
        ax.set_xticks(ticks);ax.set_ylim(7.48,-.48)
        ax.set_yticks(np.arange(8),labels if j==0 else ['']*8)
        ax.axhspan(.5,3.5,color=PALE,lw=0,zorder=-1)
        ax.axhspan(6.5,7.49,color=PALE,lw=0,zorder=-1)
        y=np.arange(8)
        ax.hlines(y,v,w,lw=1.6,color='#93A9B6',zorder=3)
        ax.plot(v,y,'o',color=BLUE,ms=4.7,zorder=5)
        ax.plot(w,y,'s',color=CS,ms=4.2,zorder=5)
        ax.set_xlabel('Detection (%)' if j<2 else 'Realized burden (%)')
    save(f,'FigS2')

def S3():
    f=plt.figure(figsize=(7.1,4.86))
    title(f,.014,.953,'(a)  DEV voting sensitivity')
    title(f,.507,.953,'(b)  DEV component comparison')
    txt(f,.014,.89,'192 cases   /   Compact masks',8.2,MUTED)
    txt(f,.507,.89,'142 cases   /   ΔNDVI = −0.15   /   Target 20%',8.2,MUTED)
    d=read('dev_tau').pivot(index='tau',columns='fraction',values='CS_minus_BA').sort_index()
    a=f.add_axes([.111,.548,.36,.289])
    norm=Normalize(-.12,.12)
    for i in range(5):
        for j in range(4):
            v=d.iloc[i,j]
            a.add_patch(Rectangle((j+.01,i+.02),.98,.96,fc=cmap(norm(v)),ec='none'))
            a.text(j+.5,i+.5,signed(v,4),ha='center',va='center',fontsize=7.45,color='white' if v<-.075 else INK)
    a.set(xlim=(0,4),ylim=(5,0),xlabel='Perturbed core fraction',ylabel='Voting fraction')
    a.set_xticks(np.arange(4)+.5,[f'{x:.0%}' for x in d.columns])
    a.set_yticks(np.arange(5)+.5,[f'{x:.0%}' for x in d.index])
    a.tick_params(pad=3.5)
    h=read('ablation').query("track=='new_common_five' and delta==.15 and target==.2").set_index('method').loc[['BA-PRPAD','BA-all-vote','BA-PRPAD-CS','CS-all-vote']]
    ax=f.add_axes([.64,.548,.33,.269]);setup(ax)
    y=np.arange(4)
    ax.set_ylim(3.42,-.46);ax.set_xlim(0,20)
    ax.set_yticks(y,['BA core','BA all','CS core','CS all'])
    ax.set_xticks([0,5,10,15,20]);ax.set_xlabel('Rate (%)')
    ax.axhline(1.5,lw=.75,c=GRID)
    for (col,c,m,off) in [('event_time_end_to_end',INK,'o',-.20),('actual_burden',TEAL,'D',.20)]:
        v=h[col].to_numpy()*100
        ax.plot(v,y+off,m,ms=4.7,c=c)
        for i,x in enumerate(v):
            ax.text(.58,i+off,f'{x:.2f}',va='center',color=c,fontsize=7.35)
    leg(f,.594,.843,[mark(INK,'o','Detection'),mark(TEAL,'D','Burden')],sz=7.4)
    txt(f,.014,.405,'Cells show CS − BA in normalized pAUC, averaged over two doses.',7.9,MUTED)
    title(f,.014,.325,'(c)  Nested held-out samples')
    d=read('supports')
    for j,(k,name,x0) in enumerate([('Coverage interaction','Coverage interaction',.155),('BA vs. IForestTime','BA − IForestTime at 40% and 60%',.604)]):
        p = d.loc[d.comparison.eq(k)].sort_values('cases')
        ax=f.add_axes([x0,.087,.364,.145]);setup(ax)
        ax.set(ylim=(2.55,-.55),xlim=(-.02,.225),xticks=[0,.05,.1,.15,.2])
        ax.set_yticks(np.arange(3),[str(q)+' cases' for q in p.cases] if j==0 else ['','',''])
        ax.axvline(0,ls='--',c=MUTED,lw=.85)
        txt(f,x0,.266,name,8.15,INK,'bold')
        for i,r in enumerate(p.itertuples()):err(ax,i,r.mean_delta_pauc,r.ci_lower,r.ci_upper,TEAL if j==0 else BLUE,'o')
    save(f,'FigS3')
RENDERERS = {'Fig3': F3, 'Fig4': F4, 'FigS1': S1, 'FigS2': S2, 'FigS3': S3}


def render(stem, data, output, audit=False):
    global DATA, OUT, AUDIT
    DATA, OUT, AUDIT = Path(data), Path(output), audit
    with mpl.rc_context(STYLE):
        RENDERERS[stem]()

