#!/usr/bin/env python3
"""BA-PRPAD Fig. 4: frozen spatial branch and AI4Boundaries geometry.
Standalone plotting script. No model fitting, predictions or data modification.
Exact source cells (fractions, not percentages) transcribed from the archived
BA_PRPAD_Result_Plot_Tables.xlsx, sheets Fig3A_Spatial, FigS_AI4B, Dataset_Units.
Source workbook SHA256: 7fc8bdf9228b181a91afa296528c92d992e86004999b4efb2b2f0b5e9b21d562
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

# Frozen historical data, six year-region macro means.
SPATIAL = [
    # method, core, boundary, all-pixel, parcel, archived signed BBI
    ('MeanSTD',       .042629, .300066, .108949, .049387,  .257436),
    ('MedianMAD',     .087289, .376121, .161574, .107723,  .288832),
    ('ParcelMeanSTD', .049189, .039441, .043739, .049189, -.009748),
    ('IForestTime',   .102278, .096586, .090489, .102278, -.005692),
    ('BA-PRPAD',      .133711, .102083, .125651, .132341, -.031628),
]
GEOMETRY = [
    # area bin (ha), count, mean 10 m boundary area fraction
    ('0.05–0.10', 120585, .990319),
    ('0.10–0.20', 215688, .928567),
    ('0.20–0.50', 460919, .769537),
    ('0.50–1.0',  452241, .574893),
    ('1.0–2.0',   457271, .429330),
    ('2.0–5.0',   413371, .303570),
    ('5.0–10.0',  131092, .210423),
    ('≥10.0',      55756, .146220),
]
MEAN_BOUNDARY = .560022
MEAN_CORE = .439978
N_AI4B = 2306923
N_COMMON = 131401
SOURCE_SHA = '7fc8bdf9228b181a91afa296528c92d992e86004999b4efb2b2f0b5e9b21d562'

# Unified flat publication palette.
BLUE='#3B6E9C'; TEAL='#2A9D8F'; AMBER='#E9C46A'; GRAY='#94A3B8'
SAGE='#89A86B'; ORANGE='#D9822B'; EMERALD='#1F7A6E'; CORAL='#D64550'
# Method identity palette shared with subsequent Fig. 6 and Fig. 8.
# Core/boundary markers use a separate semantic palette (TEAL/AMBER).
METHOD_COLORS = {
    'MeanSTD': SAGE,
    'MedianMAD': ORANGE,
    'ParcelMeanSTD': '#91A7BA',
    'IForestTime': '#8F80B9',
    'BA-PRPAD': BLUE,
    'BA-PRPAD-CS': EMERALD,
}
INK='#1E293B'; GRID='#E2E8F0'; SLATE='#475569'


def set_style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ['Arial','Helvetica','Liberation Sans','Nimbus Sans','DejaVu Sans'] if f in fonts), 'DejaVu Sans')
    plt.rcParams.update({'font.family':font, 'font.size':7.5,
        'axes.labelsize':8, 'axes.titlesize':9, 'axes.titleweight':'bold',
        'xtick.labelsize':7.5, 'ytick.labelsize':7.5, 'legend.fontsize':7.5,
        'axes.spines.top':False, 'axes.spines.right':False,
        'axes.linewidth':.65, 'axes.edgecolor':INK, 'axes.labelcolor':INK,
        'xtick.color':INK, 'ytick.color':INK, 'text.color':INK,
        'xtick.major.size':3, 'ytick.major.size':3,
        'xtick.major.width':.65, 'ytick.major.width':.65,
        'axes.axisbelow':True, 'figure.facecolor':'white', 'axes.facecolor':'white',
        'savefig.facecolor':'white', 'pdf.fonttype':42, 'ps.fonttype':42,
        'mathtext.fontset':'dejavusans', 'svg.fonttype':'none'})
    return font


def setup(ax, title, axis='y'):
    ax.set_title(title, loc='left', pad=7)
    ax.grid(axis=axis, color=GRID, ls='--', lw=.5)
    ax.tick_params(pad=2.5)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--outdir', type=Path, default=Path('fig04_output'))
    a=p.parse_args(); out=a.outdir
    out.mkdir(parents=True, exist_ok=True)
    font=set_style()
    assert sum(r[1] for r in GEOMETRY)==N_AI4B
    assert abs(MEAN_BOUNDARY+MEAN_CORE-1)<1e-10
    assert abs(sum(n*v for _,n,v in GEOMETRY)/N_AI4B-MEAN_BOUNDARY)<1e-6
    for _,c,b,_,_,bbi in SPATIAL:
        assert abs(b-c-bbi)<=1.01e-6, 'Inconsistent archived BBI'
    rows=[r for r in SPATIAL if r[0] in ('MeanSTD','MedianMAD','BA-PRPAD')]
    names=[r[0] for r in rows]; core=np.array([r[1] for r in rows])*100
    boundary=np.array([r[2] for r in rows])*100
    # Use archived BBI (not difference of rounded display percentages).
    bbi=np.array([r[5] for r in rows])*100
    ratio=boundary/core
    reduction=abs(bbi[0])-abs(bbi[2])
    method_colors=[METHOD_COLORS[m] for m in names]
    y=np.array([2,1,0])
    fig=plt.figure(figsize=(18.2/2.54,11.2/2.54), dpi=150)
    # Explicit normalized positions keep the exact physical canvas size.
    ax1=fig.add_axes([.096,.626,.388,.30]); ax2=fig.add_axes([.631,.626,.347,.30])
    ax3=fig.add_axes([.144,.12,.340,.30]); ax4=fig.add_axes([.631,.12,.347,.30])

    # (a) External geometry: categorical bins, no invented interpolation samples.
    setup(ax1,'(a) Boundary prevalence (AI4Boundaries)')
    x=np.arange(len(GEOMETRY)); v=np.array([r[2] for r in GEOMETRY])*100
    ax1.fill_between(x,0,v,color=BLUE,alpha=.15,lw=0)
    ax1.plot(x,v,'o-',color=BLUE,lw=1.35,ms=4,mec='white',mew=.45)
    ax1.set(xlim=(-.45,7.45),ylim=(0,112),ylabel='Mean 10 m boundary ratio (%)',xlabel='Parcel area (ha)')
    ax1.set_xticks(x,[r[0] for r in GEOMETRY],rotation=25,ha='right',rotation_mode='anchor')
    ax1.set_yticks([0,20,40,60,80,100])
    for i,val in enumerate(v):
        ax1.annotate(f'{val:.1f}',(i,val),xytext=(0,4),textcoords='offset points',ha='center',va='bottom',fontsize=7.5)
    # Mean per-parcel area fractions, not pooled pixel totals.
    ia=ax1.inset_axes([.60,.48,.32,.50]); ia.set_facecolor('none')
    _, _, pct_labels = ia.pie([MEAN_BOUNDARY,MEAN_CORE],colors=[AMBER,TEAL],startangle=90,counterclock=False,
           wedgeprops={'width':.48,'edgecolor':'white','linewidth':.65},radius=1,
           autopct='%1.1f%%',pctdistance=1.32,textprops={'fontsize':7.5,'color':INK})
    for label in pct_labels:
        # Align away from the ring, not centered across its outside edge.
        label.set_ha('left' if label.get_position()[0] > 0 else 'right')
    ia.text(0,0,'10 m',ha='center',va='center',fontsize=7.0)
    ia.set_axis_off()
    ax1.legend(handles=[Line2D([],[],marker='s',ls='',color=AMBER,ms=4,label='Boundary'),
                        Line2D([],[],marker='s',ls='',color=TEAL,ms=4,label='Core')],
               loc='upper center',bbox_to_anchor=(.80,.51),ncol=2,frameon=False,
               fontsize=6.7,handlelength=.8,handletextpad=.25,columnspacing=.7,borderaxespad=0)

    # (b) Dumbbell. Markers encode region, not method.
    setup(ax2,'(b) Spatial anomaly response','x')
    for j,yy in enumerate(y):
        ax2.plot([core[j],boundary[j]],[yy,yy],color=GRAY,lw=2.5,solid_capstyle='round',zorder=2)
        ax2.plot(core[j],yy,'o',color=TEAL,ms=5.5,mec='white',mew=.45,zorder=3)
        ax2.plot(boundary[j],yy,'D',color=AMBER,ms=5.4,mec='white',mew=.45,zorder=3)
        l,r=sorted([core[j],boundary[j]])
        ax2.annotate(f'{l:.2f}%',(l,yy),xytext=(-2,5),textcoords='offset points',ha='center' if j<2 else 'right',fontsize=7.5)
        ax2.annotate(f'{r:.2f}%',(r,yy),xytext=(2,5),textcoords='offset points',ha='center' if j<2 else 'left',fontsize=7.5)
    ax2.set(xlim=(0,44),ylim=(-.60,2.55),xlabel='Pixel anomaly-response rate (%)',yticks=y,yticklabels=names)
    ax2.set_xticks([0,10,20,30,40])
    handles=[Line2D([],[],ls='',marker='o',color=TEAL,ms=5,label='Core'),Line2D([],[],ls='',marker='D',color=AMBER,ms=5,label='Boundary')]
    ax2.legend(handles=handles,loc='lower right',ncol=1,frameon=False,handletextpad=.25,borderaxespad=.3,labelspacing=.3)

    # (c) Signed BBI. Magnitude reduction is separately stated.
    setup(ax3,'(c) Signed boundary bias index','x')
    ax3.axvline(0,color=SLATE,lw=1,ls=(0,(3,2)),zorder=1)
    for i,(yy,b,c) in enumerate(zip(y,bbi,method_colors)):
        ax3.plot([0,b],[yy,yy],color=c,lw=1.7,zorder=2)
        ax3.plot(b,yy,'o',color=c,ms=5.5,mec='white',mew=.45,zorder=3)
        ax3.annotate(f'{b:+.2f}',(b,yy),xytext=(4 if b>=0 else -3,5 if b<0 else 0),textcoords='offset points',ha='left' if b>=0 else 'right',va='bottom' if b<0 else 'center',fontsize=7.5)
    ax3.text(2.1,0,f'|BBI| reduction: {reduction:.2f} pp\nvs. MeanSTD',fontsize=7.2,ha='left',va='center',color=BLUE)
    ax3.set(xlim=(-12,40),ylim=(-.52,2.52),xlabel='BBI = Boundary − Core (pp)',yticks=y,yticklabels=names)
    ax3.set_xticks([-10,0,10,20,30,40])

    # (d) Ratio of macro-mean response rates, distinct from archived BFAC.
    setup(ax4,'(d) Boundary-to-core response ratio')
    xx=np.arange(3)
    ax4.bar(xx,ratio,width=.58,color=method_colors,edgecolor='none',zorder=2)
    ax4.axhline(1,color=CORAL,ls=(0,(4,2)),lw=1.05,zorder=3,label='Parity (1.0×)')
    ax4.legend(loc='upper right',frameon=False,fontsize=7.5,handlelength=1.8,borderaxespad=.3)
    for i,r in enumerate(ratio):
        ax4.text(i,max(r+.16,1.42),f'{r:.2f}×',ha='center',va='bottom',fontsize=8,weight='bold',zorder=5)
    ax4.set(xlim=(-.55,2.55),ylim=(0,8.2),ylabel='Boundary / core (×)',xticks=xx,xticklabels=names)
    ax4.set_yticks([0,2,4,6,8])

    base=out/'fig04_spatial_response'
    # Do NOT use bbox_inches='tight': it changes the specified physical size.
    fig.savefig(base.with_suffix('.pdf'))
    fig.savefig(base.with_suffix('.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    fig.savefig(base.with_suffix('.png'),dpi=300)
    fig.savefig(base.with_suffix('.svg'))
    plt.close(fig)
    with (out/'fig04_spatial_source.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['method','core_pct','boundary_pct','all_pixel_pct','parcel_pct','archived_bbi_pp','ratio_of_macro_means','included_in_figure'])
        for m,c,b,ap,pr,bi in SPATIAL: w.writerow([m,f'{100*c:.4f}',f'{100*b:.4f}',f'{100*ap:.4f}',f'{100*pr:.4f}',f'{100*bi:.4f}',f'{b/c:.9f}',m in names])
    with (out/'fig04_geometry_source.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['area_bin_ha','parcel_count','mean_boundary_fraction','mean_boundary_pct']); w.writerows((n,c,v,f'{100*v:.4f}') for n,c,v in GEOMETRY)
    (out/'fig04_provenance.json').write_text(json.dumps({'source':'BA_PRPAD_Result_Plot_Tables.xlsx','source_sha256':SOURCE_SHA,
        'sheets':['Fig3A_Spatial','FigS_AI4B','Dataset_Units'],'common_parcel_identities':N_COMMON,'ai4b_filtered_parcels':N_AI4B,
        'mean_boundary_fraction':MEAN_BOUNDARY,'mean_core_fraction':MEAN_CORE,'aggregation':'six year-region macro means (spatial); mean per-parcel geometric fractions (AI4Boundaries)',
        'ratio_definition':'ratio of macro-mean boundary and core rates; not BFAC','abs_bbi_reduction_pp':float(reduction),'font':font,'figure_cm':[18.2,11.2],'plot_revision':'v3: shared method colors in panels (c) and (d); MeanSTD sage, BA-PRPAD steel blue; raise the sub-parity ratio annotation; panel (b) retains region colors',
        'method_colors':METHOD_COLORS,'region_colors':{'Core':TEAL,'Boundary':AMBER},'reference_line_color':CORAL,
        'limits':'Descriptive anomaly response, no independent damage labels. Three spatial methods selected for figure; all five retained in CSV. Source workbook precision retained.'},indent=2),encoding='utf-8')
    print('FIG04_PASS',base,'font=',font,'N_AI4B=',N_AI4B,'N_COMMON=',N_COMMON)
    for m,c,b,bi,rr in zip(names,core,boundary,bbi,ratio): print(m, f'core={c:.4f}% boundary={b:.4f}% BBI={bi:+.4f} pp ratio={rr:.6f}')
    print(f'ABS_BBI_REDUCTION={reduction:.4f} pp')

if __name__=='__main__': main()
