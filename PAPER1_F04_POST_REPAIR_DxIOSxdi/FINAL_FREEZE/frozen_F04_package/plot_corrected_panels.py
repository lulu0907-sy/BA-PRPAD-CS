#!/usr/bin/env python3
"""Plot corrected F01-F03 results; no model inference. Outputs draft quantitative panels."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parent
D=ROOT/"tables"; O=ROOT/"draft_figures"; O.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelsize":8,"figure.facecolor":"white",
                     "savefig.facecolor":"white","svg.fonttype":"none","axes.titlesize":9})
BA="BA-PRPAD"; CS="BA-PRPAD-CS"
M=["MeanSTD","MedianMAD","ParcelMeanSTD","IForestTime",BA,CS]
colors=dict(zip(M,["#8594a5","#b19b7c","#b3b6bd","#697f9b","#b08a64","#427f75"]))
tracks=["all_cases","new_per_dose","new_common_five"]
def load(n):return pd.read_csv(D/n)
def save(fig,n):
    fig.tight_layout(pad=1.4)
    for ext in ("png","svg"):fig.savefig(O/f"{n}.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)
def panel(ax,s):ax.set_title(s,loc="left",fontweight="bold")
def doseaxis(ax):ax.set_xlabel("Negative NDVI shift");ax.set_xticks([.05,.10,.15,.20,.25],["−0.05","−0.10","−0.15","−0.20","−0.25"])
# F01: numerical panels only; geometry panel retained separately from original assets
m=load("F01_overall_macro_summary.csv").query("track=='T2_LEGACY' and population=='new_common'").set_index("method").loc[M[:-1]]
f,ax=plt.subplots(1,3,figsize=(7.2,2.65))
x=np.arange(len(m))
for i,(k,n) in enumerate([("center","Core"),("boundary","Boundary"),("all_pixel","All")]):
    ax[0].bar(x+(i-1)*.24,m[k]*100,.23,label=n)
ax[0].set_xticks(x,m.index,rotation=55,ha="right");ax[0].set_ylabel("Response rate (%)");ax[0].legend(frameon=False,fontsize=6);panel(ax[0],"(a) Spatial responses")
ax[1].barh(m.index,m.BBI*100,color=[colors[k] for k in m.index]);ax[1].axvline(0,c="k",lw=.6);ax[1].invert_yaxis();ax[1].set_xlabel("BBI (pp)");panel(ax[1],"(b) Boundary bias")
u=load("F01_year_region_summary.csv").query("track=='T2_LEGACY' and population=='new_common' and method=='BA-PRPAD'")
ax[2].barh(u.unit.str.replace("_"," "),u.BBI*100,color=colors[BA]);ax[2].axvline(0,c="k",lw=.6);ax[2].invert_yaxis();ax[2].set_xlabel("BBI (pp)");panel(ax[2],"(c) BA by unit")
save(f,"F01_spatial_statistics")
# F01 fixed examples; no invented RGB, no CS trajectories
px=load("F01_fixed_case_pixels.csv");tr=load("F01_fixed_case_trajectories.csv")
f,axs=plt.subplots(3,6,figsize=(9.2,5.1))
from matplotlib.colors import ListedColormap
for i,pid in enumerate([1039730,1530037,1590591]):
    a=px[px.parcel_id==pid]
    # use integer coordinate grid, leave outside missing transparent
    xx=a.x.to_numpy(int);yy=a.y.to_numpy(int)
    for j,(v,title) in enumerate([("ndvi","NDVI"),("MeanSTD","MeanSTD"),("MedianMAD","MedianMAD"),("BA_PRPAD_T0","BA (T0)"),("BA_PRPAD","BA (T2)")]):
        arr=np.full((yy.max()-yy.min()+1,xx.max()-xx.min()+1),np.nan)
        arr[yy-yy.min(),xx-xx.min()]=a[v]
        axs[i,j].imshow(arr,interpolation="nearest",cmap="viridis" if j==0 else ListedColormap(["#dce5df","#b85345"]),vmin=-.1 if j==0 else 0,vmax=1)
        axs[i,j].set_axis_off()
        if i==0:axs[i,j].set_title(title)
        if j==0:axs[i,j].text(-.05,.5,f"{pid}\n{str(a.date.iloc[0])[:10]}",transform=axs[i,j].transAxes,ha="right",va="center",fontsize=7)
    b=tr[tr.parcel_id==pid].copy();b["date"]=pd.to_datetime(b.date);b=b.sort_values("date")
    axs[i,5].plot(b.date,b.core_median,label="Core",color=colors[BA])
    axs[i,5].plot(b.date,b.reference_median,label="Ref.",color=colors[CS])
    axs[i,5].axvline(pd.to_datetime(a.date.iloc[0]),ls="--",color="0.5",lw=.7)
    axs[i,5].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axs[i,5].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axs[i,5].tick_params(axis="x",labelrotation=45,labelsize=6)
    axs[i,5].set_ylabel("NDVI")
    if i==0:axs[i,5].set_title("Actual-date trajectory");axs[i,5].legend(frameon=False,fontsize=6)
save(f,"F01_fixed_examples_no_RGB")
# F02 development figure
p=load("F02_six_method_pauc.csv");o=load("F02_calibrated_operating_points.csv");c=load("F02_curves.csv.gz")
f,ax=plt.subplots(2,2,figsize=(7.2,4.9))
a=p.query("cohort=='DEV' and unit=='ALL' and track=='new_common_five'")
for m in M:
    z=a[a.method==m].sort_values("delta")
    ax[0,0].plot(z.delta,z.pauc,marker="o",ms=3,label=m,color=colors[m],ls="--" if m=="ParcelMeanSTD" else "-")
doseaxis(ax[0,0]);ax[0,0].set_ylabel("Normalized pAUC");ax[0,0].legend(frameon=False,fontsize=6,ncol=2);panel(ax[0,0],"(a) Common five-dose cohort")
a=c.query("cohort=='DEV' and unit=='ALL' and track=='new_common_five' and delta==0.25")
for m in [BA,CS]:
    z=a[a.method==m];ax[0,1].plot(z.burden*100,z.detection*100,label=m,color=colors[m])
ax[0,1].set(xlim=(0,30),xlabel="Actual background burden (%)",ylabel="Event-time detection (%)");ax[0,1].legend(frameon=False);panel(ax[0,1],"(b) Low-burden curves, −0.25")
a=p.query("cohort=='DEV' and unit=='ALL'").pivot(index=["track","delta"],columns="method",values="pauc")
for trk in tracks:
    z=a.loc[trk];ax[1,0].plot(z.index,(z[CS]-z[BA])*100,"o-",ms=3,label=trk)
doseaxis(ax[1,0]);ax[1,0].set_ylabel("CS − BA (pp)");ax[1,0].legend(frameon=False,fontsize=6);panel(ax[1,0],"(c) Three evaluation tracks")
a=o.query("cohort=='DEV' and unit=='ALL' and track=='new_common_five' and delta==0.25 and calibration_target==0.20").set_index("method")
for m in [BA,CS]:ax[1,1].scatter(a.loc[m,"actual_burden"]*100,a.loc[m,"detection"]*100,label=m,color=colors[m],s=35)
ax[1,1].set(xlabel="Actual burden (%)",ylabel="Event-time detection (%)",xlim=(0,25),ylim=(0,70));ax[1,1].legend(frameon=False);panel(ax[1,1],"(d) Fixed 20% calibration target")
save(f,"F02_development")
# F03 ablation and robustness
ab=load("F03_ablation_pauc.csv").query("track=='new_common_five'")
op=load("F03_ablation_operating_points.csv").query("track=='all_cases' and delta==0.25")
rs=load("F03_replicate_mean.csv");ss=load("F03_scale_summary.csv")
f,ax=plt.subplots(2,2,figsize=(7.2,5))
for i,m in enumerate([BA,"BA-all-vote","CS-all-vote",CS]):
    z=ab[ab.method==m].sort_values("delta")
    ax[0,0].bar(np.arange(2)+(i-1.5)*.2,z.pauc,.19,label=m)
ax[0,0].set_xticks([0,1],["−0.15","−0.25"]);ax[0,0].set_ylabel("Normalized pAUC");ax[0,0].legend(frameon=False,fontsize=6);panel(ax[0,0],"(a) Component ablation")
for m in [BA,CS,"BA-all-vote","CS-all-vote"]:
    z=op[op.method==m].sort_values("target");ax[0,1].plot(z.target*100,z.boundary_new_trigger,"o-",label=m,ms=3)
ax[0,1].set(xlabel="Calibration target (%)",ylabel="New boundary triggers");ax[0,1].legend(frameon=False,fontsize=6);panel(ax[0,1],"(b) Boundary-only shift")
fam=["R00_BASELINE","D10","D20","D30","C10","C20","C30","DC20C20"]
a=rs.query("delta==0.25 and target==0.20")
for m in [BA,CS]:
    z=a[a.method==m].set_index("family").loc[fam];ax[1,0].plot(np.arange(len(fam)),z.event_time_end_to_end*100,"o-",ms=3,label=m,color=colors[m])
ax[1,0].set_xticks(range(len(fam)),["Base",*fam[1:]],rotation=45,ha="right");ax[1,0].set_ylabel("End-to-end detection (%)");ax[1,0].legend(frameon=False);panel(ax[1,0],"(c) Fixed target, −0.25")
a=ss[ss.scenario.str.match("C(10|20|30)_R")].copy();a["level"]=a.scenario.str[:3]
for i,level in enumerate(["C10","C20","C30"]):
    z=a[a.level==level];ax[1,1].scatter([i]*len(z),z.median_abs_drift,s=18,color=colors[CS])
ax[1,1].set_xticks([0,1,2],["C10","C20","C30"]);ax[1,1].set_ylabel("Median absolute MAD drift");panel(ax[1,1],"(d) Internal scale stability")
save(f,"F03_ablation_robustness")
# F02 independent held-out cohort
fm=load("F02_five_dose_mean.csv");boot=load("F02_bootstrap.csv")
f,ax=plt.subplots(2,2,figsize=(7.2,5))
a=fm.query("cohort=='HOLD' and unit=='ALL' and track=='new_common_five'").sort_values("mean_pauc")
ax[0,0].barh(a.method,a.mean_pauc,color=[colors[m] for m in a.method]);ax[0,0].set_xlabel("Five-dose mean pAUC");panel(ax[0,0],"(a) Held-out ranking")
a=boot.query("cohort=='HOLD' and track=='new_common_five' and contrast=='CS_minus_BA-PRPAD'").copy()
a["label"]=a.dose.map(lambda s:"Mean" if s=="mean" else f"−{float(s):.2f}")
y=np.arange(len(a));ax[0,1].errorbar(a.estimate*100,y,xerr=np.vstack([(a.estimate-a.ci_low)*100,(a.ci_high-a.estimate)*100]),fmt="o",color=colors[CS],capsize=2)
ax[0,1].axvline(0,ls="--",color="0.5");ax[0,1].set_yticks(y,a.label);ax[0,1].invert_yaxis();ax[0,1].set_xlabel("CS − BA (pp), 95% CI");panel(ax[0,1],"(b) Paired bootstrap")
a=fm.query("cohort=='HOLD' and unit!='ALL' and track=='new_common_five'").pivot(index="unit",columns="method",values="mean_pauc")
d=(a[CS]-a[BA])*100
ax[1,0].barh(d.index.str.replace("_"," "),d,color=np.where(d>0,colors[CS],"#b08a64"));ax[1,0].axvline(0,color="0.5");ax[1,0].invert_yaxis();ax[1,0].set_xlabel("CS − BA (pp)");panel(ax[1,0],"(c) Year–region units")
a=fm.query("cohort=='HOLD' and unit=='ALL'").pivot(index="track",columns="method",values="mean_pauc").loc[tracks]
for m in [BA,CS]:ax[1,1].plot(range(3),a[m],"o-",color=colors[m],label=m)
ax[1,1].set_xticks(range(3),["All","Per-dose","Common"],rotation=20);ax[1,1].set_ylabel("Mean pAUC");ax[1,1].legend(frameon=False);panel(ax[1,1],"(d) Three evaluation tracks")
save(f,"F02_heldout")
