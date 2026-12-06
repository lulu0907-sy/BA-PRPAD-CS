#!/usr/bin/env python3
"""Reproduce F04 fixed-target tests from frozen F02 event scores and Stage C clipping. No inference."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest
p=argparse.ArgumentParser()
p.add_argument("--base",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
if a.out.exists(): raise SystemExit("Refuse overwrite: "+str(a.out))
f=a.base/"PAPER1_TEMPORAL_FINAL_F02_FIX01_QNY8aO2c"
c=a.base/"PAPER1_TEMPORAL_STAGEC_FIX01_WT7Whkvw"
ev=pd.read_csv(f/"six_method_event_scores.csv.gz")
clip=pd.read_csv(c/"new_clipping.csv")
th=pd.read_csv(f/"threshold_grid.csv")
op=pd.read_csv(f/"calibrated_operating_points.csv")
BA,CS="BA-PRPAD","BA-PRPAD-CS"
rows=[]
for cohort in ["DEV","HOLD"]:
    cp=clip[(clip.cohort==cohort)&(clip.case_type=="core_level_shift")]
    ids=cp.groupby("case_uid").agg(n=("delta","nunique"),fail=("clip_gate_fail","sum"),available=("window_available","all"))
    ids=ids[(ids.n==5)&(ids.fail==0)&ids.available].index
    assert len(ids)=={"DEV":142,"HOLD":113}[cohort]
    for d in [.05,.10,.15,.20,.25]:
        e=ev[(ev.cohort==cohort)&(ev.case_type=="core_level_shift")&(ev.delta==d)&ev.case_uid.isin(ids)].copy()
        assert len(e)==len(ids)*3 and not e.duplicated(["case_uid","slot"]).any()
        for q in [.15,.20,.25]:
            counts={};burden={}
            for m in [BA,CS]:
                v=th.loc[(th.method==m)&np.isclose(th.q,q),"threshold"].item()
                counts[m]=((e[m]>v)&e.common_valid).groupby(e.case_uid).sum().sort_index().to_numpy()
                o=op[(op.cohort==cohort)&(op.track=="new_common_five")&(op.unit=="ALL")&(op.delta==d)&(op.method==m)&np.isclose(op.calibration_target,q)]
                burden[m]=o.actual_burden.item()
                assert abs(counts[m].mean()/3-o.detection.item())<1e-12
            x,y=counts[BA],counts[CS]
            pv=wilcoxon(y,x,alternative="two-sided",zero_method="wilcox",method="approx").pvalue if np.any(y-x) else 1.
            common=dict(cohort=cohort,delta=d,target=q,n_cases=len(ids),ba_actual_burden=burden[BA],cs_actual_burden=burden[CS])
            rows.append(dict(**common,metric="event_time",ba=x.mean()/3,cs=y.mean()/3,p=pv,discordant_01=np.nan,discordant_10=np.nan))
            for cut,metric in [(2,"event_majority"),(3,"event_complete")]:
                b=x>=cut;c=y>=cut;n01=int((~b&c).sum());n10=int((b&~c).sum())
                rows.append(dict(**common,metric=metric,ba=b.mean(),cs=c.mean(),p=binomtest(n01,n01+n10,.5).pvalue if n01+n10 else 1.,discordant_01=n01,discordant_10=n10))
z=pd.DataFrame(rows);z["gain"]=z.cs-z.ba
def holm(p):
    p=np.asarray(p);ix=np.argsort(p);adj=np.empty_like(p)
    adj[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))))
    return adj
z["holm_p_45"]=z.groupby("cohort").p.transform(holm)
z.to_csv(a.out,index=False)
print(z.groupby("cohort").holm_p_45.apply(lambda x:(x<.05).sum()))
