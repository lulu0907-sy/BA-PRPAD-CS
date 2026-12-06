#!/usr/bin/env python3
"""STEP06A: fixed-candidate, paired case bootstrap and fixed calibration tests."""
import argparse, hashlib, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest
BA='BA-PRPAD'; CS='BA-PRPAD-CS'; OLD='A4_Combined'; M=[BA,CS]; D=[.05,.10,.15,.20,.25]; Q=np.arange(101)/100

def req(v,msg):
    if not v: raise RuntimeError(msg)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(root,name):
    manifest=json.loads((root/f'{name}_file_manifest.json').read_text()); entries=manifest['files'] if isinstance(manifest,dict) else manifest
    for e in entries:
        p=root/e['rel'];req(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'manifest mismatch '+str(p))
    return len(entries)
def area(b,y):
    # Last sensitivity for each repeated burden, then trapezoid through 0.30; no extrapolation.
    b=np.asarray(b); y=np.asarray(y); b=np.concatenate([np.zeros((*b.shape[:-1],1)),b],axis=-1);y=np.concatenate([np.zeros((*y.shape[:-1],1)),y],axis=-1)
    req(np.all(np.diff(b,axis=-1)>=-1e-12),'nonmonotonic burden')
    k=b.shape[-1]; idx=np.broadcast_to(np.arange(k),b.shape)
    ends=np.concatenate([b[...,:-1]!=b[...,1:],np.ones((*b.shape[:-1],1),bool)],axis=-1)
    endidx=np.minimum.accumulate(np.where(ends,idx,k)[...,::-1],axis=-1)[...,::-1]
    y=np.take_along_axis(y,endidx,axis=-1)
    left=b[...,:-1]; width=np.diff(b,axis=-1); w=np.minimum(np.maximum(.3-left,0),width)
    frac=np.divide(w,width,out=np.zeros_like(w),where=width>0)
    val=np.sum(w*(y[...,:-1]+.5*frac*np.diff(y,axis=-1)),axis=-1)/.3
    return np.where(b[...,-1]>=.3,val,np.nan)
def read(s4,s5):
    n4=verify(s4,'STEP04'); n5=verify(s5,'STEP05');p=s5/'results'; a=json.loads((p/'STEP05_audit.json').read_text());req(a['status']=='STEP05_PASS' and a['gate']['selected']==OLD and max(a['ba_replay_max_abs'])<1e-12 and a['boundary_score_invariance_checks']==6720,'STEP05 gate')
    def read5(name):
        z=pd.read_csv(p/('STEP05_new_'+name+'_scores.csv'));z=z[z.method.isin([BA,OLD])].copy();z.method=z.method.replace(OLD,CS);req(np.isfinite(z.score).all(),'invalid cached score');return z
    ev=read5('event'); cl=read5('clean');og=read5('original');req(len(ev)==5760 and len(cl)==11894 and len(og)==1152,'score counts')
    sp=pd.read_csv(p/'STEP05_internal_positive_split.csv');req(sp.case_uid.is_unique and len(sp)==146 and sum(sp.split=='check')==74,'split mismatch')
    clsp=cl[['case_uid','split']].drop_duplicates();req(clsp.case_uid.is_unique and clsp.groupby('split').size().to_dict()=={'calibration':96,'heldout_clean':96},'background split')
    clip=pd.read_csv(s4/'five_doses/STEP04_clipping_audit.csv');req(len(clip)==2880,'clip count')
    # Replay BA scores and exact original clean split against STEP04, not against self.
    for z,name,keys in [(ev,'event',['case_uid','t_index','delta']), (cl,'clean',['case_uid','time_index','split']),(og,'original_mad',['case_uid','t_index'])]:
        r=pd.read_csv(s4/'five_doses'/f'STEP04_{name}_scores.csv');r=r[r.method==BA];
        if name=='event':r=r[r.case_type=='core_level_shift']
        j=z[z.method==BA].merge(r,on=keys,how='outer',validate='one_to_one',indicator=True,suffixes=('_5','_4'));req((j._merge=='both').all() and np.max(np.abs(j.score_5-j.score_4))<1e-12,'baseline replay '+name)
    return ev,cl,og,sp,clip,{'manifest4':n4,'manifest5':n5,'audit':a}
def counts(frame, ids, thresholds):
    g=frame.groupby('case_uid').score; a=[]; n=[]
    for uid in ids:
        z=np.sort(g.get_group(uid).to_numpy());n.append(len(z));a.append(len(z)-np.searchsorted(z,thresholds,side='right'))
    return np.array(a,dtype=np.float64),np.array(n,dtype=np.float64)
def weights(groups,B,rng):
    w=np.zeros((B,len(groups)),dtype=np.float64)
    for u in sorted(set(groups)):
        ix=np.flatnonzero(groups==u);w[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=B)
    return w
def bootstrap_task(args):
    m,cal,bg,pos,ids,bids,pw,bw=args
    th=np.quantile(cal,1-Q,method='higher');bc,bn=counts(bg,bids,th); b0=bc.sum(0)/bn.sum(); b1=(bw@bc)/(bw@bn)[:,None]
    v=[];j=[];point=[]
    for d in D:
        pc,pn=counts(pos[pos.delta==d],ids,th);req((pn==3).all(),'three times per case');y=(pw@pc)/(pw@pn)[:,None];y0=pc.sum(0)/pn.sum()
        v.append(area(np.broadcast_to(b0,y.shape),y));j.append(area(b1,y));point.append(float(area(b0,y0)))
    return m,np.array(point),np.array(v).T,np.array(j).T

def holm(p):
    p=np.asarray(p);ix=np.argsort(p);adj=np.empty_like(p);adj[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))));return adj

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--step04',type=Path,required=True);ap.add_argument('--step05',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--workers',type=int,default=2);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    ev,cl,og,sp,clip,meta=read(a.step04,a.step05);out=a.out
    cal=cl[cl.split=='calibration'];bg=cl[cl.split=='heldout_clean'];pos=ev[ev.case_uid.isin(sp.loc[sp.split=='check','case_uid'])];ids=sorted(pos.case_uid.unique());bids=sorted(bg.case_uid.unique());pu=pos.drop_duplicates('case_uid').set_index('case_uid').loc[ids].unit.to_numpy();bu=bg.drop_duplicates('case_uid').set_index('case_uid').loc[bids].unit.to_numpy();B=10000;rng=np.random.default_rng(60629);pw=weights(pu,B,rng);bw=weights(bu,B,rng)
    args=[(m,cal[cal.method==m].score.to_numpy(),bg[bg.method==m],pos[pos.method==m],ids,bids,pw,bw) for m in M]
    with ProcessPoolExecutor(max_workers=min(a.workers,2)) as pool: res={r[0]:r[1:] for r in pool.map(bootstrap_task,args)}
    p0,p1=res[BA][0],res[CS][0]; rows=[]
    for k,mode in [(1,'positive_only_fixed_background'),(2,'positive_and_heldout_background_fixed_calibration')]:
        diff=res[CS][k]-res[BA][k];diff=np.column_stack([diff,np.mean(diff,axis=1)]);points=np.r_[p1-p0,np.mean(p1-p0)]
        for i,d in enumerate([*D,'mean']):
            x=diff[:,i];x=x[np.isfinite(x)];lo,hi=np.quantile(x,[.025,.975]) if len(x) else [np.nan,np.nan];rows.append(dict(mode=mode,dose=d,delta_pauc=points[i],ci_low=lo,ci_high=hi,n_supported=len(x),replicates=B))
    pd.DataFrame(rows).to_csv(out/'bootstrap.csv',index=False)
    # Exact same thresholds as STEP05; calibration never reads positives/heldout.
    thresholds=[];tests=[];unit=[]
    for m in M:
        x=cal[cal.method==m].score.to_numpy();th=np.quantile(x,1-Q,method='higher');
        for q in [.15,.20,.25]:
            t=float(th[round(q*100)]);thresholds.append(dict(method=m,target=q,threshold=t,calibration_burden=np.mean(x>t),heldout_burden=np.mean(bg[bg.method==m].score>t)))
    tf=pd.DataFrame(thresholds);tf.to_csv(out/'thresholds.csv',index=False)
    for d in D:
        for q in [.15,.20,.25]:
            p=pos[pos.delta==d].copy();p['det']=[v>float(tf[(tf.method==m)&(tf.target==q)].threshold.iloc[0]) for m,v in zip(p.method,p.score)]; g=p.groupby(['case_uid','method']).det.sum().unstack();req(g.shape==(74,2),'paired case count');x=g[BA].to_numpy();y=g[CS].to_numpy();dif=y-x
            pv=1. if not np.any(dif) else float(wilcoxon(y,x,alternative='two-sided',zero_method='wilcox',method='approx').pvalue)
            tests.append(dict(dose=d,target=q,metric='event_time',ba=x.mean()/3,cs=y.mean()/3,delta=dif.mean()/3,p=pv,n=74,discordant_01=np.nan,discordant_10=np.nan))
            for cutoff,label in [(2,'event_majority'),(3,'event_complete')]:
                b=x>=cutoff;c=y>=cutoff;n01=int((~b&c).sum());n10=int((b&~c).sum());pv=binomtest(n01,n01+n10,.5).pvalue if n01+n10 else 1.;tests.append(dict(dose=d,target=q,metric=label,ba=b.mean(),cs=c.mean(),delta=c.mean()-b.mean(),p=pv,n=74,discordant_01=n01,discordant_10=n10))
    tt=pd.DataFrame(tests);tt['holm_p_45']=holm(tt.p);tt.to_csv(out/'paired_tests.csv',index=False)
    for u in sorted(set(pu)):
        for d in D:
            v={}
            for m in M:
                th=np.quantile(cal[cal.method==m].score,1-Q,method='higher');b=bg[(bg.method==m)&(bg.unit==u)].score.to_numpy();p=pos[(pos.method==m)&(pos.unit==u)&(pos.delta==d)].score.to_numpy();v[m]=float(area((b[:,None]>th).mean(0),(p[:,None]>th).mean(0)))
            unit.append(dict(unit=u,dose=d,ba=v[BA],cs=v[CS],delta=v[CS]-v[BA],positive_cases=int((pu==u).sum()),background_cases=int((bu==u).sum())))
    uf=pd.DataFrame(unit);uf.to_csv(out/'unit_pauc.csv',index=False);avg=uf.groupby('unit').agg(mean_delta=('delta','mean'),supported_doses=('delta','count')).reset_index();avg.to_csv(out/'unit_direction.csv',index=False)
    ref=pd.read_csv(a.step05/'results/STEP05_pauc.csv');ref=ref[(ref.track=='internal_check')&(ref.method.isin([BA,OLD]))];
    for m,v in [(BA,p0),(OLD,p1)]:
        r=ref[ref.method==m].set_index(ref[ref.method==m].dose.astype(float)).loc[D].pauc_0_30.to_numpy();req(np.allclose(v,r,atol=1e-12,rtol=0),'pAUC replay')
    result=dict(status='PASS',bootstrap=B,seed=60629,selected=CS,positive_cases=74,heldout_cases=96,calibration_cases=96,unit_positive=int(((avg.mean_delta>0)&(avg.supported_doses==5)).sum()),unit_supported=int((avg.supported_doses==5).sum()),holm_significant=int((tt.holm_p_45<.05).sum()),limits=['Internal exploratory check, not independent validation.','Calibration threshold grid fixed; joint bootstrap resamples heldout backgrounds and positives, not calibration cases.','Wilcoxon asymptotic with zero differences dropped; McNemar exact; Holm across all 45 tests.','Unit curves use global calibration thresholds; unsupported area not extrapolated.'],source=meta)
    (out/'audit.json').write_text(json.dumps(result,indent=2));print('STEP06A_PASS',json.dumps({k:v for k,v in result.items() if k!='source'}),flush=True)
if __name__=='__main__':main()
