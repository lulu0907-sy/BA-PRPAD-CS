#!/usr/bin/env python3
"""Read-only F02/S03 post-hoc alarm transitions, six methods. No new injections.
Requires historical f02_adapter.py (same setup(...,True) as S03).
Matched-burden results interpolate transition counts, not a new deployable threshold.
"""
import argparse, hashlib, json, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path('/data/sy/BA-PRAD'); RUN=BASE/'PAPER1_FINAL_SUPPLEMENT_V1/run_20261205_143649_13117'
U=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
M=['MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime','BA-PRPAD','BA-PRPAD-CS']; K=['case_uid','raw_index']; Q=np.arange(101)/100
STATUS={'stagea':'0815ce76414a2dc66bd3b5b785d4dff1a30e16b75c9ed33c2f79739fb901b910','stageb':'c956dafbb3ec3a567aa39f83f133287d1e293a9a3efee1013a98c779deeee330','stagec':'e66c8222dea55654f612174b6e3d445a43b4937fc3c0feafafbd3ae084092e21','f02':'1f3eaef11eb8f75252f6058271f0964df38ca34770a9017dfa18e0ebf8ccd298'}
FP={'six_method_clean_scores.csv.gz':'295d1ce9f44e2b3f7951d641ab01a75cc7d9c1765fc76070331b14292d3dc5af','six_method_event_scores.csv.gz':'6b05d8afd83b4be48b91173b781024bacdc2e6533ef62258084d67675efce5b7','threshold_grid.csv':'36be995d1b43c24af2417cde8354336330460748225c7f050a294c6e5db6b5c3','input_sha256.csv':'3ceaf3fd5c440addc65b5781f654c18f6f3ee7b90ce16417e9338d2a3c72b10f','six_method_pauc.csv':'5211f48eb77a4d9b73468dbd382d046c5bd5cac802e0c00bb425adbe3b9c1c40'}
PINS={'S03/status.json':'a0cb7424044dd1a7b0c0cd87ace57b5b17fdb46dcfd166a9c81a4eb227d0a0b6','S03/operating_points.csv':'31c1474be5080a804ceeefa13ee183d477a4e3fda92ed5c3de0f61ac8b29a567','S02/scale_rows.csv.gz':'6df3093a58f72f3dd835ccff8c1b732db7250c62d63a920f550026feb008fdeb'}
USED={}; AUD=[]; SEED=20261206

def req(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def gate(ok,msg):
    req(ok,msg);AUD.append(dict(check=msg,status='PASS'));print('PASS',msg,flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def check(p,h=None):
    p=Path(p);req(p.is_file(),'missing '+str(p));s=sha(p);req(h is None or s==h,'SHA mismatch '+str(p));USED[str(p)]=s;return p
def read(p,h=None):return pd.read_csv(check(p,h),float_precision='round_trip')
def equal(a,b,tol=1e-12):return np.allclose(a,b,atol=tol,rtol=0,equal_nan=True)
def save(x,p):pd.DataFrame(x).to_csv(p,index=False)
def resolve(a,man):
    for k,h in STATUS.items():
        p=getattr(a,k)
        if p is None:
            q=man.loc[(man.sha256==h)&man.path.map(lambda x:Path(x).name=='status.json'),'path'].unique();q=[Path(x).parent for x in q if Path(x).is_file()]
            if len(q)!=1:
                q=sorted(set(p.parent for d in a.base.glob('PAPER1*') if d.is_dir() for p in d.rglob('status.json') if sha(p)==h))
            req(len(q)==1,f'{k}: missing or ambiguous, pass --{k}: {q}');p=q[0]
        p=Path(p).resolve();check(p/'status.json',h);req(p!=a.out and p not in a.out.parents,'output inside frozen input');setattr(a,k,p)

def counts(pre,post,valid,t):
    """One row per planned slot; invalid pair contributes no transition count."""
    a=pre>t;b=post>t
    return np.column_stack([valid&~a&~b,valid&~a&b,valid&a&~b,valid&a&b]).astype(np.int64)
NAMES=['pre_rate','post_rate','new_rate','lost_rate','net_gain','conditional_new_rate','conditional_lost_rate','new_share_of_post_alerts','persistent_share_of_post_alerts']
def metrics(c):
    c=np.asarray(c,float);a,b,d,e=np.moveaxis(c,-1,0);n=a+b+d+e
    def div(x,y):return np.divide(x,y,out=np.full(np.shape(y),np.nan),where=y>0)
    return np.stack([div(d+e,n),div(b+e,n),div(b,n),div(d,n),div(b-d,n),div(b,a+b),div(d,d+e),div(b,b+e),div(e,b+e)],axis=-1)

def bracket(burden,target=.20):
    """Same monotone grid/duplicate-burden convention as original area(): last
    threshold for tied burden (max post detection); origin is no-alert endpoint.
    Returns grid indices (-1 denotes origin) and interpolation weight."""
    x=np.r_[0.,burden];req(np.isfinite(x).all() and (np.diff(x)>=-1e-12).all(),'nonmonotonic burden')
    end=np.r_[x[:-1]!=x[1:],True];ix=np.flatnonzero(end);v=x[ix]
    if v[-1]<target-1e-12:return None
    j=np.searchsorted(v,target,side='left')
    if j==len(v):return int(ix[-1]-1),int(ix[-1]-1),0.
    if abs(v[j]-target)<=1e-12:return int(ix[j]-1),int(ix[j]-1),0.
    req(j>0,'no lower burden');return int(ix[j-1]-1),int(ix[j]-1),float((target-v[j-1])/(v[j]-v[j-1]))

def blocks(ids,units,B,seed):
    rng=np.random.default_rng(seed);w=np.zeros((B,len(ids)),dtype=np.int16)
    for u in U:
        j=np.flatnonzero(units==u);req(len(j)>0,'empty unit '+u);w[:,j]=rng.multinomial(len(j),np.full(len(j),1/len(j)),size=B)
    req((w.sum(1)==len(ids)).all(),'block weight totals');return w

def analyze(a,out,z,bg,th,oldop):
    summary=[];detail=[];ci=[];matches=[];burden=(bg[M].to_numpy()[:,:,None]>th[None,:,:]).mean(0)
    for j,m in enumerate(M):
        r=bracket(burden[j]);req(r is not None,'20% burden unsupported '+m);lo,hi,w=r
        matches.append(dict(method=m,lower_q=Q[lo] if lo>=0 else np.nan,upper_q=Q[hi] if hi>=0 else np.nan,lower_threshold=th[j,lo] if lo>=0 else np.inf,upper_threshold=th[j,hi] if hi>=0 else np.inf,lower_burden=burden[j,lo] if lo>=0 else 0,upper_burden=burden[j,hi] if hi>=0 else 0,upper_weight=w,matched_burden=.20))
    save(matches,out/'E02_matched_burden_brackets.csv');save([dict(method=m,q=q,threshold=t,actual_burden=b) for m,tt,bb in zip(M,th,burden) for q,t,b in zip(Q,tt,bb)],out/'E02_background_curve.csv')
    for ti,(exp,d) in enumerate(z.groupby('experiment',sort=True)):
        ident=d[['case_uid','unit']].drop_duplicates().sort_values('case_uid');req(ident.case_uid.is_unique,'case unit ambiguity');ids=ident.case_uid.to_numpy();w=blocks(ids,ident.unit.to_numpy(),a.bootstrap,SEED+ti);np.save(out/f'E02_{exp}_weights.npy',w);save(ident,out/f'E02_{exp}_block_index.csv')
        for (shape,fraction,dose),g in d.groupby(['shape','fraction','delta'],sort=True):
            g=g.sort_values(['case_uid','slot']).reset_index(drop=True);req(np.array_equal(g.case_uid.to_numpy(),np.repeat(ids,3)),'frozen three-slot block mismatch');n=len(g);pre=g[['pre_'+m for m in M]].to_numpy(float);post=g[M].to_numpy(float);pv=np.isfinite(pre);sv=np.isfinite(post);common=pv.all(1)&sv.all(1)
            for j,m in enumerate(M):
                # Original F02 planned denominator is individual-validity; S03 uses all-six validity.
                post_orig=sv[:,j] if exp=='F02_uniform' else sv.all(1)
                po=((post[:,j]>th[j,20])&post_orig).mean()
                if exp=='S03_partial':
                    r=oldop[(oldop.track=='new_joint_clip')&(oldop.unit=='ALL')&(oldop['shape']==shape)&(oldop.fraction==fraction)&(oldop.delta==dose)&(oldop.method==m)&(oldop.target==.2)]
                    req(len(r)==1 and equal([po,burden[j,20],th[j,20]],r[['event_time','actual_burden','threshold']].iloc[0]),'S03 operating point mismatch '+m)
                for scope,valid in [('common_six',common),('method_pair',pv[:,j]&sv[:,j])]:
                    meta=dict(experiment=exp,shape=shape,fraction=fraction,delta=dose,method=m,validity=scope,cases=len(ids),planned=n,paired_valid=int(valid.sum()),pre_invalid=int((~pv[:,j]).sum()),post_invalid=int((~sv[:,j]).sum()),valid_to_invalid=int((pv[:,j]&~sv[:,j]).sum()),invalid_to_valid=int((~pv[:,j]&sv[:,j]).sum()),both_invalid=int((~pv[:,j]&~sv[:,j]).sum()),all_six_pre_valid=int(pv.all(1).sum()),all_six_post_valid=int(sv.all(1).sum()),all_six_valid_to_invalid=int((pv.all(1)&~sv.all(1)).sum()),all_six_invalid_to_valid=int((~pv.all(1)&sv.all(1)).sum()),all_six_both_invalid=int((~pv.all(1)&~sv.all(1)).sum()))
                    if scope=='common_six':
                        q=g[K+['unit','slot']].copy();q=q.assign(**{k:v for k,v in meta.items() if k not in ('cases','planned','paired_valid')},pre_score=pre[:,j],post_score=post[:,j],pre_valid=pv[:,j],post_valid=sv[:,j],common_pair=valid);q['pre_alarm']=np.where(valid,(pre[:,j]>th[j,20]).astype(int),np.nan);q['post_alarm']=np.where(valid,(post[:,j]>th[j,20]).astype(int),np.nan);detail.append(q)
                    fixed=counts(pre[:,j],post[:,j],valid,th[j,20]);lo,hi,alpha=bracket(burden[j]);
                    def at(i):return counts(pre[:,j],post[:,j],valid,th[j,i] if i>=0 else np.inf)
                    def planned_at(i):return float(((post[:,j]> (th[j,i] if i>=0 else np.inf))&post_orig).mean())
                    for mode,c,actual,planned_post in [('fixed_cal20',fixed,burden[j,20],po),('matched_actual20',(1-alpha)*at(lo)+alpha*at(hi),.20,(1-alpha)*planned_at(lo)+alpha*planned_at(hi))]:
                        p=c.sum(0);req(abs(p.sum()-valid.sum())<1e-9,'transition count mismatch');v=metrics(p);req(not valid.any() or abs(v[1]-v[0]-v[4])<1e-12,'net gain identity');r=dict(**meta,operating_mode=mode,actual_burden=actual,original_planned_post_rate=planned_post,threshold=th[j,20] if mode=='fixed_cal20' else np.nan,**dict(zip(['N00','N01','N10','N11'],p)),**dict(zip(NAMES,v)));summary.append(r)
                        # Conditional on frozen thresholds / observed bracket; no background recalibration.
                        if scope=='common_six' and mode=='fixed_cal20':
                            draws=metrics(w.astype(float)@c.reshape(len(ids),3,4).sum(1));
                            for k,name in enumerate(NAMES):
                                v0=draws[:,k];ok=np.isfinite(v0);low,high=np.quantile(v0,[.025,.975]) if ok.all() else (np.nan,np.nan);ci.append(dict(**{k:r[k] for k in ('experiment','shape','fraction','delta','method','validity','operating_mode')},metric=name,estimate=v[k],ci_low=low,ci_high=high,valid_replicates=int(ok.sum()),replicates=a.bootstrap))
        print('TRANSITIONS_COMPLETE',exp,flush=True)
    save(summary,out/'E02_transition_summary.csv');save(ci,out/'E02_case_bootstrap_ci.csv');save(pd.concat(detail,ignore_index=True),out/'E02_slot_transitions.csv.gz')
    # Aggregate counts/rates only across equal-weight conditions; not independent trials.
    s=pd.DataFrame(summary);cols=['experiment','method','validity','operating_mode'];agg=[]
    for key,g in s.groupby(cols):
        for label,h in [('all_unique_conditions',g),('middle_40_60',g[g.fraction.isin([.4,.6])]),('full_100',g[g.fraction==1])]:
            if h.empty:continue
            agg.append(dict(zip(cols,key),condition_set=label,conditions=len(h),**{m:float(h[m].mean()) if h[m].notna().all() else np.nan for m in NAMES}))
    save(agg,out/'E02_condition_mean.csv')

def work(a):
    out=a.out;run=a.run_dir;man=read(run/'S03/input_sha256.csv');resolve(a,man)
    for f,h in FP.items():check(a.f02/f,h)
    for f,h in PINS.items():check(run/f,h)
    gate(json.loads((run/'S03/status.json').read_text())['status']=='S03_COMPLETE','original S03 complete')
    z=read(run/'S03/partial_event_scores.csv.gz');cl=read(run/'S03/clipping.csv');op=read(run/'S03/operating_points.csv',PINS['S03/operating_points.csv']);s2=read(run/'S02/scale_rows.csv.gz',PINS['S02/scale_rows.csv.gz'])
    for df,fn,keys in [(z,'events.csv.gz',['case_uid','shape','fraction','delta','slot']),(cl,'clips.csv.gz',['case_uid','shape','fraction','delta'])]:
        raw=pd.concat([read(run/'S03'/u/fn) for u in U],ignore_index=True);pd.testing.assert_frame_equal(df.sort_values(keys).reset_index(drop=True),raw[df.columns].sort_values(keys).reset_index(drop=True),check_exact=True)
    gate(len(z)==13824 and z.case_uid.nunique()==192 and not z.duplicated(['case_uid','shape','fraction','delta','slot']).any() and len(cl)==4608 and not cl.duplicated(['case_uid','shape','fraction','delta']).any(),'S03 archive cardinality and unique keys')
    gate(np.array_equal(z.common_valid,np.isfinite(z[M]).all(1)) and z.groupby(['case_uid','slot']).raw_index.nunique().eq(1).all(),'S03 common validity/time identity')
    gate(np.array_equal(cl.clip_gate_fail,((cl.clip_ratio>.05+1e-12)|(cl.max_time_clip_ratio>.10+1e-12)).astype(int)),'S03 clipping rule')
    orig=set(z.loc[z.original_common_five,'case_uid']);joint=orig-set(cl.loc[cl.clip_gate_fail==1,'case_uid']);gate((len(orig),len(joint))==(113,107),'original 113/107 membership')
    f=read(a.f02/'six_method_event_scores.csv.gz',FP['six_method_event_scores.csv.gz']);f=f[(f.cohort=='HOLD')&(f.case_type=='core_level_shift')].copy();gate(len(f)==192*3*5 and not f.duplicated(K+['delta']).any(),'F02 full event archive')
    ends=[z[(z['shape']==s)&(z.fraction==1)].sort_values(['case_uid','slot','delta']).reset_index(drop=True) for s in ('compact','dispersed')];gate(ends[0].mask_sha256.equals(ends[1].mask_sha256) and equal(ends[0][M],ends[1][M],0),'full coverage duplicates identical')
    ep=ends[0].merge(f,on=K+['delta','slot'],suffixes=('_s','_f'),validate='one_to_one');gate(len(ep)==1152 and all(equal(ep[m+'_s'],ep[m+'_f'],0) for m in M),'F02/S03 full coverage exact scores')
    win=read(a.stagec/'chronological_windows.csv','7de2a646c0ccb5b5e0ac1da7c055bac3130bed4b6370d3d0214c1730559028d4').set_index('case_uid');oc=read(a.stagec/'new_clipping.csv','8f15e6ff8d74d3ed2b8e3168ace42721e2da9b49b5f414d2ab09fe3acad875a7');gate(orig==set(f.case_uid)-set(oc.loc[oc.clip_gate_fail==1,'case_uid']),'F02 original common-five clipping membership')
    grid=read(a.f02/'threshold_grid.csv',FP['threshold_grid.csv']);th=np.array([grid[grid.method==m].sort_values('q').threshold.to_numpy(float) for m in M]);gate(th.shape==(6,101) and np.isfinite(th).all() and (np.diff(th,axis=1)<=0).all() and all(equal(grid[grid.method==m].sort_values('q').q,Q) for m in M),'frozen threshold grid')
    # Original adapter reconstructs historical model state deterministically for IF, as in S03.
    req(a.src.is_dir(),'missing historical helper directory');sys.path.insert(0,str(a.src));check(a.src/'f02_adapter.py');import f02_adapter as ad
    ctx=ad.setup(a,True);bg=ctx.ho.copy();gate(len(bg)==7219 and bg.case_uid.nunique()==192 and np.isfinite(bg[M]).all().all() and not bg.duplicated(K).any(),'frozen HOLD background support');gate(equal(ctx.th,th,0),'adapter frozen threshold replay')
    fc=read(a.f02/'six_method_clean_scores.csv.gz',FP['six_method_clean_scores.csv.gz']);checkbg=bg.merge(fc[K+M],on=K,suffixes=('_a','_f'),validate='one_to_one');gate(len(checkbg)==7219 and all(equal(checkbg[m+'_a'],checkbg[m+'_f'],0) for m in M),'frozen background score replay');gate(set(bg.case_uid).isdisjoint(f.case_uid),'background/positive disjoint')
    pre=[];seen=set();clean_seen=set();bc=bg.set_index(K);expected=f[K+['slot','unit']].drop_duplicates();req(len(expected)==576,'event identities');
    for u in U:
        for c in ctx.cases(u,lambda uid,r:r.cohort=='HOLD' and r.case_type in ('core_level_shift','clean_control')):
            s,curve=c.score_noif(c.x)
            if c.r.case_type=='clean_control':
                if c.uid not in set(bg.case_uid):continue
                ix=np.arange(c.n);s[:,3]=c.batch_if([curve],ix)[0];keys=bg.loc[bg.case_uid==c.uid,'raw_index'].to_numpy(int);req(equal(s[keys],bc.loc[[(c.uid,int(k)) for k in keys],M].to_numpy(float),0),'clean six-method score replay '+c.uid);clean_seen.add(c.uid);continue
            nw=np.array([int(k) for k in str(win.loc[c.uid,'new_indices']).split('|')]);req(len(nw)==3 and c.uid not in seen,'event window or duplicate');seen.add(c.uid);s[:,3]=c.batch_if([curve],nw)[0]
            for slot,k in enumerate(nw):pre.append(dict(case_uid=c.uid,raw_index=int(k),slot=slot,unit=u,**{'pre_'+m:s[k,j] for j,m in enumerate(M)}))
        print('PRE_SCORES_UNIT',u,flush=True)
    pre=pd.DataFrame(pre);gate(len(seen)==192 and len(clean_seen)==192 and len(pre)==576,'pre scores and all HOLD clean cases replayed');pp=pre.merge(expected,on=K+['slot','unit'],validate='one_to_one');gate(len(pp)==576,'pre event identity replay')
    b=s2[(s2.cohort=='HOLD')&(s2.case_type=='core_before_injection')&(s2.delta==0)];p=pre.merge(b[K+['BA','CS']],on=K,validate='one_to_one');gate(len(p)==576 and equal(p['pre_BA-PRPAD'],p.BA,0) and equal(p['pre_BA-PRPAD-CS'],p.CS,0),'pre BA/CS exact S02 replay')
    save(pre,out/'E02_pre_scores.csv.gz');save(bg[K+['unit']+M],out/'E02_background_scores.csv.gz')
    if hasattr(ctx,'inputs'):save([dict(path=k,sha256=v) for k,v in ctx.inputs.items()],out/'E02_adapter_inputs.csv')
    f=f[f.case_uid.isin(orig)].assign(experiment='F02_uniform',shape='full',fraction=1.);z=z[z.case_uid.isin(joint)&z.fraction.isin([.4,.6,1.])&~((z.fraction==1)&(z['shape']=='dispersed'))].assign(experiment='S03_partial');gate(len(f)==113*3*5 and len(z)==107*3*10 and set(f.delta.unique())=={.05,.10,.15,.20,.25} and set(map(tuple,z[['shape','fraction','delta']].drop_duplicates().to_numpy()))=={(s,c,d) for s in ('compact','dispersed') for c in (.4,.6,1.) for d in (.15,.25) if not (s=='dispersed' and c==1.)},'final condition support')
    g=pd.concat([f,z],ignore_index=True).merge(pre,on=K+['slot','unit'],validate='many_to_one');gate(len(g)==4905,'merged planned rows');
    # Exact F02 fixed-target planned post rate replay when original operating table is available (archived input SHA logged).
    fp=read(a.f02/'calibrated_operating_points.csv');fr=fp[(fp.cohort=='HOLD')&(fp.track=='new_common_five')&(fp.unit=='ALL')&(fp.calibration_target==.2)]
    for dose,h in f.groupby('delta'):
        for j,m in enumerate(M):
            rr=fr[(fr.delta==dose)&(fr.method==m)];req(len(rr)==1 and equal([(h[m]>th[j,20]).mean(),(bg[m]>th[j,20]).mean(),th[j,20]],rr[['detection','actual_burden','threshold']].iloc[0]),'F02 fixed target replay '+m)
    gate(True,'F02 original fixed-target planned detection replay');analyze(a,out,g,bg,th,op)
    (out/'status.json').write_text(json.dumps(dict(status='E02_FULL6_COMPLETE',F02_cases=113,S03_cases=107,background_slots=7219,bootstrap=a.bootstrap,limits=['Post-hoc analysis, not new independent confirmation.','IF original model deterministically rebuilt via historical adapter; no hyperparameter or threshold selection.','Primary common-six pre/post valid support; secondary method-specific paired support. Planned event rates replayed separately.','Matched actual 20% burden: linear interpolation of four transition counts on frozen grid, duplicate burden uses final threshold; fractional counts are descriptive, not real alerts or recalibration. No matched-burden CI.','Fixed-target percentile CIs are stratified parcel-case bootstrap conditional on fixed thresholds and references; no multiplicity adjustment; no independent-date assumption.','No new perturbation masks or injections.']),indent=2));print('E02_FULL6_COMPLETE',flush=True)

def selftest():
    x=np.array([0,0,2,2,np.nan]);y=np.array([0,2,0,2,2]);v=np.isfinite(x)&np.isfinite(y);c=counts(x,y,v,1).sum(0);req(np.array_equal(c,[1,1,1,1]),'four states');req(equal(metrics(c),[.5,.5,.25,.25,0,.5,.5,.5,.5]),'metrics');req(bracket(np.array([.1,.1,.3]))==(1,2,.5000000000000001) or equal(bracket(np.array([.1,.1,.3])),[1,2,.5]),'duplicate burden');req(bracket(np.array([.1,.15])) is None,'no extrapolation');w=blocks(np.arange(12),np.repeat(U,2),20,1);req((w.reshape(20,6,2).sum(2)==2).all(),'stratified blocks');print('SELFTEST_PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--selftest',action='store_true');p.add_argument('--base',type=Path,default=BASE);p.add_argument('--run-dir',type=Path,default=RUN);p.add_argument('--src',type=Path,default=BASE/'tools/PAPER1_FINAL_SUPPLEMENT_V1');p.add_argument('--out',type=Path);p.add_argument('--bootstrap',type=int,default=10000);p.add_argument('--workers',type=int,default=1)
    for k in STATUS:p.add_argument('--'+k,type=Path)
    a=p.parse_args()
    if a.selftest:selftest();sys.exit(0)
    req(a.out is not None and a.bootstrap==10000,'fresh --out and 10000 bootstrap required');a.out=a.out.resolve();a.run_dir=a.run_dir.resolve();req(a.out!=a.run_dir and a.run_dir not in a.out.parents,'output in frozen run');a.out.mkdir(parents=True,exist_ok=False)
    try:work(a)
    except Exception:
        (a.out/'FAILED.txt').write_text(traceback.format_exc());raise
    finally:
        save(AUD,a.out/'audit_checks.csv');save([dict(path=k,sha256=v) for k,v in USED.items()],a.out/'input_sha256.csv')
