#!/usr/bin/env python3
"""Additional Level-1 replays. No detector inference or raw data processing."""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

def load(path,name):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def main(a):
    r=a.data.resolve(); repo=a.repo.resolve(); o=a.out.resolve();o.mkdir(parents=True,exist_ok=False)
    v=load(a.original,'level1_original');rd=v.rd;compare=v.compare;area=v.area;rates=v.rates;K=v.K;M=v.M
    f2=r/'PAPER1_TEMPORAL_FINAL_F02_FIX01_QNY8aO2c'; f3=r/'PAPER1_TEMPORAL_FINAL_F03_GnGgpZjP'; sup=r/'PAPER1_FINAL_SUPPLEMENT_V1/run_20261205_143649_13117';s2=sup/'S02';s3=sup/'S03';e1=r/'S03_EVIDENCE_V1/run_20261206_104818';e2=r/'E02_ALARM_TRANSITION_FULL6_V2/run_20261206_113249';e6=r/'E05_E06_SENSITIVITY_V1/E06_FIX01_20261206_113432'
    clean=rd(f2/'six_method_clean_scores.csv.gz');event=rd(f2/'six_method_event_scores.csv.gz');clip=rd(r/'PAPER1_TEMPORAL_STAGEC_FIX01_WT7Whkvw/new_clipping.csv');badall=set(clip.loc[clip.clip_gate_fail==1,'case_uid']);th=rd(f2/'threshold_grid.csv');tg={m:g.sort_values('q').threshold.to_numpy() for m,g in th.groupby('method')};mem=rd(e6/'E06_background_membership.csv');bg={s:clean.merge(mem[mem.split==s][K],on=K,validate='one_to_one') for s in ['CAL','DEV_BG']};bg['HOLD_BG']=clean.merge(rd(e1/'background_membership.csv')[K],on=K,validate='one_to_one')
    checks=[]
    def record(name,fn):
        try: q=fn();checks.extend(q if isinstance(q,list) else [q])
        except Exception as exc:checks.append(dict(check=name,status='FAIL',error=repr(exc)))
        print(checks[-1],flush=True);pd.DataFrame(checks).to_csv(o/'extended_audit.csv',index=False)
    def bad(track,d):return set() if track=='all_cases' else set(clip.loc[(clip.delta==d)&(clip.clip_gate_fail==1),'case_uid']) if track=='new_per_dose' else badall
    def f03():
        c=rd(f3/'ablation_clean_scores.csv.gz');ev=rd(f3/'ablation_event_scores.csv.gz');t=rd(f3/'threshold_grid.csv');cal=c.merge(bg['CAL'][K],on=K,validate='one_to_one');b=c.merge(bg['DEV_BG'][K],on=K,validate='one_to_one');ts={m:g.sort_values('q').threshold.to_numpy() for m,g in t.groupby('method')}
        for m,g in t.groupby('method'):
            g=g.sort_values('q');assert np.array_equal(np.quantile(cal[m],1-g.q.to_numpy(),method='higher'),ts[m])
        old=rd(f3/'ablation_pauc.csv');keys=['track','delta','method'];rows=[]
        for x in old.itertuples():
            g=ev[(ev.delta==x.delta)&(ev.case_type=='core_level_shift')&~ev.case_uid.isin(bad(x.track,x.delta))];tt=ts[x.method];rows.append(dict(track=x.track,delta=x.delta,method=x.method,pauc=area(rates(b[x.method],tt),rates(g[x.method],tt)),cases=g.case_uid.nunique(),planned=len(g),finite=int(np.isfinite(g[x.method]).sum())))
        q=[compare(old,pd.DataFrame(rows),keys,'F03 ablation calibration and pAUC')];old=rd(f3/'ablation_operating_points.csv');rows=[]
        for x in old.itertuples():
            z=ev[(ev.delta==x.delta)&~ev.case_uid.isin(bad(x.track,x.delta))];g=z[z.case_type=='core_level_shift'];ed=z[z.case_type=='boundary_only'];t0=ts[x.method][round(100*x.target)];rows.append(dict(track=x.track,delta=x.delta,method=x.method,target=x.target,actual_burden=(b[x.method]>t0).mean(),event_time_end_to_end=(g[x.method]>t0).mean(),boundary_new_trigger=int(((ed['clean_'+x.method]<=t0)&(ed[x.method]>t0)).sum())))
        q.append(compare(old,pd.DataFrame(rows),keys+['target'],'F03 ablation operating points'))
        p=rd(f3/'scale_diagnostics.csv.gz');z=p.groupby('scenario').agg(cases=('case_uid','size'),valid_times=('valid_times','sum'),single_core_times=('single_core_times','sum'),zero_intra_times=('zero_intra_times','sum'),median_abs_drift=('intra_abs_median','median'),median_p95_drift=('intra_abs_p95','median')).reset_index();q.append(compare(rd(f3/'scale_summary.csv'),z,['scenario'],'F03 scale summary'));return q
    record('F03',f03)
    def s02():
        z=rd(s2/'scale_rows.csv.gz');hk=K;pre=z[z.case_type=='core_before_injection'][K+['rho','lambda_']].rename(columns={'rho':'pre_rho','lambda_':'pre_lambda'});ev=z[z.delta>0].merge(pre,on=K,validate='many_to_one');ev['lambda_change']=ev.lambda_-ev.pre_lambda
        b=pd.concat([z[z.case_type=='clean_control'].merge(g[K],on=K,validate='one_to_one').assign(split=n) for n,g in bg.items()]);edges=np.quantile(b[b.split=='CAL'].rho,[.25,.5,.75]);assert np.allclose(edges,rd(s2/'calibration_rho_cutpoints.csv').quartile_cut,atol=1e-12,rtol=0)
        quart=lambda x:np.where(np.isfinite(x),np.searchsorted(edges,x,side='right')+1,0)
        b['quartile']=quart(b.rho);ev['quartile']=quart(ev.pre_rho);ev=ev.merge(event[K+['delta','common_valid']],on=K+['delta'],validate='one_to_one');old=rd(s2/'heterogeneity_strata_pauc.csv');keys=['cohort','unit','delta','quartile'];rows=[]
        for x in old.itertuples():
            bb=b[(b.split==('DEV_BG' if x.cohort=='DEV' else 'HOLD_BG'))&(b.quartile==x.quartile)];vv=ev[(ev.cohort==x.cohort)&(ev.delta==x.delta)&~ev.case_uid.isin(badall)&(ev.quartile==x.quartile)];bb=bb if x.unit=='ALL' else bb[bb.unit==x.unit];vv=vv if x.unit=='ALL' else vv[vv.unit==x.unit];p=[area(rates(bb[m],tg[n]),rates(vv[m],tg[n],vv.common_valid)) for m,n in [('BA','BA-PRPAD'),('CS','BA-PRPAD-CS')]];rows.append(dict(**{k:getattr(x,k) for k in keys},event_slots=len(vv),background_slots=len(bb),event_cases=vv.case_uid.nunique(),background_cases=bb.case_uid.nunique(),BA_pauc=p[0],CS_pauc=p[1],gain=p[1]-p[0]))
        return compare(old,pd.DataFrame(rows),keys,'S02 calibration strata and pAUC')
    record('S02',s02)
    def e02():
        # Original analysis implementation replayed from independently joined archived pre/post scores.
        m=load(repo/'tools/E02_ALARM_TRANSITION_FULL6_V2.py','e02_original');pre=rd(e2/'E02_pre_scores.csv.gz');sm=rd(e1/'case_membership.csv');orig=set(sm.loc[sm.original_common_five,'case_uid']);joint=set(sm.loc[sm.new_joint_clip,'case_uid']);f=event[(event.cohort=='HOLD')&(event.case_type=='core_level_shift')&event.case_uid.isin(orig)].assign(experiment='F02_uniform',shape='full',fraction=1.);z=rd(s3/'partial_event_scores.csv.gz');z=z[z.case_uid.isin(joint)&z.fraction.isin([.4,.6,1.])&~((z.fraction==1)&(z['shape']=='dispersed'))].assign(experiment='S03_partial');print('E02 join',len(f),len(z),flush=True)
        # Slot identity from saved pre-score table, without relying on prior alarm states.
        g=pd.concat([f,z],ignore_index=True);g=g.drop(columns=['slot'],errors='ignore').merge(pre,on=K+['unit'],validate='many_to_one');assert len(g)==4905
        d=o/'E02_replayed';d.mkdir();m.analyze(argparse.Namespace(bootstrap=10000),d,g,bg['HOLD_BG'],np.array([tg[n] for n in M]),rd(s3/'operating_points.csv'))
        keys=['experiment','shape','fraction','delta','method','validity','operating_mode'];q=[]
        for name,k in [('transition_summary',keys),('case_bootstrap_ci',keys+['metric']),('condition_mean',['experiment','method','validity','operating_mode','condition_set']),('background_curve',['method','q']),('matched_burden_brackets',['method'])]:
            old=rd(e2/f'E02_{name}.csv');new=rd(d/f'E02_{name}.csv');q.append(compare(old,new,k,'E02 '+name))
        for exp in ['F02_uniform','S03_partial']:assert np.array_equal(np.load(e2/f'E02_{exp}_weights.npy'),np.load(d/f'E02_{exp}_weights.npy')),exp
        return q
    record('E02',e02)
    status='EXTENDED_SELECTED_LEVEL1_CHECKS_PASS' if all(x['status']=='PASS' for x in checks) else 'REVIEW_REQUIRED';(o/'status.json').write_text(json.dumps(dict(status=status,checks=checks,limits=['F03 selected ablation and scale summaries only, not robustness scenario re-aggregation','S02 strata pAUC only; no raw MAD recalculation','E02 original statistic routine replay, not independent detector scoring','E03/E04/DATA_QC and full figure generation not checked'],environment=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__)),indent=2));print(status);return int(status=='REVIEW_REQUIRED')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--original',type=Path,default=Path(__file__).with_name('verify_ba_prpad_level1.py'));sys.exit(main(p.parse_args()))
