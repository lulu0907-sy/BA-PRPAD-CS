#!/usr/bin/env python3
"""Recover STEP06 summaries from successfully completed unit files. No model or scenario execution."""
import argparse, json, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

UNITS=['2019_TCF','2019_TCG','2019_TDG','2020_TCF','2020_TCG','2020_TDG']
EXPECTED_ROWS=[5392,3566,2480,3902,3134,2859]
EXPECTED_VALID=[5256,3490,2439,3850,2809,2849]
EXPECTED_ROB_VALID=[103020,68476,47982,75445,55147,55838]
DOSES=[0.,.15,.25]
TRACKS=['all_cases_descriptive','per_dose_clip_gate','common_5deltas_clip_gate']

def require(x,msg):
    if not x: raise RuntimeError(msg)

def check_bool(df, cols):
    for c in cols:
        require(df[c].dtype == bool, 'expected boolean CSV column: '+c)

def source_digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def clean_and_thresholds(at, cl, methods, saved, known):
    ct=at.loc[(at['dose']==0)&(at['case_type']=='clean_control')&at['valid'], ['unit','case_uid','t_index']+['clean_'+m for m in methods]].copy()
    ct=ct.rename(columns={'clean_'+m:m for m in methods});split=cl[['case_uid','split']].drop_duplicates()
    require(len(split)==192 and split.case_uid.is_unique,'background split')
    ct=ct.merge(split,on='case_uid',how='left',validate='many_to_one')
    require(len(ct)==5947 and ct.case_uid.nunique()==192 and not ct.duplicated(['case_uid','t_index']).any(),'background reconstruction count')
    require(ct.groupby('split').size().to_dict()=={'calibration':3137,'heldout_clean':2810},'background row split')
    require(np.isfinite(ct[methods]).all().all(),'nonfinite background score')
    err=0.
    for m in methods[:2]:
        z=cl.loc[cl['method']==m,['case_uid','time_index','split','score']].rename(columns={'time_index':'t_index'})
        j=ct.merge(z,on=['case_uid','t_index','split'],how='outer',validate='one_to_one',indicator=True)
        require(len(j)==5947 and (j['_merge']=='both').all(),'cached background identity '+m)
        e=float(np.max(np.abs(j[m]-j['score'])));require(e<1e-12,'cached background score '+m);err=max(err,e)
    rows=[]
    for m in methods:
        cal=ct.loc[ct['split']=='calibration',m].to_numpy();bg=ct.loc[ct['split']=='heldout_clean',m].to_numpy()
        for q in [.15,.20,.25]:
            t=float(np.quantile(cal,1-q,method='higher'));rows.append(dict(method=m,target=q,threshold=t,calibration_burden=float(np.mean(cal>t)),heldout_burden=float(np.mean(bg>t))))
    ts=pd.DataFrame(rows)
    for old,n in [(saved,12),(known,6)]:
        j=ts.merge(old,on=['method','target'],validate='one_to_one',suffixes=('_new','_old'))
        require(len(j)==n and len(old)==n,'threshold coverage')
        for c in ['threshold','calibration_burden','heldout_burden']:
            require(np.allclose(j[c+'_new'],j[c+'_old'],atol=1e-12,rtol=0),'threshold replay '+c)
    return ct,ts,err

def pauc_rows(at, ct, methods, drops, common, Q, area):
    rows=[]
    for m in methods:
        cal=ct.loc[ct['split']=='calibration',m].to_numpy();bg=ct.loc[ct['split']=='heldout_clean',m].to_numpy();tt=np.quantile(cal,1-Q,method='higher');bur=(bg[:,None]>tt).mean(0)
        for d in DOSES:
            p=at.loc[(at['dose']==d)&at['gt']&at['valid']]
            require(len(p)==576,'original core event count '+str(d))
            for track in TRACKS:
                z=p.loc[~p['case_uid'].isin(common)] if track.startswith('common') else p.loc[~p['case_uid'].isin(drops[d])] if track.startswith('per') and d else p
                require(len(z)==(438 if track.startswith('common') else {0.:576,.15:573,.25:438}[d] if track.startswith('per') else 576),'clip track denominator')
                x=z['injected_'+m].to_numpy();require(np.isfinite(x).all(),'nonfinite positive score')
                y=(x[:,None]>tt).mean(0);rows.append(dict(method=m,dose=d,track=track,positive_times=len(z),normalized_pauc_0_30=float(area(bur,y))))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--code',type=Path,required=True);ap.add_argument('--run',type=Path,required=True);ap.add_argument('--step04',type=Path,required=True);ap.add_argument('--step05',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    sys.path.insert(0,str(a.code.resolve()));from dual06 import aggregate, METHODS, PIN;from stats06 import read, D, Q, area
    src=a.run/'B_formal';stat=a.run/'A_statistics';out=a.out
    require(src.is_dir() and stat.is_dir(),'missing completed input directories');require(not out.exists(),'output exists; use fresh path')
    require(json.loads((stat/'audit.json').read_text())['status']=='PASS','statistics gate')
    # Read the same frozen result manifests and split; no recomputation of bootstrap or pixel predictions.
    ev,cl,og,sp,clip,meta=read(a.step04,a.step05)
    pa=pd.read_csv(src/'preflight.csv');require(set(pa['unit'])==set(UNITS) and len(pa)==6,'preflight units')
    for c,n in [('time_rows',21333),('valid_rows',20693),('clean_matched',5947),('fixed_matched',2880),('original_matched',576),('boundary_checks_new',6720)]:require(pa[c].sum()==n,'preflight '+c)
    require(pa['max_abs'].max()<1e-12,'preflight replay error')
    print('SUMMARY_INPUT_PREFLIGHT_PASS',flush=True)
    rbparts=[];abparts=[];atparts=[];sdparts=[];audits=[]
    for u,n,nv,nrv in zip(UNITS,EXPECTED_ROWS,EXPECTED_VALID,EXPECTED_ROB_VALID):
        p=src/u;aud=json.loads((p/'unit_audit.json').read_text());require(aud==dict(unit=u,case_scenarios=2112,time_rows=n*22,valid_rows=nrv,original_valid=nv,left_response_replay='PASS'),'unit audit mismatch '+u)
        rb=pd.read_csv(p/'robust_case.csv');ab=pd.read_csv(p/'ablation_case.csv');at=pd.read_csv(p/'ablation_time.csv.gz');sd=pd.read_csv(p/'scale_diagnostics.csv');rt=pd.read_csv(p/'robust_time.csv.gz')
        for z in [rb,ab,at,sd,rt]:require(set(z['unit'])=={u} and z['case_uid'].nunique()==96,'unit identity '+u)
        require(len(rb)==2112*2*3 and len(ab)==96*3*4*3 and len(sd)==2112 and len(at)==n*3 and len(rt)==n*22,'unit counts '+u)
        for z,keys in [(rb,['case_uid','scenario','method','target']),(ab,['case_uid','dose','method','target']),(at,['case_uid','dose','t_index']),(sd,['case_uid','scenario']),(rt,['case_uid','scenario','t_index'])]:require(not z.duplicated(keys).any(),'duplicate keys '+u)
        require(set(rb['method'])==set(METHODS[:2]) and set(ab['method'])==set(METHODS) and set(at['dose'])==set(DOSES) and rt['scenario'].nunique()==22,'methods/scenarios '+u)
        require(set(rb['target'])==set(ab['target'])=={.15,.20,.25},'target grid '+u)
        check_bool(at,['valid','gt','injection_gt']);check_bool(rt,['valid','gt','injection_gt'])
        require(int(rt['valid'].sum())==nrv and at.groupby('dose')['valid'].sum().eq(nv).all(),'validity counts '+u)
        require((rt.groupby('case_uid')['scenario'].nunique()==22).all(),'scenario coverage '+u)
        require(rb['boundary_new_trigger_all_times'].sum()==0 and sd['n_nonfinite_intra'].sum()==0,'boundary or scale failure '+u)
        for m in ['BA','CS']:
            v=rt['valid'].to_numpy();x=rt['clean_'+m].to_numpy();y=rt['injected_'+m].to_numpy();require(np.array_equal(np.isfinite(x),v) and np.array_equal(np.isfinite(y),v),'robust score validity '+u)
            edge=(rt['case_type']=='boundary_only').to_numpy()&v;require(np.array_equal(x[edge],y[edge]),'boundary score changed '+u)
        for m in METHODS:
            for prefix in ['clean_','injected_']:require(np.array_equal(np.isfinite(at[prefix+m]),at['valid'].to_numpy()),'ablation score validity '+u)
        rbparts.append(rb);abparts.append(ab);atparts.append(at);sdparts.append(sd);audits.append(aud);print('SUMMARY_UNIT_CACHE_PASS',u,flush=True)
    rb=pd.concat(rbparts,ignore_index=True);ab=pd.concat(abparts,ignore_index=True);at=pd.concat(atparts,ignore_index=True);sd=pd.concat(sdparts,ignore_index=True)
    require(len(rb)==12672*2*3 and len(ab)==576*3*4*3 and len(sd)==12672 and len(at)==21333*3,'global counts')
    ct,ts,err=clean_and_thresholds(at,cl,METHODS,pd.read_csv(src/'thresholds.csv'),pd.read_csv(stat/'thresholds.csv'));print('SUMMARY_THRESHOLDS_REPLAY_PASS 12/12',flush=True)
    drops={d:set(clip.loc[(clip['delta']==d)&(clip['clip_gate_fail']==1),'case_uid']) for d in D};common=set().union(*drops.values());require(len(common)==113,'common clip count')
    # Rebuild exactly the original aggregation logic, in a new directory.
    r19=aggregate(rb,['scenario','method','target']);u19=aggregate(rb,['unit','scenario','method','target']);require(len(r19)==22*2*3 and len(u19)==6*22*2*3,'robust summaries')
    frames=[]
    for track in TRACKS:
        g=ab.copy();g=g.loc[~g['case_uid'].isin(common)] if track.startswith('common') else g.loc[~((g['dose']==.15)&g['case_uid'].isin(drops[.15]))&~((g['dose']==.25)&g['case_uid'].isin(drops[.25]))] if track.startswith('per') else g
        r=aggregate(g,['dose','method','target']);r['track']=track;frames.append(r)
    r18=pd.concat(frames,ignore_index=True);require(len(r18)==108,'ablation summary rows')
    p18=pauc_rows(at,ct,METHODS,drops,common,Q,area);require(len(p18)==36,'pAUC row count')
    s19=sd.groupby(['scenario','missing_rate','cloud_rate']).agg(case_count=('case_uid','size'),valid_times=('n_valid','sum'),single_core_times=('n_single_core','sum'),zero_intra_times=('n_intra_zero','sum'),nonfinite_intra_times=('n_nonfinite_intra','sum'),median_case_abs_drift=('intra_abs_median','median'),median_case_p95_abs_drift=('intra_abs_p95','median')).reset_index();require(len(s19)==22,'scale summary rows')
    out.mkdir(parents=True,exist_ok=False)
    for name,z in [('thresholds',ts),('stage19_summary',r19),('stage19_unit_summary',u19),('stage18_supplement_summary',r18),('stage18_pauc_descriptive',p18),('stage19_scale_summary',s19)]:z.to_csv(out/(name+'.csv'),index=False)
    manifest=[]
    for p in sorted(src.rglob('*')):
        if p.is_file():manifest.append(dict(rel=str(p.relative_to(a.run)),bytes=p.stat().st_size,sha256=source_digest(p)))
    (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'audit.json').write_text(json.dumps(dict(status='PASS',recovery='summary_only',source_formal_dir=str(src),case_index_sha256=PIN,original_invalid_times=640,new_core_checks=6720,stage19_case_scenarios=12672,stage19_time_rows=469326,units=audits,background_score_max_abs=err,thresholds_replayed=12,excluded_common=113,unsupported_pauc_rows=int(p18['normalized_pauc_0_30'].isna().sum()),table1_scope='Frozen spatial response diagnosis only; old Parcel/PPD remain historical, not CS.',limits=['Same previously observed 576 cases; not independent confirmation.','Unit compute gates inherited from original preflight and unit audit files; summary-only recovery does not rerun historical masks.','Stage19 original MAD only; synthetic occlusion not cloud radiometry.','Calibration frozen on unobscured controls; no scenario recalibration.','Source hashes recorded now, not pre-existing cryptographic seals.']),indent=2))
    print('STEP06_SUMMARY_FIX01_PASS',out,flush=True)

if __name__=='__main__':main()
