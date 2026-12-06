#!/usr/bin/env python3
"""STEP03-B frozen-reference P1 five-method fixed ΔNDVI evaluation.
Historical source and predictions are read-only; no fit uses injected data.
Requires numpy, pandas, scikit-learn and the original project package for IForest.
Fails on identity / original prediction replay mismatches. Writes outputs only after checks.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,sys,warnings
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np

METHODS=('BA-PRPAD','MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime')
PROJECT_REL='baidu_download/BA_PRPAD_repro_final_v1'
STAGE15='output_npy_v1/12_semisynthetic_benchmark_v1/generated_cases_v1'
STAGE16='output_npy_v1/16_full_benchmark_results_v1/full_benchmark_five_methods'
SOURCE_PINS={'stage6_additional_baselines.py':'abd2e3a443ad7b958aa97ed3f0926f8191ba7b84acb596e14cb92bfe0ffebde9',
             'config.py':'cee80f17f9597e19f3e296474a6cc01a34f05e49a4b88252e96ac4220a2bc4aa',
             'npy_table_io.py':'803be7be836da6e602c09e48d53dd61254e43cdd65d8d20396da69ebed921d7e'}

def fail(msg):raise RuntimeError('STEP03_P1_STOP: '+str(msg))
def req(v,msg):
    if not v:fail(msg)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def readcsv(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def read_frozen_case_index(project):
    # Stage16c CASE_INDEX_PATH is the structured NPY, not its CSV export.
    root=project/STAGE15
    index=root/'full_generated_case_index.npy'
    csv_path=root/'full_generated_case_index.csv'
    req(index.is_file() and csv_path.is_file(),'missing frozen NPY/CSV index')
    digest=sha(index)
    csv_digest=sha(csv_path)
    units=[f'{y}_{r}' for y in ('2019','2020') for r in ('TCF','TCG','TDG')]
    for unit in units:
        path=project/STAGE16/'four_baselines'/'unit_runs'/unit/'unit_run_manifest.json'
        req(path.is_file(),'missing historical unit manifest '+str(path))
        m=json.loads(path.read_text(encoding='utf-8-sig'))
        req(m['status']=='passed' and m['unit']==unit and int(m['benchmark_case_count'])==96,'historical unit manifest not passed '+unit)
        expected=m['case_index_sha256']
        print('CASE_INDEX_NPY_PIN',unit,'EXPECTED='+str(expected),'ACTUAL='+digest,'MATCH='+str(expected==digest),flush=True)
        req(expected==digest,'historical NPY case index hash differs '+unit+' expected='+str(expected)+' actual='+digest)
    arr=np.load(index,allow_pickle=False,mmap_mode='r')
    fields=('case_uid','parcel_uid','year','region','file','parcel_id','crop_label','case_type','pilot_case_type','time_count','clean_case_sha256','injected_case_sha256','reference_sha256')
    req(arr.ndim==1 and len(arr)==576 and arr.dtype.names is not None,'invalid structured historical NPY case index')
    req(set(fields).issubset(arr.dtype.names),'missing NPY fields '+str(set(fields)-set(arr.dtype.names)))
    orig=[{key:str(row[key]) for key in fields} for row in arr]
    exported=readcsv(csv_path)
    old={r['case_uid']:r for r in exported}
    req(len(exported)==len(old)==576 and len({r['case_uid'] for r in orig})==576,'duplicate/missing case index rows')
    req(set(old)=={r['case_uid'] for r in orig},'CSV/NPY UID sets differ')
    from decimal import Decimal
    numeric={'year','parcel_id','crop_label','time_count'}
    for row in orig:
        c=old[row['case_uid']]
        for key in fields:
            req(key in c,'missing CSV field '+key)
            if key in numeric:
                same=Decimal(row[key])==Decimal(c[key])
            else:
                same=row[key]==c[key]
            req(same,'NPY/CSV case identity differs '+row['case_uid']+' field='+key)
        row['year']=str(int(Decimal(row['year'])))
    print('CASE_INDEX_PIN_PASS 6/6 NPY_SHA256='+digest+' CSV_SHA256='+csv_digest,flush=True)
    print('CASE_INDEX_NPY_CSV_IDENTITY_PASS 576/576 selected_fields='+str(len(fields)),flush=True)
    return index,orig

def writecsv(p,rows,columns=None):
    req(len(rows)>0,'refuse to save empty csv '+str(p))
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=(columns or list(rows[0])),extrasaction='ignore');w.writeheader();w.writerows(rows)
def sval(a,key):return str(np.asarray(a[key]).item())
def unit_of(row):return f"{row['year']}_{row['region']}"
def tok(uid):return hashlib.sha256(uid.encode()).hexdigest()[:24]
def orig_mask_path(root,method,unit,uid):
    if method=='BA-PRPAD':return root/'ba_prpad_k2p0_tau0p4_bw1p5'/'prediction_masks'/unit/f'ba_prpad_{tok(uid)}.npz'
    token=hashlib.sha256(f'{method}|{uid}'.encode()).hexdigest()[:24]
    return root/'four_baselines'/'prediction_masks'/unit/f'{method.lower()}_{token}.npz'
def aggregate(ndvi,mask,mode):
    subset=np.asarray(ndvi,float)[np.asarray(mask,bool),:]
    req(subset.shape[0]>0,'no core pixels')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        if mode=='mean':return np.nanmean(subset,axis=0)
        if mode=='median':return np.nanmedian(subset,axis=0)
    fail('unsupported frozen aggregation mode '+mode)
def get_agg_mode(a):
    m=sval(a,'aggregate_mode')
    bits=dict(x.split('=',1) for x in m.split(';') if '=' in x)
    req(bits.get('center') in ('mean','median'),f'unknown center aggregate mode {m}')
    return bits['center']
def validate_score(score,pred,valid,old,prefix,method,uid):
    oscore=np.asarray(old[f'{prefix}_parcel_score'],float)
    opred=np.asarray(old[f'{prefix}_parcel_prediction'],bool)
    ovalid=np.asarray(old[f'{prefix}_parcel_prediction_valid'],bool)
    req(score.shape==oscore.shape==pred.shape==opred.shape==valid.shape,f'shape mismatch {method} {uid}')
    req(np.array_equal(valid,ovalid),f'valid mismatch {method} {uid} {prefix}')
    req(np.array_equal(pred,opred),f'original decision mismatch {method} {uid} {prefix}')
    req(np.array_equal(np.isfinite(score),np.isfinite(oscore)),f'score finite mismatch {method} {uid} {prefix}')
    if np.isfinite(oscore).any():
        req(np.allclose(score[np.isfinite(oscore)],oscore[np.isfinite(oscore)],atol=5e-4,rtol=2e-3),
            f'original score replay mismatch {method} {uid} {prefix}')
def ref_method(ndvi,center,old,method):
    if method in ('MeanSTD','MedianMAD'):mode='mean'
    elif method=='ParcelMeanSTD':mode=get_agg_mode(old)
    else:fail('wrong reference method '+method)
    curve=aggregate(ndvi,center,mode)
    loc=np.asarray(old['reference_location'],float)
    scale=np.asarray(old['reference_scale'],float)
    valid=np.isfinite(curve)&np.isfinite(loc)&np.isfinite(scale)&(scale>0)
    req(loc.shape==scale.shape==curve.shape,'reference shape invalid')
    score=np.full(curve.shape,np.nan,float)
    np.divide(np.abs(curve-loc),scale,out=score,where=valid)
    return score,valid&(score>2),valid

def ba_prediction(ndvi,center,orig):
    m=np.asarray(orig['reference_median'],float)
    s=np.asarray(orig['reference_sigma_raw'],float)
    n=np.asarray(orig['reference_valid_count'],int)
    req(m.shape==s.shape==n.shape==(ndvi.shape[1],),'BA reference dimensions invalid')
    v=np.isfinite(m)&np.isfinite(s)&(s>0)&(n>=10)
    observed=np.isfinite(ndvi)&v[None,:]
    hit=observed&(np.abs(ndvi-m[None,:])>2*s[None,:])
    denom=observed[center].sum(axis=0);count=hit[center].sum(axis=0)
    return (denom>0)&(count/np.maximum(denom,1)>=.4),denom>0

def iforest_pred(ndvi,center,old,models,crop_id):
    mode=get_agg_mode(old)
    curve=aggregate(ndvi,center,mode)
    times=np.asarray(old['time_columns']).astype(str)
    req(curve.shape==times.shape,'time count mismatch iforest')
    score=np.full(len(times),np.nan,float);pred=np.zeros(len(times),bool);valid=np.zeros(len(times),bool)
    for j,t in enumerate(times):
        model=models.get((crop_id,t))
        if model is None or not np.isfinite(curve[j]):continue
        sample=np.array([[float(curve[j])]],float)
        score[j]=float(-model.score_samples(sample)[0]);pred[j]=bool(model.predict(sample)[0]==-1);valid[j]=True
    return score,pred,valid

def resolve_frozen_table(unit_root,historical,expected):
    # Historical Windows paths are data, not usable Linux paths. Restrict lookup
    # to the actual year-region unit and demand original byte identity.
    req(isinstance(expected,str) and len(expected)==64,'missing historical SHA256 '+str(historical))
    parts=str(historical).replace(chr(92),'/').split('/')
    name=parts[-1]
    req(name not in ('','.','..'),'invalid historical basename')
    candidates=sorted(p for p in unit_root.rglob(name) if p.is_file())
    req(bool(candidates),'no local candidate '+str(historical))
    matched=[p for p in candidates if sha(p)==expected.lower()]
    req(bool(matched),'NO_HISTORICAL_HASH_MATCH '+str(historical)+' expected='+expected+' candidates='+str([str(p) for p in candidates]))
    # Identical copies are interchangeable; prefer the historical relative path.
    if unit_root.name in parts:
        suffix=parts[parts.index(unit_root.name)+1:]
        if suffix and all(s not in ('','.','..') for s in suffix):
            preferred=unit_root.joinpath(*suffix)
            if preferred in matched:return preferred,len(candidates)
    return matched[0],len(candidates)

def pinned_inputs(project,unit,original):
    unit_root=project/'output_npy_v1'/unit
    manifest=project/STAGE16/'four_baselines'/'unit_runs'/unit/'unit_run_manifest.json'
    req(manifest.is_file(),'missing historical unit manifest '+str(manifest))
    m=json.loads(manifest.read_text(encoding='utf-8-sig'))
    req(m['status']=='passed' and m['unit']==unit and int(m['benchmark_case_count'])==96,'historical unit manifest not passed '+unit)
    actual=sha(project/STAGE15/'full_generated_case_index.npy')
    req(m['case_index_sha256']==actual,'historical NPY case index hash differs '+unit+' expected='+str(m['case_index_sha256'])+' actual='+actual)
    paths={};evidence={}
    for role,keywords in [('center',original.CENTER_TS_KEYWORDS),('all',original.ALL_TS_KEYWORDS)]:
        old=m['formal_paths'][role];h=m['formal_path_hashes'][role]
        pinned,n=resolve_frozen_table(unit_root,old,h)
        auto=original.find_first_table(unit_root,keywords)
        auto_hash=sha(auto) if auto else None
        evidence[role]={'historical_path':old,'historical_sha256':h,'resolved_path':str(pinned),'auto_path':str(auto),'auto_sha256':auto_hash,'auto_hash_match':auto_hash==h,'candidate_count':n}
        print('FORMAL_INPUT_PIN',unit,role,'AUTO_HASH_MATCH='+str(auto_hash==h),'PINNED='+str(pinned),'AUTO='+str(auto),flush=True)
        paths[role]=pinned
    return paths,evidence,m,manifest

def build_iforest_models(project,unit,unit_cases):
    for f,h in SOURCE_PINS.items():
        p=project/f;req(p.is_file(),f'missing original module {p}')
        req(sha(p)==h,f'source SHA not frozen expected: {f}')
    if str(project) not in sys.path:sys.path.insert(0,str(project))
    import stage6_additional_baselines as original
    import sklearn
    import pandas as pd
    paths,evidence,m,manifest=pinned_inputs(project,unit,original)
    year,region=unit.split('_',1)
    # Reproduce original Stage16 standardization without changing row order.
    center_df,ctimes,_=original.standardize_timeseries_df(original.read_table_safely(paths['center']),str(paths['center']),year,region,unit)
    all_df,atimes,_=original.standardize_timeseries_df(original.read_table_safely(paths['all']),str(paths['all']),year,region,unit)
    times=[t for t in ctimes if t in set(atimes)]
    req(bool(times),'no historical time-column intersection '+unit)
    for name,df in [('center',center_df),('all',all_df)]:
        req(not df.duplicated(original.PARCEL_KEYS).any(),f'duplicate original {name} key {unit}')
    del all_df
    target_crops={int(float(x['crop_label'])) for x in unit_cases}
    fit_df=center_df[center_df['crop_id'].isin(target_crops)].copy()
    req(len(fit_df)>0,f'no formal Stage4 fitting rows for {unit}')
    req(len(target_crops)==int(m['target_crop_count']),'historical crop count mismatch '+unit)
    # Historical fit summary is a second independent check on the actual fitting population.
    old_summary=manifest.parent/'iforest_model_summary.npy'
    req(old_summary.is_file() and sha(old_summary)==m['output_hashes']['iforest'],'historical IForest fit summary hash mismatch '+unit)
    old=original.read_table_safely(old_summary)
    print('IFOREST_FIT_PINNED',unit,'target_crops',len(target_crops),'formal_rows',len(fit_df),'time_cols',len(times),flush=True)
    models,summary=original.fit_iforest_models(fit_df,times,contamination=.10,random_state=42)
    def normalize(df):
        x=df[['crop_id','time','n_train','status']].copy()
        x['crop_id']=pd.to_numeric(x['crop_id'],errors='raise').astype('int64')
        x['time']=x['time'].astype(str);x['n_train']=pd.to_numeric(x['n_train'],errors='raise').astype('int64');x['status']=x['status'].astype(str)
        req(not x.duplicated(['crop_id','time']).any(),'duplicate model summary rows '+unit)
        return x.sort_values(['crop_id','time']).reset_index(drop=True)
    req(normalize(old).equals(normalize(summary)),'historical per-crop/time fit summary differs '+unit)
    req(len(models)==int(m['iforest_model_count']) and len(models)>0,'historical model count mismatch '+unit)
    print('IFOREST_TRAIN_COUNTS_PASS',unit,'models',len(models),flush=True)
    return models,{'unit':unit,'fit_rows':len(fit_df),'crop_groups':len(target_crops),'models':len(models),'sklearn_version':sklearn.__version__,'historical_manifest_sha256':sha(manifest),'historical_inputs':evidence,'training_summary_identity':'PASS'}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',default='/data/sy/BA-PRAD');ap.add_argument('--out',required=True)
    ap.add_argument('--p1-root',default=None)
    a=ap.parse_args();base=Path(a.base).resolve();project=base/PROJECT_REL
    root=project/STAGE15;mask_root=project/STAGE16
    p1root=Path(a.p1_root).resolve() if a.p1_root else base/'supplement_P0_P1'/'STEP02_P1_fixed_delta_v1'
    manifest=p1root/'P1_fixed_delta_manifest.csv';case_audit=p1root/'P1_fixed_delta_case_audit.csv'
    out=Path(a.out).resolve()
    req(not out.exists(),'refusing existing output directory '+str(out))
    for p in (manifest,case_audit):req(p.is_file(),'missing '+str(p))
    index,orig=read_frozen_case_index(project)
    p1=readcsv(manifest);audit=readcsv(case_audit)
    req(len(orig)==576 and len(p1)==1728 and len(audit)==1728,'expected 576 original cases x 3 P1 deltas')
    indexed={x['case_uid']:x for x in orig};req(len(indexed)==576,'duplicate original UID')
    audit_map={(r['case_uid'],round(float(r['delta']),4)):r for r in audit}
    p1by=defaultdict(dict)
    for row in p1:
        d=round(float(row['delta_ndvi']),4);uid=row['case_uid']
        req(uid in indexed,'P1 UID not in Stage15')
        req(d not in p1by[uid],f'duplicate delta {uid}')
        p1by[uid][d]=row
    deltas=sorted({round(float(x['delta_ndvi']),4) for x in p1});req(deltas==[.05,.10,.15],'P1 frozen deltas changed: '+str(deltas))
    req(all(set(d)==set(deltas) for d in p1by.values()),'some case missing P1 doses')
    req(len(audit_map)==len(audit),'P1 audit duplicate case/delta')
    case_groups=defaultdict(list)
    for r in orig:case_groups[unit_of(r)].append(r)
    req(len(case_groups)==6 and all(len(rs)==96 for rs in case_groups.values()),'unit membership mismatch')
    rows=[];clean_record=[];replay=Counter();frozen_core_hit=Counter();fit_summary=[];all_clip_excluded=defaultdict(set)
    # Work unit by unit and fit IForest only on ORIGINAL formal data.
    for unit in sorted(case_groups):
        cases=case_groups[unit]
        models,fit_info=build_iforest_models(project,unit,cases);fit_summary.append(fit_info)
        for position,row in enumerate(cases,1):
            uid=row['case_uid'];ctype=row['case_type'];token=tok(uid)
            source_clean=root/'unit_runs'/unit/'clean_cases'/f'clean_{token}.npz'
            source_original=root/'unit_runs'/unit/'injected_cases'/f'injected_{token}.npz'
            ref_path=root/'unit_runs'/unit/'clean_reference_cache'/f'reference_{token}.npz'
            for key,path in (('clean_case_sha256',source_clean),('injected_case_sha256',source_original),('reference_sha256',ref_path)):
                req(path.is_file(),f'missing remapped frozen source {uid} {key} {path}')
                h=row[key].lower().strip();req(len(h)==64 and sha(path)==h,f'original SHA256 mismatched {uid} {key}')
            req(source_clean.resolve()==Path(p1by[uid][.05]['clean_case_path']).resolve(),'wrong Linux clean path '+uid)
            with np.load(source_clean,allow_pickle=False) as clean,np.load(source_original,allow_pickle=False) as older:
                req(sval(clean,'case_uid')==sval(older,'case_uid')==uid,'case ID mismatch '+uid)
                original_ndvi=np.asarray(older['ndvi_injected'],float)
                clean_ndvi=np.asarray(clean['ndvi_clean'],float)
                center=np.asarray(clean['center_mask'],bool)
                gt=np.asarray(older['parcel_time_gt'],bool)
                ev=np.asarray(older['injection_time_gt'],bool)
                req(clean_ndvi.shape==original_ndvi.shape and clean_ndvi.shape[0]==len(center),'case NDVI dimensions '+uid)
                req(int(gt.sum())==(3 if ctype=='core_level_shift' else 0),'case GT wrong '+uid)
                req(np.array_equal(clean['time_columns'],older['time_columns']),'clean/injected times mismatch '+uid)
                base_masks={};baseresults={}
                for method in METHODS:
                    f=orig_mask_path(mask_root,method,unit,uid)
                    req(f.is_file(),f'missing frozen {method} mask: {f}')
                    with np.load(f,allow_pickle=False) as old:
                        req(sval(old,'case_uid')==uid and sval(old,'pilot_case_type')==ctype,f'{method}: identity mismatch {uid}')
                        req(np.array_equal(old['time_columns'],clean['time_columns']),f'{method}: time mismatch {uid}')
                        req(np.array_equal(old['parcel_time_gt'],gt),f'{method}: GT mismatch {uid}')
                        if method=='BA-PRPAD':
                            cleanp,cleanv=ba_prediction(clean_ndvi,center,older)
                            originalp,originalv=ba_prediction(original_ndvi,center,older)
                            req(np.array_equal(cleanp,old['clean_parcel_prediction']) and np.array_equal(originalp,old['injected_parcel_prediction']),f'BA original replay mismatch {uid}')
                            # Stage16 BA-PRPAD NPZ uses a SINGLE frozen reference_time_valid
                            # flag shared by clean/injected, not baseline-only *_parcel_prediction_valid.
                            # Reconstruct observed-pixel validity from the frozen score cache.
                            refvalid=np.asarray(old['reference_time_valid'],bool)
                            req(refvalid.shape==cleanv.shape==originalv.shape,f'BA reference-valid shape mismatch {uid}')
                            req(np.all(~cleanv|refvalid) and np.all(~originalv|refvalid),f'BA validity inconsistent with frozen reference {uid}')
                            for pref,source_ndvi,localvalid in (('clean',clean_ndvi,cleanv),('injected',original_ndvi,originalv)):
                                frozen_scores=np.asarray(old[f'{pref}_anomaly_score'],float)
                                req(frozen_scores.shape==source_ndvi.shape,f'BA {pref} pixel-score shape mismatch {uid}')
                                expected_pixelvalid=np.isfinite(source_ndvi)&refvalid[None,:]
                                req(np.array_equal(np.isfinite(frozen_scores),expected_pixelvalid),f'BA {pref} pixel-valid replay mismatch {uid}')
                                req(np.array_equal(localvalid,np.any(expected_pixelvalid[center],axis=0)),f'BA {pref} core-valid replay mismatch {uid}')
                                frozen_center_score=frozen_scores[center]
                                sigma=np.asarray(older['reference_sigma_raw'],float)
                                loc=np.asarray(older['reference_median'],float)
                                reconstructed=np.abs(source_ndvi[center]-loc[None,:])/sigma[None,:]
                                valid_center=expected_pixelvalid[center]
                                req(np.allclose(frozen_center_score[valid_center],reconstructed[valid_center],rtol=2e-5,atol=2e-5),f'BA {pref} normalized core-score replay mismatch {uid}')
                        elif method=='IForestTime':
                            crop=int(float(row['crop_label']))
                            clean_s,cleanp,cleanv=iforest_pred(clean_ndvi,center,old,models,crop)
                            orig_s,originalp,originalv=iforest_pred(original_ndvi,center,old,models,crop)
                            validate_score(clean_s,cleanp,cleanv,old,'clean',method,uid)
                            validate_score(orig_s,originalp,originalv,old,'injected',method,uid)
                        else:
                            clean_s,cleanp,cleanv=ref_method(clean_ndvi,center,old,method)
                            orig_s,originalp,originalv=ref_method(original_ndvi,center,old,method)
                            validate_score(clean_s,cleanp,cleanv,old,'clean',method,uid)
                            validate_score(orig_s,originalp,originalv,old,'injected',method,uid)
                        base_masks[method]={k:np.array(old[k]) for k in ('reference_location','reference_scale','aggregate_mode','time_columns') if k in old.files}
                        baseresults[method]=(cleanp,cleanv)
                        if ctype=='core_level_shift': frozen_core_hit[method]+=int(originalp[gt].sum())
                        replay[method]+=1
                # Preserve non-injected clean-control denominator and only jointly valid times.
                if ctype=='clean_control':
                    denom=np.logical_and.reduce([baseresults[m][1] for m in METHODS])
                    for t in np.flatnonzero(denom):
                        for method in METHODS:
                            clean_record.append({'unit':unit,'case_uid':uid,'time_index':int(t),'method':method,
                                                 'clean_positive':int(baseresults[method][0][t])})
                for delta in deltas:
                    prow=p1by[uid][delta];aud=audit_map[(uid,delta)]
                    f=Path(prow['p1_injected_case_path'])
                    req(f.is_file(),f'P1 materialized NPZ missing {uid}: {f}')
                    with np.load(f,allow_pickle=False) as new:
                        req(sval(new,'case_uid')==uid,f'P1 case ID wrong {uid}')
                        req(abs(float(new['p1_delta_ndvi'])-delta)<1e-10,f'wrong delta {uid}')
                        req(np.array_equal(new['parcel_time_gt'],gt),'P1 GT changed '+uid)
                        req(np.array_equal(new['center_mask'],center),'P1 center changed '+uid)
                        new_ndvi=np.asarray(new['ndvi_injected'],float)
                        req(new_ndvi.shape==clean_ndvi.shape,'P1 NDVI dimensions '+uid)
                        intended=np.asarray(older['injection_intended_mask'],bool)
                        calc=np.array(clean_ndvi,copy=True);calc[intended]=np.maximum(clean_ndvi[intended]-delta,-.1)
                        req(np.allclose(new_ndvi,calc,atol=3e-6,rtol=1e-6,equal_nan=True),f'P1 injection values wrong {uid} delta {delta}')
                        clipfail=(float(aud['clip_ratio'])>.05+1e-12 or float(aud['max_time_clip_ratio'])>.10+1e-12)
                        if clipfail:all_clip_excluded[delta].add(uid)
                        req(abs(float(new['case_clip_ratio'])-float(aud['clip_ratio']))<1e-9,f'clip audit mismatch {uid} {delta}')
                        # Compute four baselines using frozen reference stats / original fitted models.
                        for method in METHODS:
                            if method=='BA-PRPAD':newp,newv=ba_prediction(new_ndvi,center,older)
                            elif method=='IForestTime':
                                crop=int(float(row['crop_label']))
                                mpath=orig_mask_path(mask_root,method,unit,uid)
                                with np.load(mpath,allow_pickle=False) as old:
                                    _,newp,newv=iforest_pred(new_ndvi,center,old,models,crop)
                            else:
                                mpath=orig_mask_path(mask_root,method,unit,uid)
                                with np.load(mpath,allow_pickle=False) as old:
                                    _,newp,newv=ref_method(new_ndvi,center,old,method)
                            req(np.all(newv[gt]),f'non-evaluable positive {method} {uid} delta {delta}')
                            if method=='BA-PRPAD':
                                req(int(newp[gt].sum())==int(aud['core_event_detect_n']),f'BA STEP02 new delta replay mismatch {uid} {delta}')
                            if ctype=='core_level_shift':
                                for t in np.flatnonzero(gt):
                                    rows.append({'unit':unit,'case_uid':uid,'case_type':ctype,'delta':delta,
                                                 'method':method,'t_index':int(t),'event_detected':int(newp[t]),
                                                 'clip_gate_fail':int(clipfail)})
                            elif ctype=='boundary_only':
                                valid=ev & newv & baseresults[method][1]
                                incremental=((~baseresults[method][0])&newp&valid)
                                rows.append({'unit':unit,'case_uid':uid,'case_type':ctype,'delta':delta,
                                             'method':method,'t_index':-1,'event_detected':int(incremental.sum()),
                                             'clip_gate_fail':int(clipfail)})
        print('UNIT_FINISHED',unit,'frozen-replay',dict(replay),flush=True)
        del models
    req(all(replay[m]==576 for m in METHODS),'not all original 576-case masks replayed')
    expected_frozen_hits={'BA-PRPAD':557,'MedianMAD':515,'IForestTime':469,'MeanSTD':334,'ParcelMeanSTD':334}
    for method,expected in expected_frozen_hits.items():
        req(frozen_core_hit[method]==expected,f'original frozen sensitivity gate failed {method}: got {frozen_core_hit[method]}, expected {expected}')
    for method,expected_pct in {'BA-PRPAD':24.57,'MeanSTD':9.87,'MedianMAD':20.67,'ParcelMeanSTD':9.87,'IForestTime':18.26}.items():
        cleanrows=[r for r in clean_record if r['method']==method]
        req(cleanrows,'no clean control observations for '+method)
        burden=100*sum(r['clean_positive'] for r in cleanrows)/len(cleanrows)
        req(abs(burden-expected_pct)<.025,f'original clean burden gate failed for {method}: got {burden:.4f}%, expected {expected_pct}%')
    report=[];common_excl=set().union(*all_clip_excluded.values())
    for delta in deltas:
        for method in METHODS:
            positives=[r for r in rows if r['case_type']=='core_level_shift' and r['method']==method and r['delta']==delta]
            req(len(positives)==576,f'positive count wrong {method} {delta}')
            for track in ('all_cases_descriptive','per_delta_clip_gate','common_3deltas_clip_gate'):
                excluded=set() if track=='all_cases_descriptive' else all_clip_excluded[delta] if track=='per_delta_clip_gate' else common_excl
                eligible=[r for r in positives if r['case_uid'] not in excluded]
                req(len(eligible)>0,'no eligible positives')
                hit=sum(r['event_detected'] for r in eligible)
                cl=[r for r in clean_record if r['method']==method]
                burden=sum(r['clean_positive'] for r in cl)/len(cl)
                report.append({'delta_ndvi':-delta,'method':method,'track':track,
                               'positive_event_times':len(eligible),'detected_event_times':hit,
                               'core_event_time_detection':hit/len(eligible),
                               'source_clean_control_times':len(cl),'clean_control_background_burden_original_threshold':burden,
                               'excluded_case_count':len(excluded),'clip_gate_status':'PASS' if not excluded else 'EXCLUSION_DOCUMENTED'})
    out.mkdir(parents=True,exist_ok=False)
    writecsv(out/'P1_five_method_results.csv',report)
    writecsv(out/'P1_five_method_raw_events.csv',rows)
    writecsv(out/'P1_clean_control_original_threshold.csv',clean_record)
    summary={'status':'P1_FIVE_METHOD_COMPLETED_ORIGINAL_THRESHOLDS','replay_576_each_method':dict(replay),'frozen_core_hits_out_of_576':dict(frozen_core_hit),
             'full_source_sha256':sha(index),'full_source_index_format':'historical structured NPY','case_index_csv_sha256':sha(index.with_suffix('.csv')),'manifest_sha256':sha(manifest),'p1_audit_sha256':sha(case_audit),
             'model_fit':fit_summary,'per_delta_clipping_excluded':{str(k):sorted(v) for k,v in all_clip_excluded.items()},
             'common_three_dose_excluded':sorted(common_excl),
             'original_protocol':'BA K2 tau0.4; MeanSTD/MedianMAD/ParcelMeanSTD K2; IForestTime original per-crop per-time model.predict with 0.10 contamination',
             'critical_limits':[
                 'Background burden uses unchanged clean copies and original frozen thresholds; not a real-world false-positive rate.',
                 'Original baseline models/reference populations never fitted on fixed-delta data.',
                 'Fixed absolute NDVI delta reduces direct perturbation-scale coupling but cases/event windows remain frozen Stage15 sample selection.',
                 'All-cases descriptive track includes cases failing clipped-pixel gate; qualified tracks exclude complete case across all five methods.',
                 'IForestTime model retraining must reproduce original scores and predictions before any fixed-delta results are released.']}
    (out/'STEP03_P1_audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('STEP03_P1_PASS',out,'excluded_common',len(common_excl))
if __name__=='__main__':main()
