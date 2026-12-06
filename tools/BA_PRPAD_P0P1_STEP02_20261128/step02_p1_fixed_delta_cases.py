#!/usr/bin/env python3
"""P1: method-independent fixed absolute ΔNDVI injections on frozen 576-case identities.
Uses original clean NDVI, masks and timestamps. Never changes original artifacts.
Includes BA-PRPAD-only diagnostic replay; 5-method P1 evaluation requires a new run.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

PROJECT_REL='baidu_download/BA_PRPAD_repro_final_v1'
MANIFEST_REL='output_npy_v1/12_semisynthetic_benchmark_v1/generated_cases_v1/full_generated_case_index.csv'
BA_REL='output_npy_v1/16_full_benchmark_results_v1/full_benchmark_five_methods/ba_prpad_k2p0_tau0p4_bw1p5/prediction_masks'

def req(q,msg):
    if not q:raise RuntimeError('P1_STOP: '+msg)

def sha(path):
    d=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): d.update(chunk)
    return d.hexdigest()

def as_str(data,key):return str(data[key].item())

def parcel_vote(ndvi,ref_m,ref_sig,ref_n,center,k=2,tau=.4):
    n,t=ndvi.shape
    req(ref_m.shape==ref_sig.shape==ref_n.shape==(t,), 'reference shape mismatch')
    req(center.shape==(n,), 'center mask shape mismatch')
    ref_valid=(np.isfinite(ref_m)&np.isfinite(ref_sig)&(ref_sig>0)&(ref_n>=10))
    observed=np.isfinite(ndvi)&ref_valid[None,:]
    abnormal=observed & (np.abs(ndvi-ref_m[None,:])>k*ref_sig[None,:])
    denom=observed[center,:].sum(axis=0)
    numer=abnormal[center,:].sum(axis=0)
    fraction=np.zeros(t,dtype=float)
    np.divide(numer,denom,out=fraction,where=denom>0)
    return (denom>0)&(fraction>=tau)

def safe_original_path(row,project,unit,label):
    """Use downloaded local paths, not stale Windows/old-host absolute paths."""
    uid=row['case_uid']
    token=hashlib.sha256(uid.encode('utf-8')).hexdigest()[:24]
    filename=f'{"clean" if label=="clean" else "injected"}_{token}.npz'
    folder='clean_cases' if label=='clean' else 'injected_cases'
    generated=project/'output_npy_v1'/'12_semisynthetic_benchmark_v1'/'generated_cases_v1'
    candidates=[]
    raw=row.get(f'{label}_case_path','')
    if raw: candidates.append(Path(raw))
    rel=row.get(f'{label}_case_relpath','')
    if rel: candidates.append(project/rel)
    candidates.append(generated/'unit_runs'/unit/folder/filename)
    for item in candidates:
        path=item.resolve()
        if path.is_file() and (project==path or project in path.parents):
            return path
    raise RuntimeError(f'P1_STOP: {label} original file unresolved for {uid}: {candidates}')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',default='/data/sy/BA-PRAD')
    ap.add_argument('--deltas',default='0.05,0.10,0.15')
    ap.add_argument('--materialize',action='store_true',help='save NEW P1 NPZ copies; no overwrite')
    ap.add_argument('--out',default=None)
    args=ap.parse_args()
    base=Path(args.base).resolve();project=base/PROJECT_REL
    source=project/MANIFEST_REL
    req(source.is_file(),f'original manifest not found: {source}')
    out=Path(args.out) if args.out else base/'supplement_P0_P1'/'STEP02_P1_fixed_delta_v1'
    req(not out.exists(),f'will not overwrite prior output {out}')
    try:deltas=[float(s) for s in args.deltas.split(',')]
    except ValueError:raise RuntimeError('bad --deltas list')
    req(len(deltas)==len(set(deltas)) and all(0<d<1 for d in deltas), 'delta values must be unique and in (0,1)')
    with source.open(encoding='utf-8-sig',newline='') as f:
        cases=list(csv.DictReader(f))
    req(len(cases)==576,f'original case index expected 576: got {len(cases)}')
    ccounts=Counter(row['case_type'] for row in cases)
    req(ccounts==Counter({'core_level_shift':192,'boundary_only':192,'clean_control':192}),f'case counts {ccounts}')
    record=[];audits=Counter();scores=defaultdict(list);manifest=[]
    out.mkdir(parents=True,exist_ok=False)
    for j,row in enumerate(cases,1):
        uid=row['case_uid'];unit=f"{row['year']}_{row['region']}";typ=row['case_type']
        origclean=safe_original_path(row,project,unit,'clean')
        originj=safe_original_path(row,project,unit,'injected')
        # Optional hash identity from frozen Stage-15 case index; no data mutation.
        for k,p in (('clean_case_sha256',origclean),('injected_case_sha256',originj)):
            pinned=(row.get(k) or '').strip().lower()
            if len(pinned)==64 and all(x in '0123456789abcdef' for x in pinned):
                req(sha(p)==pinned,f'original source SHA256 mismatch {uid} {k}')
        with np.load(origclean,allow_pickle=False) as clean, np.load(originj,allow_pickle=False) as old:
            req(as_str(clean,'case_uid')==uid==as_str(old,'case_uid'),'case identity mismatch')
            ndvi=np.asarray(clean['ndvi_clean'],dtype=np.float64)
            valid=np.asarray(clean['valid_mask'],dtype=bool)
            center=np.asarray(clean['center_mask'],dtype=bool)
            boundary=np.asarray(clean['boundary_mask'],dtype=bool)
            event=np.asarray(old['injection_time_gt'],dtype=bool)
            gt=np.asarray(old['parcel_time_gt'],dtype=bool)
            intended=np.asarray(old['injection_intended_mask'],dtype=bool)
            req(ndvi.shape==valid.shape==intended.shape,'mask/NDVI shapes differ')
            req(intended.sum()==0 if typ=='clean_control' else intended.sum()>0,'invalid intended mask membership')
            req(not (intended & ~valid).any(),'invalid-pixel injected')
            req(not (intended & ~event[None,:]).any(),'injection outside frozen event times')
            req(int(gt.sum())==(3 if typ=='core_level_shift' else 0),'unexpected GT')
            req(not(intended & (~(center if typ=='core_level_shift' else boundary)[:,None])).any() if typ!='clean_control' else True,'wrong spatial injection region')
            ref_m=np.asarray(old['reference_median'],dtype=float)
            ref_sig=np.asarray(old['reference_sigma_raw'],dtype=float)
            ref_n=np.asarray(old['reference_valid_count'],dtype=int)
            original_clean_pred=parcel_vote(ndvi,ref_m,ref_sig,ref_n,center)
            original_inj_pred=parcel_vote(np.asarray(old['ndvi_injected'],dtype=float),ref_m,ref_sig,ref_n,center)
            token=hashlib.sha256(uid.encode('utf-8')).hexdigest()[:24]
            frozen_mask=project/BA_REL/unit/f'ba_prpad_{token}.npz'
            req(frozen_mask.is_file(),f'missing BA frozen mask {frozen_mask}')
            with np.load(frozen_mask,allow_pickle=False) as b:
                frozen_c=np.asarray(b['clean_parcel_prediction'],dtype=bool)
                frozen_i=np.asarray(b['injected_parcel_prediction'],dtype=bool)
            req(np.array_equal(original_clean_pred,frozen_c),f'BA clean replay mismatch {uid}')
            req(np.array_equal(original_inj_pred,frozen_i),f'BA original injected replay mismatch {uid}')
            audits['frozen_ba_replay_pass']+=1
            for d in deltas:
                new=ndvi.copy()
                new[intended]=np.maximum(ndvi[intended]-d,-0.1)
                # Clip within NDVI fixed benchmark admissible range; no positive injection in this pilot.
                clipped=intended & ((ndvi-d)<-0.1)
                changed=intended & (np.abs(new-ndvi)>1e-12)
                inten=int(intended.sum());nclip=int(clipped.sum())
                clipratio=nclip/inten if inten else 0.
                time_ratios=[]
                for t in range(ndvi.shape[1]):
                    n_t=int(intended[:,t].sum())
                    if n_t:time_ratios.append(int(clipped[:,t].sum())/n_t)
                max_time=max(time_ratios,default=0.)
                perturb=ndvi[intended]-new[intended]
                mean_real=float(perturb.mean()) if len(perturb) else 0.
                newpred=parcel_vote(new,ref_m,ref_sig,ref_n,center)
                gtidx=gt.astype(bool)
                if typ=='core_level_shift':
                    scores[d].extend(newpred[gtidx].astype(int).tolist())
                # Must not mutate any frozen reference/clean artifacts.
                file_out=''
                if args.materialize:
                    dest=out/f'delta_{str(d).replace(".","p")}'/unit/f'p1_injected_{token}.npz'
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    req(not dest.exists(),f'will not overwrite {dest}')
                    data={key:np.array(old[key]) for key in old.files}
                    data.update(ndvi_injected=new.astype(np.float32),
                                actual_change_mask=changed.astype(bool),
                                floor_clipped_mask=clipped.astype(bool),
                                floor_clipped_observation_count=np.asarray(nclip,dtype=np.int64),
                                case_clip_ratio=np.asarray(clipratio,dtype=np.float64),
                                max_time_clip_ratio=np.asarray(max_time,dtype=np.float64),
                                severity_sigma=np.asarray(float('nan'),dtype=np.float64),
                                benchmark_version=np.asarray('P1_FIXED_DELTA_NDVI_V1',dtype='U64'),
                                p1_delta_ndvi=np.asarray(d,dtype=float),
                                p1_original_injected_path=np.asarray(str(originj),dtype='U1024'))
                    np.savez_compressed(dest,**data);file_out=str(dest)
                record.append({'unit':unit,'case_uid':uid,'case_type':typ,'delta':d,
                               'intended_n':inten,'actually_changed_n':int(changed.sum()),'clip_n':nclip,
                               'clip_ratio':clipratio,'max_time_clip_ratio':max_time,
                               'mean_realized_delta':mean_real,
                               'core_event_detect_n':int(newpred[gtidx].sum()),
                               'core_event_total_n':int(gtidx.sum()),
                               'boundary_incremental_trigger_n':int(((~original_clean_pred)&newpred&event).sum()) if typ=='boundary_only' else 0,
                               'new_injected_path':file_out})
                manifest.append({'case_uid':uid,'unit':unit,'case_type':typ,'delta_ndvi':d,
                                 'clean_case_path':str(origclean),'original_injected_case_path':str(originj),
                                 'reference_path':row.get('reference_path',''),
                                 'p1_injected_case_path':file_out})
        if j%96==0:print('P1_PROGRESS',j,'/576')
    with (out/'P1_fixed_delta_case_audit.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(record[0]));w.writeheader();w.writerows(record)
    with (out/'P1_fixed_delta_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
    bydelta={}
    for d in deltas:
        r=[x for x in record if x['delta']==d]
        failed_clip=[x for x in r if x['clip_ratio']>.05+1e-12 or x['max_time_clip_ratio']>.10+1e-12]
        pos=sum(x['core_event_total_n'] for x in r);hit=sum(x['core_event_detect_n'] for x in r)
        bydelta[str(d)]={'cases':len(r),'clip_affected_cases':sum(x['clip_n']>0 for x in r),
                         'clip_gate_fail_cases':len(failed_clip),'max_clip_ratio':max(x['clip_ratio'] for x in r),
                         'max_time_clip_ratio':max(x['max_time_clip_ratio'] for x in r),
                         'BA_only_core_event_detection':hit/pos if pos else None,
                         'BA_only_positive_count':pos,
                         'ready_for_five_method_rerun':len(failed_clip)==0}
    report={'status':'P1_CASES_MATERIALIZED' if args.materialize else 'P1_AUDIT_ONLY',
            'source_manifest':str(source),'frozen_original_cases':len(cases),'frozen_replay':dict(audits),
            'independent_perturbation':'fixed absolute negative NDVI shift, no MAD/reference scale used to define shift',
            'output_root':str(out),'deltas':bydelta,
            'important_limit':'BA-only provisional sensitivity, NOT 5-method P1; clipping can bias severity; unchanged real clean controls are not verified natural negatives'}
    (out/'P1_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('P1_END',out);print(json.dumps(bydelta,ensure_ascii=False))
    print('P1_FIVE_METHOD_COMPARISON_NOT_RUN')

if __name__=='__main__':main()
