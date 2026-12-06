#!/usr/bin/env python3
"""BA-PRPAD P0: honest 5-method score-threshold/burden comparison.
Read-only historical prediction masks. Fail-closed reproduction of frozen K=2 results.
This is a new score rethresholding analysis, not a refit or true natural FPR.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,shutil,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np

METHODS=('BA-PRPAD','MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime')
BASE_PATH='baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1/16_full_benchmark_results_v1/full_benchmark_five_methods'
TRACES=('clean','injected')
TARGETS=(0.05,0.10,0.15,0.20,0.25,0.30)

def require(ok,msg):
    if not ok: raise RuntimeError('P0_STOP: '+msg)

def hfile(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def pstr(a,key):return str(a[key].item())

def get_bool(a,key,length):
    x=np.asarray(a[key],dtype=bool)
    require(x.shape==(length,),f'bad shape {key}: {x.shape}, expected {(length,)}')
    return x

def ensure_score(a,prefix,method,tau):
    if method=='BA-PRPAD':
        # BA-PRPAD: for n valid core pixels, parcel is flagged iff at least ceil(tau*n)
        # normalized pixel deviations exceed k. Thus the m-th largest pixel
        # deviation is an equivalent scalar parcel score, holding tau fixed.
        x=np.asarray(a[f'{prefix}_anomaly_score'],dtype=float)
        cm=np.asarray(a['center_mask'],dtype=bool)
        require(x.ndim==2 and cm.shape==(x.shape[0],),'bad BA score/core mask dimensions')
        out=np.full(x.shape[1],np.nan)
        for t in range(x.shape[1]):
            values=x[cm,t]
            values=values[np.isfinite(values)]
            n=len(values)
            if n:
                m=int(math.ceil(tau*n-1e-12))
                out[t]=np.partition(values,n-m)[n-m]
        return out,np.isfinite(out)
    score=np.asarray(a[f'{prefix}_parcel_score'],dtype=float)
    valid=np.asarray(a[f'{prefix}_parcel_prediction_valid'],dtype=bool)
    require(score.ndim==1 and score.shape==valid.shape,'bad baseline score/valid shapes')
    return score, valid & np.isfinite(score)

def baseline_npz(root,unit,method,case_uid):
    if method=='BA-PRPAD':
        hashpart=hashlib.sha256(case_uid.encode('utf-8')).hexdigest()[:24]
        return root/'ba_prpad_k2p0_tau0p4_bw1p5'/'prediction_masks'/unit/f'ba_prpad_{hashpart}.npz'
    hashpart=hashlib.sha256(f'{method}|{case_uid}'.encode('utf-8')).hexdigest()[:24]
    return root/'four_baselines'/'prediction_masks'/unit/f'{method.lower()}_{hashpart}.npz'

def save_csv(path,rows,fields):
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def quantile_higher(a,q):
    try:return float(np.quantile(a,q,method='higher'))
    except TypeError:return float(np.quantile(a,q,interpolation='higher'))

def plot_curve(path,curves):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:
        print('P0_FIGURE_SKIPPED: missing matplotlib:',e);return
    fig,ax=plt.subplots(figsize=(7.4,5.4))
    for method in METHODS:
        pts=[r for r in curves if r['method']==method]
        if pts:
            ax.plot([100*r['eval_burden'] for r in pts],
                    [100*r['eval_event_detection'] for r in pts],
                    label=method,linewidth=1.7,marker='.',markersize=3)
    ax.set(xlabel='Held-out clean-control background alert burden (%)',
           ylabel='Injected core-event detection (%)',
           title='P0: threshold sensitivity–background burden')
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(path,dpi=240);plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',default='/data/sy/BA-PRAD')
    ap.add_argument('--out',default=None)
    ap.add_argument('--tau',type=float,default=.4)
    args=ap.parse_args()
    require(0<args.tau<=1,'invalid tau')
    base=Path(args.base).resolve();root=base/BASE_PATH
    out=Path(args.out) if args.out else base/'supplement_P0_P1'/'STEP02_P0_equal_burden_v1'
    require(root.is_dir(),f'missing result root: {root}')
    require(not out.exists(),f'refusing existing output directory: {out}')
    parent=out.parent;parent.mkdir(parents=True,exist_ok=True)
    # BA original NPZ list enumerates unique 576 frozen cases.
    ba_root=root/'ba_prpad_k2p0_tau0p4_bw1p5'/'prediction_masks'
    ba_files=sorted(ba_root.glob('????_???/ba_prpad_*.npz'))
    require(len(ba_files)==576,f'expected exactly 576 BA original mask files; found {len(ba_files)}')
    rows=[]; originals=Counter();methods_by_case={};raw_source_hashes=[]
    cases=defaultdict(list);triple_types=Counter();keyset=set()
    for pos,ba_path in enumerate(ba_files,1):
        with np.load(ba_path,allow_pickle=False) as ref:
            uid=pstr(ref,'case_uid');case_type=pstr(ref,'pilot_case_type')
            unit=ba_path.parent.name
        require(uid not in keyset,f'duplicate case_uid {uid}');keyset.add(uid)
        require(case_type in ('core_level_shift','boundary_only','clean_control'),f'unknown type: {case_type}')
        triple_types[case_type]+=1;cases[(unit,case_type)].append(uid)
        data={}
        for method in METHODS:
            path=baseline_npz(root,unit,method,uid)
            require(path.is_file(),f'original mask file missing: {path}')
            with np.load(path,allow_pickle=False) as a:
                require(pstr(a,'case_uid')==uid,f'{method} UID mismatch')
                require(pstr(a,'pilot_case_type')==case_type,f'{method} case type mismatch')
                times=np.asarray(a['time_columns']).astype(str)
                positives=np.asarray(a['parcel_time_gt'],dtype=bool)
                clean,cv=ensure_score(a,'clean',method,args.tau)
                injected,iv=ensure_score(a,'injected',method,args.tau)
                require(clean.shape==injected.shape==positives.shape==times.shape,
                        f'{uid} {method} shape mismatch')
                frozen_c=get_bool(a,'clean_parcel_prediction',len(times))
                frozen_i=get_bool(a,'injected_parcel_prediction',len(times))
                if method!='IForestTime':
                    cmp_c=(clean>2)&cv;cmp_i=(injected>2)&iv
                    dc=int((cmp_c!=frozen_c).sum());di=int((cmp_i!=frozen_i).sum())
                    originals[f'mismatch_{method}']+=dc+di
                data[method]=(clean,cv,injected,iv,frozen_c,frozen_i)
                if method==METHODS[0]:base_times=times;base_pos=positives
                else:
                    require(np.array_equal(base_times,times),f'time mismatch {uid} {method}')
                    require(np.array_equal(base_pos,positives),f'GT mismatch {uid} {method}')
        if case_type=='core_level_shift':require(int(base_pos.sum())==3,f'core GT !=3 {uid}')
        else:require(int(base_pos.sum())==0,f'negative GT positives {uid}')
        for t in range(len(base_times)):
            row={'case_uid':uid,'unit':unit,'case_type':case_type,
                 't_index':t,'parcel_time_gt':bool(base_pos[t]),'time_column':base_times[t]}
            valid_all=True
            for method in METHODS:
                cl,cv,inj,iv,fc,fi=data[method]
                row[method+'_clean']=float(cl[t]);row[method+'_clean_valid']=bool(cv[t]);
                row[method+'_injected']=float(inj[t]);row[method+'_injected_valid']=bool(iv[t]);
                row[method+'_frozen_clean']=bool(fc[t]);row[method+'_frozen_injected']=bool(fi[t]);
                valid_all=valid_all and bool(cv[t])
            row['joint_clean_valid']=valid_all
            row['joint_positive_valid']=all(row[m+'_injected_valid'] for m in METHODS)
            rows.append(row)
        if pos%96==0:print(f'P0_SCAN {pos}/576')
    require(triple_types==Counter({'core_level_shift':192,'boundary_only':192,'clean_control':192}),
            f'GT case counts wrong {triple_types}')
    require(all(len(cases[(unit,typ)])==32 for unit in ('2019_TCF','2019_TCG','2019_TDG','2020_TCF','2020_TCG','2020_TDG') for typ in triple_types),
            'expected 32 cases per unit and type')
    require(all(originals['mismatch_'+m]==0 for m in METHODS[:-1]),
            f'frozen prediction replay not exact (not a valid P0 input): {dict(originals)}')
    # Keep clean-control calibration and evaluation cases disjoint in each year–region unit.
    cal=set();eval_clean=set()
    for (unit,typ),ids in sorted(cases.items()):
        if typ!='clean_control':continue
        ordered=sorted(ids,key=lambda uid:hashlib.sha256(f'P0CAL|{unit}|{uid}'.encode()).hexdigest())
        cal.update(ordered[:16]);eval_clean.update(ordered[16:])
    require(len(cal)==len(eval_clean)==96,'cal/test split 96/96 not achieved')
    calib=[r for r in rows if r['case_uid'] in cal and r['joint_clean_valid']]
    testclean=[r for r in rows if r['case_uid'] in eval_clean and r['joint_clean_valid']]
    positives=[r for r in rows if r['case_type']=='core_level_shift' and r['parcel_time_gt'] and r['joint_positive_valid']]
    require(len(calib)>100 and len(testclean)>100,'too few valid clean-control times')
    require(len(positives)==576,f'expected 576 jointly valid core event times; got {len(positives)}')
    # Frozen original result gate, using jointly valid clean-control denominator.
    orig_clean={m:sum(r[m+'_frozen_clean'] for r in rows if r['case_type']=='clean_control' and r['joint_clean_valid'])/sum(r['case_type']=='clean_control' and r['joint_clean_valid'] for r in rows) for m in METHODS}
    orig_detect={m:sum(r[m+'_frozen_injected'] for r in positives)/len(positives) for m in METHODS}
    require(round(orig_detect['BA-PRPAD']*100,2)==96.70,
            f"frozen BA sensitivity mismatch: {orig_detect['BA-PRPAD']*100:.4f}%")
    require(round(orig_clean['BA-PRPAD']*100,2)==24.57,
            f"frozen BA background burden mismatch: {orig_clean['BA-PRPAD']*100:.4f}%")
    expect={'MedianMAD':20.67,'IForestTime':18.26,'MeanSTD':9.87,'ParcelMeanSTD':9.87}
    for method,x in expect.items():
        require(abs(orig_clean[method]*100-x)<0.02,
                f'{method} frozen burden differs ({100*orig_clean[method]:.3f}% vs {x}%)')
    def summarize(method,thr):
        den_cal=len(calib);den_ev=len(testclean);den_pos=len(positives)
        cal_rate=sum(r[method+'_clean']>thr for r in calib)/den_cal
        burden=sum(r[method+'_clean']>thr for r in testclean)/den_ev
        sensitivity=sum(r[method+'_injected']>thr for r in positives)/den_pos
        return cal_rate,burden,sensitivity
    equal=[];curves=[]
    for method in METHODS:
        cs=np.array([r[method+'_clean'] for r in calib])
        require(np.isfinite(cs).all(),f'calibration score nonfinite {method}')
        for target in TARGETS:
            thr=quantile_higher(cs,1-target)
            calrate,burden,sens=summarize(method,thr)
            equal.append({'method':method,'target_calibration_burden':target,'threshold':thr,
                          'calibration_burden':calrate,'heldout_clean_burden':burden,
                          'core_event_detection':sens,'cal_n':len(calib),'heldout_clean_n':len(testclean),
                          'event_positive_n':len(positives)})
        for frac in np.linspace(0,1,101):
            thr=quantile_higher(cs,1-float(frac))
            calrate,burden,sens=summarize(method,thr)
            curves.append({'method':method,'target_quantile_burden':float(frac),'threshold':thr,
                           'calibration_burden':calrate,'eval_burden':burden,'eval_event_detection':sens})
    out.mkdir(parents=True,exist_ok=False)
    save_csv(out/'P0_equal_burden.csv',equal,['method','target_calibration_burden','threshold','calibration_burden','heldout_clean_burden','core_event_detection','cal_n','heldout_clean_n','event_positive_n'])
    save_csv(out/'P0_tradeoff_curve.csv',curves,['method','target_quantile_burden','threshold','calibration_burden','eval_burden','eval_event_detection'])
    save_csv(out/'P0_case_splits.csv',[{'unit':k[0],'case_type':k[1],'case_uid':u,'split':('calibration' if u in cal else 'heldout_clean' if u in eval_clean else 'event_evaluation')} for k,ids in cases.items() for u in ids],['unit','case_type','case_uid','split'])
    report={'source_root':str(root),'frozen_original_burden':orig_clean,'frozen_original_event_detection':orig_detect,
            'frozen_mismatches':dict(originals),'case_counts':dict(triple_types),
            'calibration_clean_cases':len(cal),'heldout_clean_cases':len(eval_clean),
            'calibration_clean_times':len(calib),'heldout_clean_times':len(testclean),'positive_event_times':len(positives),
            'evaluation_protocol':'heldout clean control cases; positive event times from independent core cases; all methods jointly valid',
            'calibration_protocol':'per-unit 16 clean-control cases calibration, 16 clean-control held-out; thresholds chosen only on calibration clean scores',
            'warning':'Not real FPR; source clean controls may contain naturally occurring unlabeled anomalies. IForestTime global score thresholds here differ from its original crop/time-specific model.predict cutoffs.'}
    (out/'P0_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    plot_curve(out/'P0_tradeoff_curve.png',curves)
    unitcsv=root/'publication_package_v1'/'table3_unit_stability.csv'
    unitcsv=root/'publication_package_v1'/'table3_unit_stability.csv' if unitcsv.is_file() else root/'five_method_comparison'/'../publication_package_v1'/'table3_unit_stability.csv'
    # Correct published table path under result root itself.
    if unitcsv.is_file():
        shutil.copyfile(unitcsv,out/'FigS_UnitStability_existing.csv')
    print('P0_FINISHED',out);print('P0_FROZEN_BA_REPLAY',round(orig_detect['BA-PRPAD']*100,2),round(orig_clean['BA-PRPAD']*100,2))
    print('P0_NEXT: review calibration vs held-out achieved burden; do not call burden true FPR')

if __name__=='__main__':main()
