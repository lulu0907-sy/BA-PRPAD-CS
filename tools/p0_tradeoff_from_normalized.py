#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P0 tradeoff evaluation from a *manually verified* normalized frozen score table.

IMPORTANT: Does not read original project outputs directly. Do not fabricate the
standardized file. Field mappings must be verified against frozen Stage16 outputs.

CSV required columns: method,unit,case_id,time_id,case_type,is_event,score,split
case_type: core | clean | boundary; is_event: 1 for injected core-event times
split: calibration | test. For post-hoc descriptive-only mode use test rows.
score: higher = more anomalous; source method scores must be oriented correctly.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--mode',choices=['descriptive','calibrated'],required=True)
    ap.add_argument('--methods',default='BA-PRPAD,MedianMAD,IForestTime,MeanSTD,ParcelMeanSTD')
    ap.add_argument('--burdens',default='0.10,0.15,0.20,0.25')
    args=ap.parse_args()
    try:
        import numpy as np
        import pandas as pd
    except ImportError:
        raise SystemExit('p0_tradeoff requires numpy+pandas in the chosen server Python environment')
    cols=['method','unit','case_id','time_id','case_type','is_event','score','split']
    if not args.input.exists():raise SystemExit('Missing normalized CSV: '+str(args.input))
    df=pd.read_csv(args.input,dtype={'method':str,'unit':str,'case_id':str,'time_id':str,'case_type':str,'split':str})
    missing=set(cols)-set(df.columns)
    if missing:raise SystemExit('Missing normalized columns: '+str(sorted(missing)))
    if len(df)==0:raise SystemExit('Empty CSV')
    methods=[x.strip() for x in args.methods.split(',')]
    if len(methods)!=5 or len(set(methods))!=5:raise SystemExit('Exactly 5 distinct method names needed')
    if set(df['method'].dropna().unique())!=set(methods):
        raise SystemExit('Method names mismatch; found=%s expected=%s'%(sorted(df['method'].dropna().unique()),methods))
    df['case_type']=df['case_type'].astype(str).str.strip().str.lower()
    df['split']=df['split'].astype(str).str.strip().str.lower()
    if not set(df['case_type']).issubset({'core','clean','boundary'}):raise SystemExit('Invalid case_type in normalized input')
    if not set(df['split']).issubset({'calibration','test'}):raise SystemExit('Invalid split; must be calibration/test')
    def truth(s):
        t=str(s).strip().lower()
        if t in ('1','1.0','true','t','yes'):return True
        if t in ('0','0.0','false','f','no'):return False
        raise ValueError('Ambiguous is_event value: '+str(s))
    df['is_event']=df['is_event'].map(truth)
    df['score']=pd.to_numeric(df['score'],errors='coerce')
    ids=['unit','case_id','time_id','case_type','is_event','split']
    if df[ids+['method']].isna().any().any():raise SystemExit('Null join keys/method found')
    if df.duplicated(ids+['method']).any():raise SystemExit('Duplicate method x parcel-time keys; do not aggregate without auditing')
    if (df['case_type'].eq('clean') & df['is_event']).any():raise SystemExit('Clean control marked event')
    # Exclude boundary-only experiments from clean-control negatives: boundary
    # interventions are not ordinary unmodified controls.
    df=df[(df['case_type'].eq('clean')) | (df['case_type'].eq('core') & df['is_event'])].copy()
    if len(df)==0:raise SystemExit('No usable core event / clean-control observations')
    pv=df.pivot(index=ids,columns='method',values='score')
    import numpy as np
    mask=np.isfinite(pv[methods].to_numpy(dtype=float)).all(axis=1)
    common=pv.loc[mask,methods].reset_index()
    if common.empty:raise SystemExit('No finite all-method common-valid parcel-time keys')
    test=common[common['split']=='test']
    cal=common[common['split']=='calibration']
    positive=test[(test['case_type']=='core') & test['is_event']]
    clean_test=test[test['case_type']=='clean']
    clean_cal=cal[cal['case_type']=='clean']
    if len(positive)==0 or len(clean_test)==0:
        raise SystemExit('Must have both core-event positives and clean controls in TEST, common-valid across 5 methods')
    if args.mode=='calibrated' and len(clean_cal)==0:
        raise SystemExit('Calibration mode requires separately frozen CALIBRATION clean controls. Do not tune on test.')
    if args.mode=='calibrated':
        cal_cases=set(zip(cal['unit'],cal['case_id']))
        test_cases=set(zip(test['unit'],test['case_id']))
        if cal_cases & test_cases:
            raise SystemExit('Calibration/test (unit, case_id) keys overlap. Split by case identity, not observation.')
    burdens=[float(v) for v in args.burdens.split(',')]
    if not all(0<x<1 for x in burdens):raise SystemExit('Target burdens must be in (0,1)')
    args.output.mkdir(parents=True,exist_ok=False)
    curves=[]
    eq=[]
    for method in methods:
        neg=clean_test[method].to_numpy(dtype=float)
        pos=positive[method].to_numpy(dtype=float)
        values=np.concatenate((neg,pos))
        # Thresholds sampled without optimizing according to positive labels.
        quantiles=np.unique(np.quantile(values,np.linspace(0,1,201)))
        thresholds=np.concatenate(([-np.inf],quantiles,[np.inf]))
        for t in thresholds:
            curves.append({'method':method,'threshold':float(t),'background_burden':float(np.mean(neg>=t)),
                           'event_time_detection':float(np.mean(pos>=t)),
                           'n_clean_test':len(neg),'n_core_positive_test':len(pos),'mode':'descriptive_test_curve'})
        reference=clean_cal[method].to_numpy(dtype=float) if args.mode=='calibrated' else neg
        unique=np.unique(reference)
        # Find most permissive threshold with empirical calibration burden <= b.
        # Strictly descriptive if using the same test controls for threshold choice.
        for b in burdens:
            # all possible score thresholds including infinities; choose lowest passing threshold
            choices=np.concatenate((unique,[np.inf]))
            ordered=np.searchsorted(np.sort(reference),choices,side='left')
            empirical=1.0-(ordered/len(reference))
            ok=choices[empirical<=b+1e-12]
            t=float(ok.min()) if len(ok) else float('inf')
            eq.append({'method':method,'target_calibration_burden':b,'threshold':t,
                       'actual_calibration_burden':float(np.mean(reference>=t)),
                       'observed_test_burden':float(np.mean(neg>=t)),
                       'observed_test_event_time_detection':float(np.mean(pos>=t)),
                       'n_clean_calibration':len(reference) if args.mode=='calibrated' else 0,
                       'n_clean_test':len(neg),'n_core_positive_test':len(pos),
                       'interpretation':'independently_calibrated' if args.mode=='calibrated' else 'exploratory_test_tuned_not_unbiased'})
    pd.DataFrame(curves).to_csv(args.output/'p0_tradeoff_curve.csv',index=False)
    pd.DataFrame(eq).to_csv(args.output/'p0_equal_burden.csv',index=False)
    sha=hashlib.sha256()
    with args.input.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):sha.update(b)
    summary={'mode':args.mode,'input_sha256':sha.hexdigest(), 'total_input_rows':len(df),
             'common_valid_time_rows':len(common),'positive_test_rows':len(positive),
             'clean_test_rows':len(clean_test),'clean_calibration_rows':len(clean_cal),
             'excluded_boundary_only':True,
             'label_warning':'Core events are synthetic injected positives; clean controls may include unlabeled natural anomalies. Burden is NOT a real-world false positive rate.',
             'mode_warning':('Exploratory descriptive curve and test-tuned operating points, not prospective generalization evidence.' if args.mode=='descriptive' else 'Thresholds chosen on independent clean calibration subset; verify split was frozen upstream.')}
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7.1,5.1))
        for m in methods:
            sub=[x for x in curves if x['method']==m]
            ax.plot([v['background_burden']*100 for v in sub],
                    [v['event_time_detection']*100 for v in sub],label=m,lw=1.6)
        ax.set(xlabel='Clean-control background response burden (%)',
               ylabel='Injected core-event detection (%)',title='P0: controlled sensitivity–burden trade-off')
        ax.set_xlim(0,100); ax.set_ylim(0,101);ax.grid(alpha=.2)
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(args.output/'p0_tradeoff.png',dpi=300)
        fig.savefig(args.output/'p0_tradeoff.pdf');plt.close(fig)
    except ImportError:
        print('Matplotlib absent: CSV results written; figures skipped.')
    print('P0_COMPLETE_MODE='+args.mode)
    print('OUTPUT='+str(args.output))
    print('SUMMARY='+json.dumps(summary,ensure_ascii=False))

if __name__=='__main__':main()
