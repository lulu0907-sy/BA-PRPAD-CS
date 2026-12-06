#!/usr/bin/env python3
"""Local synthetic unit+integration tests; not scientific results."""
from pathlib import Path
import tempfile,subprocess,hashlib,csv,json,sys
import numpy as np
from step02_p0_from_frozen_masks import ensure_score
from step02_p1_fixed_delta_cases import parcel_vote

def run_tests():
    # Fast deterministic checks: equivalent BA score for all floating thresholds.
    p=np.array([[1.,2.,3.],[2.,5.,7.],[4.,6.,8.],[8.,9.,0.]])
    cm=np.array([True,True,True,False]);tau=.4
    for pref in ['clean','injected']:
        d={pref+'_anomaly_score':p,'center_mask':cm}
        score,v=ensure_score(d,pref,'BA-PRPAD',tau)
        for k in [0.,1.,2.,2.5,5.,6.,7.,9.]:
            truth=np.array([np.mean(p[cm,t]>k)>=tau for t in range(p.shape[1])])
            assert np.array_equal(score>k,truth),(k,score,truth)
    nd=np.zeros((2,3));mask=np.array([True,False])
    ref=np.zeros(3);sig=np.full(3,.1);count=np.full(3,12)
    assert not parcel_vote(nd,ref,sig,count,mask).any()
    nd[0,0]=-0.25
    assert parcel_vote(nd,ref,sig,count,mask).tolist()==[True,False,False]
    print('UNIT_TESTS_PASSED')

if __name__=='__main__':run_tests()
