"""Local regression tests: artificial score inputs and actual STEP04 cached baseline tables."""
import sys,tempfile
from pathlib import Path
import numpy as np,pandas as pd
import step05 as s
x=np.array([[.2,.3,.4,np.nan],[.4,.5,.6,np.nan],[.6,.7,.8,np.nan],[.8,.9,1.,np.nan]],dtype=np.float32).astype(float)
old={'reference_median':np.array([.5,.6,.7,.6]),'reference_sigma_raw':np.array([.02,.06,.10,0]),'reference_valid_count':np.array([20,20,20,20])}
c=np.array([True,True,True,False]); a=s.scores(x,c,old); b=s.scores(x.copy(),c,old)
assert all(np.array_equal(v,b[k],equal_nan=True) for k,v in a.items())
assert all(np.isnan(v[-1]) for v in a.values())
assert np.all(a['A3_Floor08'][:3]<=a[s.BA][:3]); assert np.all(a['A4_Combined'][:3]<=a[s.BA][:3])
orig,_,_=s.s4.ba_score(x,c,old);assert np.array_equal(orig,a[s.BA],equal_nan=True)
y=x.copy();y[~c,:]-=.2; assert all(np.array_equal(v,s.scores(y,c,old)[k],equal_nan=True) for k,v in a.items())
print('SYNTHETIC_SCORE_TEST_PASS')
if len(sys.argv)>1:
    audit,ev,cl,og,clip,pa=s.load_reference(Path(sys.argv[1]))
    # Duplicated BA scores only for testing report schema and selection; NOT real candidate results.
    def dummy(df):return pd.concat([df]+[df[df.method==s.BA].assign(method=m) for m in s.CAND],ignore_index=True)
    with tempfile.TemporaryDirectory() as t:
        gate=s.report(Path(t),dummy(ev),dummy(cl),dummy(og),clip,pa)
        assert abs(gate['check_gap_vs_BA'])<1e-12
    print('REAL_BASELINE_REPORT_REPLAY_PASS (dummy candidate scores only)')
