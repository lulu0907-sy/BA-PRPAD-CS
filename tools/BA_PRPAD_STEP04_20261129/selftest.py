import tempfile, csv, math
from pathlib import Path
import numpy as np
import step04 as s
from collections import Counter
# Compare old evidence keys, counts, membership, and actual P0 grid.
ev=s.f.readcsv(s.E/'P1_five_method_raw_events.csv');cl=s.f.readcsv(s.E/'P1_clean_control_original_threshold.csv');au=s.f.readcsv(s.E/'P1_fixed_delta_case_audit.csv')
assert len(ev)==len({s.key(x) for x in ev})==11520
assert len(cl)==len({s.clean_key(x) for x in cl})==29735
assert len(au)==1728
assert Counter(x['split'] for x in s.f.readcsv(s.E/'P0_case_splits.csv'))==Counter(calibration=96,heldout_clean=96,event_evaluation=384)
assert len(s.f.readcsv(s.E/'P0_tradeoff_curve.csv'))==505
# Directly test dose clipping, including unchanged clean data and invalid-scale masking.
nd=np.array([[.2,.04,np.nan],[.5,.5,.3],[.6,.6,.6]])
mask=np.array([[True,True,False],[True,False,False],[False,False,False]])
x,a=s.fixed(nd,mask,.25)
assert np.isclose(x[0,1],-.1) and np.isclose(x[1,0],.25) and np.isnan(x[0,2]) and a['clip_n']==1 and a['clip_gate_fail']==1
ref={'reference_median':np.array([.5,.5,.5]),'reference_sigma_raw':np.array([.1,0,.1]),'reference_valid_count':np.array([10,10,10])}
score,p,v=s.ba_score(nd,np.ones(3,dtype=bool),ref)
assert np.isnan(score[1]) and not v[1] and np.array_equal((score>2)&v,p)
# Test event statistics on the real historical raw records without claiming new results.
rr=[x for x in ev if x['method']=='BA-PRPAD' and float(x['delta'])==.15 and x['case_type']=='core_level_shift' and int(x['clip_gate_fail'])==0]
assert s.stats(rr)['positive_times']==573 and s.stats(rr)['detected_times']==233
# Full reporting path using artificial scores and previous real case identities; not an experiment.
sp={x['case_uid']:x['split'] for x in s.f.readcsv(s.E/'P0_case_splits.csv')}
cle=[];ori=[];events=[];audit=[]
for i,r in enumerate(cl):
    cle.append(dict(r,score=float((i//5)%100)/100,clean_positive=int(r['clean_positive'])))
for r in ev:
    if float(r['delta'])!=.05:continue
    for d in s.D:events.append(dict(r,delta=d,event_detected=int(r['event_detected']),clip_gate_fail=0,score=.5 if r['case_type']=='core_level_shift' else ''))
    if r['case_type']=='core_level_shift':ori.append(dict(r,score=.5,event_detected=int(r['event_detected'])))
for uid in sp:
    for d in s.D:audit.append(dict(case_uid=uid,delta=d,clip_gate_fail=0))
th=[]
for m in s.M:
    ca=np.array([r['score'] for r in cle if r['method']==m and sp[r['case_uid']]=='calibration']);te=np.array([r['score'] for r in cle if r['method']==m and sp[r['case_uid']]=='heldout_clean'])
    for q in np.linspace(0,1,101):
        t=s.p0.quantile_higher(ca,1-q)
        th.append(dict(method=m,target_quantile_burden=q,threshold=t,calibration_burden=np.mean(ca>t),eval_burden=np.mean(te>t),eval_event_detection=float(.5>t)))
with tempfile.TemporaryDirectory() as tmp:
    exc,common=s.report(Path(tmp),events,cle,ori,audit,sp,th)
    assert common==[] and len(s.f.readcsv(Path(tmp)/'STEP04_calibrated_burden.csv'))==450
    assert len(s.f.readcsv(Path(tmp)/'STEP04_curves.csv'))==7575
print('SELFTEST_PASS: previous evidence schema/counts, injection clipping, BA valid-score handling, event aggregation, calibration and complete reporting (synthetic scores only)')
