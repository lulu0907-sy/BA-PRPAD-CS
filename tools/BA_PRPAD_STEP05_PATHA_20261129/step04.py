#!/usr/bin/env python3
"""STEP04: five fixed doses and frozen P0 calibration. No test threshold tuning."""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, json, math, hashlib, csv
import numpy as np
import fix03_core as f
import p0_core as p0
D=(.05,.10,.15,.20,.25)
M=f.METHODS
E=Path(__file__).resolve().parent/'evidence'
req=f.req

def key(r):return (r['case_uid'],round(float(r['delta']),2),r['method'],int(r['t_index']))
def clean_key(r):return r['case_uid'],r['method'],int(r['time_index'])
def ba_score(ndvi,center,old):
    loc=np.asarray(old['reference_median'],float);sig=np.asarray(old['reference_sigma_raw'],float)
    count=np.asarray(old['reference_valid_count'],int)
    x=np.asarray(ndvi,float)[center];v=np.isfinite(x)&(np.isfinite(loc)&np.isfinite(sig)&(sig>0)&(count>=10))[None,:]
    s=np.full(x.shape,np.nan)
    np.divide(np.abs(x-loc[None,:]),sig[None,:],out=s,where=v)
    # Match historical score storage (float32) before applying P0 order statistic.
    s=s.astype(np.float32).astype(float)
    out=np.full(x.shape[1],np.nan)
    for t in range(x.shape[1]):
        a=s[:,t];a=a[np.isfinite(a)];n=len(a)
        if n:out[t]=np.partition(a,n-int(math.ceil(.4*n-1e-12)))[n-int(math.ceil(.4*n-1e-12))]
    pred,valid=f.ba_prediction(ndvi,center,old)
    req(np.array_equal(np.isfinite(out),valid),'BA score valid mismatch')
    return out,pred,valid

def fixed(ndvi,mask,d):
    req(ndvi.shape==mask.shape and np.isfinite(ndvi[mask]).all(),'invalid injection mask')
    raw=ndvi.copy();raw[mask]=np.maximum(ndvi[mask]-d,-.1)
    clip=mask & (ndvi-d < -.1);n=int(mask.sum());nc=int(clip.sum())
    denom=mask.sum(axis=0);rat=np.divide(clip.sum(axis=0),denom,out=np.zeros(len(denom)),where=denom>0)
    ratio=nc/n if n else 0.;mx=float(rat.max()) if len(rat) else 0.
    actual=ndvi[mask]-raw[mask]
    req(not n or np.all((actual>=-1e-7)&(actual<=d+1e-7)),'unexpected realized NDVI change')
    return raw.astype(np.float32).astype(float),dict(intended_n=n,clip_n=nc,clip_ratio=ratio,max_time_clip_ratio=mx,
        mean_realized_delta=float(actual.mean()) if n else 0.,min_realized_delta=float(actual.min()) if n else 0.,
        max_realized_delta=float(actual.max()) if n else 0.,clip_gate_fail=int(ratio>.05+1e-12 or mx>.10+1e-12))

def pin_reader(previous):
    # Direct path verified in FIX03; no recursive table search or environment audit.
    def load(project,unit,original):
        item=previous[unit];p=project/f.STAGE16/'four_baselines'/'unit_runs'/unit/'unit_run_manifest.json'
        req(f.sha(p)==item['historical_manifest_sha256'],'FIX03 manifest changed '+unit)
        m=json.loads(p.read_text(encoding='utf-8-sig'));paths={}
        for role in ('center','all'):
            q=project/'output_npy_v1'/unit/'04_parcel_timeseries'/('parcel_center_timeseries_mean.npy' if role=='center' else 'parcel_all_timeseries_mean.npy')
            h=item['historical_inputs'][role]['historical_sha256']
            req(q.is_file() and f.sha(q)==h==m['formal_path_hashes'][role],'FIX03 input changed '+unit+' '+role)
            paths[role]=q
        return paths,item['historical_inputs'],m,p
    return load

def stats(items):
    req(bool(items),'empty eligible set')
    per=defaultdict(list)
    for r in items:per[r['case_uid']].append(int(r['event_detected']))
    req(all(len(x)==3 for x in per.values()),'incomplete positive event')
    sums=[sum(x) for x in per.values()];n=len(sums)
    return dict(positive_cases=n,positive_times=3*n,detected_times=sum(sums),event_time_detection=sum(sums)/(3*n),
                event_any=sum(x>=1 for x in sums)/n,event_majority=sum(x>=2 for x in sums)/n,event_complete=sum(x==3 for x in sums)/n)

def score_summary(records,clean,original,splits,thresholds):
    # All thresholds are frozen STEP02 values; no choice using fixed-dose events.
    ca={m:np.array([r['score'] for r in clean if r['method']==m and splits[r['case_uid']]=='calibration']) for m in M}
    te={m:np.array([r['score'] for r in clean if r['method']==m and splits[r['case_uid']]=='heldout_clean']) for m in M}
    og={m:np.array([r['score'] for r in original if r['method']==m]) for m in M}
    for m in M:req(len(ca[m])==3137 and len(te[m])==2810 and len(og[m])==576,'P0 denominator changed '+m)
    res=[]
    for row in thresholds:
        m=row['method'];q=float(row['target_quantile_burden']);th=float(row['threshold'])
        req(th==p0.quantile_higher(ca[m],1-q),'P0 threshold differs '+m+' '+str(q))
        c=float(np.mean(ca[m]>th));b=float(np.mean(te[m]>th));o=float(np.mean(og[m]>th))
        for val,col in ((c,'calibration_burden'),(b,'eval_burden'),(o,'eval_event_detection')):
            req(abs(val-float(row[col]))<1e-12,'P0 cached score reproduction differs '+m+' '+col)
        res.append((m,q,th,c,b))
    req(len(res)==505 and len({(r[0],r[1]) for r in res})==505,'P0 threshold grid incomplete')
    return res

def report(out,events,clean,original,audit,splits,thresholds):
    excluded={d:{r['case_uid'] for r in audit if r['delta']==d and r['clip_gate_fail']} for d in D}
    common=set().union(*excluded.values());results=[];calibrated=[];curves=[];units=[];boundary=[];orig_compare=[]
    params=score_summary(events,clean,original,splits,thresholds)
    tracks=('all_cases_descriptive','per_delta_clip_gate','common_5deltas_clip_gate')
    for d in D:
        for track in tracks:
            drop=set() if track==tracks[0] else excluded[d] if track==tracks[1] else common
            for m in M:
                pos=[r for r in events if r['delta']==d and r['method']==m and r['case_type']=='core_level_shift' and r['case_uid'] not in drop]
                cl=[r for r in clean if r['method']==m];st=stats(pos)
                tag=dict(delta_ndvi=-d,method=m,track=track,excluded_case_count=len(drop),excluded_core_cases=192-st['positive_cases'])
                results.append(dict(**tag,**st,clean_control_times=len(cl),background_burden=sum(r['clean_positive'] for r in cl)/len(cl)))
                bb=[r for r in events if r['delta']==d and r['method']==m and r['case_type']=='boundary_only' and r['case_uid'] not in drop]
                boundary.append(dict(**tag,boundary_cases=len(bb),incremental_alarm_times=sum(r['event_detected'] for r in bb)))
                if track==tracks[2]:
                    for u in sorted({r['unit'] for r in pos}):units.append(dict(**tag,unit=u,**stats([r for r in pos if r['unit']==u])))
                for mm,q,th,c,b in params:
                    if mm!=m:continue
                    x=[dict(r,event_detected=int(r['score']>th)) for r in pos];ss=stats(x)
                    record=dict(**tag,target_calibration_burden=q,threshold=th,calibration_burden=c,heldout_clean_burden=b,**ss)
                    curves.append(record)
                    if any(abs(q-target)<1e-12 for target in p0.TARGETS):calibrated.append(record)
    # Also give original MAD results on identical core subset to isolate exclusion effect.
    for m in M:
        for track,drop in [('all_cases_descriptive',set()),('common_5deltas_clip_gate',common)]:
            rr=[r for r in original if r['method']==m and r['case_uid'] not in drop]
            orig_compare.append(dict(method=m,track=track,**stats(rr)))
    for name,data in [('STEP04_fixed_threshold_summary.csv',results),('STEP04_calibrated_burden.csv',calibrated),('STEP04_curves.csv',curves),('STEP04_unit_summary.csv',units),('STEP04_boundary_summary.csv',boundary),('STEP04_original_mad_matched.csv',orig_compare),('STEP04_event_scores.csv',events),('STEP04_clean_scores.csv',clean),('STEP04_original_mad_scores.csv',original),('STEP04_clipping_audit.csv',audit)]:f.writecsv(out/name,data)
    # Descriptive attained-burden alignment: monotone curve, duplicate x -> maximum sensitivity; no extrapolation.
    diag=[];areas=[]
    for d in D:
        for m in M:
            rows=[r for r in curves if r['delta_ndvi']==-d and r['method']==m and r['track']==tracks[2]]
            by={}
            for r in rows:
                x=r['heldout_clean_burden'];by[x]=max(by.get(x,0),r['event_time_detection'])
            x=np.array(sorted(by));y=np.array([by[z] for z in x]);req(np.all(np.diff(y)>=-1e-12),'nonmonotone curve')
            for target in (.15,.20,.22,.30):
                value=float(np.interp(target,x,y)) if x[0]<=target<=x[-1] else None
                diag.append(dict(delta_ndvi=-d,method=m,actual_test_burden=target,interpolated_detection=value,interpretation='POST_HOC_DESCRIPTIVE_ONLY'))
            supported=bool(x[0]<=0.0 and x[-1]>=.30)
            xx=np.r_[0.,x[(x>0)&(x<.30)],.30]
            area=float(np.trapz(np.interp(xx,x,y),xx)/.30) if supported else None
            areas.append(dict(delta_ndvi=-d,method=m,burden_min=float(x[0]),burden_max=float(x[-1]),normalized_partial_area_0_30=area,interpretation='POST_HOC_DESCRIPTIVE_ONLY'))
    f.writecsv(out/'STEP04_actual_burden_descriptive.csv',diag)
    f.writecsv(out/'STEP04_partial_area_descriptive.csv',areas)
    return {str(d):sorted(excluded[d]) for d in D},sorted(common)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',default='/data/sy/BA-PRAD');ap.add_argument('--out',required=True);a=ap.parse_args()
    project=Path(a.base).resolve()/f.PROJECT_REL;out=Path(a.out).resolve();req(not out.exists(),'output already exists')
    prev=json.loads((E/'STEP03_P1_audit.json').read_text());req(prev['replay_576_each_method']=={m:576 for m in M},'prior FIX03 not passed')
    f.pinned_inputs=pin_reader({r['unit']:r for r in prev['model_fit']})
    idx,cases=f.read_frozen_case_index(project);req(f.sha(idx)==prev['full_source_sha256'],'original NPY pin differs from FIX03')
    root=project/f.STAGE15;maskroot=project/f.STAGE16
    old_events={key(r):r for r in f.readcsv(E/'P1_five_method_raw_events.csv')};old_clean={clean_key(r):r for r in f.readcsv(E/'P1_clean_control_original_threshold.csv')}
    old_audit={(r['case_uid'],round(float(r['delta']),2)):r for r in f.readcsv(E/'P1_fixed_delta_case_audit.csv')};req(len(old_audit)==1728,'prior clipping audit incomplete')
    splitrows=f.readcsv(E/'P0_case_splits.csv');splits={r['case_uid']:r['split'] for r in splitrows};req(len(splits)==576 and set(splits)=={r['case_uid'] for r in cases},'P0 split IDs changed')
    req(Counter(splits.values())==Counter(calibration=96,heldout_clean=96,event_evaluation=384),'P0 splits wrong')
    ev=[];cl=[];orig=[];audit=[];replay=Counter();checked_events=set();checked_clean=set();fits=[]
    for u in sorted({f.unit_of(r) for r in cases}):
        uc=[r for r in cases if f.unit_of(r)==u];req(len(uc)==96,'unit count');models,fit=f.build_iforest_models(project,u,uc);fits.append(fit)
        for r in uc:
            uid=r['case_uid'];typ=r['case_type'];tok=f.tok(uid);ur=root/'unit_runs'/u
            paths=[ur/'clean_cases'/f'clean_{tok}.npz',ur/'injected_cases'/f'injected_{tok}.npz',ur/'clean_reference_cache'/f'reference_{tok}.npz']
            for p,k in zip(paths,('clean_case_sha256','injected_case_sha256','reference_sha256')):req(f.sha(p)==r[k],'source hash differs '+uid+' '+k)
            with np.load(paths[0],allow_pickle=False) as c,np.load(paths[1],allow_pickle=False) as old:
                req(f.sval(c,'case_uid')==f.sval(old,'case_uid')==uid,'UID mismatch')
                nd=np.asarray(c['ndvi_clean'],float);inj=np.asarray(old['ndvi_injected'],float);center=np.asarray(c['center_mask'],bool);boundary=np.asarray(c['boundary_mask'],bool)
                gt=np.asarray(old['parcel_time_gt'],bool);evt=np.asarray(old['injection_time_gt'],bool);mask=np.asarray(old['injection_intended_mask'],bool)
                req(nd.shape==inj.shape==mask.shape and center.shape==(nd.shape[0],),'bad source shape')
                req(np.array_equal(c['time_columns'],old['time_columns']) and int(gt.sum())==(3 if typ=='core_level_shift' else 0),'GT/time mismatch')
                req(not np.any(mask&~np.asarray(c['valid_mask'],bool)) and not np.any(mask&~evt[None,:]),'mask changed')
                req(not mask.any() if typ=='clean_control' else mask.any() and not np.any(mask&~(center if typ=='core_level_shift' else boundary)[:,None]),'region mask changed')
                doses={}
                for d in D:
                    new,au=fixed(nd,mask,d);doses[d]=new;audit.append(dict(unit=u,case_uid=uid,case_type=typ,delta=d,**au))
                    if d<=.15:
                        aa=old_audit[(uid,d)]
                        for k in ('intended_n','clip_n','clip_ratio','max_time_clip_ratio','mean_realized_delta'):
                            req(abs(float(aa[k])-float(au[k]))<1e-9,'STEP02 dose audit changed '+uid+' '+k)
                originals={};clean_predictions={}
                for m in M:
                    with np.load(f.orig_mask_path(maskroot,m,u,uid),allow_pickle=False) as frozen:
                        req(f.sval(frozen,'case_uid')==uid and np.array_equal(frozen['time_columns'],c['time_columns']) and np.array_equal(frozen['parcel_time_gt'],gt),'frozen mask identity')
                        cs,cv=p0.ensure_score(frozen,'clean',m,.4);os,ov=p0.ensure_score(frozen,'injected',m,.4)
                        cp=np.asarray(frozen['clean_parcel_prediction'],bool);op=np.asarray(frozen['injected_parcel_prediction'],bool)
                        crop=int(float(r['crop_label']))
                        def predict(x):
                            if m=='BA-PRPAD':return ba_score(x,center,old)
                            if m=='IForestTime':return f.iforest_pred(x,center,frozen,models,crop)
                            return f.ref_method(x,center,frozen,m)
                        # Verify reconstructed IForest and original threshold while used, not a separate audit stage.
                        if m=='IForestTime':
                            for x,prefix in ((nd,'clean'),(inj,'injected')):
                                ss,pp,vv=predict(x);f.validate_score(ss,pp,vv,frozen,prefix,m,uid)
                        else:req(np.array_equal((cs>2)&cv,cp) and np.array_equal((os>2)&ov,op),'original score decision differs '+m+' '+uid)
                        originals[m]=(cs,cv,os,ov,cp,op)
                        if typ=='core_level_shift':
                            req(np.all(ov[gt]),'invalid original positives')
                            for t in np.flatnonzero(gt):orig.append(dict(unit=u,case_uid=uid,method=m,t_index=int(t),score=float(os[t]),event_detected=int(op[t])))
                        for d,new in doses.items():
                            if typ=='clean_control':continue
                            ns,npred,nv=predict(new);ns=np.asarray(ns,np.float32).astype(float)
                            req(np.all(nv[gt]) and np.isfinite(ns[gt]).all(),'invalid new positive')
                            cf=audit[-5+D.index(d)]['clip_gate_fail']
                            if typ=='core_level_shift':
                                result=[dict(unit=u,case_uid=uid,case_type=typ,delta=d,method=m,t_index=int(t),event_detected=int(npred[t]),clip_gate_fail=cf,score=float(ns[t])) for t in np.flatnonzero(gt)]
                            else:result=[dict(unit=u,case_uid=uid,case_type=typ,delta=d,method=m,t_index=-1,event_detected=int(((~cp)&npred&evt&nv&cv).sum()),clip_gate_fail=cf,score='')]
                            for rr in result:
                                if d<=.15:
                                    k=key(rr);o=old_events[k];req(int(o['event_detected'])==rr['event_detected'] and int(o['clip_gate_fail'])==cf,'FIX03 old dose replay mismatch '+str(k));checked_events.add(k)
                                ev.append(rr)
                        replay[m]+=1
                if typ=='clean_control':
                    valid=np.logical_and.reduce([originals[m][1] for m in M])
                    for m in M:
                        cs,cv,os,ov,cp,op=originals[m]
                        for t in np.flatnonzero(valid):
                            rr=dict(unit=u,case_uid=uid,time_index=int(t),method=m,clean_positive=int(cp[t]),score=float(cs[t]),split=splits[uid]);k=clean_key(rr)
                            req(int(old_clean[k]['clean_positive'])==rr['clean_positive'],'FIX03 clean mismatch '+str(k));checked_clean.add(k);cl.append(rr)
        print('STEP04_UNIT_DONE',u,dict(replay),flush=True);del models
    req(replay==Counter({m:576 for m in M}),'case coverage incomplete')
    req(len(checked_events)==len(old_events)==11520 and len(checked_clean)==len(old_clean)==29735,'FIX03 record coverage incomplete')
    req(len(ev)==19200 and len(audit)==2880 and len(orig)==2880,'STEP04 record count wrong')
    req(Counter({m:sum(r['event_detected'] for r in orig if r['method']==m) for m in M})==Counter(prev['frozen_core_hits_out_of_576']),'original hits changed')
    print('FIX03_THREE_DOSE_REPLAY_PASS',len(checked_events),'CLEAN_REPLAY_PASS',len(checked_clean),flush=True)
    out.mkdir(parents=True,exist_ok=False)
    exc,common=report(out,ev,cl,orig,audit,splits,f.readcsv(E/'P0_tradeoff_curve.csv'))
    summary=dict(status='STEP04_PASS',doses=D,original_case_count=576,method_case_count=dict(replay),old_event_records_replayed=len(checked_events),old_clean_records_replayed=len(checked_clean),event_rows=len(ev),clip_audit_rows=len(audit),excluded_per_dose=exc,excluded_common=common,p0_threshold_grid_replayed=505,model_fit=fits,source_index_sha256=f.sha(idx),evidence_sha256={p.name:f.sha(p) for p in E.iterdir() if p.is_file()},limits=['Fixed dose uses Stage15 identities/masks and NDVI floor -0.1; clipping thresholds remain 5% per case /10% per event time.','Original model.predict for IForest; P0 global score thresholds are separate protocol.','Thresholds from STEP02 calibration only; heldout clean burdens may differ; actual burden interpolation is post-hoc descriptive.','Clean controls are unlabeled natural observations; background burden not FPR.','No A4 or tau search, no independent real-damage validation.'])
    (out/'STEP04_audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False));print('STEP04_PASS',out,'excluded_common',len(common),flush=True)
if __name__=='__main__':main()
