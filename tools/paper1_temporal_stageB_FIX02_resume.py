#!/usr/bin/env python3
"""FIX02: resume Phase B with pinned cache and exact archived DEV references.
Requires the exact uploaded Stage A outputs and frozen STEP04/05/07 archives.
Primary calibration excludes all HOLD identities in BOTH reference modes.
Historical T0 score/grid/pAUC replay is a separate gate, never replaced.
"""
import argparse, hashlib, json, re, traceback, warnings
from pathlib import Path
import sys
import numpy as np
import pandas as pd

U=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
D=[.05,.10,.15,.20,.25]; Q=np.arange(101)/100
M=['BA','CS']; G=['T0_BA','T0_CS','T2_BA','T2_CS']
PINS={'target_reference_comparison.csv.gz':'e8f1f39a793fb8e2206b5c00c3beebf03f7ae6031de9aff6e817e896e0f94201','source_date_mapping.csv.gz':'004d4120ae810f2ed152d66abbe68438072d9e9a1f53ad6ecfb83ef33fe06478','archived_event_date_audit.csv':'189e50b16a34fde345fc1a6cf09f6cc3ddd8a97fe434e9ce05a67b37f328f349','source_sha256.csv':'fd33fc58ac6565f7eca499270255881c94076442c787b107cfc464ac5e5b775b','status.json':'0815ce76414a2dc66bd3b5b785d4dff1a30e16b75c9ed33c2f79739fb901b910'}

def req(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def dump(p,x):
    Path(p).write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
def norm_method(s):
    return s.map({'BA':'BA','CS':'CS','BA-PRPAD':'BA','BA_PRPAD':'BA','A4_Combined':'CS','BA-PRPAD-CS':'CS','BA-PRPAD-CS (Combined)':'CS'})
def normal_scores(d):
    d=d.copy(); d['method']=norm_method(d.method); d=d[d.method.notna()].copy()
    if 'raw_index' not in d:
        for k in ('time_index','t_index'):
            if k in d: d=d.rename(columns={k:'raw_index'});break
    if 'dose' in d and 'delta' not in d: d=d.rename(columns={'dose':'delta'})
    if 'delta_ndvi' in d and 'delta' not in d: d=d.rename(columns={'delta_ndvi':'delta'})
    if 'delta' in d: d['delta']=pd.to_numeric(d.delta).round(8)
    return d

def archived_dev(s5,expected_core):
    # Discover by exact schema, method set, cardinality, identity. Never choose by recency.
    clean=[];events=[]
    for p in sorted(s5.glob('*.csv*')):
        if not (p.name.endswith('.csv') or p.name.endswith('.csv.gz')):continue
        cols=set(pd.read_csv(p,nrows=0).columns)
        if not {'case_uid','method','score'}.issubset(cols) or not cols&{'time_index','t_index','raw_index'}:continue
        d=normal_scores(pd.read_csv(p,float_precision="round_trip"));
        if set(d.method)!=set(M):continue
        if 'split' in d and set(d.split)=={'calibration','heldout_clean'} and all(d[d.method==m].case_uid.nunique()==192 for m in M):
            if not d.duplicated(['case_uid','raw_index','method']).any():clean.append((p,d))
        if 'delta' in d:
            z=d[d.case_uid.isin(expected_core)&d.delta.isin(D)].copy()
            if len(z)==192*5*3*2 and not z.duplicated(['case_uid','raw_index','delta','method']).any():events.append((p,z))
    req(len(clean)==1 and len(events)==1,'STEP05 archive discovery ambiguous/missing: clean='+str([str(p) for p,_ in clean])+' events='+str([str(p) for p,_ in events]))
    return clean[0],events[0]

def stats(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        n=np.isfinite(a).sum(0); loc=np.nanmedian(a,axis=0); sig=1.4826*np.nanmedian(np.abs(a-loc),axis=0)
    return n,loc,sig

def vote(x,loc,sig,n):
    valid=np.isfinite(loc)&np.isfinite(sig)&(sig>0)&(n>=10)&np.isfinite(x).any(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med=np.nanmedian(x,axis=0); intra=1.4826*np.nanmedian(np.abs(x-med),axis=0)
    out=[]
    for scale in (sig,np.hypot(sig,intra)):
        z=np.full(x.shape,np.nan);np.divide(np.abs(x-loc),scale,out=z,where=np.isfinite(x)&valid[None,:]);z=z.astype(np.float32).astype(float)
        v=np.full(x.shape[1],np.nan)
        for t in np.flatnonzero(valid):
            a=z[:,t];a=a[np.isfinite(a)]; k=len(a)-int(np.ceil(.4*len(a)-1e-12));v[t]=np.partition(a,k)[k]
        req(np.array_equal(np.isfinite(v),valid),'score validity mismatch');out.append(v)
    return np.array(out).T

def score(x,refs):
    return np.column_stack([vote(x,*refs[t]) for t in ('T0','T2')])
def fixed(x,mask,d):
    y=x.copy(); y[mask]=np.maximum(x[mask]-d,-.1)
    clip=mask&(x-d<-.1); n=int(mask.sum());nc=int(clip.sum());den=mask.sum(0);rat=np.divide(clip.sum(0),den,out=np.zeros(len(den)),where=den>0)
    r=nc/n if n else 0.; mx=float(rat.max()) if len(rat) else 0.
    return y.astype(np.float32).astype(float),dict(intended_n=n,clip_n=nc,clip_ratio=r,max_time_clip_ratio=mx,clip_gate_fail=int(r>.05+1e-12 or mx>.10+1e-12))
def area(b,y):
    # Duplicate burden -> max detection; monotonic envelope; no extrapolation.
    b=np.r_[0.,np.asarray(b,float)];y=np.r_[0.,np.asarray(y,float)]
    if not np.isfinite(b).all() or not np.isfinite(y).all(): return np.nan
    i=np.argsort(b,kind='stable');b=b[i];y=y[i]; x,idx=np.unique(b,return_index=True);v=np.maximum.accumulate(np.maximum.reduceat(y,idx))
    if x[-1]<.30-1e-12:return np.nan
    k=x<.30; xx=np.r_[x[k],.30]; yy=np.r_[v[k],np.interp(.30,x,v)];return float(np.sum(np.diff(xx)*(yy[1:]+yy[:-1])*.5)/.30)
def thresholds(v):return np.quantile(np.asarray(v,float),1-Q,method='higher')
def matrix(df,ids,cols,th):
    # All selected rows count in denominator; nonfinite or ineligible scores are misses.
    counts=[]; ns=[]
    for uid in ids:
        s=df[df.case_uid==uid];ns.append(len(s));a=[]
        for c,t in zip(cols,th):
            v=s[c].to_numpy(float);v=np.sort(v[np.isfinite(v)]);a.append(len(v)-np.searchsorted(v,t,side='right'))
        counts.append(a)
    return np.asarray(counts,float),np.asarray(ns,float)
def weights(df,ids,B,rng):
    unit=df.drop_duplicates('case_uid').set_index('case_uid').loc[ids,'unit'].to_numpy();w=np.zeros((B,len(ids)),dtype=float)
    for u in np.unique(unit):
        ix=np.flatnonzero(unit==u);w[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=B)
    return w

def compare_archive(archive,new,key,label,scorecols):
    s=new.melt(id_vars=key,value_vars=scorecols,var_name='method',value_name='replay');s['method']=s.method.str.rsplit('_',n=1).str[-1]
    z=archive.merge(s,on=key+['method'],how='left',validate='one_to_one',indicator=True)
    req((z._merge=='both').all(),label+' missing replay keys')
    x=z.score.to_numpy(float);y=z.replay.to_numpy(float); req(np.array_equal(np.isfinite(x),np.isfinite(y)),label+' validity mismatch')
    a=np.isfinite(x);diff=np.abs(x[a]-y[a]); maxerr=float(diff.max()) if len(diff) else 0.
    if not np.array_equal(x[a],y[a]):
        print('REPLAY_MISMATCH',label,z.loc[a].iloc[np.argsort(diff)[-5:]][key+['method','score','replay']].to_string(index=False),flush=True)
        raise RuntimeError(label+' score mismatch max='+str(maxerr))
    return dict(label=label,rows=len(z),finite=int(a.sum()),max_abs=maxerr)

def run(a):
    global Q
    req(a.bootstrap==10000,'diagnostic uses frozen 10000 bootstrap replicates')
    base=a.base.resolve();out=a.out.resolve();A=a.stagea.resolve();req(out.parent==base and out.name.startswith('PAPER1_TEMPORAL_STAGEB_FIX02_'),'unsafe output');req(out.is_dir() and all(p.name in ('audit.pid','audit.log') for p in out.iterdir()),'output not fresh')
    root=base/'baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1';project=root.parent
    H=base/'STEP07_final_holdout_v1/run_20261129_202816_20308/A_E_holdout';S4=base/'supplement_P0_P1/STEP04_20261129_135620_17320/five_doses';S5=base/'supplement_P0_P1/STEP05_PATHA_20261129_160229_43278/results'
    inputs={}
    def pin(p,expected=None):
        p=Path(p);h=sha(p);req(expected is None or h==expected,'SHA mismatch '+str(p));inputs[str(p)]=h;return p
    for name,h in PINS.items():pin(A/name,h)
    req(json.loads((A/'status.json').read_text())['status']=='STAGE_A_COMPLETE','stage A not complete')
    for row in pd.read_csv(A/'source_sha256.csv').itertuples():pin(row.path,row.sha256)
    f=pd.read_csv(A/'target_reference_comparison.csv.gz');dates=pd.read_csv(A/'source_date_mapping.csv.gz');eventmeta=pd.read_csv(A/'archived_event_date_audit.csv');req(len(f)==43327 and f.event_slot.sum()==2304 and f.case_uid.nunique()==1152 and not f.duplicated(['case_uid','raw_index']).any(),'stage A identity')
    dev=f[f.cohort=='DEV'];hold=f[f.cohort=='HOLD'];hc=hold.drop_duplicates('case_uid');holdids=set((u.split('_')[1],int(pid)) for u,pid in zip(hc.unit,hc.parcel_id));req(len(holdids)==576,'HOLD identities')
    (cp,dc),(ep,de)=archived_dev(S5,set(dev.loc[dev.case_type=='core_level_shift','case_uid']));pin(cp);pin(ep);print('DEV_ARCHIVES',cp,ep,flush=True)
    req(len(dc)==2*5947,'DEV historical matched-clean score count');req(set(map(tuple,dc[dc.method=='BA'][['case_uid','raw_index','split']].to_numpy()))==set(map(tuple,dc[dc.method=='CS'][['case_uid','raw_index','split']].to_numpy())),'DEV historical BA/CS clean key mismatch');calids=set(dc.loc[dc.split=='calibration','case_uid']);bgids=set(dc.loc[dc.split=='heldout_clean','case_uid']);req(len(calids)==len(bgids)==96 and not calids&bgids and calids|bgids==set(dev.loc[dev.case_type=='clean_control','case_uid']),'calibration identities')
    he=[];hb=[];clips=[]
    c=pd.read_csv(pin(S4/'STEP04_clipping_audit.csv'));c['cohort']='DEV';clips.append(c)
    for u in U:
        he.append(normal_scores(pd.read_csv(pin(H/u/'event_scores.csv.gz'),float_precision='round_trip')));hb.append(normal_scores(pd.read_csv(pin(H/u/'background_scores.csv.gz'),float_precision='round_trip')));c=pd.read_csv(pin(H/u/'clipping.csv'));c['cohort']='HOLD';clips.append(c)
    he=pd.concat(he,ignore_index=True);hb=pd.concat(hb,ignore_index=True);clip=pd.concat(clips,ignore_index=True);clip['delta']=clip.delta.round(8)
    req(len(clip)==5760 and not clip.duplicated(['case_uid','delta']).any(),'clip archive count'); clipidx=clip.set_index(['case_uid','delta'])
    oldgrid=normal_scores(pd.read_csv(pin(H/'threshold_grid.csv'),float_precision='round_trip'));req(len(oldgrid)==202 and all(np.allclose(oldgrid[oldgrid.method==m].sort_values('q').q,Q,atol=1e-12,rtol=0) for m in M),'old thresholds'); Q=oldgrid[oldgrid.method=='BA'].sort_values('q').q.to_numpy(float);req(np.array_equal(Q,oldgrid[oldgrid.method=='CS'].sort_values('q').q.to_numpy(float)),'archived q grids differ'); oldth=np.array([oldgrid[oldgrid.method==m].sort_values('q').threshold.to_numpy() for m in M])
    # FIX02: preserve failed cache as immutable input, using hashes printed by FIX01.
    failed=a.failed.resolve()
    req(failed.parent==base and failed.name=='PAPER1_TEMPORAL_STAGEB_eR2Wuxcf' and failed!=out,'unexpected failed cache')
    cachepins={
        'clean_scores.csv.gz':'0789c0a3ac0f0114da403c572acbf70db66530572f82e484594bcc245f6f000f',
        'event_scores.csv.gz':'2775c5d563579da291b6b558a8c660d95ba85ce5ec7c7abdcd59c3013016d928',
        'clipping_replay.csv':'aa94ea9a8d3bd5a682f84ee975f789f8902504aed70d7b8d1cec4506328c283c',
        'boundary_invariance.csv':'b5049c9c57671aba749f82f6f9613c20cdc7b46249b9a021d1fc3b0d7ec38d3a',
        'reference_pool_audit.csv':'e30672ddf0e4f49623faa157bd52ee443a0adf026640973891094b4e939e1552'}
    for name,h in cachepins.items():pin(failed/name,h)
    read=lambda p:pd.read_csv(p,float_precision='round_trip')
    c=read(failed/'clean_scores.csv.gz');e=read(failed/'event_scores.csv.gz'); cr=read(failed/'clipping_replay.csv');bi=read(failed/'boundary_invariance.csv');pools=read(failed/'reference_pool_audit.csv')
    req(len(c)==13665 and len(e)==11520 and not c.duplicated(['case_uid','raw_index']).any() and not e.duplicated(['case_uid','raw_index','delta']).any(),'cache scores cardinality')
    req(len(cr)==5760 and len(bi)==1920 and not cr.duplicated(['case_uid','delta']).any() and not bi.duplicated(['case_uid','delta']).any() and pd.api.types.is_bool_dtype(bi.pass_invariant) and bi.pass_invariant.all(),'cache clip/boundary cardinality')
    req(len(pools)==6 and set(pools.unit)==set(U) and pools.excluded.sum()==593 and pools.strict_pool.sum()==130935,'cache pools')
    for u in U:
        au=json.loads(pin(H/u/'audit.json').read_text());q=pools[pools.unit==u].iloc[0];req(int(q.excluded)==au['reference_excluded'] and int(q.strict_pool)==au['fit_rows'],'pool mismatch '+u)
    # Recheck every cached clipping field against the frozen archives.
    fields=['intended_n','clip_n','clip_ratio','max_time_clip_ratio','clip_gate_fail']
    z=cr.merge(clip[['case_uid','delta']+fields],on=['case_uid','delta'],suffixes=('_cache','_old'),validate='one_to_one')
    req(len(z)==5760 and all(np.allclose(z[k+'_cache'],z[k+'_old'],atol=1e-10,rtol=0) for k in fields),'cached clipping mismatch')
    # Exact keys against Stage A (including all scheduled events, not just archived positives).
    key=['case_uid','raw_index']; ce=f[f.case_type=='clean_control'][key+['cohort','unit','case_type']]; ee=f[f.event_slot][key+['cohort','unit','case_type']].merge(pd.DataFrame({'delta':D}),how='cross')
    for left,right,keys in [(c,ce,key),(e,ee,key+['delta'])]:
        ks=keys+['cohort','unit','case_type'];req(len(left)==len(right) and len(left.merge(right,on=ks,validate='one_to_one'))==len(right),'cached score identity mismatch')
    c0=c.copy(deep=True);e0=e.copy(deep=True)
    devpath=pin(root/'12_semisynthetic_benchmark_v1/generated_cases_v1/full_generated_case_index.csv','8b01da3f1495d6feb006f1b22c45f1edb7a2cfc0a819e8fcd3d498d415eec7d6')
    plan=read(devpath);req(len(plan)==576 and plan.case_uid.nunique()==576 and set(plan.case_uid)==set(dev.case_uid),'DEV plan mismatch')
    # Frozen index paths may still name the original Windows machine. Resolve only by
    # exact basename, within the archived unit directory; require content SHA256.
    archive_root=devpath.parent
    def frozen_file(row,pathkey,hashkey,subdir):
        name=str(row[pathkey]).replace(chr(92),'/').split('/')[-1]
        unit=str(row['year'])+'_'+str(row['region']).replace('31T','T',1)
        req(unit in U,'invalid unit '+unit)
        q=archive_root/'unit_runs'/unit/subdir/name
        if not q.is_file():
            found=list(archive_root.rglob(name));req(len(found)==1,'missing/ambiguous archive '+name+' '+str(found[:4]));q=found[0]
        req(q.resolve().is_relative_to(archive_root.resolve()),'unsafe historical archive path')
        return pin(q,str(row[hashkey]))
    cols=['historical_T0_BA','historical_T0_CS']; c=c.set_index(key);e=e.set_index(key+['delta']);audit=[]
    for j,row in enumerate(plan.to_dict('records'),1):
        uid=row['case_uid']; typ=row['case_type'];t=dev[dev.case_uid==uid].sort_values('raw_index');n=len(t);req(n>0 and t.raw_index.tolist()==list(range(n)) and t.case_type.eq(typ).all(),'DEV target identity '+uid)
        pc=frozen_file(row,'clean_case_path','clean_case_sha256','clean_cases');pi=frozen_file(row,'injected_case_path','injected_case_sha256','injected_cases');pr=frozen_file(row,'reference_path','reference_sha256','clean_reference_cache')
        with np.load(pc,allow_pickle=False) as clean,np.load(pi,allow_pickle=False) as old,np.load(pr,allow_pickle=False) as ref:
            def sval(a,k):return str(np.asarray(a[k]).item())
            req(sval(clean,'case_uid')==sval(old,'case_uid')==uid,'historical NPZ UID '+uid)
            nd=np.asarray(clean['ndvi_clean'],float);center=np.asarray(clean['center_mask'],bool);mask=np.asarray(old['injection_intended_mask'],bool);gt=np.asarray(old['parcel_time_gt'],bool);evt=np.asarray(old['injection_time_gt'],bool)
            req(nd.shape[:-1]==center.shape and mask.shape==nd.shape and nd.shape[-1]>=n and np.array_equal(clean['time_columns'],old['time_columns']),'historical NPZ shape '+uid)
            x=nd[center];loc=np.asarray(old['reference_median'],float);sig=np.asarray(old['reference_sigma_raw'],float);count=np.asarray(old['reference_valid_count'],int)
            req(loc.shape==sig.shape==count.shape==(nd.shape[-1],),'reference shape '+uid)
            req(gt.shape==evt.shape==(nd.shape[-1],),'event mask shape '+uid)
            win=np.flatnonzero(evt);req(np.array_equal(win,t.loc[t.event_slot,'raw_index'].to_numpy(int)) and int(gt.sum())==(3 if typ=='core_level_shift' else 0),'archived window mismatch '+uid)
            if typ=='core_level_shift':req(np.array_equal(gt,evt),'core event mismatch '+uid)
            if typ=='clean_control':req(not mask.any(),'clean mask nonempty '+uid)
            oldscore=vote(x,loc,sig,count)
            req(np.array_equal(np.isfinite(oldscore[:n,0]),t.T0_valid.to_numpy(bool)),'historical T0 validity changed '+uid)
            req(not np.isfinite(oldscore[n:]).any(),'unexpected valid padding '+uid)
            audit.append(dict(case_uid=uid,unit=t.iloc[0].unit,case_type=typ,reference_loc_dtype=str(old['reference_median'].dtype),reference_sigma_dtype=str(old['reference_sigma_raw'].dtype),max_loc_diff=float(np.max(np.abs(loc[:n]-t.T0_loc.to_numpy(float))[np.isfinite(loc[:n])&np.isfinite(t.T0_loc)])) if (np.isfinite(loc[:n])&np.isfinite(t.T0_loc)).any() else np.nan,clean_sha256=inputs[str(pc)],injected_sha256=inputs[str(pi)],reference_sha256=inputs[str(pr)]))
            if typ=='clean_control':
                idx=[(uid,i) for i in range(n)];c.loc[idx,cols]=oldscore[:n]
            else:
                # Historical fixed() acts on all intended pixels; flatten spatial axes only.
                nd2=nd.reshape(-1,nd.shape[-1]);mask2=mask.reshape(nd2.shape)
                req(np.all(np.isfinite(nd2[mask2])),'nonfinite intended injection '+uid)
                for d in D:
                    new,cl=fixed(nd2,mask2,d);ar=clipidx.loc[(uid,d)];req(all(abs(float(cl[k])-float(ar[k]))<=1e-10 for k in cl),'historical NPZ clipping '+uid+' '+str(d))
                    scores=vote(new[center.ravel()],loc,sig,count)
                    if typ=='boundary_only':req(np.array_equal(scores,oldscore,equal_nan=True),'historical boundary changed '+uid)
                    e.loc[[(uid,int(i),d) for i in win],cols]=scores[win]
        if j%48==0:print('DEV_ARCHIVED_REFERENCE_REPLAY',j,'/576',flush=True)
    c=c.reset_index()[c0.columns];e=e.reset_index()[e0.columns]
    for x,y in [(c,c0),(e,e0)]:
        req(x.drop(columns=cols).equals(y.drop(columns=cols)),'main cached scores or keys changed')
        req(x[x.cohort=='HOLD'].equals(y[y.cohort=='HOLD']),'HOLD cached values changed')
    pd.DataFrame(audit).to_csv(out/'dev_frozen_reference_replay.csv',index=False)
    c.to_csv(out/'clean_scores.csv.gz',index=False);e.to_csv(out/'event_scores.csv.gz',index=False)
    # Copy byte-identical evidence into the new run, never overwrite failed cache.
    import shutil
    for name in ['clipping_replay.csv','boundary_invariance.csv','reference_pool_audit.csv']:shutil.copyfile(failed/name,out/name)
    replays=[]
    print('FIX02_ARCHIVED_REFERENCE_REPLAY_COMPLETE',len(audit),flush=True)
    sc=['historical_T0_BA','historical_T0_CS']; replays.append(compare_archive(dc,c,['case_uid','raw_index'],'DEV clean',sc));replays.append(compare_archive(de,e,['case_uid','raw_index','delta'],'DEV core',sc));replays.append(compare_archive(hb,c,['case_uid','raw_index'],'HOLD clean',sc));replays.append(compare_archive(he,e,['case_uid','raw_index','delta'],'HOLD event',sc))
    # Historical full calibration replay; archive only, no tuning.
    arcal=dc[dc.split=='calibration'];rth=np.array([thresholds(arcal[arcal.method==m].score) for m in M]);req(np.allclose(rth,oldth,atol=1e-12,rtol=0),'historical threshold grid mismatch')
    pd.DataFrame(replays).to_csv(out/'T0_replay.csv',index=False);print('T0_SCORE_AND_GRID_REPLAY_PASS',replays,flush=True)
    # Historical pAUC replay on exact original six-method support and denominator.
    def common_flag(d,keys):
        req('common_valid' in d and pd.api.types.is_bool_dtype(d.common_valid),'missing/nonboolean archived common_valid');q=d.groupby(keys).common_valid.agg(['min','max']).reset_index();req((q['min']==q['max']).all(),'historical validity inconsistent');return q[keys+['min']].rename(columns={'min':'archived_common'})
    hk=['case_uid','raw_index'];ek=hk+['delta'];hf=common_flag(hb,hk);ef=common_flag(he,ek)
    cb=c[c.cohort=='HOLD'].merge(hf,on=hk,validate='one_to_one');ee=e[(e.cohort=='HOLD')&(e.case_type=='core_level_shift')].merge(ef,on=ek,validate='one_to_one');req(len(ee)==2880 and len(cb)==len(c[c.cohort=='HOLD']),'historical core/background slots')
    allbad=set(clip.loc[clip.clip_gate_fail==1,'case_uid']);req(len(set(dev.loc[dev.case_type=='core_level_shift','case_uid'])-allbad)==146 and len(set(hold.loc[hold.case_type=='core_level_shift','case_uid'])-allbad)==103,'frozen common five cohort mismatch');pos=ee[~ee.case_uid.isin(allbad)].copy();bg=cb[cb.archived_common].copy();req(pos.case_uid.nunique()==103 and bg.case_uid.nunique()==192,'historical cohort counts')
    hist=[]
    for d in D:
        p=pos[pos.delta==d].copy();p.loc[~p.archived_common,sc]=np.nan
        bb=np.array([(bg[k].to_numpy()[:,None]>t).mean(0) for k,t in zip(sc,oldth)]);yy=np.array([(p[k].to_numpy()[:,None]>t).mean(0) for k,t in zip(sc,oldth)])
        hist.extend(dict(delta=d,method=m,pauc=area(b,y)) for m,b,y in zip(M,bb,yy))
    historical=pd.DataFrame(hist);ref=normal_scores(pd.read_csv(pin(H/'pauc.csv'),float_precision='round_trip'));ref=ref[(ref.track=='common_5deltas_clip_gate')&(ref.unit=='ALL')];j=historical.merge(ref[['delta','method','pauc']],on=['delta','method'],suffixes=('_new','_old'),validate='one_to_one');j.to_csv(out/'historical_pauc_replay.csv',index=False);req(len(j)==10 and np.allclose(j.pauc_new,j.pauc_old,atol=1e-10,rtol=0),'historical pAUC replay mismatch; inspect historical_pauc_replay.csv')
    # Same calibration slots in both protocols. Strict refs exclude HOLD in both T0/T2.
    calkeys=arcal[arcal.method=='BA'][hk];cal=c.merge(calkeys,on=hk,validate='one_to_one');req(len(cal)==len(calkeys),'calibration merge');cal=cal[np.isfinite(cal[G]).all(axis=1)];req(cal.case_uid.nunique()==96,'lost entire calibration case');th=np.array([thresholds(cal[k]) for k in G]);pd.DataFrame([dict(group=k,q=q,threshold=v) for k,t in zip(G,th) for q,v in zip(Q,t)]).to_csv(out/'strict_threshold_grid.csv',index=False)
    # DEV backgrounds: original matched control slots. HOLD: original six-method common-valid backgrounds.
    db=c.merge(dc[(dc.method=='BA')&(dc.split=='heldout_clean')][hk],on=hk,validate='one_to_one');dp=e[(e.cohort=='DEV')&(e.case_type=='core_level_shift')].copy();dp['archived_common']=True
    report=[];curves=[];boot=[];support=[]
    rng=np.random.default_rng(70729)
    for cohort,b0,p0 in [('DEV',db,dp),('HOLD',bg,ee)]:
        b=b0[np.isfinite(b0[G]).all(axis=1)].copy();req(b.case_uid.nunique()==b0.case_uid.nunique(),'entire background case lost')
        support.append(dict(cohort=cohort,kind='background',planned=len(b0),common=len(b),cases=b.case_uid.nunique()))
        for track in ('all_cases','per_dose','common_five'):
            for subset in ('planned_event','common_event'):
                for unit in ['ALL']+U:
                    bb=b if unit=='ALL' else b[b.unit==unit];bids=sorted(bb.case_uid.unique());bm,bn=matrix(bb,bids,G,th);bw=weights(bb,bids,a.bootstrap,rng) if track=='common_five' and unit=='ALL' else None;bc=bm.sum(0)/bn.sum();Bcur=(bw@bm.reshape(len(bids),-1)).reshape(-1,4,len(Q))/(bw@bn)[:,None,None] if bw is not None else None
                    shared=None;allboot=[];allpoint=[]
                    for d in D:
                        bad=set() if track=='all_cases' else allbad if track=='common_five' else set(clip.loc[(clip.delta==d)&(clip.clip_gate_fail==1),'case_uid']);p=p0[(p0.delta==d)&~p0.case_uid.isin(bad)].copy();p=p if unit=='ALL' else p[p.unit==unit];p.loc[~p.archived_common,G]=np.nan; ok=np.isfinite(p[G]).all(axis=1);nplan=len(p)
                        if subset=='common_event':p=p[ok]
                        if len(p)==0:continue
                        # Keep full planned case universe in bootstrap, even if all slots missing in common-event mode.
                        pids=sorted(p0[(p0.delta==d)&~p0.case_uid.isin(bad)&((p0.unit==unit) if unit!='ALL' else True)].case_uid.unique());pm,pn=matrix(p,pids,G,th);yc=pm.sum(0)/pn.sum();v=np.array([area(x,y) for x,y in zip(bc,yc)]);gain0=v[1]-v[0];gain2=v[3]-v[2];change=gain2-gain0
                        report.append(dict(cohort=cohort,track=track,subset=subset,unit=unit,delta=d,planned=nplan,common=int(ok.sum()),evaluated=len(p),background=len(bb),**dict(zip(G,v)),gain_T0=gain0,gain_T2=gain2,delta_gain=change))
                        if unit=='ALL':
                            for k,x,y in zip(G,bc,yc):curves.extend(dict(cohort=cohort,track=track,subset=subset,delta=d,group=k,q=q,burden=xx,detection=yy) for q,xx,yy in zip(Q,x,y))
                        if bw is not None:
                            if shared is None:shared=(pids,weights(p0,pids,a.bootstrap,rng))
                            req(pids==shared[0],'common five case universe changed');pw=shared[1];den=pw@pn;Y=(pw@pm.reshape(len(pids),-1)).reshape(-1,4,len(Q))/np.where(den>0,den,np.nan)[:,None,None];vv=np.array([[area(x,y) for x,y in zip(bc_,yc_)] for bc_,yc_ in zip(Bcur,Y)]);g0=vv[:,1]-vv[:,0];g2=vv[:,3]-vv[:,2];allboot.append(np.column_stack([g0,g2,g2-g0]));allpoint.append([gain0,gain2,change])
                    if bw is not None and len(allboot)==5:
                        for d,rep,point in zip(D+['mean'],allboot+[np.mean(allboot,axis=0)],allpoint+[np.mean(allpoint,axis=0)]):
                            for i,k in enumerate(['gain_T0','gain_T2','delta_gain']):
                                z=rep[:,i];z=z[np.isfinite(z)];lo,hi=np.quantile(z,[.025,.975]) if len(z) else [np.nan,np.nan];boot.append(dict(cohort=cohort,track=track,subset=subset,dose=d,metric=k,estimate=point[i],ci_low=lo,ci_high=hi,supported=len(z),replicates=a.bootstrap))
    r=pd.DataFrame(report);r.to_csv(out/'paired_pauc.csv',index=False);pd.DataFrame(curves).to_csv(out/'curves.csv.gz',index=False);pd.DataFrame(boot).to_csv(out/'bootstrap.csv',index=False);pd.DataFrame(support+[dict(cohort='DEV',kind='calibration',planned=len(calkeys),common=len(cal),cases=96)]).to_csv(out/'support.csv',index=False)
    mean=r.groupby(['cohort','track','subset','unit'])[G+['gain_T0','gain_T2','delta_gain']].agg(lambda x:x.mean() if len(x)==5 and x.notna().all() else np.nan).reset_index();mean.to_csv(out/'five_dose_mean.csv',index=False)
    for p,h in inputs.items():req(sha(p)==h,'input changed '+p)
    pd.DataFrame([dict(path=p,sha256=h) for p,h in inputs.items()]).to_csv(out/'input_sha256.csv',index=False)
    print(mean[(mean.track=='common_five')&(mean.unit=='ALL')].to_string(index=False),flush=True)
    dump(out/'status.json',dict(status='STAGE_B_COMPLETE',historical_score_grid_pauc_replay=True,resume_source=str(failed),bootstrap=a.bootstrap,primary='HOLD/common_five/planned_event; common background support; fixed original events; strict matched calibration excluding HOLD identities',limits=['FIX02 main four-group scores reused byte-pinned failed-run cache; not independently regenerated in this run.','Historical DEV scores recomputed using SHA-pinned Stage15 arrays; HOLD cache unchanged.','Not a corrected chronological event benchmark.','DEV results exploratory.','Historical and strict-calibration T0 are separately reported; no claim that their thresholds are identical.','Bootstrap conditional on frozen common calibration slots; no calibration resampling.','Common-event sensitivity conditions on available scores; planned-event denominator counts invalid as misses.','No other baseline refits or paper writing.']))
    print('STAGE_B_PAIRED_IMPACT_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--stagea',type=Path,required=True);p.add_argument('--failed',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--bootstrap',type=int,default=10000);a=p.parse_args()
    try:run(a)
    except Exception:
        traceback.print_exc();raise
