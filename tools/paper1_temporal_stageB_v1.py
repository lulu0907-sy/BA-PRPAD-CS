#!/usr/bin/env python3
"""Read-only Phase B, frozen event indices, paired T0/T2 BA/CS impact.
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
        d=normal_scores(pd.read_csv(p));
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
    if not np.allclose(x[a],y[a],rtol=0,atol=1e-6):
        print('REPLAY_MISMATCH',label,z.loc[a].iloc[np.argsort(diff)[-5:]][key+['method','score','replay']].to_string(index=False),flush=True)
        raise RuntimeError(label+' score mismatch max='+str(maxerr))
    return dict(label=label,rows=len(z),finite=int(a.sum()),max_abs=maxerr)

def run(a):
    global Q
    req(a.bootstrap==10000,'diagnostic uses frozen 10000 bootstrap replicates')
    base=a.base.resolve();out=a.out.resolve();A=a.stagea.resolve();req(out.parent==base and out.name.startswith('PAPER1_TEMPORAL_STAGEB_'),'unsafe output');req(out.is_dir() and all(p.name in ('audit.pid','audit.log') for p in out.iterdir()),'output not fresh')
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
        he.append(normal_scores(pd.read_csv(pin(H/u/'event_scores.csv.gz'))));hb.append(normal_scores(pd.read_csv(pin(H/u/'background_scores.csv.gz'))));c=pd.read_csv(pin(H/u/'clipping.csv'));c['cohort']='HOLD';clips.append(c)
    he=pd.concat(he,ignore_index=True);hb=pd.concat(hb,ignore_index=True);clip=pd.concat(clips,ignore_index=True);clip['delta']=clip.delta.round(8)
    req(len(clip)==5760 and not clip.duplicated(['case_uid','delta']).any(),'clip archive count'); clipidx=clip.set_index(['case_uid','delta'])
    oldgrid=normal_scores(pd.read_csv(pin(H/'threshold_grid.csv'),float_precision='round_trip'));req(len(oldgrid)==202 and all(np.allclose(oldgrid[oldgrid.method==m].sort_values('q').q,Q,atol=1e-12,rtol=0) for m in M),'old thresholds'); Q=oldgrid[oldgrid.method=='BA'].sort_values('q').q.to_numpy(float);req(np.array_equal(Q,oldgrid[oldgrid.method=='CS'].sort_values('q').q.to_numpy(float)),'archived q grids differ'); oldth=np.array([oldgrid[oldgrid.method==m].sort_values('q').threshold.to_numpy() for m in M])
    sys.path.insert(0,str(project));from npy_table_io import read_table
    allclean=[];allevent=[];cliprows=[];boundary=[];replays=[];pools=[]
    for u in U:
        print('UNIT_START',u,flush=True); unit=f[f.unit==u];z=read_table(root/u/'04_parcel_timeseries/parcel_center_timeseries_median.npy').reset_index(drop=True);z['file']=z.file.astype(str).str.replace('\\','/',regex=False).str.split('/').str[-1];z['file']=z.file.map(lambda v:v if v.endswith('.nc') else v+'.nc');z['parcel_id']=z.parcel_id.astype(int);z['crop_label']=z.crop_label.astype(int);req(not z.duplicated(['file','parcel_id']).any(),'Stage4 duplicate')
        cols=sorted([c for c in z if re.fullmatch(r't\d+',str(c))],key=lambda k:int(k[1:]));X=z[cols].to_numpy(float);X[~np.isfinite(X)]=np.nan
        dm={r.file:r.dates.split('|') for r in dates[dates.unit==u].itertuples()};days=sorted({s[:10] for seq in dm.values() for s in seq});dayidx={d:i for i,d in enumerate(days)};Y=np.full((len(z),len(days)),np.nan);maps={}
        for file,ix in z.groupby('file').indices.items():
            ds=[s[:10] for s in dm[file]]; req(len(ds)==len(set(ds)),'duplicate calendar date');ii=np.array([dayidx[s] for s in ds]);Y[np.ix_(ix,ii)]=X[np.ix_(ix,np.arange(len(ii)))];maps[file]=ii
        allow=np.array([(u.split('_')[1],p) not in holdids for p in z.parcel_id]); lookup={(r.file,int(r.parcel_id)):i for i,r in enumerate(z.itertuples())}; crops=z.crop_label.to_numpy()
        au=json.loads((H/u/'audit.json').read_text());req((~allow).sum()==au['reference_excluded'],'reference exclusion count');pools.append(dict(unit=u,pool=len(z),excluded=int((~allow).sum()),strict_pool=int(allow.sum())))
        for file,ff in unit.groupby('file',sort=True):
            path=root/u/'03_pixel_timeseries/chunks'/(Path(file).stem+'.npy');digest=pin(path); arr=np.load(path,allow_pickle=False,mmap_mode='r');pc=sorted([c for c in arr.dtype.names if re.fullmatch(r't\d+',str(c))],key=lambda k:int(k[1:]));
            # HOLD chunks have archived content hashes. Compare by basename, fail if ambiguous.
            if (ff.cohort=='HOLD').any():
                hs=[h for p,h in au['stage3_hashes'].items() if str(p).replace('\\','/').split('/')[-1]==path.name];req(len(hs)==1 and inputs[str(path)]==hs[0],'HOLD Stage3 pin '+str(path))
            for uid,t in ff.groupby('case_uid',sort=True):
                t=t.sort_values('raw_index');r=t.iloc[0];n=len(t);req(t.raw_index.tolist()==list(range(n)) and n<=len(pc),'time index');i=lookup[(file,int(r.parcel_id))];sel=arr[arr['parcel_id']==int(r.parcel_id)];req(len(sel)>0 and set(sel['crop_label'].astype(int))=={int(r.crop_label)},'pixel/crop mismatch '+uid)
                x=np.column_stack([sel[k] for k in pc[:n]]).astype(np.float32).astype(float);ce=sel['pixel_type'].astype(str)=='center';ed=sel['pixel_type'].astype(str)=='boundary';req((ce|ed).all() and ce.any() and ed.any() and not (ce&ed).any(),'pixel labels')
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning); med=np.nanmedian(x[ce],axis=0)
                req(np.allclose(med,X[i,:n],atol=2e-5,rtol=2e-5,equal_nan=True),'Stage3/4 median mismatch '+uid)
                original={k:(t[k+'_loc'].to_numpy(float),t[k+'_sigma'].to_numpy(float),t[k+'_n'].to_numpy(int)) for k in ('T0','T2')}
                strict=original
                if r.cohort=='DEV':
                    mask=allow&(crops==int(r.crop_label));mask[i]=False
                    ns,loc,sig=stats(X[mask,:n]);ns2,loc2,sig2=stats(Y[mask][:,maps[file]])
                    strict={'T0':(loc,sig,ns),'T2':(loc2,sig2,ns2)}
                def scored(nd):
                    orig=score(nd[ce],original);v=score(nd[ce],strict)
                    # Old invalid observations cannot re-enter the primary comparison.
                    v[~np.isfinite(orig[:,0]),:]=np.nan
                    return orig,v
                old,v=scored(x);req(np.array_equal(np.isfinite(old[:,0]),t.T0_valid.to_numpy(bool)) and np.array_equal(np.isfinite(old[:,2]),t.T2_valid.to_numpy(bool)),'Stage A clean validity replay '+uid);meta=dict(cohort=r.cohort,unit=u,case_uid=uid,case_type=r.case_type)
                def record(j,old,v):return dict(**meta,raw_index=int(j),**dict(zip(G,v[j])),historical_T0_BA=old[j,0],historical_T0_CS=old[j,1])
                if r.case_type=='clean_control':
                    for j in range(n):allclean.append(record(j,old,v))
                win=t.loc[t.event_slot,'raw_index'].to_numpy(int);req(len(win)==(0 if r.case_type=='clean_control' else 3),'event length')
                for d in D:
                    mask=np.zeros(x.shape,bool)
                    if len(win):mask[np.ix_(ce if r.case_type=='core_level_shift' else ed,win)]=True;mask &= np.isfinite(x)
                    new,cl=fixed(x,mask,d);archive=clipidx.loc[(uid,d)];req(all(abs(float(cl[k])-float(archive[k]))<=1e-10 for k in cl),'clipping replay '+uid+' '+str(d));cliprows.append(dict(**meta,delta=d,**cl))
                    if len(win):
                        no,nv=scored(new)
                        if r.case_type=='boundary_only':
                            req(np.array_equal(v,nv,equal_nan=True),'boundary score changed '+uid);boundary.append(dict(**meta,delta=d,pass_invariant=True))
                        for j in win:allevent.append(dict(**record(j,no,nv),delta=d))
            del arr
        print('UNIT_DONE',u,flush=True)
    c=pd.DataFrame(allclean);e=pd.DataFrame(allevent); req(len(cliprows)==5760 and len(boundary)==384*5,'clip/boundary cardinality');req(len(e)==768*5*3 and not e.duplicated(['case_uid','raw_index','delta']).any(),'event output count')
    c.to_csv(out/'clean_scores.csv.gz',index=False);e.to_csv(out/'event_scores.csv.gz',index=False);pd.DataFrame(cliprows).to_csv(out/'clipping_replay.csv',index=False);pd.DataFrame(boundary).to_csv(out/'boundary_invariance.csv',index=False);pd.DataFrame(pools).to_csv(out/'reference_pool_audit.csv',index=False)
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
    historical=pd.DataFrame(hist);ref=normal_scores(pd.read_csv(pin(H/'pauc.csv')));ref=ref[(ref.track=='common_5deltas_clip_gate')&(ref.unit=='ALL')];j=historical.merge(ref[['delta','method','pauc']],on=['delta','method'],suffixes=('_new','_old'),validate='one_to_one');j.to_csv(out/'historical_pauc_replay.csv',index=False);req(len(j)==10 and np.allclose(j.pauc_new,j.pauc_old,atol=1e-10,rtol=0),'historical pAUC replay mismatch; inspect historical_pauc_replay.csv')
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
    dump(out/'status.json',dict(status='STAGE_B_COMPLETE',historical_score_grid_pauc_replay=True,bootstrap=a.bootstrap,primary='HOLD/common_five/planned_event; common background support; fixed original events; strict matched calibration excluding HOLD identities',limits=['Not a corrected chronological event benchmark.','DEV results exploratory.','Historical and strict-calibration T0 are separately reported; no claim that their thresholds are identical.','Bootstrap conditional on frozen common calibration slots; no calibration resampling.','Common-event sensitivity conditions on available scores; planned-event denominator counts invalid as misses.','No other baseline refits or paper writing.']))
    print('STAGE_B_PAIRED_IMPACT_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--stagea',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--bootstrap',type=int,default=10000);a=p.parse_args()
    try:run(a)
    except Exception:
        traceback.print_exc();raise
