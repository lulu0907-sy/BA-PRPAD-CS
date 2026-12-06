#!/usr/bin/env python3
"""S03 post-hoc evidence. Frozen CSVs only; no detector/mask/threshold refitting."""
import argparse, hashlib, json, itertools, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE=Path('/data/sy/BA-PRAD')
RUN=BASE/'PAPER1_FINAL_SUPPLEMENT_V1/run_20261205_143649_13117'
U=[f'{y}_{r}' for y in (2019,2020) for r in ('TCF','TCG','TDG')]
M=['MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime','BA-PRPAD','BA-PRPAD-CS']; BA,CS=M[-2:]
C=list(itertools.product(('compact','dispersed'),(.1,.2,.4,.6,.8,1.),(.15,.25)))
MID=[i for i,c in enumerate(C) if c[1] in (.4,.6)]; FULL=[i for i,c in enumerate(C) if c[0]=='compact' and c[1]==1.]
K=['case_uid','raw_index']; CK=['shape','fraction','delta']; EK=['case_uid','slot']+CK
PINS={'S03/status.json':'a0cb7424044dd1a7b0c0cd87ace57b5b17fdb46dcfd166a9c81a4eb227d0a0b6','S03/partial_pauc.csv':'5878236591b30df25f2919c9b8b940fffb6d173e0c1484e3b422ed43c631fc89','S03/operating_points.csv':'31c1474be5080a804ceeefa13ee183d477a4e3fda92ed5c3de0f61ac8b29a567','S03/spatial_summary.csv':'df29f3e530a2b086e2ef7fbc5424e8358080247f4f696dd489ddeb5a552bc0c5','S03/F02_endpoint_replay.csv':'f9c47e688a9f18aec0232e24b192bdf3186bd45c5669db782d8a155d0152bf03','S02/scale_rows.csv.gz':'6df3093a58f72f3dd835ccff8c1b732db7250c62d63a920f550026feb008fdeb','S02/status.json':'383e0845558bb2105fed2f9fa2a626452ebc8ba196a16ca46207a0772a078be6'}
F02P={'status.json':'1f3eaef11eb8f75252f6058271f0964df38ca34770a9017dfa18e0ebf8ccd298','six_method_clean_scores.csv.gz':'295d1ce9f44e2b3f7951d641ab01a75cc7d9c1765fc76070331b14292d3dc5af','six_method_event_scores.csv.gz':'6b05d8afd83b4be48b91173b781024bacdc2e6533ef62258084d67675efce5b7','threshold_grid.csv':'36be995d1b43c24af2417cde8354336330460748225c7f050a294c6e5db6b5c3','input_sha256.csv':'3ceaf3fd5c440addc65b5781f654c18f6f3ee7b90ce16417e9338d2a3c72b10f','support.csv':'21925afc3ffbb0c5f050a11c165c1b490ba355489eacdf8543cfe6f7878d0050','six_method_pauc.csv':'5211f48eb77a4d9b73468dbd382d046c5bd5cac802e0c00bb425adbe3b9c1c40'}
BPIN='403a80c01278362e562bb57c5a6d2bc541a01fba99f3644dda21db76c27a8134'; APIN='e8f1f39a793fb8e2206b5c00c3beebf03f7ae6031de9aff6e817e896e0f94201'
B=10000; SEED=20261206
USED={}; AUD=[]

def req(x,msg):
    if not bool(x): raise RuntimeError(msg)
def gate(x,msg):
    req(x,msg); AUD.append({'check':msg,'status':'PASS'}); print('PASS',msg,flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def check(p,pin=None):
    p=Path(p);req(p.is_file(),f'missing {p}');h=sha(p);req(pin is None or h==pin,f'hash mismatch {p}: {h}');USED[str(p)]=h;return p
def read(p,pin=None):return pd.read_csv(check(p,pin),float_precision='round_trip')
def equal(a,b,tol=1e-12):return np.allclose(a,b,atol=tol,rtol=0,equal_nan=True)
def save(df,out,name):df.to_csv(out/name,index=False)
def area(b,y):
    # Exact Stage B definition, including origin, duplicate-burden max and no extrapolation.
    b=np.r_[0.,np.asarray(b,float)];y=np.r_[0.,np.asarray(y,float)]
    if not np.isfinite(b).all() or not np.isfinite(y).all():return np.nan
    i=np.argsort(b,kind='stable');b=b[i];y=y[i];x,idx=np.unique(b,return_index=True);v=np.maximum.accumulate(np.maximum.reduceat(y,idx))
    if x[-1]<.30-1e-12:return np.nan
    k=x<.30;xx=np.r_[x[k],.30];yy=np.r_[v[k],np.interp(.30,x,v)];return float(np.sum(np.diff(xx)*(yy[1:]+yy[:-1])*.5)/.30)
def weights(units,rng,n=B):
    w=np.zeros((n,len(units)),dtype=np.float64)
    for u in U:
        ix=np.flatnonzero(np.asarray(units)==u);req(len(ix)>0,'empty year-region '+u);w[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=n)
    return w

def counts(df,ids,th,valid=None):
    # Case x method x threshold counts, not case-level average; all planned rows retained.
    n=np.zeros(len(ids)); a=np.zeros((len(ids),len(M),th.shape[1]))
    groups=dict(tuple(df.groupby('case_uid',sort=False)))
    for i,uid in enumerate(ids):
        g=groups[uid];n[i]=len(g);good=np.ones(len(g),bool) if valid is None else g[valid].to_numpy(bool)
        for j,m in enumerate(M):
            v=np.sort(g.loc[good,m].to_numpy(float));v=v[np.isfinite(v)];a[i,j]=len(v)-np.searchsorted(v,th[j],side='right')
    return a,n

def auc_cube(x,y):
    # x: replicate x method x threshold; y: replicate x condition x method x threshold.
    # Thresholds nonincreasing -> burden/detection nondecreasing. Vectorize exact duplicate-max envelope.
    n,c,m,q=y.shape; result=np.full((n,c,m),np.nan)
    for j in range(m):
        for i in range(n):
            xx=np.r_[0.,x[i,j]]; yy=np.column_stack([np.zeros(c),y[i,:,j,:]])
            if not np.isfinite(xx).all() or xx[-1]<.30-1e-12:continue
            req(np.all(np.diff(xx)>=-1e-12),'nonmonotone background curve')
            ends=np.r_[xx[:-1]!=xx[1:],True]; xx=xx[ends];yy=np.maximum.accumulate(yy,axis=1)[:,ends]
            k=np.searchsorted(xx,.30,side='left');req(k>0,'no lower support')
            if k==len(xx): # only rounding tolerance at .30
                z=yy[:,-1]
            else:z=yy[:,k-1]+(yy[:,k]-yy[:,k-1])*(.30-xx[k-1])/(xx[k]-xx[k-1])
            xx2=np.r_[xx[:k],.30];yy2=np.column_stack([yy[:,:k],z]);result[i,:,j]=np.sum(np.diff(xx2)*(yy2[:,1:]+yy2[:,:-1])*.5,axis=1)/.30
    return result

def effects(p):
    # last two dimensions condition, method; preserve same replicate in all comparisons.
    d=p[...,4]-p[...,3];e=p[...,4]-p[...,0];f=p[...,5]-p[...,4]
    return np.stack([d[...,MID].mean(-1),e[...,MID].mean(-1),f[...,MID].mean(-1),f[...,FULL].mean(-1)-f[...,MID].mean(-1)],axis=-1)

def archive_check(run,archive):
    if archive is None:return {}
    check(archive,'80e5531713ba716df3e0395c7dd35112ec860e013884c589dc6d4d18641bd52d')
    with zipfile.ZipFile(archive) as z:
        man={l.split(maxsplit=1)[1].strip().lstrip('*'):l.split()[0] for l in z.read('SHA256SUMS.txt').decode().splitlines() if l.strip()}
    return man

def discover(man,name,pin=None,unit=None):
    z=man[man.path.map(lambda s:Path(s).name==name and (unit is None or Path(s).parent.name==unit))]
    if pin is not None:z=z[z.sha256==pin]
    z=z.drop_duplicates(['path','sha256']);req(len(z)==1,f'ambiguous/missing manifest entry {name}, {unit}: {z.path.tolist()}');r=z.iloc[0];return Path(r.path),str(r.sha256)

def main(a):
    run=a.run_dir.resolve(); out=a.outdir.resolve();req(run not in out.parents and out!=run,'output inside frozen run');out.mkdir(parents=True,exist_ok=False)
    try: work(a,run,out)
    except Exception:
        (out/'FAILED.txt').write_text(traceback.format_exc());raise
    finally:
        save(pd.DataFrame(AUD),out,'audit_checks.csv');save(pd.DataFrame([{'path':k,'sha256':v} for k,v in USED.items()]),out,'input_sha256.csv')

def work(a,run,out):
    am=archive_check(run,a.archive)
    def rr(n):
        if am and n not in PINS: req(n in am or n=='S03/input_sha256.csv', 'raw file absent from pinned archive manifest '+n)
        return read(run/n,PINS.get(n,am.get(n)))
    for n in PINS:check(run/n,PINS[n])
    gate(json.loads((run/'S03/status.json').read_text())['status']=='S03_COMPLETE','S03 complete')
    gate(json.loads((run/'S02/status.json').read_text())['status']=='S02_COMPLETE','S02 complete')
    z=rr('S03/partial_event_scores.csv.gz');cl=rr('S03/clipping.csv');pix=rr('S03/spatial_injection_response.csv.gz');old=rr('S03/partial_pauc.csv');op=rr('S03/operating_points.csv');s2=rr('S02/scale_rows.csv.gz')
    # Raw tables independently compared with original unit caches if no pinned final ZIP.
    if not am:
        for name,df,fn,keys in [('events',z,'events.csv.gz',EK),('clips',cl,'clips.csv.gz',['case_uid']+CK),('pixels',pix,'pixels.csv.gz',EK)]:
            d=pd.concat([read(run/'S03'/u/fn) for u in U],ignore_index=True)
            pd.testing.assert_frame_equal(df.sort_values(keys).reset_index(drop=True),d[df.columns].sort_values(keys).reset_index(drop=True),check_exact=True)
            gate(True,'raw '+name+' matches six unit caches')
    man=rr('S03/input_sha256.csv');req({'path','sha256'}<=set(man),'S03 input manifest schema')
    if a.f02 is None:
        fp,_=discover(man,'status.json',F02P['status.json']);f02=fp.parent
    else:f02=a.f02.resolve()
    req(f02 not in out.parents and f02!=out,'output in F02 directory')
    for n,h in F02P.items():check(f02/n,h)
    fman=read(f02/'input_sha256.csv',F02P['input_sha256.csv']);hist=pd.concat([man,fman]).drop_duplicates(['path','sha256']);gate(hist.groupby('path').sha256.nunique().max()==1,'historical manifest consistency')
    bg0=read(f02/'six_method_clean_scores.csv.gz',F02P['six_method_clean_scores.csv.gz']);f_ev=read(f02/'six_method_event_scores.csv.gz',F02P['six_method_event_scores.csv.gz']);grid=read(f02/'threshold_grid.csv',F02P['threshold_grid.csv'])
    bp,bh=discover(hist,'clean_scores.csv.gz',BPIN);bc=read(bp,bh);hk=[]
    for u in U:
        p,h=discover(hist,'background_scores.csv.gz',unit=u);d=read(p,h)
        if 'raw_index' not in d:d=d.rename(columns={next(k for k in ('time_index','t_index') if k in d):'raw_index'})
        d=d[d.method.isin(['BA','CS','BA-PRPAD','BA_PRPAD','A4_Combined','BA-PRPAD-CS','BA-PRPAD-CS (Combined)'])];hk.append(d[K+['common_valid']])
    h=pd.concat(hk).groupby(K).common_valid.agg(['min','max']).reset_index();gate((h['min']==h['max']).all(),'archived background common flags agree')
    bc=bc[np.isfinite(bc[['T0_BA','T0_CS','T2_BA','T2_CS']]).all(axis=1)];keys=bc.merge(h.loc[h['min'],K],on=K,validate='one_to_one')[K];gate(len(keys)==7219,'historical background key count')
    bg=bg0.merge(keys,on=K,validate='one_to_one');bg=bg[np.isfinite(bg[M]).all(axis=1)].copy();gate(len(bg)==7219 and bg.case_uid.nunique()==192 and (bg.cohort=='HOLD').all(),'exact F02 background support')
    Q=grid[grid.method==M[0]].sort_values('q').q.to_numpy(float);gate(equal(Q,np.arange(101)/100),'frozen q grid')
    th=np.array([grid[grid.method==m].sort_values('q').threshold.to_numpy(float) for m in M]);gate(th.shape==(6,101) and np.isfinite(th).all() and (np.diff(th,axis=1)<=0).all(),'frozen method thresholds')
    for m in M:gate(equal(grid[grid.method==m].sort_values('q').q,Q),'q alignment '+m)
    gate(len(z)==13824 and z.case_uid.nunique()==192 and not z.duplicated(EK).any(),'S03 event cardinality and keys')
    gate(set(map(tuple,z[CK].drop_duplicates().to_numpy()))==set(C),'exact 24 conditions')
    gate(z.groupby(['case_uid']+CK).size().eq(3).all() and z.groupby(['case_uid']+CK).slot.apply(lambda x:set(x)=={0,1,2}).all(),'three fixed slots in every condition')
    gate(z.groupby(['case_uid','slot']).raw_index.nunique().eq(1).all() and z.groupby('case_uid').unit.nunique().eq(1).all() and z.groupby('case_uid').original_common_five.nunique().eq(1).all(),'case and time identity fixed')
    gate(pd.api.types.is_bool_dtype(z.common_valid) and np.array_equal(z.common_valid,np.isfinite(z[M]).all(axis=1)),'all-six common validity')
    gate(set(z.unit)==set(U) and set(bg.unit)==set(U) and not (set(z.case_uid)&set(bg.case_uid)),'six units and disjoint background cases')
    gate(len(cl)==192*24 and not cl.duplicated(['case_uid']+CK).any() and len(z.merge(cl[['case_uid']+CK],on=['case_uid']+CK,validate='many_to_one'))==len(z),'clipping keys')
    gate((cl.clip_n>=0).all() and (cl.intended_n>=cl.clip_n).all() and equal(cl.clip_ratio,np.divide(cl.clip_n.to_numpy(float),cl.intended_n.to_numpy(float),out=np.zeros(len(cl)),where=cl.intended_n.to_numpy()>0)),'clipping ratios')
    gate(np.array_equal(cl.clip_gate_fail.to_numpy(),((cl.clip_ratio>.05+1e-12)|(cl.max_time_clip_ratio>.10+1e-12)).astype(int)),'original clipping gate')
    gate((z.intended_pixels==np.ceil(z.fraction*z.valid_core_pixels-1e-12)).all() and (z.valid_core_pixels>=0).all(),'original ceil coverage rule')
    gate(z.mask_sha256.str.fullmatch('[0-9a-f]{64}').all() and z.groupby(['case_uid','slot','shape','fraction']).mask_sha256.nunique().eq(1).all(),'same stored mask hash across doses')
    gate(z.groupby(['case_uid','slot']).valid_core_pixels.nunique().eq(1).all(),'fixed core denominator')
    def endpoint(shape):return z[(z['shape']==shape)&(z.fraction==1)].sort_values(['case_uid','slot','delta']).reset_index(drop=True)
    x,y=endpoint('compact'),endpoint('dispersed');gate(x.mask_sha256.equals(y.mask_sha256) and equal(x[M],y[M]),'100% shapes identical')
    ep=x.merge(f_ev,on=K+['delta','slot'],suffixes=('_s','_f'),validate='one_to_one');gate(len(ep)==1152 and all(equal(ep[m+'_s'],ep[m+'_f']) for m in M),'all 1152 unique 100% endpoints replay F02 scores')
    orig=set(z.loc[z.original_common_five,'case_uid']);strict=orig-set(cl.loc[cl.clip_gate_fail==1,'case_uid']);tracks={'new_joint_clip':strict,'original_common_five':orig,'all_cases':set(z.case_uid)};gate([len(v) for v in tracks.values()]==[107,113,192],'original nested case sets')
    gate(z[z.case_uid.isin(strict)].common_valid.all(),'107-case joint support: all 321 slots per condition valid')
    wp,wh=discover(hist,'chronological_windows.csv');win=read(wp,wh).set_index('case_uid');req(win.index.is_unique,'duplicate window keys')
    zz=z[['case_uid','slot','raw_index']].drop_duplicates().sort_values(['case_uid','slot']);gate(all(list(g.raw_index)==[int(k) for k in str(win.loc[uid,'new_indices']).split('|')] for uid,g in zz.groupby('case_uid')),'all original chronological windows replay')
    cp,ch=discover(hist,'new_clipping.csv');oc=read(cp,ch);gate(orig==set(z.case_uid)-set(oc.loc[oc.clip_gate_fail==1,'case_uid']),'original 113-case membership replay from Stage C')
    gate(equal(z.groupby(['case_uid']+CK).intended_pixels.sum().sort_index(),cl.set_index(['case_uid']+CK).intended_n.sort_index()),'intended pixel total reconciles with clipping table')
    sel=z[['case_uid','unit']].drop_duplicates().sort_values('case_uid');
    for t,v in tracks.items():sel[t]=sel.case_uid.isin(v)
    save(sel,out,'case_membership.csv');save(bg[K+['unit']],out,'background_membership.csv')
    # Archive reference and chronological-window checks without reading/reprocessing raster pixels.
    ap,ah=discover(hist,'target_reference_comparison.csv.gz',APIN);ref=read(ap,ah);rp=ref[K+['unit','T0_valid','T2_n','T2_loc','T2_sigma']];gate(not rp.duplicated(K).any(),'unique reference keys')
    pre=s2[(s2.cohort=='HOLD')&(s2.case_type=='core_before_injection')&(s2.delta==0)].copy();gate(len(pre)==576 and not pre.duplicated(K).any(),'exact S02 pre-injection scores')
    bb=s2[(s2.cohort=='HOLD')&(s2.case_type=='clean_control')&(s2.delta==0)].merge(bg[K],on=K,validate='one_to_one');gate(len(bb)==7219,'S02 background scale support')
    for p in [pre,bb]:gate((p.intra_sigma.dropna()>=0).all(),'nonnegative intra scale '+str(len(p)))
    gate(equal(bb.merge(bg,on=K,validate='one_to_one').BA,bb.merge(bg,on=K,validate='one_to_one')[BA]) and equal(bb.merge(bg,on=K,validate='one_to_one').CS,bb.merge(bg,on=K,validate='one_to_one')[CS]),'S02 vs F02 background BA/CS exact support')
    v=z.merge(rp,on=K+['unit'],validate='many_to_one').merge(pre[K+['reference_sigma','intra_sigma','rho','lambda_','BA','CS']].rename(columns={'BA':'pre_BA','CS':'pre_CS','intra_sigma':'pre_intra','rho':'pre_rho','lambda_':'pre_lambda'}),on=K,validate='many_to_one');gate(len(v)==len(z) and equal(v.reference_sigma,v.T2_sigma),'pre-reference sigma replay')
    v['ref_valid']=v.T0_valid.astype(bool)&(v.T2_n>=10)&np.isfinite(v.T2_loc)&np.isfinite(v.T2_sigma)&(v.T2_sigma>0)
    gate(not (np.isfinite(v[BA])&~v.ref_valid).any() and not (np.isfinite(v[CS])&~v.ref_valid).any(),'invalid historical references never revive')
    pp=pix.merge(z[EK+['intended_pixels','valid_core_pixels']],on=EK,validate='one_to_one');gate(len(pp)==len(z) and (pp.injected==pp.intended_pixels).all() and (pp.injected+pp.valid_uninjected==pp.valid_core_pixels).all() and (pp.new_responding_uninjected==0).all(),'pixel count reconciliation and no new uninjected responses')
    gate(np.array_equal(pix.merge(v[EK+['ref_valid']],on=EK,validate='one_to_one').reference_valid,pix.merge(v[EK+['ref_valid']],on=EK,validate='one_to_one').ref_valid),'spatial reference validity replay')
    # Background and all 432 pooled S03 pAUC points replay before inference.
    bid=sorted(bg.case_uid.unique());bu=bg.drop_duplicates('case_uid').set_index('case_uid').loc[bid,'unit'].to_numpy();bcnt,bn=counts(bg,bid,th);bgpoint=bcnt.sum(0)/bn.sum();rng=np.random.default_rng(SEED);wb=weights(bu,rng);save(pd.DataFrame({'index':range(len(bid)),'case_uid':bid,'unit':bu}),out,'background_block_index.csv');np.save(out/'background_bootstrap_weights.npy',wb.astype(np.int16))
    bgboot=(wb@bcnt.reshape(len(bid),-1)).reshape(B,6,101)/(wb@bn)[:,None,None]
    allres=[];conds=[];rep=[]
    for ti,(track,ids0) in enumerate(tracks.items()):
        ids=sorted(ids0);d=z[z.case_uid.isin(ids)];units=sel.set_index('case_uid').loc[ids,'unit'].to_numpy();w=weights(units,np.random.default_rng(SEED+100+ti));np.save(out/f'{track}_bootstrap_weights.npy',w.astype(np.int16));save(pd.DataFrame({'index':range(len(ids)),'case_uid':ids,'unit':units}),out,f'{track}_block_index.csv')
        ec=[]
        for c in C:
            g=d[(d['shape']==c[0])&(d.fraction==c[1])&(d.delta==c[2])];cnt,n=counts(g,ids,th,'common_valid');req((n==3).all(),'event denominator');ec.append(cnt)
        ec=np.stack(ec,axis=1);p=np.array([[area(bgpoint[j],ec[:,i,j].sum(0)/(3*len(ids))) for j in range(6)] for i in range(24)])
        for i,c in enumerate(C):
            for j,m in enumerate(M):
                ar=old[(old.track==track)&(old.unit=='ALL')&(old['shape']==c[0])&(old.fraction==c[1])&(old.delta==c[2])&(old.method==m)];req(len(ar)==1 and equal(p[i,j],ar.pauc.iloc[0]),f'pAUC replay {track} {c} {m}');req(ar.planned.iloc[0]==3*len(ids) and ar.background.iloc[0]==7219,'archived denominator')
                for target in (.15,.20,.25):
                    q=int(np.argmin(abs(Q-target)));o=op[(op.track==track)&(op.unit=='ALL')&(op['shape']==c[0])&(op.fraction==c[1])&(op.delta==c[2])&(op.method==m)&(op.target==target)];k=ec[:,i,j,q];req(len(o)==1 and equal([th[j,q],bgpoint[j,q],k.mean()/3,(k>=1).mean(),(k>=2).mean(),(k==3).mean()],o[['threshold','actual_burden','event_time','event_any','event_majority','event_complete']].iloc[0]),f'operating point replay {track} {c} {m} {target}')
        gate(True,'all pooled pAUC and operating points replay '+track)
        draws=np.empty((B,4));cdraw=np.empty((B,24,3));flat=ec.reshape(len(ids),-1)
        for k in range(0,B,200):
            stop=min(B,k+200);yy=(w[k:stop]@flat).reshape(stop-k,24,6,101)/(3*len(ids));pb=auc_cube(bgboot[k:stop],yy);draws[k:stop]=effects(pb);cdraw[k:stop]=np.stack([pb[:,:,4]-pb[:,:,3],pb[:,:,4]-pb[:,:,0],pb[:,:,5]-pb[:,:,4]],axis=-1)
        names=['BA vs. IForestTime','BA vs. MeanSTD','CS vs. BA','Coverage interaction'];point=effects(p);pointd=np.stack([p[:,4]-p[:,3],p[:,4]-p[:,0],p[:,5]-p[:,4]],axis=-1)
        for j,name in enumerate(names):
            f=draws[:,j];ok=np.isfinite(f);lo,hi=np.quantile(f[ok],[.025,.975]) if ok.all() else (np.nan,np.nan);allres.append(dict(track=track,comparison_id='E01-'+chr(65+j),comparison=name,mean_delta_pauc=point[j],ci_lower=lo,ci_upper=hi,positive_conditions=f'{sum(pointd[MID,j]>0)}/8' if j<3 else 'NA',supported=int(ok.sum()),requested=B,ci_status='COMPLETE' if ok.all() else 'UNSUPPORTED_REPLICATES_NO_CI',cases=len(ids),background_cases=len(bid),background_slots=7219))
        for i,c in enumerate(C):
            for j in range(3):
                f=cdraw[:,i,j];ok=np.isfinite(f);lo,hi=np.quantile(f,[.025,.975]) if ok.all() else (np.nan,np.nan);conds.append(dict(track=track,shape=c[0],fraction=c[1],delta=c[2],comparison=names[j],delta_pauc=pointd[i,j],ci_lower=lo,ci_upper=hi,supported=int(ok.sum()),duplicate_full_endpoint=c[1]==1 and c[0]=='dispersed'))
        rep.append(pd.DataFrame(draws,columns=['E01_A','E01_B','E01_C','E01_D']).assign(track=track,replicate=np.arange(B)))
        print('BOOTSTRAP_COMPLETE',track,flush=True)
    save(pd.DataFrame(allres),out,'E01_bootstrap_summary.csv');save(pd.DataFrame(conds),out,'E01_condition_diagnostics.csv');save(pd.concat(rep),out,'E01_replicates.csv.gz')
    # E02 and E04: exact pre MAD and scores from S02. No claim of exact post-partial MAD.
    v['pre_pair_valid']=np.isfinite(v[['pre_BA','pre_CS']]).all(axis=1);v['post_pair_valid']=np.isfinite(v[[BA,CS]]).all(axis=1);v['pre_mad_group']=np.select([~v.pre_pair_valid|~np.isfinite(v.pre_intra),v.pre_intra==0],['invalid','zero'],default='positive')
    bb['mad_group']=np.select([~np.isfinite(bb.intra_sigma),bb.intra_sigma==0],['invalid','zero'],default='positive')
    v['post_score_ratio']=np.divide(v[CS],v[BA],out=np.full(len(v),np.nan),where=v.post_pair_valid&(v[BA]>0));v['post_ratio_equal_within_2e7']=np.isfinite(v.post_score_ratio)&(abs(v.post_score_ratio-1)<=2e-7)
    gate((v.loc[v.post_pair_valid,CS]<=v.loc[v.post_pair_valid,BA]+2e-7).all(),'combined scale does not increase continuous score')
    # Full coverage exact post MAD is already in S02, partial post-MAD not archived in S03.
    post=s2[(s2.cohort=='HOLD')&(s2.case_type=='core_level_shift')&s2.delta.isin([.15,.25])][K+['delta','intra_sigma','BA','CS']].rename(columns={'intra_sigma':'post_intra_full','BA':'full_BA','CS':'full_CS'})
    v=v.merge(post,on=K+['delta'],how='left',validate='many_to_one');full=v.fraction==1;gate(equal(v.loc[full,BA],v.loc[full,'full_BA']) and equal(v.loc[full,CS],v.loc[full,'full_CS']),'S02 full-coverage score/MAD alignment');v.loc[~full,'post_intra_full']=np.nan;v=v.drop(columns=['full_BA','full_CS'])
    tr=[];mr=[];prep=[];eventdetail=[]
    for track,ids in tracks.items():
        d=v[v.case_uid.isin(ids)].copy();
        for c,g in d.groupby(CK):
            shape,frac,dose=c;meta=dict(track=track,shape=shape,fraction=frac,delta=dose,duplicate_full_endpoint=frac==1 and shape=='dispersed')
            prep.append(dict(**meta,cases=g.case_uid.nunique(),planned=len(g),common_valid=int(g.common_valid.sum()),reference_valid=int(g.ref_valid.sum()),historical_invalid=int((~g.T0_valid).sum()),reference_zero=int((g.T2_sigma==0).sum()),reference_nonfinite=int((~np.isfinite(g.T2_sigma)).sum()),reference_lt10=int((g.T2_n<10).sum()),actual_coverage_mean=(g.intended_pixels/g.valid_core_pixels.replace(0,np.nan)).mean(),actual_coverage_max=(g.intended_pixels/g.valid_core_pixels.replace(0,np.nan)).max()))
            for group,h in [('all',g)]+list(g.groupby('pre_mad_group')):
                mr.append(dict(**meta,pre_mad_group=group,slots=len(h),pre_zero=int((h.pre_intra==0).sum()),post_full_mad_known=int(h.post_intra_full.notna().sum()),post_full_mad_zero=int((h.post_intra_full==0).sum()),post_ratio_known=int(h.post_score_ratio.notna().sum()),post_ratio_near_one=int(h.post_ratio_equal_within_2e7.sum()),post_ratio_median=h.post_score_ratio.median(),post_ba_zero=int((h[BA]==0).sum())))
                for target in (.15,.20,.25):
                    q=int(np.argmin(abs(Q-target)))
                    for method,j,precol in [(BA,4,'pre_BA'),(CS,5,'pre_CS')]:
                        # Transition restricted to pair-valid before & all-six-common after; invalid separate.
                        ok=h.pre_pair_valid & h.common_valid;hh=h[ok];before=hh[precol]>th[j,q];after=hh[method]>th[j,q];n00=int((~before&~after).sum());n01=int((~before&after).sum());n10=int((before&~after).sum());n11=int((before&after).sum());den=len(hh)
                        tr.append(dict(**meta,pre_mad_group=group,target=target,method=method,threshold=th[j,q],actual_bg_burden=bgpoint[j,q],planned=len(h),paired_valid=den,invalid_excluded=len(h)-den,n00=n00,n01=n01,n10=n10,n11=n11,net_new_rate=(n01-n10)/den if den else np.nan,new_given_preclear=n01/(n00+n01) if n00+n01 else np.nan,lost_given_prealarm=n10/(n10+n11) if n10+n11 else np.nan))
                        if group=='all':
                            ed=hh[K+['unit','slot','pre_mad_group']].copy();ed['before']=before.to_numpy();ed['after']=after.to_numpy();eventdetail.append(ed.assign(**meta,target=target,method=method))
    det=pd.concat(eventdetail,ignore_index=True);save(pd.DataFrame(tr),out,'E02_alarm_transitions.csv');save(det,out,'E02_alarm_transition_slots.csv.gz');
    cr=[]
    for k,g in det.groupby(['track']+CK+['target','method']):
        h=g.groupby('case_uid').agg(slots=('slot','size'),before=('before','sum'),after=('after','sum'));planned=next(len(ids) for t,ids in tracks.items() if t==k[0]);h=h[h.slots==3]
        for rule,cut in [('any',1),('majority',2),('complete',3)]:
            b=h.before>=cut;a=h.after>=cut;cr.append(dict(**dict(zip(['track']+CK+['target','method'],k)),rule=rule,planned_cases=planned,paired_complete_cases=len(h),n00=int((~b&~a).sum()),n01=int((~b&a).sum()),n10=int((b&~a).sum()),n11=int((b&a).sum())))
    save(pd.DataFrame(cr),out,'E02_alarm_transition_cases.csv');save(pd.DataFrame(prep),out,'E03_preprocessing_summary.csv');save(pd.DataFrame(mr),out,'E04_zero_mad_summary.csv')
    # Descriptive pAUC by pre-injection MAD; compare to corresponding background MAD stratum only.
    zr=[];bgmad=bg.merge(bb[K+['mad_group']],on=K,validate='one_to_one')
    for track,ids in tracks.items():
        for c,g in v[v.case_uid.isin(ids)].groupby(CK):
            for group in ('all','zero','positive'):
                h=g if group=='all' else g[g.pre_mad_group==group];b=bgmad if group=='all' else bgmad[bgmad.mad_group==group];p=[]
                for j,m in [(4,BA),(5,CS)]:
                    x=(b[m].to_numpy()[:,None]>th[j]).mean(0) if len(b) else np.full(101,np.nan);y=((h[m].to_numpy()[:,None]>th[j])&h.common_valid.to_numpy(bool)[:,None]).mean(0) if len(h) else np.full(101,np.nan);p.append(area(x,y))
                zr.append(dict(track=track,shape=c[0],fraction=c[1],delta=c[2],pre_mad_group=group,event_slots=len(h),event_cases=h.case_uid.nunique(),background_slots=len(b),background_cases=b.case_uid.nunique(),BA_pauc=p[0],CS_pauc=p[1],delta_pauc=p[1]-p[0],status='SUPPORTED' if np.isfinite(p).all() else 'UNSUPPORTED'))
    save(pd.DataFrame(zr),out,'E04_mad_stratum_pauc.csv');save(bb[K+['unit','reference_sigma','intra_sigma','mad_group']],out,'E04_background_mad.csv.gz')
    save(v[EK+['raw_index','unit','T0_valid','T2_n','T2_sigma','ref_valid','pre_intra','pre_mad_group','pre_BA','pre_CS',BA,CS,'post_intra_full','post_score_ratio','post_ratio_equal_within_2e7','common_valid','mask_sha256','intended_pixels','valid_core_pixels']],out,'E03_E04_slot_audit.csv.gz')
    (out/'status.json').write_text(json.dumps(dict(status='S03_EVIDENCE_COMPLETE',bootstrap=B,seed=SEED,analysis='post-hoc exploratory, fixed references, fixed calibration',event_cohorts={k:len(s) for k,s in tracks.items()},background_slots=len(bg),background_cases=len(bid),primary_estimand='pooled observation-level normalized pAUC; equal condition weighting, six-unit case-block stratified bootstrap',ci='percentile 95%; no p values; if any unsupported draws, CI withheld',raw_source='pinned final archive' if am else 'original unit cache replay and pinned published summary; raw hashes recorded at analysis time',limitations=['pre-injection BA/CS exact S02 only; baseline pre-injection scores not archived','no partial post-injection exact MAD or raw mask reconstruction; ratio near 1 is not exact zero MAD','pre/post transitions descriptive; pair-valid only; no claim of true crop damage','not new independent confirmation; fixed reference/calibration conditional inference','pre-MAD strata descriptive and may have inadequate burden support']),indent=2))
    print(pd.DataFrame(allres).to_string(index=False));print('S03_EVIDENCE_COMPLETE',out,flush=True)

def selftest():
    rng=np.random.default_rng(42);x=np.sort(rng.choice(np.linspace(0,1,51),size=(4,6,101),replace=True),axis=-1);y=np.sort(rng.random((4,24,6,101)),axis=-1);p=auc_cube(x,y);ref=np.array([[[area(x[i,j],y[i,k,j]) for j in range(6)] for k in range(24)] for i in range(4)]);req(equal(p,ref),'vector pAUC mismatch');u=np.repeat(U,3);w=weights(u,rng,10);req(np.all(w.reshape(10,6,3).sum(2)==3),'stratified weights');p0=np.zeros((24,6));p0[MID,5]=.1;p0[FULL,5]=.3;req(equal(effects(p0),[0,0,.1,.2]),'interaction formula');print('SELFTEST_PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,default=RUN);p.add_argument('--f02',type=Path);p.add_argument('--archive',type=Path,help='optional exact final S01-S03 ZIP used for raw-file hashes');p.add_argument('--outdir',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args()
    if a.selftest:selftest()
    else:req(a.outdir is not None,'--outdir required');main(a)
