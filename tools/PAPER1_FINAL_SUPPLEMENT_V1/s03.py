#!/usr/bin/env python3
"""Partial-core perturbation on frozen F02 HOLD. Compact/dispersed masks, fixed seed, fixed thresholds."""
from f02_adapter import *
import hashlib
import multiprocessing as mp
FRACTIONS=(.1,.2,.4,.6,.8,1.);DOSES=(.15,.25);SHAPES=('compact','dispersed')
def ranks(coords,uid):
    # Select a reproducible seed independently of scores/NDVI. Compact = nearest spatial distance, not necessarily connected on irregular masks.
    seed=int.from_bytes(hashlib.sha256(('S03|'+uid).encode()).digest()[:8],'little');rng=np.random.default_rng(seed);n=len(coords);k=int(rng.integers(n));d=((coords-coords[k])**2).sum(1);return {'compact':np.lexsort((coords[:,1],coords[:,0],d)),'dispersed':rng.permutation(n)}
def mask_for(x,ce,nw,order,frac):
    core=np.flatnonzero(ce);m=np.zeros(x.shape,bool)
    for j in nw:
        cand=core[order[np.isfinite(x[core[order],j])]];k=int(np.ceil(frac*len(cand)-1e-12));m[cand[:k],j]=True;req(m[:,j].sum()==k,'coverage count')
    req(not m[~ce].any() and not (m&~np.isfinite(x)).any(),'mask validity');return m

def scan_unit(u):
    ctx=CTX;rows=[];pix=[];clips=[];cases=set();
    for c in ctx.cases(u,lambda uid,r:r.cohort=='HOLD' and r.case_type=='core_level_shift'):
        cases.add(c.uid);nw=window(ctx,c);coords=c.coords[c.ce];req(len(np.unique(coords,axis=0))==len(coords),'duplicate core coordinates');orders=ranks(coords,c.uid);meta=dict(unit=u,case_uid=c.uid,original_common_five=c.uid not in ctx.badall)
        # Replay six-method full-coverage endpoints against actual F02, not only BA/CS.
        for d in DOSES:
            v,cl=full_perturb(ctx,c,nw,d);ss,cv=c.score_noif(v);ss[:,3]=c.batch_if([cv],nw)[0];old=ctx.fe.loc[[(c.uid,d,int(k)) for k in nw],M].to_numpy(float);replay(ss[nw],old,'S03 full six-method replay '+c.uid)
            for shape in SHAPES:
                for frac in FRACTIONS:
                    mask=mask_for(c.x,c.ce,nw,orders[shape],frac);x,cl=ctx.b.fixed(c.x,mask,d);req(np.array_equal(x[~c.ce],c.x[~c.ce],equal_nan=True),'boundary changed');s,curve=c.score_noif(x);s[:,3]=c.batch_if([curve],nw)[0]
                    if frac==1.:replay(s[nw],old,'S03 100% endpoint')
                    clips.append(dict(**meta,shape=shape,fraction=frac,delta=d,**cl))
                    for slot,k in enumerate(nw):
                        valid=np.isfinite(s[k]).all();rows.append(dict(**meta,shape=shape,fraction=frac,delta=d,raw_index=int(k),slot=slot,common_valid=bool(valid),intended_pixels=int(mask[:,k].sum()),valid_core_pixels=int(np.isfinite(c.x[c.ce,k]).sum()),mask_sha256=hashlib.sha256(np.asarray(c.coords[mask[:,k]],dtype='<i8').tobytes()).hexdigest(),**dict(zip(M,s[k]))))
                        # Separate spatial diagnosis (F02 reference, not claim exact F01 real-data branch); paired injection response changes for known injected subset.
                        validcore=np.isfinite(c.x[c.ce,k]);refok=bool(c.t.T0_valid.iloc[k] and c.ns[k]>=10 and np.isfinite(c.loc[k]) and np.isfinite(c.sig[k]) and c.sig[k]>0);pred0=(abs(c.x[c.ce,k]-c.loc[k])>2*c.sig[k])&validcore&refok;pred=(abs(x[c.ce,k]-c.loc[k])>2*c.sig[k])&validcore&refok;gt=mask[c.ce,k];pix.append(dict(**meta,shape=shape,fraction=frac,delta=d,slot=slot,reference_valid=refok,injected=int(gt.sum()),responding_injected=int((pred & gt).sum()),new_responding_injected=int((pred & ~pred0 & gt).sum()),responding_uninjected=int((pred&~gt).sum()),new_responding_uninjected=int((pred&~pred0&~gt).sum()),valid_uninjected=int((validcore&~gt).sum())))
    print('S03_UNIT_PASS',u,flush=True)
    for name,data in [("events",rows),("pixels",pix),("clips",clips)]:pd.DataFrame(data).to_csv(OUT/u/(name+".csv.gz"),index=False)
    pd.DataFrame([dict(path=k,sha256=v) for k,v in ctx.inputs.items()]).to_csv(OUT/u/"input_sha256.csv",index=False)

def main(a):
    global CTX,OUT
    a.out.mkdir(parents=True,exist_ok=False);CTX=ctx=setup(a,True);OUT=a.out
    with mp.get_context("fork").Pool(min(6,a.workers)) as pool:pool.map(scan_unit,U)
    rows,pix,clips=[pd.concat([read(a.out/u/(name+".csv.gz")) for u in U],ignore_index=True) for name in ("events","pixels","clips")];cases=set(rows.case_uid)
    z=pd.DataFrame(rows);cl=pd.DataFrame(clips);req(len(cases)==192 and len(z)==192*3*2*2*6 and not z.duplicated(['case_uid','shape','fraction','delta','slot']).any(),'S03 cardinality');z.to_csv(a.out/'partial_event_scores.csv.gz',index=False);cl.to_csv(a.out/'clipping.csv',index=False);pd.DataFrame(pix).to_csv(a.out/'spatial_injection_response.csv.gz',index=False)
    # Strict common subset across all new conditions, nested in original common-five cases. Report all-case as well.
    strict=set(z[z.original_common_five].case_uid)-set(cl.loc[cl.clip_gate_fail==1,'case_uid']);res=[];ops=[];cur=[]
    for (shape,frac,d),g in z.groupby(['shape','fraction','delta']):
        for track in ('all_cases','original_common_five','new_joint_clip'):
            g1=g if track=='all_cases' else g[g.original_common_five] if track=='original_common_five' else g[g.case_uid.isin(strict)]
            for u in ['ALL']+U:
                v=g1 if u=='ALL' else g1[g1.unit==u];bg=ctx.ho if u=='ALL' else ctx.ho[ctx.ho.unit==u]
                for k,m in enumerate(M):
                    th=ctx.th[k];x=(bg[m].to_numpy()[:,None]>th).mean(0);det=(v[m].to_numpy()[:,None]>th)&v.common_valid.to_numpy(bool)[:,None];y=det.mean(0) if len(v) else np.full(len(th),np.nan);r=dict(shape=shape,fraction=frac,delta=d,track=track,unit=u,method=m,cases=v.case_uid.nunique(),planned=len(v),valid=int(v.common_valid.sum()),background=len(bg));res.append(dict(**r,pauc=ctx.b.area(x,y)))
                    for j,q in enumerate(ctx.Q):cur.append(dict(**r,q=q,burden=x[j],detection=y[j]))
                    for q in (.15,.20,.25):
                        j=int(np.argmin(abs(ctx.Q-q)));h=v[['case_uid']].copy();h['det']=det[:,j];n=h.groupby('case_uid').det.sum();ops.append(dict(**r,target=q,threshold=th[j],actual_burden=x[j],event_time=y[j],event_any=(n>=1).mean(),event_majority=(n>=2).mean(),event_complete=(n==3).mean()))
    # Summaries of spatial responses only over valid reference slots; preserve unsupported rows in raw table.
    pp=pd.DataFrame(pix);ss=[]
    for name,df in [('all_cases',pp),('new_joint_clip',pp[pp.case_uid.isin(strict)])]:
        for u in ['ALL']+U:
            v=df if u=='ALL' else df[df.unit==u]
            for (shape,frac,d),g in v.groupby(['shape','fraction','delta']):
                h=g[g.reference_valid];ni=int(h.injected.sum());nu=int(h.valid_uninjected.sum());ss.append(dict(track=name,unit=u,shape=shape,fraction=frac,delta=d,planned_slots=len(g),reference_valid_slots=len(h),injected_pixels=ni,uninjected_pixels=nu,injected_response_rate=h.responding_injected.sum()/ni if ni else np.nan,new_injected_response_rate=h.new_responding_injected.sum()/ni if ni else np.nan,uninjected_response_rate=h.responding_uninjected.sum()/nu if nu else np.nan,new_uninjected_response_count=int(h.new_responding_uninjected.sum())))
    pd.DataFrame(ss).to_csv(a.out/'spatial_summary.csv',index=False)
    pd.DataFrame(res).to_csv(a.out/'partial_pauc.csv',index=False);pd.DataFrame(ops).to_csv(a.out/'operating_points.csv',index=False);pd.DataFrame(cur).to_csv(a.out/'curves.csv.gz',index=False);pd.concat([read(a.out/u/"input_sha256.csv") for u in U]).drop_duplicates().to_csv(a.out/'input_sha256.csv',index=False)
    # Independent 100% endpoint pAUC replay on original common-five, both shape duplicates.
    old=read(a.f02/'six_method_pauc.csv');rr=pd.DataFrame(res);j=rr[(rr.fraction==1.)&(rr.track=='original_common_five')].merge(old[(old.cohort=='HOLD')&(old.track=='new_common_five')],on=['unit','method','delta'],suffixes=('_new','_old'));req(len(j)==2*2*7*6 and np.allclose(j.pauc_new,j.pauc_old,atol=1e-12,rtol=0,equal_nan=True),'F02 endpoint pAUC replay');j.to_csv(a.out/'F02_endpoint_replay.csv',index=False)
    save(a.out/'status.json',dict(status='S03_COMPLETE',cases=len(cases),event_rows=len(z),joint_clip_cases=len(strict),limits=['New exploratory perturbations of held-out parcels; not external damage validation. Compact uses distance-ranked masks; not guaranteed connected. Dispersed uses fixed random rank. Coverage rounded upward among valid core pixels per date.','100% masks identical across shapes (not independent repetitions). All cases and matched joint clipping subset both reported. Original common-five track retains original cohort even if new clipping occurs.','Isolation Forest deterministic refit using identical F02 source, reference membership and seed; exact replay at 100% mandatory. No tuning or threshold recalibration. Spatial diagnostic counts use F02 reference; not F01 real-data rates.']));print('S03_COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument('--'+k,type=Path,required=True) for k in ('base','stagea','stageb','stagec','f02','out')];p.add_argument("--workers",type=int,default=2);main(p.parse_args())
