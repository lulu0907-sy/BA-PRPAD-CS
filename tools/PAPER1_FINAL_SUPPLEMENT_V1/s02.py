#!/usr/bin/env python3
"""Exact intra/inter scale diagnostics using F02 frozen inputs; no threshold fitting."""
from f02_adapter import *
import multiprocessing as mp

def scales(c,x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(x[c.ce],axis=0);intra=1.4826*np.nanmedian(abs(x[c.ce]-med),axis=0)
    v=np.isfinite(c.loc)&np.isfinite(c.sig)&(c.sig>0)&(c.ns>=10)&np.isfinite(x[c.ce]).any(0)&c.t.T0_valid.to_numpy(bool)
    rho=np.divide(intra,c.sig,out=np.full(c.n,np.nan),where=v);lam=np.divide(c.sig,np.hypot(c.sig,intra),out=np.full(c.n,np.nan),where=v)
    return intra,rho,lam

def scan_unit(u):
    ctx=CTX;rows=[]
    def collect(c,x,j,d,expected):
        scores=votes(ctx,c,x);replay(scores[j],expected,'S02 F02 score replay '+c.uid);intra,rho,lam=scales(c,x);valid=np.isfinite(scores[:,0]);req(np.array_equal(valid,np.isfinite(lam)),'scale validity');req(np.allclose(scores[valid,1],scores[valid,0]*lam[valid],rtol=2e-7,atol=2e-7),'shrinkage identity');
        for k in j:rows.append(dict(cohort=c.r.cohort,unit=c.r.unit,case_uid=c.uid,raw_index=int(k),case_type=c.r.case_type,delta=d,reference_sigma=c.sig[k],intra_sigma=intra[k],rho=rho[k],lambda_=lam[k],BA=scores[k,0],CS=scores[k,1]))
    for c in ctx.cases(u,lambda uid,r:r.case_type in ('clean_control','core_level_shift')):
        if c.r.case_type=='clean_control':
            j=np.arange(c.n);old=ctx.fc.loc[[(c.uid,int(k)) for k in j],BA].to_numpy(float);collect(c,c.x,j,0.,old)
        else:
            j=window(ctx,c);v=votes(ctx,c,c.x);intra,rho,lam=scales(c,c.x)
            for k in j:rows.append(dict(cohort=c.r.cohort,unit=u,case_uid=c.uid,raw_index=int(k),case_type='core_before_injection',delta=0.,reference_sigma=c.sig[k],intra_sigma=intra[k],rho=rho[k],lambda_=lam[k],BA=v[k,0],CS=v[k,1]))
            for d in D:
                x,_=full_perturb(ctx,c,j,d);old=ctx.fe.loc[[(c.uid,d,int(k)) for k in j],BA].to_numpy(float);collect(c,x,j,d,old)
    print('S02_UNIT_PASS',u,flush=True)
    pd.DataFrame(rows).to_csv(OUT/u/'scale_rows.csv.gz',index=False);pd.DataFrame([dict(path=k,sha256=v) for k,v in ctx.inputs.items()]).to_csv(OUT/u/'input_sha256.csv',index=False)

def main(a):
    global CTX,OUT
    a.out.mkdir(parents=True,exist_ok=False);CTX=ctx=setup(a);OUT=a.out
    with mp.get_context("fork").Pool(min(6,a.workers)) as pool: pool.map(scan_unit,U)
    rows=pd.concat([read(a.out/u/"scale_rows.csv.gz") for u in U],ignore_index=True)
    z=pd.DataFrame(rows);req(len(z)==13665+384*3*6,'S02 expected row count');req(not z.duplicated(['case_uid','raw_index','delta']).any(),'duplicate scores');z.to_csv(a.out/'scale_rows.csv.gz',index=False)
    base=z[z.case_type=='core_before_injection'][['case_uid','raw_index','rho','lambda_']].rename(columns={'rho':'pre_rho','lambda_':'pre_lambda'});ev=z[z.delta>0].merge(base,on=['case_uid','raw_index'],validate='many_to_one');ev['lambda_change']=ev.lambda_-ev.pre_lambda;ev.to_csv(a.out/'paired_injection_scales.csv.gz',index=False)
    hk=['case_uid','raw_index'];bg=[]
    for name,q in [('CAL',ctx.ca),('DEV_BG',ctx.dv),('HOLD_BG',ctx.ho)]:
        y=z[z.case_type=='clean_control'].merge(q[hk],on=hk,validate='one_to_one');req(len(y)==len(q) and y.rho.notna().all(),'background support '+name);bg.append(y.assign(split=name,pre_rho=y.rho))
    bg=pd.concat(bg);edges=np.quantile(bg[bg.split=='CAL'].rho,[.25,.5,.75]);req(np.isfinite(edges).all(),'quartile edges');
    # searchsorted gives deterministic tie handling even if quartile cutpoints coincide.
    def group(v):return np.where(np.isfinite(v),np.searchsorted(edges,v,side='right')+1,0)
    bg['quartile']=group(bg.pre_rho.to_numpy());ev['quartile']=group(ev.pre_rho.to_numpy());ev['common_five']=~ev.case_uid.isin(ctx.badall)
    summ=[]
    for label,df in [('background',bg),('injection',ev[ev.common_five])]:
        keys=['split','unit'] if label=='background' else ['cohort','unit','delta'];
        for k,g in pd.concat([df,df.assign(unit='ALL')],ignore_index=True).groupby(keys):
            r=dict(zip(keys,k));r['source']=label;r['rows']=len(g);r['valid']=int(g.rho.notna().sum());
            for c in ['rho','lambda_','BA','CS']:
                q=g[c].dropna();r.update({c+'_q25':q.quantile(.25),c+'_median':q.median(),c+'_q75':q.quantile(.75)})
            if label=='injection':r['paired_lambda_change_median']=g.lambda_change.median()
            summ.append(r)
    pd.DataFrame(summ).to_csv(a.out/'scale_distribution.csv',index=False)
    # Descriptive strata defined on pre-injection rho; use the same calibration-derived boundaries for background.
    # Same original all-six validity and fixed F02 threshold grid; no within-stratum recalibration.
    full=ctx.event[['case_uid','raw_index','delta','common_valid']];ev=ev.merge(full,on=['case_uid','raw_index','delta'],validate='one_to_one');out=[]
    for cohort,spl in [('DEV','DEV_BG'),('HOLD','HOLD_BG')]:
        for u in ['ALL']+U:
            for d in D:
                for q in range(1,5):
                    b=bg[(bg.split==spl)&(bg.quartile==q)];v=ev[(ev.cohort==cohort)&(ev.delta==d)&ev.common_five&(ev.quartile==q)];
                    if u!='ALL':b=b[b.unit==u];v=v[v.unit==u]
                    r=dict(cohort=cohort,unit=u,delta=d,quartile=q,event_slots=len(v),background_slots=len(b),event_cases=v.case_uid.nunique(),background_cases=b.case_uid.nunique());p=[]
                    for j,m in enumerate(['BA','CS']):
                        th=ctx.th[j+4];x=(b[m].to_numpy()[:,None]>th).mean(0) if len(b) else np.full(len(th),np.nan);y=((v[m].to_numpy()[:,None]>th)&v.common_valid.to_numpy(bool)[:,None]).mean(0) if len(v) else np.full(len(th),np.nan);p.append(ctx.b.area(x,y));r[m+'_pauc']=p[-1]
                    r['gain']=p[1]-p[0];out.append(r)
    pd.DataFrame(out).to_csv(a.out/'heterogeneity_strata_pauc.csv',index=False);pd.DataFrame({'quartile_cut':edges}).to_csv(a.out/'calibration_rho_cutpoints.csv',index=False);pd.concat([read(a.out/u/"input_sha256.csv") for u in U]).drop_duplicates().to_csv(a.out/'input_sha256.csv',index=False)
    save(a.out/'status.json',dict(status='S02_COMPLETE',rows=len(z),limits=['All clean/event BA/CS scores replay F02 exactly; pre-injection scores are newly derived.','Quartiles use calibration controls only; invalid pre-injection slots omitted from stratum analysis, not from primary F02 results.','Stratified pAUC descriptive; unsupported burden range yields NaN. No causal or true damage inference.']));print('S02_COMPLETE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();[p.add_argument('--'+k,type=Path,required=True) for k in ('base','stagea','stageb','stagec','f02','out')];p.add_argument("--workers",type=int,default=2);main(p.parse_args())
