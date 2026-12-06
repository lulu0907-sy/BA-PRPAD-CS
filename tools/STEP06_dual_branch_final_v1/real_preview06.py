#!/usr/bin/env python3
"""Geometry-selected real, unmodified observations from common-set parcel intersection.
These are Stage16 frozen-protocol map previews, NOT certified Table1 map reproductions.
No raw NC needed; NDVI is exported, not true color. Fail closed on unsupported schema.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import fix03_core as f
from dual06 import calc,load_case,PIN
from stats06 import req,BA,CS

def table(p): return pd.DataFrame.from_records(np.load(p,allow_pickle=False))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',type=Path,required=True);ap.add_argument('--stats',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);p=a.base/f.PROJECT_REL
    cm=p/'output_npy_v1/common_set_summary_2019-2020_TCG-TCF-TDG_6units/common_set_parcel_manifest.npy';common=table(cm);(a.out/'common_schema.json').write_text(json.dumps(dict(path=str(cm),sha256=f.sha(cm),columns=list(common.columns),rows=len(common)),indent=2));req({'file','parcel_id'}.issubset(common.columns),'common manifest schema needs inspection')
    if 'experiment_id' not in common:
        req({'year','region'}.issubset(common.columns),'no year/region keys');common['experiment_id']=common.year.astype(str)+'_'+common.region.astype(str)
    keys=set(zip(common.experiment_id.astype(str),common.file.astype(str).map(lambda x:x.replace('\\','/').split('/')[-1]),pd.to_numeric(common.parcel_id).astype(int)))
    idx,cases=f.read_frozen_case_index(p);req(f.sha(idx)==PIN,'index pin');cand=[];cache={}
    for r in cases:
        if r['case_type']!='clean_control':continue
        uid=r['case_uid'];u=f.unit_of(r)
        if (u,Path(r['file']).name,int(r['parcel_id'])) not in keys:continue
        root=p/f.STAGE15/'unit_runs'/u;cp=root/'clean_cases'/f'clean_{f.tok(uid)}.npz';req(f.sha(cp)==r['clean_case_sha256'],'clean hash')
        with np.load(cp,allow_pickle=False) as d:
            x=np.asarray(d['x'],float);y=np.asarray(d['y'],float);ce=np.asarray(d['center_mask'],bool);n=len(ce);xy=np.stack([x,y],axis=1);req(xy.shape==(n,2),'coordinate shape');sv=np.linalg.svd(xy-xy.mean(0),compute_uv=False);elong=float(sv[0]/max(sv[-1],1e-9));cand.append(dict(unit=u,case_uid=uid,pixels=n,boundary_fraction=float((~ce).mean()),elongation=elong));cache[uid]=r
    df=pd.DataFrame(cand);df.to_csv(a.out/'geometry_candidates.csv',index=False);req(len(df)>=3,'fewer than three common-set clean controls')
    chosen=[]
    for name,by,ascending in [('small','pixels',True),('elongated','elongation',False),('boundary_rich','boundary_fraction',False)]:
        g=df[~df.case_uid.isin([r['case_uid'] for r in chosen])];distinct=g[~g.unit.isin([r['unit'] for r in chosen])];g=distinct if len(distinct) else g;r=g.sort_values([by,'case_uid'],ascending=[ascending,True]).iloc[0].to_dict();r['selection']=name;chosen.append(r)
    pd.DataFrame(chosen).to_csv(a.out/'selected_cases.csv',index=False)
    root=p/f.STAGE16;ba=root/'ba_prpad_k2p0_tau0p4_bw1p5';bb=root/'four_baselines';maps={}
    for d,stem in [(ba,'ba_prpad'),(bb,'four_baseline')]:
        q=d/(stem+'_full_case_summary.npy');m=json.loads((d/(stem+'_full_run_audit.json')).read_text());req(f.sha(q)==m['output_hashes']['case_summary'],'historical summary hash');maps[stem]=table(q)
    th=pd.read_csv(a.stats/'thresholds.csv');cut=float(th[(th.method==CS)&(th.target==.20)].threshold.iloc[0]);fig,axes=plt.subplots(3,6,figsize=(19,10),layout='constrained')
    for i,r in enumerate(chosen):
        uid=r['case_uid'];u=r['unit'];a0=cache[uid];a1=load_case(p,a0);sc,v,_,_=calc(a1,a1['ndvi_clean']);t=int(np.flatnonzero(v)[len(np.flatnonzero(v))//2]);cp=p/f.STAGE15/'unit_runs'/u/'clean_cases'/f'clean_{f.tok(uid)}.npz'
        with np.load(cp,allow_pickle=False) as c: x=np.asarray(c['x'],float);y=np.asarray(c['y'],float)
        nd=a1['ndvi_clean'];ce=a1['center_mask'];fields={'NDVI':nd[:,t],'Core / Boundary':np.where(ce,1.,0.)};hashes={}
        for m in [BA,'MeanSTD','MedianMAD']:
            z=maps['ba_prpad'] if m==BA else maps['four_baseline'];z=z[z.case_uid==uid] if m==BA else z[(z.case_uid==uid)&(z.method==m)];req(len(z)==1,'mask summary UID');mp=f.orig_mask_path(root,m,u,uid);req(f.sha(mp)==str(z.prediction_mask_sha256.iloc[0]),'pixel mask hash');hashes[m]=f.sha(mp)
            with np.load(mp,allow_pickle=False) as mm:
                req(np.array_equal(mm['time_columns'].astype(str),a1['time_columns']),'map time identity');mask=np.asarray(mm['clean_pixel_anomaly'],bool);req(mask.shape==nd.shape,'map shape');fields[m]=np.where(np.isfinite(nd[:,t]),mask[:,t].astype(float),np.nan)
        for j,(label,val) in enumerate(fields.items()):
            ax=axes[i,j];ax.scatter(x,y,c=val,marker='s',s=25,cmap='RdYlGn' if j==0 else 'viridis' if j==1 else 'Reds',vmin=-.1 if j==0 else 0,vmax=1);ax.set_aspect('equal');ax.set_title(label,fontsize=10);ax.axis('off')
        ax=axes[i,5];ax.plot(sc[BA],label=BA);ax.plot(sc[CS],label=CS);ax.axhline(cut,ls='--',lw=.8,label='CS 20% cal.');ax.axvline(t,color='grey',lw=.8);ax.legend(fontsize=7);ax.set_title(r['selection']+' | '+u,fontsize=10);ax.set_xlabel('Original time index')
        pd.DataFrame(dict(time=a1['time_columns'],valid=v,BA=sc[BA],CS=sc[CS])).to_csv(a.out/f'case{i+1}_scores.csv',index=False);np.savez_compressed(a.out/f'case{i+1}_assets.npz',x=x,y=y,ndvi=nd,center=ce,time_index=t,**{k.replace(' / ','_').replace('-','_').replace(' ','_'):v for k,v in fields.items()});(a.out/f'case{i+1}_source.json').write_text(json.dumps(dict(case_uid=uid,selected_time=t,mask_hashes=hashes,clean_sha256=a0['clean_case_sha256']),indent=2))
    fig.suptitle('Unmodified real observations | common-set parcel membership | Stage16 protocol preview',fontsize=13);fig.savefig(a.out/'real_case_preview.png',dpi=200);plt.close(fig);(a.out/'audit.json').write_text(json.dumps(dict(status='PREVIEW_PASS',limitations=['Common-set parcel identity verified; exact 131401 common-valid time membership not verified.','Maps are frozen Stage16 protocol on unmodified clean samples, not confirmed identical to Table1 real-cohort maps.','No RGB; NDVI only. No real damage labels. Geometry selection only.']),indent=2));print('REAL_CASE_PREVIEW_PASS',flush=True)
if __name__=='__main__':main()
