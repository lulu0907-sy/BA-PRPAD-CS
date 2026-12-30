#!/usr/bin/env python3
"""Recompute frozen spatial response and paired boundary-weight effect by patch-edge flag."""
from pathlib import Path
import argparse,zipfile
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
def read(p,**kw):return pd.read_csv(p,float_precision='round_trip',**kw)
def calc(df,group):
 d=df.copy();d['BBI']=d.boundary-d.center;d['abs_parcel_BBI']=d.BBI.abs()
 cols=['center','boundary','all_pixel','parcel','BBI','abs_parcel_BBI']
 u=d.groupby(group+['unit'],as_index=False).agg(n=('parcel_uid','size'),**{c:(c,'mean') for c in cols})
 m=u.groupby(group,as_index=False).agg(n=('n','sum'),**{c:(c,'mean') for c in cols});m['unit']='MACRO'
 p=d.groupby(group,as_index=False).agg(n=('parcel_uid','size'),**{c:(c,'mean') for c in cols});p['unit']='POOLED'
 out=pd.concat([u,m,p],ignore_index=True);out['boundary_core_ratio']=out.boundary/out.center
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--f01',type=Path,required=True);ap.add_argument('--level1',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 a.out.mkdir(exist_ok=False,parents=True)
 e=read(HERE/'inputs/selected_parcel_edge_flags.csv.gz').query('common_valid').copy()
 e['parcel_uid']=e.unit.str.replace('_','|',regex=False)+'|'+e.file+'|'+e.parcel_id.astype(str)
 assert len(e)==131401 and e.parcel_uid.is_unique
 ed=e.set_index('parcel_uid').touches_outer_edge
 def annotate(d):
  d=d.copy();d['edge']=d.parcel_uid.map(ed);assert d.edge.notna().all();return d
 def allscopes(d,group):
  x=[]
  for scope,g in [('all',d),('non_edge',d[~d.edge]),('edge',d[d.edge])]:
   q=calc(g,group);q['scope']=scope;x.append(q)
  return pd.concat(x,ignore_index=True)
 # Only exact-date legacy and supported new-common tracks; preserve per-parcel weights.
 frames=[]
 for d in read(a.f01/'parcel_metrics.csv.gz',chunksize=200000):
  g=d[(d.population=='new_common')&d.track.isin(['T2_LEGACY','T2_SUPPORTED'])]
  if len(g): frames.append(g)
 d=annotate(pd.concat(frames,ignore_index=True));assert not d.duplicated(['track','method','parcel_uid']).any()
 assert (d.groupby(['track','method']).size()==131401).all()
 r=allscopes(d,['track','method'])
 orig=read(a.f01/'overall_macro_summary.csv').query("population=='new_common'")
 z=r.query("scope=='all' and unit=='MACRO'").merge(orig,on=['track','method'],suffixes=('','_orig'),validate='one_to_one')
 assert len(z)==10 and np.allclose(z[['center','boundary','all_pixel','parcel','BBI']],z[[c+'_orig' for c in ['center','boundary','all_pixel','parcel','BBI']]],atol=1e-12)
 r.to_csv(a.out/'A04_spatial_responses.csv',index=False)
 frames=[]
 with zipfile.ZipFile(a.level1) as z:
  for n in z.namelist():
   if '/E05_' in n and n.endswith('_parcel_metrics.csv.gz'):
    d=read(z.open(n),compression='gzip');g=d[(d.population=='legacy_fixed') & (d['mask']=='legacy')];frames.append(g)
  n=next(n for n in z.namelist() if n.endswith('/E05_macro_metrics.csv'))
  orig=read(z.open(n)).query("comparison_mask=='legacy' and reported_mask=='legacy'")
 d=annotate(pd.concat(frames,ignore_index=True));assert not d.duplicated(['weight','parcel_uid']).any()
 assert (d.groupby('weight').size()==131401).all()
 piv=d.pivot(index='parcel_uid',columns='weight',values='center');assert np.array_equal(piv[1.0],piv[1.5])
 r=allscopes(d,['weight']);v=r.query("scope=='all' and unit=='MACRO'").merge(orig,on='weight',suffixes=('','_orig'))
 assert len(v)==2 and np.allclose(v[['center','boundary','all_pixel','parcel','BBI']],v[[c+'_orig' for c in ['center','boundary','all_pixel','parcel','BBI']]],atol=1e-12)
 r.to_csv(a.out/'A04_boundary_weight.csv',index=False)
 print('A04_SPATIAL_REPLAY_PASS',flush=True)
if __name__=='__main__':main()
