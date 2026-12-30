#!/usr/bin/env python3
"""Read-only, no fitting, no mask changes. Run in the frozen experiment environment."""
from pathlib import Path
import argparse, json, hashlib, re, sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
I = HERE / 'inputs'
KEY = ['unit','file','parcel_id']

def require(x, msg):
    if not x: raise RuntimeError(msg)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def filebase(s):
    s=str(s).replace('\\','/').split('/')[-1]
    return s if s.endswith('.nc') else s+'.nc'

def ids(frame):
    return set(map(tuple, frame[KEY].itertuples(index=False,name=None)))

def edge_ids(array):
    a=np.ma.asarray(array)
    require(a.ndim==2 and min(a.shape)>0, f'Unexpected parcel raster: {a.shape}')
    a=np.ma.filled(a,0)
    full=np.unique(a); edge=np.unique(np.concatenate([a[0,:],a[-1,:],a[:,0],a[:,-1]]))
    require(np.isfinite(full).all() and np.equal(full,np.floor(full)).all(), 'Invalid parcel labels')
    return set(map(int,full[full!=0])), set(map(int,edge[edge!=0]))

def stage4_audit(root,b,calkeys,out):
    pins=pd.read_csv(I/'stage4_mean_sha256.csv')
    dates=pd.read_csv(I/'source_date_mapping.csv.gz')
    summaries=pd.read_csv(I/'iforest_fit_summary.csv')
    hold=b[b.cohort=='HOLD']; holdset=set(zip(hold.unit.str.split('_').str[1],hold.parcel_id))
    allframes=[]; metrics=[]; obs=[]
    for r in pins.itertuples():
        p=root/r.unit/'04_parcel_timeseries'/'parcel_center_timeseries_mean.npy'
        require(p.is_file(),f'Missing pinned Stage4: {p}')
        require(sha(p)==r.sha256,f'Stage4 hash mismatch: {p}')
        d=pd.DataFrame.from_records(np.load(p,allow_pickle=False)); d['file']=d.file.map(filebase)
        d['parcel_id']=d.parcel_id.astype(int); d['crop_label']=d.crop_label.astype(int); d['unit']=r.unit
        require(not d.duplicated(KEY).any(),f'Duplicate Stage4 identity: {r.unit}')
        allframes.append(d[KEY].copy())
        crop_set=set(b.loc[b.unit==r.unit,'crop_label']); region=r.unit.split('_')[1]
        allowed=~d.parcel_id.map(lambda n:(region,n) in holdset)
        fit=allowed & d.crop_label.isin(crop_set)
        timecols=sorted([c for c in d if re.fullmatch(r't\d+',c)],key=lambda c:int(c[1:]))
        date_map={x.file:[v[:10] for v in x.dates.split('|')] for x in dates[dates.unit==r.unit].itertuples()}
        require(set(d.file)<=set(date_map),'Missing date map')
        day_counts={}
        for file,g in d[fit].groupby('file'):
            dd=date_map[file];require(len(dd)==len(set(dd)) and len(dd)<=len(timecols),'Bad dates')
            for crop,cg in g.groupby('crop_label'):
                vals=cg[timecols[:len(dd)]].apply(pd.to_numeric,errors='raise').to_numpy(float)
                for day,n in zip(dd,np.isfinite(vals).sum(axis=0)):
                    day_counts[(int(crop),day)]=day_counts.get((int(crop),day),0)+int(n)
        ms=summaries[summaries.unit==r.unit]
        for s in ms.itertuples():
            n=day_counts.get((int(s.crop_id),s.calendar_date),0)
            require(n==s.n_train,f'Fit count mismatch {r.unit} crop={s.crop_id} date={s.calendar_date} {n} != {s.n_train}')
        # Every calibration observation specifically used to estimate thresholds.
        c=b[(b.unit==r.unit)&b.case_uid.isin(calkeys.case_uid)].merge(d,on=KEY,suffixes=('','_stage4'),validate='one_to_one')
        require(len(c)==16 and (c.crop_label==c.crop_label_stage4).all(),'Calibration identity mismatch')
        for x in c.itertuples(index=False):
            require((region,x.parcel_id) not in holdset and x.crop_label in crop_set,'Calibration row excluded from fit')
            for q in calkeys[calkeys.case_uid==x.case_uid].itertuples():
                dd=date_map[x.file]; require(dd[q.raw_index]==q.calendar_date,'Calibration date mismatch')
                v=getattr(x,timecols[q.raw_index])
                s=ms[(ms.crop_id==x.crop_label)&(ms.calendar_date==q.calendar_date)]
                require(len(s)==1 and s.status.iloc[0]=='ok' and np.isfinite(v),'Calibration not in successful fit')
                obs.append(dict(unit=r.unit,case_uid=x.case_uid,parcel_id=x.parcel_id,file=x.file,calendar_date=q.calendar_date,raw_index=q.raw_index,fit_member=True))
        metrics.append(dict(unit=r.unit,stage4_rows=len(d),holdout_excluded=int((~allowed).sum()),fit_candidate_rows=int(fit.sum()),models_audited=len(ms),calibration_fit_parcels=len(c),stage4_sha256=r.sha256))
        print('FIT_PASS',r.unit,flush=True)
    eligible=pd.concat(allframes,ignore_index=True); require(len(eligible)==131528 and not eligible.duplicated(KEY).any(),'Eligible denominator mismatch')
    require(len(obs)==3051 and len({z['case_uid'] for z in obs})==96,'Calibration membership count mismatch')
    pd.DataFrame(metrics).to_csv(out/'stage4_fit_by_unit.csv',index=False)
    pd.DataFrame(obs).to_csv(out/'actual_calibration_fit_observations.csv',index=False)
    return eligible

def scan_edges(ncroot,eligible,common,b,calkeys,out,all_raw):
    from netCDF4 import Dataset
    cal=b[b.case_uid.isin(calkeys.case_uid)]
    scopes={'eligible':eligible,'common_valid':common,'DEV':b[b.cohort=='DEV'],'HOLD':b[b.cohort=='HOLD'],'calibration':cal}
    keys={k:ids(v) for k,v in scopes.items()}
    requested={}
    for scope,ks in keys.items():
        for u,f,p in ks: requested.setdefault((u,f),set()).add(p)
    inv=pd.read_csv(I/'raw_nc_inventory.csv')
    inv['unit']=inv.year.astype(str)+'_'+inv.tile.str.removeprefix('31'); inv['file']=inv.relative_path.map(filebase)
    require(not inv.duplicated(['unit','file']).any(),'Raw inventory duplicates')
    invkeys=set(zip(inv.unit,inv.file));require(set(requested)<=invkeys,'Missing patch in frozen inventory')
    if not all_raw: inv=inv[[ (u,f) in requested for u,f in zip(inv.unit,inv.file)]]
    patch_rows=[]; allrows=[]; found=set()
    for j,r in enumerate(inv.itertuples(),1):
        p=ncroot/r.relative_path
        require(p.is_file(),f'Missing raw NetCDF: {p}')
        require(p.stat().st_size==r.bytes,f'Inventory size mismatch: {p}')
        with Dataset(p,'r') as ds:
            full,edge=edge_ids(ds.groups['parcels'].variables['parcels'][:])
        wanted=requested.get((r.unit,r.file),set())
        require(wanted<=full,f'Frozen parcel identities absent from {p}: {sorted(wanted-full)[:10]}')
        found.update((r.unit,r.file,k) for k in wanted)
        patch_rows.append(dict(unit=r.unit,file=r.file,n_raw_parcel_records=len(full),n_edge_raw_parcel_records=len(edge),size_bytes=r.bytes))
        for k in sorted(wanted):
            identity=(r.unit,r.file,k)
            allrows.append(dict(unit=r.unit,file=r.file,parcel_id=k,touches_outer_edge=k in edge,**{s:identity in v for s,v in keys.items()}))
        if j%100==0 or j==len(inv):print('NC_SCAN',j,len(inv),flush=True)
    require(found==set().union(*keys.values()),'Not all selected identity records scanned')
    df=pd.DataFrame(allrows);df.to_csv(out/'selected_parcel_edge_flags.csv.gz',index=False,compression='gzip')
    patch=pd.DataFrame(patch_rows);patch.to_csv(out/'patch_edge_counts.csv',index=False)
    totals=[]
    for s,ks in keys.items():
        for u in ['ALL']+sorted(df.unit.unique()):
            g=df[df[s] & ((df.unit==u) if u!='ALL' else True)]
            n=len(g);e=int(g.touches_outer_edge.sum())
            totals.append(dict(scope=s,unit=u,denominator=n,edge_records=e,edge_pct=100*e/n if n else None))
    for u in ['ALL']+sorted(patch.unit.unique()):
        g=patch if u=='ALL' else patch[patch.unit==u];n=int(g.n_raw_parcel_records.sum());e=int(g.n_edge_raw_parcel_records.sum())
        totals.append(dict(scope='all_raw_inventory' if all_raw else 'raw_in_selected_patches_only',unit=u,denominator=n,edge_records=e,edge_pct=100*e/n if n else None))
    pd.DataFrame(totals).to_csv(out/'edge_summary.csv',index=False)
    collisions=b[b.parcel_id.isin([893600,1535629])].merge(df,on=KEY)
    collisions.to_csv(out/'collision_raster_edge_flags.csv',index=False)
    return len(inv)

def polygon_audit(manifest,out):
    import geopandas as gpd
    pairs=pd.read_csv(I/'collision_pairs.csv'); config=pd.read_csv(manifest,keep_default_na=False)
    result=[]; features=[]
    for p in pairs.itertuples():
        shapes=[]
        for cohort in ['dev','hold']:
            u=getattr(p,'unit_'+cohort);f=getattr(p,'file_'+cohort)
            s=config[(config.unit==u)&(config.file==f)&(config.parcel_id.astype(int)==p.parcel_id)]
            require(len(s)==1,f'Need one explicit original-vector provenance row: {u}/{f}/{p.parcel_id}')
            r=s.iloc[0];v=Path(r.vector_path);require(v.is_file(),f'Vector missing: {v}')
            if r.sha256:require(sha(v)==r.sha256,f'Vector SHA mismatch: {v}')
            g=gpd.read_file(v,**({'layer':r.layer} if r.layer else {}))
            require(g.crs is not None and r.id_column in g,'CRS or ID field missing')
            g=g[pd.to_numeric(g[r.id_column],errors='coerce').eq(p.parcel_id)]
            if r.match_column:
                require(r.match_column in g,'Bad selector field')
                g=g[g[r.match_column].astype(str)==r.match_value]
            require(len(g)==1,'Ambiguous original polygon; select exact source feature rather than dissolve')
            require(g.geometry.iloc[0].is_valid and g.geometry.iloc[0].geom_type in ('Polygon','MultiPolygon'),'Invalid/nonpolygon source geometry; no silent repair')
            shape=g.to_crs(3035).geometry.iloc[0];require(not shape.is_empty and shape.area>0,'Empty/nonpositive geometry')
            shapes.append(shape);features.append(dict(unit=u,file=f,parcel_id=p.parcel_id,source=str(v),layer=r.layer,source_crs=str(g.crs),source_sha256=sha(v),geometry_sha256=hashlib.sha256(g.geometry.iloc[0].wkb).hexdigest(),area_m2=shape.area))
        a,b=shapes;inter=a.intersection(b).area;union=a.union(b).area
        result.append(dict(year=p.year,parcel_id=p.parcel_id,dev_area_m2=a.area,hold_area_m2=b.area,intersection_m2=inter,iou=inter/union,dev_overlap_fraction=inter/a.area,hold_overlap_fraction=inter/b.area,distance_m=a.distance(b),touches=a.touches(b),equals=a.equals(b),positive_area_overlap=inter>0,crs='EPSG:3035'))
    pd.DataFrame(features).to_csv(out/'original_polygon_provenance.csv',index=False)
    pd.DataFrame(result).to_csv(out/'original_polygon_overlap.csv',index=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--nc-root',type=Path,required=True);ap.add_argument('--stage4-root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--all-raw',action='store_true')
    ap.add_argument('--original-vectors',type=Path,help='Explicit original source geometry manifest, not raster-derived polygons')
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    b=pd.read_csv(I/'benchmark_identities.csv');common=pd.read_csv(I/'common_valid_identities.csv.gz');calkeys=pd.read_csv(I/'calibration_observations.csv')
    require(len(b)==1152 and len(common)==131401 and len(calkeys)==3051,'Frozen input count mismatch')
    status={'stage4_fit':'NOT_RUN','edge_scan':'NOT_RUN','original_polygon':'NOT_RUN'}
    try:
        e=stage4_audit(a.stage4_root,b,calkeys,a.out);status['stage4_fit']='PASS'
        require(ids(common)<=ids(e),'Common cohort not subset of eligible')
        status['nc_files_scanned']=scan_edges(a.nc_root,e,common,b,calkeys,a.out,a.all_raw);status['edge_scan']='PASS'
        if a.original_vectors:
            polygon_audit(a.original_vectors,a.out);status['original_polygon']='PASS'
        else:status['original_polygon']='BLOCKED_ORIGINAL_VECTOR_SOURCE_REQUIRED'
    except Exception as ex:
        status['error']=str(ex);raise
    finally:
        (a.out/'audit_status.json').write_text(json.dumps(status,indent=2),encoding='utf8')
    print(json.dumps(status,indent=2))
if __name__=='__main__':main()
