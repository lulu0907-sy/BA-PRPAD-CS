#!/usr/bin/env python3
"""Read-only audit of frozen Stage3 order and Stage4 same-index date mixing.
No model inference, fitting, recalibration or modification of source data.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from netCDF4 import Dataset, num2date
from scipy.ndimage import binary_erosion

def dates(ds, band):
    v = ds.groups[band].variables["time"]
    a = v[:]
    if np.ma.getmaskarray(a).any():
        raise ValueError("masked time coordinates")
    return tuple(str(x) for x in num2date(
        np.asarray(a), v.units, getattr(v, "calendar", "standard")))

def tcols(names):
    return sorted([str(c) for c in names if re.fullmatch(r"t\d+", str(c))],
                  key=lambda c: int(c[1:]))

def compare(a, b):
    return bool(np.allclose(a, b, rtol=0, atol=2e-6, equal_nan=True))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    base, out = args.base, args.out
    out.mkdir(exist_ok=True)
    project = base/"baidu_download/BA_PRPAD_repro_final_v1"
    root = project/"output_npy_v1"
    raw = base/"datasets/Sen4AgriNet/data"
    sys.path.insert(0, str(project))
    from npy_table_io import read_table
    mix_rows, replay_rows, errors = [], [], []
    for year in (2019, 2020):
        for region in ("TCF","TCG","TDG"):
            unit = f"{year}_{region}"
            folder = raw/str(year)/("31"+region)
            stage = root/unit
            print("UNIT", unit, flush=True)
            try:
                d = read_table(stage/"04_parcel_timeseries/parcel_center_timeseries_median.npy")
                tc = tcols(d.columns)
                if not tc or not {"file","crop_label"}.issubset(d.columns):
                    raise ValueError("Stage4 schema: "+str(list(d.columns)))
                d["file"] = d.file.astype(str).map(lambda f: Path(f).name)
                d["file"] = d.file.map(lambda f: f if f.endswith(".nc") else f+".nc")
                d[tc] = d[tc].apply(pd.to_numeric, errors="coerce")
                d[tc] = d[tc].where(np.isfinite(d[tc]))
                counts = d.groupby(["file","crop_label"], dropna=False)[tc].count()
                date_map = {}
                for file in sorted(d.file.unique()):
                    try:
                        with Dataset(folder/file) as ds:
                            a,b = dates(ds,"B04"),dates(ds,"B08")
                            if a != b:
                                raise ValueError("B04/B08 decoded time mismatch")
                            date_map[file] = a
                    except Exception as exc:
                        errors.append((unit,"time",file,str(exc)))
                hist = defaultdict(Counter)
                same_file_pairs = Counter()
                beyond = 0
                for (file,crop), row in counts.iterrows():
                    seq = date_map.get(file)
                    if seq is None:
                        continue
                    for col in tc:
                        n = int(row[col])
                        if not n:
                            continue
                        j = int(col[1:])-1
                        if j >= len(seq):
                            beyond += n
                            continue
                        k = (str(crop),col)
                        hist[k][seq[j][:10]] += n
                        same_file_pairs[k] += n*(n-1)//2
                unit_rows = []
                for (crop,col), h in hist.items():
                    n = sum(h.values())
                    total = n*(n-1)//2
                    same = sum(v*(v-1)//2 for v in h.values())
                    cross = total - same_file_pairs[(crop,col)]
                    mismatch = total-same
                    if cross:
                        span = (pd.Timestamp(max(h))-pd.Timestamp(min(h))).days
                        unit_rows.append(dict(unit=unit,crop=crop,time_col=col,
                            valid_records=n,distinct_calendar_dates=len(h),
                            date_span_days=span,cross_patch_pairs=cross,
                            different_date_pairs=mismatch,
                            mismatch_fraction=mismatch/cross))
                mix_rows.extend(unit_rows)
                cross = sum(r["cross_patch_pairs"] for r in unit_rows)
                mis = sum(r["different_date_pairs"] for r in unit_rows)
                print("STAGE4_ROWS",len(d),"SOURCE_FILES",d.file.nunique(),
                      "DATE_MAP_FILES",len(date_map),"BEYOND_RAW_TIME",beyond)
                print("CROP_INDEX_GROUPS",len(unit_rows),
                      "MIXED_DATE_GROUPS",sum(r["distinct_calendar_dates"]>1 for r in unit_rows),
                      "CROSS_PATCH_PAIR_MISMATCH",mis/cross if cross else None,
                      "MAX_DATE_SPAN_DAYS",max((r["date_span_days"] for r in unit_rows),default=None),
                      flush=True)
                if beyond:
                    errors.append((unit,"stage4","finite beyond raw time",str(beyond)))
                # Five deterministic patches, smallest/largest frozen parcel per patch.
                files = sorted(f for f in date_map
                    if (stage/"03_pixel_timeseries/chunks"/(Path(f).stem+".npy")).is_file())
                if not files:
                    raise ValueError("no matched frozen Stage3 chunks")
                sample = [files[i] for i in sorted(set(np.linspace(
                    0,len(files)-1,min(5,len(files)),dtype=int)))]
                for file in sample:
                    try:
                        q = stage/"03_pixel_timeseries/chunks"/(Path(file).stem+".npy")
                        a = np.load(q,allow_pickle=False,mmap_mode="r")
                        ids,n = np.unique(a["parcel_id"],return_counts=True)
                        order = np.argsort(n,kind="stable")
                        selected = list(dict.fromkeys([int(ids[order[0]]),int(ids[order[-1]])]))
                        with Dataset(folder/file) as ds:
                            pm = np.asarray(ds.groups["parcels"].variables["parcels"][:])
                            red = np.ma.asarray(ds.groups["B04"].variables["B04"][:],
                                                dtype=np.float32).filled(np.nan)
                            nir = np.ma.asarray(ds.groups["B08"].variables["B08"][:],
                                                dtype=np.float32).filled(np.nan)
                            with np.errstate(divide="ignore",invalid="ignore"):
                                nd = (nir-red)/(nir+red+1e-6)
                            nd[(nd<-.1)|(nd>1.)] = np.nan
                        seq = date_map[file]
                        sort = np.argsort(seq,kind="stable")
                        cols = tcols(a.dtype.names)[:len(seq)]
                        if len(cols)!=len(seq) or nd.shape[0]!=len(seq):
                            raise ValueError("time shape mismatch")
                        for pid in selected:
                            g = a[a["parcel_id"]==pid]
                            x,y = g["x"].astype(int),g["y"].astype(int)
                            frozen = np.column_stack([g[c] for c in cols]).astype(float)
                            orig = nd[:,y,x].T
                            ce = g["pixel_type"].astype(str)=="center"
                            ed = g["pixel_type"].astype(str)=="boundary"
                            mask = pm==pid
                            it = max(1,int(np.sqrt(mask.sum())/20))
                            core = binary_erosion(mask,iterations=it)
                            boundary = mask & ~core
                            fc,fb = np.zeros_like(mask),np.zeros_like(mask)
                            fc[y[ce],x[ce]]=True
                            fb[y[ed],x[ed]]=True
                            rec = dict(unit=unit,file=file,parcel_id=pid,
                                iterations=it,raw_pixels=int(mask.sum()),
                                frozen_rows=len(g),raw_order_match=compare(frozen,orig),
                                chronological_order_match=compare(frozen,orig[:,sort]),
                                core_difference_pixels=int(np.count_nonzero(fc!=core)),
                                boundary_difference_pixels=int(np.count_nonzero(fb!=boundary)),
                                labels_complete=bool((ce|ed).all() and not (ce&ed).any()),
                                coordinate_unique=len(set(zip(x,y)))==len(g))
                            replay_rows.append(rec)
                            print("REPLAY",rec,flush=True)
                    except Exception as exc:
                        errors.append((unit,"replay",file,str(exc)))
            except Exception as exc:
                errors.append((unit,"unit","",str(exc)))
    pd.DataFrame(mix_rows).to_csv(out/"date_mixing_by_crop_index.csv",index=False)
    pd.DataFrame(replay_rows).to_csv(out/"frozen_stage3_replay.csv",index=False)
    pd.DataFrame(errors,columns=["unit","module","file","error"]).to_csv(
        out/"errors.csv",index=False)
    print("REPLAY_CASES",len(replay_rows),
          "RAW_ORDER_MATCH",sum(r["raw_order_match"] for r in replay_rows),
          "CHRONOLOGICAL_ORDER_MATCH",sum(r["chronological_order_match"] for r in replay_rows))
    print("GEOMETRY_MATCH",sum(r["core_difference_pixels"]==0 and
        r["boundary_difference_pixels"]==0 and r["labels_complete"] and
        r["coordinate_unique"] for r in replay_rows))
    print("ERRORS",len(errors))
    print("AUDIT_OUTPUT",out)
    print("TIME_ALIGNMENT_DIAGNOSTIC_COMPLETE")

if __name__=="__main__":
    main()
