from pathlib import Path
from netCDF4 import Dataset
import numpy as np
import csv
import hashlib

BASE = Path("/data/sy/BA-PRAD")
ROOT = BASE / "datasets/Sen4AgriNet/data"

def read_mask(year, tile, patch, pid):
    p = ROOT / str(year) / tile
    p = p / f"{year}_{tile}_patch_{patch}.nc"
    with Dataset(p) as ds:
        g = ds.groups["parcels"]
        v = g.variables["parcels"]
        a = np.ma.filled(v[:], 0)
        x = np.asarray(g.variables["x"][:])
        y = np.asarray(g.variables["y"][:])
        t = np.asarray(v.getncattr("transform"))
        assert "32631" in str(v.getncattr("crs"))
        assert np.allclose(t[[0,1,3,4]], [10,0,0,-10])
        assert a.shape == (len(y), len(x))
        assert np.allclose(x, t[2]+10*(np.arange(len(x))+0.5), rtol=0)
        assert np.allclose(y, t[5]-10*(np.arange(len(y))+0.5), rtol=0)
        assert np.allclose(x % 10, 5, rtol=0)
        assert np.allclose(y % 10, 5, rtol=0)
        r, c = np.where(a == pid)
        assert len(r) > 0
        pts = set(zip(x[c].astype(int), y[r].astype(int)))
        bounds = (x.min()-5,y.min()-5,x.max()+5,y.max()+5)
        return pts, bounds

results = []
for year,pid,p1,p2 in [
    (2019,893600,"06_00","06_27"),
    (2020,1535629,"05_00","05_27")
]:
    a, ba = read_mask(year,"31TCF",p1,pid)
    b, bb = read_mask(year,"31TCG",p2,pid)
    i, u = a & b, a | b
    outside = sum(not (bb[0]<x<bb[2] and bb[1]<y<bb[3])
                  for x,y in a)
    row = dict(
        year=year, parcel_id=pid,
        dev_pixels=len(a), hold_pixels=len(b),
        intersection_pixels=len(i), union_pixels=len(u),
        intersection_m2=len(i)*100,
        iou=len(i)/len(u),
        dev_overlap=len(i)/len(a),
        hold_overlap=len(i)/len(b),
        dev_only=len(a-b), hold_only=len(b-a),
        dev_outside_hold=outside,
        identical=a==b, hold_subset=b<=a
    )
    results.append(row)
    print(row, flush=True)
    p = BASE / f"IJDE_COLLISION_PIXELS_{year}_{pid}.csv"
    with p.open("w") as f:
        w = csv.writer(f)
        w.writerow(["x","y","dev","hold"])
        for x,y in sorted(u):
            w.writerow([x,y,int((x,y) in a),int((x,y) in b)])

out = BASE / "IJDE_COLLISION_OVERLAP_FINAL.csv"
with out.open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)
print("RASTER_OVERLAP_AUDIT_COMPLETED")
