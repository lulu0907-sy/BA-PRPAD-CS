#!/usr/bin/env python3
"""Read-only source; dry-run by default. Export to fresh private staging dir. No redistribution authorization implied."""
import argparse,csv,hashlib,json,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--tier',choices=['results','method'],default='results');p.add_argument('--copy',action='store_true');p.add_argument('--manifest',type=Path,default=Path(__file__).resolve().parents[1]/'manifests/data_export_plan.csv');a=p.parse_args()
base=a.base.resolve();rows=[r for r in csv.DictReader(a.manifest.open()) if r['tier']=='results' or a.tier=='method' and r['tier']=='method']; missing=[];sizebad=[];total=0
for r in rows:
 rel=Path(r['relative_path']);s=base/rel
 if rel.is_absolute() or '..' in rel.parts or not s.resolve().is_relative_to(base):raise SystemExit('UNSAFE PATH '+str(rel))
 if not s.is_file():missing.append(str(rel));continue
 n=s.stat().st_size;total+=n
 if r['bytes'] and n!=int(r['bytes']):sizebad.append(str(rel))
print(json.dumps(dict(tier=a.tier,files=len(rows),bytes=total,missing=missing,size_mismatch=sizebad,copy_requested=a.copy),indent=2))
if missing or sizebad:raise SystemExit('STOP: input missing or size changed')
if not a.copy:raise SystemExit(0)
if a.out is None:raise SystemExit('--out required for --copy')
out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
with (out/'export_manifest.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['relative_path','bytes','sha256','historical_pin_verified'])
 for r in rows:
  rel=Path(r['relative_path']);s=base/rel;t=out/rel;h=sha(s)
  if r['sha256'] and h!=r['sha256']:raise SystemExit('STOP: SHA mismatch '+str(rel))
  t.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(s,t)
  if sha(t)!=h:raise SystemExit('STOP: copy mismatch '+str(rel))
  w.writerow([str(rel),t.stat().st_size,h,bool(r['sha256'])]);f.flush()
(out/'EXPORT_COMPLETE.json').write_text(json.dumps(dict(status='PRIVATE_EXPORT_COMPLETE',tier=a.tier,files=len(rows),bytes=total),indent=2))
print('PRIVATE_EXPORT_COMPLETE',out)
