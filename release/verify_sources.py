#!/usr/bin/env python3
import csv,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((root/'manifests/source_manifest.csv').open()))
bad=[]
for r in rows:
 p=root/r['path']
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:bad.append(r['path'])
print(f'SOURCES_CHECKED={len(rows)} MISMATCH={len(bad)}')
for p in bad:print(p)
raise SystemExit(bool(bad))
