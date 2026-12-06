import hashlib,json,sys,zipfile
from pathlib import Path
p=Path(sys.argv[1]);z=p/'STEP07_RESULTS_TO_UPLOAD.zip';man=p/'file_manifest.json'
if z.exists() or man.exists():raise RuntimeError('refuse overwrite pack')
files=[x for x in sorted(p.rglob('*')) if x.is_file() and x.name not in ('file_manifest.json','STEP07_RESULTS_TO_UPLOAD.zip')]
def sha(x):
 h=hashlib.sha256()
 with x.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
rows=[dict(rel=str(x.relative_to(p)),bytes=x.stat().st_size,sha256=sha(x)) for x in files];man.write_text(json.dumps(rows,indent=2)+'\n')
with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as q:
 for x in files+[man]:q.write(x,x.relative_to(p))
print('PACKED',z,'manifest',len(rows),flush=True)
