"""Pack the completed original run and repair outputs with a new uniquely named manifest."""
import sys,json,hashlib,zipfile
from pathlib import Path
p=Path(sys.argv[1]);tag=sys.argv[2]
manifest=p/f'file_manifest_FIX01_{tag}.json';out=p/f'STEP06_RESULTS_FIX01_{tag}.zip'
if manifest.exists() or out.exists():raise RuntimeError('refusing overwrite')
entries=[]
for q in sorted(p.rglob('*')):
    if not q.is_file() or q.suffix=='.zip' or q.name.startswith('file_manifest'):continue
    h=hashlib.sha256()
    with q.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    entries.append(dict(rel=str(q.relative_to(p)),bytes=q.stat().st_size,sha256=h.hexdigest()))
with manifest.open('x') as f:json.dump(entries,f,indent=2)
with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for e in entries:z.write(p/e['rel'],e['rel'])
    z.write(manifest,'file_manifest.json')
print('UPLOAD_FILE='+str(out),flush=True)
