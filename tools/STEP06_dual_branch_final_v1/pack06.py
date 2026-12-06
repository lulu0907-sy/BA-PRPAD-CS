import sys,json,hashlib,zipfile
from pathlib import Path
p=Path(sys.argv[1]);entries=[]
for q in sorted(p.rglob('*')):
    if not q.is_file() or q.name in ('file_manifest.json','STEP06_RESULTS_TO_UPLOAD.zip'):continue
    h=hashlib.sha256()
    with q.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    entries.append(dict(rel=str(q.relative_to(p)),bytes=q.stat().st_size,sha256=h.hexdigest()))
(p/'file_manifest.json').write_text(json.dumps(entries,indent=2))
with zipfile.ZipFile(p/'STEP06_RESULTS_TO_UPLOAD.zip','w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for e in entries:z.write(p/e['rel'],e['rel'])
    z.write(p/'file_manifest.json','file_manifest.json')
print('PACKED',p/'STEP06_RESULTS_TO_UPLOAD.zip',flush=True)
