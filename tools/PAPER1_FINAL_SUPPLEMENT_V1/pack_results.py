import sys,json,hashlib,zipfile
from pathlib import Path
root=Path(sys.argv[1]);rc=list(map(int,sys.argv[2:]));expected=['S01_COMPLETE','S02_COMPLETE','S03_COMPLETE'];status=[]
for i,s in enumerate(expected):
    p=root/s[:3]/'status.json';actual=json.loads(p.read_text()).get('status') if p.is_file() else 'MISSING';status.append(dict(module=s[:3],exit=rc[i],status=actual,pass_=rc[i]==0 and actual==s))
(root/'summary_status.json').write_text(json.dumps(status,indent=2));manifest=[]
for p in sorted(root.rglob('*')):
    if p.is_file() and p.name not in ('file_manifest.json','S01_S02_S03_RESULTS_TO_UPLOAD.zip'):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(2**20),b''):h.update(b)
        manifest.append(dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=h.hexdigest()))
(root/'file_manifest.json').write_text(json.dumps(manifest,indent=2));z=root/'S01_S02_S03_RESULTS_TO_UPLOAD.zip'
# Full data remain on server; zip only top-level summaries/logs plus manifest, not duplicate per-unit / raw per-slot caches.
with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as f:
    for p in sorted(root.rglob('*')):
        if p.is_file() and p!=z and len(p.relative_to(root).parts)<=2 and (not p.name.endswith('.csv.gz') or p.parent.name in ('S02','S03')):f.write(p,p.relative_to(root))
print('UPLOAD_FILE='+str(z));print(json.dumps(status));sys.exit(0 if all(x['pass_'] for x in status) else 1)
