from pathlib import Path
import sys,hashlib,json,zipfile
root=Path(sys.argv[1]);out=root/'STEP04_RESULTS_TO_UPLOAD.zip';manifest=root/'STEP04_file_manifest.json'
files=sorted(p for p in root.rglob('*') if p.is_file() and p not in (out,manifest))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
manifest.write_text(json.dumps({'run_root':str(root),'files':[{'rel':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]},indent=2))
with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files+[manifest]:z.write(p,p.relative_to(root))
print('PACKED',out)
