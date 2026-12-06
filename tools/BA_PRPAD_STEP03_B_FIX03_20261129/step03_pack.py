#!/usr/bin/env python3
import argparse,zipfile,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root).resolve()
files=[q for q in root.rglob('*') if q.is_file() and q.name!='STEP03_RESULTS_TO_UPLOAD.zip' and '__pycache__' not in q.parts]
manifest={'run_root':str(root),'files':[{'rel':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]}
(root/'STEP03_file_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
files.append(root/'STEP03_file_manifest.json')
output=root/'STEP03_RESULTS_TO_UPLOAD.zip'
with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
 for file in files:z.write(file,file.relative_to(root))
print('STEP03_UPLOAD_ZIP='+str(output))
