#!/usr/bin/env python3
"""Render only manuscript Figures 8 and 9 from hash-pinned Level 1 inputs."""
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
PINS = {'common.py': 'dec2f6b062a2bd30d140260882fc656d3599cf045a5721f2e4d9e76def48ce91', 'plot_fig08_mechanism.py': 'bf9cbb540736bdfb16814d96aa73959ad3d0d8abc2de8a4e04cef870ebb3d5dc', 'plot_fig09_partial_core.py': '056b9d5de3ac15de8c8ce9e6977d455ebc20cb2cbafa81ee73783a5d7fb36992'}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--dpi',type=int,default=150);a=p.parse_args()
    root=Path(__file__).resolve().parents[1];data=a.data.resolve();out=a.out.resolve();run=data/'PAPER1_FINAL_SUPPLEMENT_V1/run_20261205_143649_13117'
    if not run.is_dir() or out.is_relative_to(data) or out.is_relative_to(root) or a.dpi<150:raise SystemExit('Invalid data/output/DPI; output must be outside frozen data and repository.')
    for n,h in PINS.items():
        if hashlib.sha256((root/'tools'/n).read_bytes()).hexdigest()!=h:raise RuntimeError('Source hash mismatch: '+n)
    out.mkdir(parents=True,exist_ok=False);reports={}
    for i,n in [(8,'plot_fig08_mechanism.py'),(9,'plot_fig09_partial_core.py')]:
        d=out/f'fig{i:02}';subprocess.run([sys.executable,str(root/'tools'/n),'--run-dir',str(run),'--outdir',str(d),'--dpi',str(a.dpi)],check=True,cwd=out)
        r=json.loads((d/'render_audit.json').read_text());r.pop('run_dir',None)
        if r['status']!=f'FIG{i:02}_COMPLETE' or r['verified_input_files']!=5:raise RuntimeError('Unexpected render status')
        reports[f'fig{i:02}']=r
    s={'status':'SELECTED_FIGURES_RENDER_PASS','figures':[8,9],'reports':reports,'limits':'Not pixel identity; other figures and detector scoring not verified.'};(out/'status.json').write_text(json.dumps(s,indent=2)+'\n');print(s['status'])
if __name__=='__main__':main()
