#!/usr/bin/env python3
"""Run both selected frozen-result verification suites using local paths."""
import argparse,csv,hashlib,json,os,subprocess,sys
from pathlib import Path

def main():
    if not __debug__: raise SystemExit('Do not use Python -O (assertions are required).')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True,help='Extracted reproduction_results directory')
    p.add_argument('--out',type=Path,required=True,help='New audit directory')
    a=p.parse_args(); root=Path(__file__).resolve().parents[1]; data=a.data.resolve(); out=a.out.resolve()
    if not (data/'export_manifest.csv').is_file():raise SystemExit('Missing export_manifest.csv in --data')
    if out.is_relative_to(data) or out.is_relative_to(root):raise SystemExit('Output must be outside source and frozen data trees')
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1');env.pop('PYTHONOPTIMIZE',None);env.pop('PYTHONPATH',None)
    results=[]
    try:
        subprocess.run([sys.executable,str(root/'release/verify_sources.py')],cwd=out,env=env,check=True)
        for name,h in [('verify_ba_prpad_level1.py','dda12858b8f1989319927bd479071bc9db6e282f791a4f88e93db87743d5138d'),('verify_ba_prpad_level1_extended.py','e042ba4267e34bdd82d674f319b54dd3c9ac4b1bb6ba96af8b7a40c0d779933e')]:
            if hashlib.sha256((root/'release'/name).read_bytes()).hexdigest()!=h:raise RuntimeError('Verifier hash mismatch: '+name)
        for phase,name,expected in [('primary','verify_ba_prpad_level1.py','SELECTED_LEVEL1_CHECKS_PASS'),('extended','verify_ba_prpad_level1_extended.py','EXTENDED_SELECTED_LEVEL1_CHECKS_PASS')]:
            subprocess.run([sys.executable,str(root/'release'/name),'--data',str(data),'--repo',str(root),'--out',str(out/phase)],cwd=out,env=env,check=True)
            s=json.loads((out/phase/'status.json').read_text());checks=s['checks']
            if s['status']!=expected or len(checks)!=9 or any(c['status']!='PASS' for c in checks):raise RuntimeError('Unexpected phase status: '+phase)
            results.extend(dict(phase=phase,**c) for c in checks)
        n=sum(c['rows'] for c in results if 'max_abs_error' in c); err=max(c['max_abs_error'] for c in results if 'max_abs_error' in c)
        if n!=7124 or err>1e-12:raise RuntimeError('Unexpected count or tolerance')
        with (out/'combined_audit.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['phase','check','rows','status','historical_pins','max_abs_error']);w.writeheader();w.writerows(results)
        s=dict(status='SELECTED_LEVEL1_RELEASE_CHECKS_PASS',checks=len(results),numeric_records=n,max_abs_error=err,limits='Selected frozen-result checks only; see phase status files and docs/LEVEL1.md.')
        (out/'status.json').write_text(json.dumps(s,indent=2)+'\n');print(json.dumps(s,indent=2))
    except Exception as exc:
        (out/'FAILED.txt').write_text(repr(exc)+'\n');raise
if __name__=='__main__':main()
