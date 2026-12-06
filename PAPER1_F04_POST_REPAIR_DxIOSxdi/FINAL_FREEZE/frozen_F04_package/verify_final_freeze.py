#!/usr/bin/env python3
"""Read-only verification of server results and scripts against uploaded byte snapshots."""
import argparse,csv,json,hashlib,shutil
from pathlib import Path
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def checked(root,rel):
    p=(root/rel).resolve()
    if not p.is_relative_to(root.resolve()):raise RuntimeError("Unsafe path: "+rel)
    return p
def read(path):
    with path.open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parent
    a.out.mkdir(parents=False,exist_ok=False)
    rows=[]
    for category,folder,name in [
        ("package",root,"package_manifest.csv"),
        ("result",a.base,"server_result_manifest.csv"),
        ("script",a.base,"server_script_manifest.csv")]:
        for x in read(root/name):
            f=checked(folder,x["relative_path"])
            got=sha(f) if f.is_file() else ""
            size=f.stat().st_size if f.is_file() else -1
            ok=got==x["sha256"] and size==int(x["bytes"])
            rows.append(dict(category=category,relative_path=x["relative_path"],expected_bytes=x["bytes"],actual_bytes=size,expected_sha256=x["sha256"],actual_sha256=got,match=ok))
    with (a.out/"verification.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    bad=[r for r in rows if not r["match"]]
    status=dict(status="F04_DATA_CODE_FREEZE_PASS" if not bad else "F04_VERIFY_FAIL",checked=len(rows),mismatch=len(bad),
                scope="Uploaded A-C and F01-F03 result snapshots, executed workflow scripts and F04 derived tables/draft figures; original raw input files not rehashed here.",
                manuscript_layout="Pending; draft figures omit unavailable original RGB/geometry assets.")
    (a.out/"status.json").write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2))
    if bad:
        for x in bad[:20]:print("MISMATCH",x["category"],x["relative_path"])
        raise SystemExit(1)
    shutil.copytree(root,a.out/"frozen_F04_package")
    print("F04_DATA_CODE_FREEZE_PASS")
if __name__=="__main__":main()
