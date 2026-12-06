import os, math
from pathlib import Path
cpu=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count();mem=int(next(s.split()[1] for s in open('/proc/meminfo') if s.startswith('MemAvailable:')))*1024
root=Path('/sys/fs/cgroup')
def ancestors(p,root):
    for q in (p,*p.parents):
        if q==root or root in q.parents:yield q
        if q==root:break
for ln in Path('/proc/self/cgroup').read_text().splitlines():
    _,ctrl,rel=ln.split(':',2)
    if not ctrl:
        for d in ancestors(root/rel.lstrip('/'),root):
            p=d/'cpu.max'
            if p.exists():
                q,t=p.read_text().split();cpu=min(cpu,max(1,int(q)//int(t))) if q!='max' else cpu
            p=d/'memory.max';u=d/'memory.current'
            if p.exists() and u.exists() and p.read_text().strip()!='max':mem=min(mem,max(0,int(p.read_text())-int(u.read_text())))
    else:
        for c in ('cpu','memory'):
            if c not in ctrl.split(','):continue
            roots=[root/ctrl,root/c,root/'cpu,cpuacct'] if c=='cpu' else [root/c]
            for r in roots:
                for d in ancestors(r/rel.lstrip('/'),r):
                    q=d/'cpu.cfs_quota_us';t=d/'cpu.cfs_period_us'
                    if c=='cpu' and q.exists() and t.exists() and int(q.read_text())>0:cpu=min(cpu,max(1,int(q.read_text())//int(t.read_text())))
                    q=d/'memory.limit_in_bytes';u=d/'memory.usage_in_bytes'
                    if c=='memory' and q.exists() and u.exists():mem=min(mem,max(0,int(q.read_text())-int(u.read_text())))
print(cpu,mem//(1024**3))
