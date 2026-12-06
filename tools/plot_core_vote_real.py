#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core vote illustration from STEP07-F verified BA-PRPAD counts.
No simulated heights or experiment rerun. Original No/Yes and Ratio axes retained.
"""
import argparse, base64, csv, hashlib, io, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib import font_manager

SOURCE_SHA256 = 'd49290408386555c74cdfb6a5a733ad9dfbaf60fc6817946a1bbf2f32ef7ddd8'
SOURCE_B64 = 'Y2FzZSxtZXRob2QsdmVyaWZpY2F0aW9uX2xldmVsLHpvbmUsdGltZSxyZXBsYXllZF92YWxpZCxhcmNoaXZlZF92YWxpZCxyZXBsYXllZF9hbm9tYWx5LGFyY2hpdmVkX2Fub21hbHksbWF0Y2gscGF0aCxtZXRyaWMscmVwbGF5ZWQsYXJjaGl2ZWQsY29tcGFyaXNvbl9hcmNoaXZlLGFic19lcnJvcixjb21wYXJpc29uX3BhdGgKMSxCQS1QUlBBRCxzZWxlY3RlZF90aW1lX2NvdW50cyxjZW50ZXIsdDE0LDEwNy4wLDEwNy4wLDkyLjAsOTIuMCxUcnVlLC9kYXRhL3N5L0JBLVBSQUQvYmFpZHVfZG93bmxvYWQvQkFfUFJQQURfcmVwcm9fZmluYWxfdjEvb3V0cHV0X25weV92MS8yMDE5X1RDRy8wNl9iYV9wcnBhZF9rMnAwX3RhdTBwNF9idzFwNS9waXhlbF9hbm9tYWx5X3JlY29yZHMubnB5LCwsLCwsCjEsQkEtUFJQQUQsc2VsZWN0ZWRfdGltZV9jb3VudHMsYm91bmRhcnksdDE0LDQzLjAsNDMuMCw2LjAsNi4wLFRydWUsL2RhdGEvc3kvQkEtUFJBRC9iYWlkdV9kb3dubG9hZC9CQV9QUlBBRF9yZXByb19maW5hbF92MS9vdXRwdXRfbnB5X3YxLzIwMTlfVENHLzA2X2JhX3BycGFkX2sycDBfdGF1MHA0X2J3MXA1L3BpeGVsX2Fub21hbHlfcmVjb3Jkcy5ucHksLCwsLCwKMSxCQS1QUlBBRCxzZWxlY3RlZF90aW1lX2NvdW50cyxhbGwsdDE0LDE1MC4wLDE1MC4wLDk4LjAsOTguMCxUcnVlLC9kYXRhL3N5L0JBLVBSQUQvYmFpZHVfZG93bmxvYWQvQkFfUFJQQURfcmVwcm9fZmluYWxfdjEvb3V0cHV0X25weV92MS8yMDE5X1RDRy8wNl9iYV9wcnBhZF9rMnAwX3RhdTBwNF9idzFwNS9waXhlbF9hbm9tYWx5X3JlY29yZHMubnB5LCwsLCwsCjEsTWVhblNURCxzZWxlY3RlZF90aW1lX2NvdW50cyxjZW50ZXIsdDE0LDEwNy4wLDEwNy4wLDUuMCw1LjAsVHJ1ZSwvZGF0YS9zeS9CQS1QUkFEL2JhaWR1X2Rvd25sb2FkL0JBX1BSUEFEX3JlcHJvX2ZpbmFsX3YxL291dHB1dF9ucHlfdjEvMjAxOV9UQ0cvMDZfYW5vbWFseV9rMi4wL3BpeGVsX2Fub21hbHlfcmVjb3Jkcy5ucHksLCwsLCwKMSxNZWFuU1RELHNlbGVjdGVkX3RpbWVfY291bnRzLGJvdW5kYXJ5LHQxNCw0My4wLDQzLjAsNi4wLDYuMCxUcnVlLC9kYXRhL3N5L0JBLVBSQUQvYmFpZHVfZG93bmxvYWQvQkFfUFJQQURfcmVwcm9fZmluYWxfdjEvb3V0cHV0X25weV92MS8yMDE5X1RDRy8wNl9hbm9tYWx5X2syLjAvcGl4ZWxfYW5vbWFseV9yZWNvcmRzLm5weSwsLCwsLAoxLE1lYW5TVEQsc2VsZWN0ZWRfdGltZV9jb3VudHMsYWxsLHQxNCwxNTAuMCwxNTAuMCwxMS4wLDExLjAsVHJ1ZSwvZGF0YS9zeS9CQS1QUkFEL2JhaWR1X2Rvd25sb2FkL0JBX1BSUEFEX3JlcHJvX2ZpbmFsX3YxL291dHB1dF9ucHlfdjEvMjAxOV9UQ0cvMDZfYW5vbWFseV9rMi4wL3BpeGVsX2Fub21hbHlfcmVjb3Jkcy5ucHksLCwsLCwKMixCQS1QUlBBRCxzZWxlY3RlZF90aW1lX2NvdW50cyxjZW50ZXIsdDEyLDI2NC4wLDI2NC4wLDAuMCwwLjAsVHJ1ZSwvZGF0YS9zeS9CQS1QUkFEL2JhaWR1X2Rvd25sb2FkL0JBX1BSUEFEX3JlcHJvX2ZpbmFsX3YxL291dHB1dF9ucHlfdjEvMjAyMF9UQ0cvMDZfYmFfcHJwYWRfazJwMF90YXUwcDRfYncxcDUvcGl4ZWxfYW5vbWFseV9yZWNvcmRzLm5weSwsLCwsLAoyLEJBLVBSUEFELHNlbGVjdGVkX3RpbWVfY291bnRzLGJvdW5kYXJ5LHQxMiwxNzkuMCwxNzkuMCwwLjAsMC4wLFRydWUsL2RhdGEvc3kvQkEtUFJBRC9iYWlkdV9kb3dubG9hZC9CQV9QUlBBRF9yZXByb19maW5hbF92MS9vdXRwdXRfbnB5X3YxLzIwMjBfVENHLzA2X2JhX3BycGFkX2sycDBfdGF1MHA0X2J3MXA1L3BpeGVsX2Fub21hbHlfcmVjb3Jkcy5ucHksLCwsLCwKMixCQS1QUlBBRCxzZWxlY3RlZF90aW1lX2NvdW50cyxhbGwsdDEyLDQ0My4wLDQ0My4wLDAuMCwwLjAsVHJ1ZSwvZGF0YS9zeS9CQS1QUkFEL2JhaWR1X2Rvd25sb2FkL0JBX1BSUEFEX3JlcHJvX2ZpbmFsX3YxL291dHB1dF9ucHlfdjEvMjAyMF9UQ0cvMDZfYmFfcHJwYWRfazJwMF90YXUwcDRfYncxcDUvcGl4ZWxfYW5vbWFseV9yZWNvcmRzLm5weSwsLCwsLAoyLE1lYW5TVEQsc2VsZWN0ZWRfdGltZV9jb3VudHMsY2VudGVyLHQxMiwyNjQuMCwyNjQuMCwxNS4wLDE1LjAsVHJ1ZSwvZGF0YS9zeS9CQS1QUkFEL2JhaWR1X2Rvd25sb2FkL0JBX1BSUEFEX3JlcHJvX2ZpbmFsX3YxL291dHB1dF9ucHlfdjEvMjAyMF9UQ0cvMDZfYW5vbWFseV9rMi4wL3BpeGVsX2Fub21hbHlfcmVjb3Jkcy5ucHksLCwsLCwKMixNZWFuU1RELHNlbGVjdGVkX3RpbWVfY291bnRzLGJvdW5kYXJ5LHQxMiwxNzkuMCwxNzkuMCwxMzcuMCwxMzcuMCxUcnVlLC9kYXRhL3N5L0JBLVBSQUQvYmFpZHVfZG93bmxvYWQvQkFfUFJQQURfcmVwcm9fZmluYWxfdjEvb3V0cHV0X25weV92MS8yMDIwX1RDRy8wNl9hbm9tYWx5X2syLjAvcGl4ZWxfYW5vbWFseV9yZWNvcmRzLm5weSwsLCwsLAoyLE1lYW5TVEQsc2VsZWN0ZWRfdGltZV9jb3VudHMsYWxsLHQxMiw0NDMuMCw0NDMuMCwxNTIuMCwxNTIuMCxUcnVlLC9kYXRhL3N5L0JBLVBSQUQvYmFpZHVfZG93bmxvYWQvQkFfUFJQQURfcmVwcm9fZmluYWxfdjEvb3V0cHV0X25weV92MS8yMDIwX1RDRy8wNl9hbm9tYWx5X2syLjAvcGl4ZWxfYW5vbWFseV9yZWNvcmRzLm5weSwsLCwsLAozLEJBLVBSUEFELHNlbGVjdGVkX3RpbWVfY291bnRzLGNlbnRlcix0MTMsMTA0LjAsMTA0LjAsMC4wLDAuMCxUcnVlLC9kYXRhL3N5L0JBLVBSQUQvYmFpZHVfZG93bmxvYWQvQkFfUFJQQURfcmVwcm9fZmluYWxfdjEvb3V0cHV0X25weV92MS8yMDIwX1RDRi8wNl9iYV9wcnBhZF9rMnAwX3RhdTBwNF9idzFwNS9waXhlbF9hbm9tYWx5X3JlY29yZHMubnB5LCwsLCwsCjMsQkEtUFJQQUQsc2VsZWN0ZWRfdGltZV9jb3VudHMsYm91bmRhcnksdDEzLDczLjAsNzMuMCwwLjAsMC4wLFRydWUsL2RhdGEvc3kvQkEtUFJBRC9iYWlkdV9kb3dubG9hZC9CQV9QUlBBRF9yZXByb19maW5hbF92MS9vdXRwdXRfbnB5X3YxLzIwMjBfVENGLzA2X2JhX3BycGFkX2sycDBfdGF1MHA0X2J3MXA1L3BpeGVsX2Fub21hbHlfcmVjb3Jkcy5ucHksLCwsLCwKMyxCQS1QUlBBRCxzZWxlY3RlZF90aW1lX2NvdW50cyxhbGwsdDEzLDE3Ny4wLDE3Ny4wLDAuMCwwLjAsVHJ1ZSwvZGF0YS9zeS9CQS1QUkFEL2JhaWR1X2Rvd25sb2FkL0JBX1BSUEFEX3JlcHJvX2ZpbmFsX3YxL291dHB1dF9ucHlfdjEvMjAyMF9UQ0YvMDZfYmFfcHJwYWRfazJwMF90YXUwcDRfYncxcDUvcGl4ZWxfYW5vbWFseV9yZWNvcmRzLm5weSwsLCwsLAozLE1lYW5TVEQsc2VsZWN0ZWRfdGltZV9jb3VudHMsY2VudGVyLHQxMywxMDQuMCwxMDQuMCw1LjAsNS4wLFRydWUsL2RhdGEvc3kvQkEtUFJBRC9iYWlkdV9kb3dubG9hZC9CQV9QUlBBRF9yZXByb19maW5hbF92MS9vdXRwdXRfbnB5X3YxLzIwMjBfVENGLzA2X2Fub21hbHlfazIuMC9waXhlbF9hbm9tYWx5X3JlY29yZHMubnB5LCwsLCwsCjMsTWVhblNURCxzZWxlY3RlZF90aW1lX2NvdW50cyxib3VuZGFyeSx0MTMsNzMuMCw3My4wLDEwLjAsMTAuMCxUcnVlLC9kYXRhL3N5L0JBLVBSQUQvYmFpZHVfZG93bmxvYWQvQkFfUFJQQURfcmVwcm9fZmluYWxfdjEvb3V0cHV0X25weV92MS8yMDIwX1RDRi8wNl9hbm9tYWx5X2syLjAvcGl4ZWxfYW5vbWFseV9yZWNvcmRzLm5weSwsLCwsLAozLE1lYW5TVEQsc2VsZWN0ZWRfdGltZV9jb3VudHMsYWxsLHQxMywxNzcuMCwxNzcuMCwxNS4wLDE1LjAsVHJ1ZSwvZGF0YS9zeS9CQS1QUkFEL2JhaWR1X2Rvd25sb2FkL0JBX1BSUEFEX3JlcHJvX2ZpbmFsX3YxL291dHB1dF9ucHlfdjEvMjAyMF9UQ0YvMDZfYW5vbWFseV9rMi4wL3BpeGVsX2Fub21hbHlfcmVjb3Jkcy5ucHksLCwsLCwK'
TAU = 0.40
CASES = [('No', 2, 't12', '2020_TCG', 1530037),
         ('Yes', 1, 't14', '2019_TCG', 1039730)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--source-csv', type=Path, help='Optional original stage6_count_replay.csv; must match archived SHA256')
    args = parser.parse_args()
    raw = args.source_csv.read_bytes() if args.source_csv else base64.b64decode(SOURCE_B64)
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise RuntimeError('Frozen source SHA256 mismatch')
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    data = []
    for label, case, time, unit, parcel in CASES:
        hits = [r for r in rows if r['case']==str(case) and r['method']=='BA-PRPAD' and r['zone']=='center' and r['time']==time and r['verification_level']=='selected_time_counts']
        if len(hits)!=1: raise RuntimeError('Missing or duplicate selected-time row')
        r = hits[0]
        n, k = int(float(r['archived_valid'])), int(float(r['archived_anomaly']))
        if not (r['match']=='True' and n==float(r['replayed_valid']) and k==float(r['replayed_anomaly']) and 0<=k<=n and n>0):
            raise RuntimeError('Archived/replayed counts differ')
        ratio = k/n
        if (ratio>=TAU)!=(label=='Yes'): raise RuntimeError('Vote inconsistent')
        data.append(dict(label=label,case=case,unit=unit,parcel=parcel,time=time,core_valid=n,core_response=k,ratio=ratio,threshold=TAU))
    out = args.outdir
    out.mkdir(parents=True,exist_ok=True)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = next((x for x in ['Arial','Liberation Sans','DejaVu Sans'] if x in installed),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.linewidth':0.8,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'mathtext.fontset':'dejavusans'})
    # Keep the original axes: Ratio 0.0--1.0 (0.2 intervals), No/Yes.
    fig, ax = plt.subplots(figsize=(2.15,2.05),facecolor='white')
    fig.subplots_adjust(left=.23,right=.96,bottom=.15,top=.96)
    heights = [r['ratio'] for r in data]
    ax.bar([0,1],heights,width=.58,color=['#91A7BA','#1F7A6E'],edgecolor='none',zorder=2)
    ax.set_xlim(-.5,1.5); ax.set_ylim(0,1)
    ax.set_xticks([0,1],['No','Yes']); ax.set_yticks([0,.2,.4,.6,.8,1]); ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.set_ylabel('Ratio',fontweight='bold',labelpad=1)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(axis='both',length=3,width=.8,pad=2)
    # Preserve the original threshold line; annotation now in empty space.
    ax.axhline(TAU,color='#475569',linestyle='--',linewidth=.9,zorder=3)
    ax.annotate(r'$\tau=0.40$',xy=(.38,TAU),xytext=(.23,.60),ha='center',va='bottom',fontsize=8,arrowprops=dict(arrowstyle='->',color='#334155',lw=.8),zorder=4)
    # Zero-height bar remains exactly zero; show its value rather than inventing height.
    for i,h in enumerate(heights):
        ax.text(i,h+.025,f'{h:.2f}',ha='center',va='bottom',fontsize=7.5,color='#1E293B',zorder=5)
    for ext in ['png','pdf','svg','tiff']:
        fig.savefig(out/f'core_vote_real.{ext}',dpi=600,facecolor='white')
    plt.close(fig)
    with (out/'core_vote_source.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(data)
    (out/'core_vote_provenance.json').write_text(json.dumps({'source_archive':'STEP07_RESULTS_TO_UPLOAD(1).zip (STEP07-F FIX02)','source_member':'F_real_cases/stage6_count_replay.csv','source_sha256':SOURCE_SHA256,'source_mode':'external' if args.source_csv else 'embedded archived CSV','note':'Response votes, not ground-truth damage labels; selected-time counts verified against Stage6 archive.','cases':data},indent=2),encoding='utf-8')
    for r in data: print(f"{r['label']}: {r['core_response']}/{r['core_valid']} = {r['ratio']:.8f}")
    print('CORE_VOTE_FIG_PASS',out)

if __name__=='__main__': main()
