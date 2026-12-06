#!/usr/bin/env python3
"""Paper 1 F01 fixed-example plots. Read only; no detector inference or refitting."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

A_REL = 'PAPER1_TEMPORAL_STAGEA_GRdDyHFC/source_date_mapping.csv.gz'
F_REL = 'PAPER1_TEMPORAL_FINAL_F01_pOr3XjjV'
ROOT_REL = 'baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1'
DATE_SHA = '004d4120ae810f2ed152d66abbe68438072d9e9a1f53ad6ecfb83ef33fe06478'
TRAJ_SHA = 'eccceba1b2b7eddaa8ded6ccb388dae37f1dd180801d90fc6dc0fad8fb8acff5'
STATUS_SHA = '04d4c655d4364808b3f7df5aa07d682da0934f6183c7639c02aad121b6952d00'
CASES = {
    '2019_TCG': (1039730, '914b07717c347f08ec5af0345ea87b7068ab7a1e86fda044eaf926667367b2a5'),
    '2020_TCG': (1530037, 'ff71d3dfcf3f7bd734d6d172d19c9930b399b1157120e8a0a76b7c6c49547cb1'),
    '2020_TCF': (1590591, '156d70f9222de449f73fc02ebd93ff33cf255f9c6ca7f8d0749bd5a8f7225bcb'),
}
K = 2.0
EPS = 1e-6

def req(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def pin(p, expected):
    req(p.is_file(), 'Missing file: ' + str(p))
    req(sha(p) == expected, 'SHA256 mismatch: ' + str(p))
    print('SHA256_PASS', p, flush=True)
    return p

def basename(v):
    return str(v).replace('\\', '/').rsplit('/', 1)[-1]

def reference_stats(mat):
    # One reference per full parcel identity per calendar day. F01 spatial branch.
    n = np.isfinite(mat).sum(axis=0)
    m = np.full(mat.shape[1], np.nan)
    s = np.full(mat.shape[1], np.nan)
    ok = n > 0
    if ok.any():
        m[ok] = np.nanmedian(mat[:, ok], axis=0)
        s[ok] = 1.4826 * np.nanmedian(np.abs(mat[:, ok] - m[None, ok]), axis=0)
    # F01 zero/nonfinite-scale replacement. Missing location stays unsupported.
    s[~np.isfinite(s) | (s == 0)] = EPS
    return n, m, s

def rebuild(base, unit):
    pid, stage4_sha = CASES[unit]
    f01 = base / F_REL
    status = pin(f01 / 'status.json', STATUS_SHA)
    req(json.loads(status.read_text())['status'] == 'F01_COMPLETE', 'F01 not complete')
    tp = pin(f01 / 'fixed_case_trajectories.csv', TRAJ_SHA)
    dp = pin(base / A_REL, DATE_SHA)
    sp = pin(base / ROOT_REL / unit / '04_parcel_timeseries' / 'parcel_center_timeseries_median.npy', stage4_sha)
    traj = pd.read_csv(tp, float_precision='round_trip')
    target = traj[(traj.unit == unit) & (traj.parcel_id == pid)].copy()
    req(len(target) > 0 and target.file.nunique() == 1, 'Target identity missing/ambiguous')
    target['timestamp'] = pd.to_datetime(target.date, errors='raise')
    target = target.sort_values('timestamp').reset_index(drop=True)
    target['day'] = target.timestamp.dt.strftime('%Y-%m-%d')
    req(target.day.is_unique and target.raw_index.is_unique, 'Duplicate target date/index')
    file = basename(target.file.iloc[0])
    days = target.day.tolist()
    lookup = {d: j for j, d in enumerate(days)}
    date_table = pd.read_csv(dp)
    date_table = date_table[date_table.unit == unit]
    req(not date_table.file.duplicated().any(), 'Duplicate patch date maps')
    mapping = {basename(r.file): str(r.dates).split('|') for r in date_table.itertuples()}
    a = np.load(sp, mmap_mode='r', allow_pickle=False)
    req(a.dtype.names is not None, 'Expected structured Stage4 NPY')
    cols = sorted([c for c in a.dtype.names if re.fullmatch(r't\d+', c)], key=lambda c: int(c[1:]))
    req(cols == [f't{i+1}' for i in range(len(cols))], 'Nonconsecutive time columns')
    keys = pd.DataFrame({k: a[k] for k in ('year','region','file','parcel_id','crop_label')})
    keys['file'] = keys.file.map(basename)
    keys['parcel_id'] = keys.parcel_id.astype('int64')
    req(not keys.duplicated(['year','region','file','parcel_id']).any(), 'Duplicate Stage4 identity')
    req(set(keys.year.astype(str)+'_'+keys.region.astype(str).str.upper()) == {unit}, 'Wrong Stage4 unit')
    req(set(keys.file) == set(mapping), 'Stage4/date-map file mismatch')
    ix = np.flatnonzero((keys.file == file) & (keys.parcel_id == pid))
    req(len(ix) == 1, 'Target Stage4 row not unique')
    h = int(ix[0]); crop = keys.crop_label.iloc[h]
    group = np.flatnonzero(keys.crop_label.to_numpy() == crop)
    req(len(group) >= 4, 'F01 minimum total crop group size not met')
    ref = group[group != h]
    all_idx = np.r_[h, ref]
    raw = np.column_stack([a[c][all_idx] for c in cols]).astype(float)
    # Match F01 numeric range check exactly (float32 representation of -0.1).
    raw[~np.isfinite(raw) | (raw < float(np.float32(-0.1))) | (raw > 1.0)] = np.nan
    aligned = np.full((len(all_idx), len(days)), np.nan)
    for i, k in enumerate(all_idx):
        f = keys.file.iloc[k]
        ds = mapping[f]; dd = [x[:10] for x in ds]
        req(len(ds) <= len(cols) and len(set(dd)) == len(dd), 'Duplicate day or too many slots: '+f)
        req(not np.isfinite(raw[i, len(ds):]).any(), 'Finite NDVI beyond patch dates: '+f)
        for j, d in enumerate(dd):
            if d in lookup:
                aligned[i, lookup[d]] = raw[i, j]
    for r in target.itertuples():
        req(mapping[file][int(r.raw_index)] == r.date, 'Frozen target raw index/date mismatch')
    refs = aligned[1:]
    n, med, sig = reference_stats(refs)
    # Compare all observations to frozen F01: do not accept a new visual reference.
    for name, v, frozen in [('target', aligned[0], target.core_median.to_numpy(float)),
                            ('median', med, target.reference_median.to_numpy(float)),
                            ('sigma', sig, target.reference_sigma.to_numpy(float))]:
        req(np.allclose(v, frozen, atol=1e-12, rtol=0, equal_nan=True), 'F01 replay mismatch: '+name)
    req(np.array_equal(n, target.n_reference.to_numpy(int)), 'F01 reference counts mismatch')
    print('F01_REFERENCE_REPLAY_PASS', unit, pid, 'dates', len(days), 'pool', len(ref), 'daily_support', int(n.min()), int(n.max()), flush=True)
    return target, keys.iloc[ref].copy(), refs, crop

def plot(target, ref_keys, refs, crop, out, max_lines=0, ref_legend=False):
    from matplotlib.ticker import MultipleLocator
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
                         'font.size':11,'axes.labelsize':12,'xtick.labelsize':10,'ytick.labelsize':10,
                         'axes.linewidth':1.0,'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white',
                         'axes.facecolor':'white','savefig.facecolor':'white'})
    x = pd.to_datetime(target.day).to_numpy()
    y = target.core_median.to_numpy(float)
    m = target.reference_median.to_numpy(float)
    s = target.reference_sigma.to_numpy(float)
    n = target.n_reference.to_numpy(int)
    support = (n > 0) & np.isfinite(m) & np.isfinite(s)
    lo = np.where(support, m-K*s, np.nan); hi = np.where(support, m+K*s, np.nan)
    # Expand axes to include the actual, unclipped robust band. Same limits for both panels.
    vals = np.r_[y, lo, hi, refs.ravel()]
    vals = vals[np.isfinite(vals)]
    ymin = min(-.2, np.floor(vals.min()/.2)*.2)
    ymax = max(1., np.ceil(vals.max()/.2)*.2)
    eligible = np.flatnonzero(np.isfinite(refs).any(axis=1))
    # Default: display every eligible reference. Optional subset affects visualization only.
    chosen = eligible
    if max_lines > 0 and len(eligible) > max_lines:
        # Deterministic identity order, no selection on anomaly scores/curve shapes.
        chosen = np.array(sorted(eligible, key=lambda i: hashlib.sha256(f'{ref_keys.iloc[i].file}|{ref_keys.iloc[i].parcel_id}'.encode()).hexdigest())[:max_lines])
    def axes():
        fig, ax = plt.subplots(figsize=(4.95,3.08))
        fig.subplots_adjust(left=.16,right=.98,bottom=.19,top=.95)
        ax.set_ylim(ymin,ymax)
        # Keep a five-day margin at both ends to avoid clipping endpoint markers.
        pad = np.timedelta64(5, "D")
        ax.set_xlim(x[0] - pad, x[-1] + pad)
        ax.set_ylabel('NDVI'); ax.set_xlabel('Calendar date ($d$)')
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax.yaxis.set_major_locator(MultipleLocator(.2))
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(direction='out',length=3,width=.9,pad=3)
        return fig, ax
    marks = list(range(0,len(x),max(1,len(x)//7)))
    if marks[-1] != len(x)-1: marks.append(len(x)-1)
    def save(fig, name):
        for ext in ('png','pdf','svg'):
            fig.savefig(out/f'{name}.{ext}',dpi=600)
        plt.close(fig)
    fig, ax = axes()
    ax.plot(x,y,color='#C8102E',lw=1.8,marker='o',markevery=marks,ms=4.3,mfc='white',mec='#C8102E',mew=1.25,label=r'Target parcel ($p$)')
    ax.legend(loc='upper right',fontsize=9,frameon=True,edgecolor='#D6DCE3',framealpha=1)
    save(fig,'01_target_parcel_ndvi')
    fig, ax = axes()
    ax.fill_between(x,lo,hi,where=support,color='#A9C8E1',alpha=.42,lw=0,label=r'$m_{p,d}\pm K\sigma_{p,d}$',zorder=1)
    for j,i in enumerate(chosen):
        v = refs[i]; ax.plot(x,v,color='#8DB3D2',alpha=.27,lw=.7,zorder=2,label='Same-crop reference parcels' if j==0 else None)
        ok=np.isfinite(v); ax.scatter(x[ok],v[ok],s=3,color='#8DB3D2',alpha=.22,linewidths=0,zorder=2)
    ax.plot(x,np.where(support,m,np.nan),color='#1766A5',lw=1.9,marker='o',markevery=marks,ms=4.3,mfc='white',mec='#1766A5',mew=1.25,label=r'Median $m_{p,d}$',zorder=4)
    if ref_legend: ax.legend(loc='upper right',fontsize=7.5,frameon=False)
    save(fig,'02_same_crop_reference_ndvi')
    result=target.copy(); result['band_lower']=lo; result['band_upper']=hi; result.to_csv(out/'plot_values.csv',index=False)
    ref_keys=ref_keys.reset_index(drop=True).copy();ref_keys['displayed']=False;ref_keys.loc[chosen,'displayed']=True
    pd.concat([ref_keys,pd.DataFrame(refs,columns=target.day.tolist())],axis=1).to_csv(out/'reference_ensemble.csv.gz',index=False,compression='gzip')
    report={'unit':str(target.unit.iloc[0]),'file':str(target.file.iloc[0]),'parcel_id':int(target.parcel_id.iloc[0]),'crop_label':str(crop),'target_dates':len(x),'full_reference_pool':len(refs),'reference_parcels_displayed':len(chosen),'reference_count_min':int(n.min()),'reference_count_max':int(n.max()),'K':K,'scale':'F01 spatial scaled MAD, zero/nonfinite replaced by 1e-6','date_match':'exact calendar day; target full identity excluded; no interpolation or imputation','line_segments':'visual guides only; NaN breaks lines','status':'F01_REFERENCE_PLOTS_COMPLETE'}
    (out/'plot_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));print('F01_REFERENCE_PLOTS_COMPLETE')

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,default=Path('/data/sy/BA-PRAD'));p.add_argument('--unit',choices=CASES,default='2019_TCG');p.add_argument('--out',type=Path,required=True);p.add_argument('--max-reference-lines',type=int,default=0,help='0 = all; display only, statistics always full pool');p.add_argument('--reference-legend',action='store_true');a=p.parse_args()
    req(a.max_reference_lines>=0,'Negative display limit')
    out=a.out.resolve();req(not out.exists() or (out.is_dir() and not any(out.iterdir())), 'Output must be fresh/empty')
    t,k,r,c=rebuild(a.base.resolve(),a.unit);out.mkdir(parents=True,exist_ok=True);plot(t,k,r,c,out,a.max_reference_lines,a.reference_legend)
if __name__=='__main__': main()
