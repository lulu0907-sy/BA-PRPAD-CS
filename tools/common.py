"""Read frozen S02/S03 files directly on sy server; no ZIP or detector execution."""
import argparse, hashlib, io, json
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_RUN=Path('/data/sy/BA-PRAD/PAPER1_FINAL_SUPPLEMENT_V1/run_20261205_143649_13117')
PINS={'S02/calibration_rho_cutpoints.csv': '66232d32259abf8c66990bd395481f8eeeb3d169b3236c918ed86d673cf9adb5',
 'S02/heterogeneity_strata_pauc.csv': 'c2e377a76ac2d51984facb7dde531f2a3381b9536d2bb953b9a6075ccd220fb7',
 'S02/scale_distribution.csv': '678ce79149e8faebbe2d875d48a0ea5710edf6a84e680a86803300997b762d76',
 'S02/scale_rows.csv.gz': '6df3093a58f72f3dd835ccff8c1b732db7250c62d63a920f550026feb008fdeb',
 'S02/status.json': '383e0845558bb2105fed2f9fa2a626452ebc8ba196a16ca46207a0772a078be6',
 'S03/F02_endpoint_replay.csv': 'f9c47e688a9f18aec0232e24b192bdf3186bd45c5669db782d8a155d0152bf03',
 'S03/operating_points.csv': '31c1474be5080a804ceeefa13ee183d477a4e3fda92ed5c3de0f61ac8b29a567',
 'S03/partial_pauc.csv': '5878236591b30df25f2919c9b8b940fffb6d173e0c1484e3b422ed43c631fc89',
 'S03/spatial_summary.csv': 'df29f3e530a2b086e2ef7fbc5424e8358080247f4f696dd489ddeb5a552bc0c5',
 'S03/status.json': 'a0cb7424044dd1a7b0c0cd87ace57b5b17fdb46dcfd166a9c81a4eb227d0a0b6'}
BA='BA-PRPAD'; CS='BA-PRPAD-CS'
M=['MeanSTD','MedianMAD','ParcelMeanSTD','IForestTime',BA,CS]
C={'MeanSTD':'#89A86B','MedianMAD':'#D9822B','ParcelMeanSTD':'#91A7BA','IForestTime':'#8F80B9',BA:'#3B6E9C',CS:'#1F7A6E'}

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def parser(description):
    p=argparse.ArgumentParser(description=description)
    p.add_argument('--run-dir',type=Path,default=DEFAULT_RUN,help='Existing run directory containing S02 and S03')
    p.add_argument('--outdir',type=Path,required=True)
    p.add_argument('--dpi',type=int,default=600)
    return p

class Data:
    def __init__(self,a):
        self.path=a.run_dir.resolve(); self.out=a.outdir.resolve(); self.dpi=a.dpi
        require(self.path.is_dir(),f'Missing experiment directory: {self.path}')
        require(self.dpi>=150,'DPI must be >=150')
        require(self.out!=self.path and self.path not in self.out.parents,'Output must be outside frozen run')
        require(not self.out.exists(),'Use a new output directory')
        self.out.mkdir(parents=True)
        self.used={};self.font=None
    def _read_bytes(self,n):
        require(n in PINS,'Not an approved frozen input: '+n)
        p=self.path/n
        require(p.is_file(),'Missing original experiment result: '+str(p))
        b=p.read_bytes(); h=hashlib.sha256(b).hexdigest()
        require(h==PINS[n],f'SHA256 mismatch: {p}; expected {PINS[n]}, got {h}')
        self.used[n]=h
        print('INPUT_SHA256_PASS',n,flush=True)
        return b
    def read(self,n):
        return pd.read_csv(io.BytesIO(self._read_bytes(n)),compression='gzip' if n.endswith('.gz') else None,float_precision='round_trip')
    def status(self,n):
        return json.loads(self._read_bytes(n))
    def csv(self,n,df):df.to_csv(self.out/n,index=False)
    def finish(self,extra):
        (self.out/'render_audit.json').write_text(json.dumps(dict(source_mode='direct_frozen_result_files',run_dir=str(self.path),verified_input_files=len(self.used),inputs=self.used,font=self.font,**extra),indent=2,ensure_ascii=False))
        print('EXPORT_COMPLETE',self.out,flush=True)

def init_plot(d):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    avail={f.name for f in fontManager.ttflist};d.font=next(x for x in ['Arial','Helvetica','Liberation Sans','DejaVu Sans'] if x in avail)
    plt.rcParams.update({'font.family':d.font,'font.size':7.5,'axes.titlesize':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.2,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':True,'xtick.major.size':3,'ytick.major.size':3})
    return plt

def title(ax,letter,s):
    ax.set_title(f'({letter}) {s}',loc='left',fontweight='bold',pad=8)

def grid(ax,axis='y'):
    ax.set_axisbelow(True);ax.grid(axis=axis,color='#DDE3E8',lw=.55,ls='--')

def export(d,stem,panels):
    import matplotlib.pyplot as plt
    f,axs=plt.subplots(2,2,figsize=(18.2/2.54,11.4/2.54))
    f.subplots_adjust(left=.10,right=.965,bottom=.12,top=.925,wspace=.48,hspace=.69)
    for ax,fn in zip(axs.ravel(),panels):fn(ax)
    def save(fig,base):
        for ext in ['pdf','png','tiff']:
            kw={'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}
            fig.savefig(d.out/f'{base}.{ext}',dpi=d.dpi,facecolor='white',**kw)
    save(f,stem);plt.close(f)
    for letter,fn in zip('abcd',panels):
        f,ax=plt.subplots(figsize=(9.1/2.54,6.0/2.54));f.subplots_adjust(left=.19,right=.87 if (stem.startswith("Fig09") and letter=="c") else .94,bottom=.22,top=.87);fn(ax)
        save(f,f'{stem}_{letter}');plt.close(f)
