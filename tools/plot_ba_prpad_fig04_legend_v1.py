#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fig. 4 legend matching the frozen real-parcel V4 plotting script."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
from matplotlib.font_manager import fontManager

# Exact display colors and NDVI normalization from real_panels_final_v4.py.
CORE = '#248682'
BOUNDARY = '#E6B849'
FLAGGED = '#C82435'
UNFLAGGED = '#CCDBe5'
FONT_SIZE = 14  # increase/decrease this value to resize all legend text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('/data/sy/BA-PRAD/FINAL_FIGURES/Fig04_Legend'))
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fonts = {f.name for f in fontManager.ttflist}
    font = next(f for f in ('Arial', 'Liberation Sans', 'DejaVu Sans') if f in fonts)
    plt.rcParams.update({'font.family': font, 'font.size': FONT_SIZE,
                         'mathtext.fontset': 'stixsans', 'svg.fonttype': 'none',
                         'pdf.fonttype': 42, 'axes.unicode_minus': True})
    fig = plt.figure(figsize=(11.0, 1.12), facecolor='white')
    # Horizontal NDVI colorbar, matching the same YlGn mapping used by V4.
    cax = fig.add_axes([0.035, 0.57, 0.375, 0.27])
    sm = ScalarMappable(norm=Normalize(vmin=0.10, vmax=0.85, clip=True), cmap='YlGn')
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal', ticks=[0.10, 0.40, 0.70, 0.85])
    cb.set_ticklabels(['0.10', '0.40', '0.70', '0.85'])
    cb.ax.tick_params(labelsize=FONT_SIZE, length=3.5, width=0.8, pad=2)
    cb.outline.set_linewidth(0.8)
    cb.set_label('NDVI', fontsize=FONT_SIZE+1, labelpad=2)
    # Two columns of legend entries, using patches without extra outlines
    # so the swatches match the actual solid raster pixels.
    for x, handles in [(0.455, [Patch(facecolor=CORE, edgecolor='none', label=r'Core ($C_p$)'),
                                Patch(facecolor=BOUNDARY, edgecolor='none', label=r'Boundary ($B_p$)')]),
                       (0.685, [Patch(facecolor=FLAGGED, edgecolor='none', label='Flagged (response = 1)'),
                                Patch(facecolor=UNFLAGGED, edgecolor='none', label='Unflagged (response = 0)')])]:
        ax = fig.add_axes([x, 0.18, 0.30, 0.80]); ax.set_axis_off()
        ax.legend(handles=handles, loc='center left', frameon=False,
                  fontsize=FONT_SIZE, handlelength=1.7, handleheight=0.75,
                  handletextpad=0.65, labelspacing=0.48, borderaxespad=0,
                  borderpad=0)
    for ext in ('png', 'svg'):
        path = args.out / f'Fig04_legend.{ext}'
        fig.savefig(path, dpi=args.dpi, facecolor='white', bbox_inches='tight', pad_inches=0.035)
        print('SAVED', path)
    plt.close(fig)

if __name__ == '__main__':
    main()
