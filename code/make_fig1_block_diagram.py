"""
make_fig1_block_diagram.py - draw Fig. 1 (block diagram of the overall pipeline) in plain black and white.

Outputs (in outputs/figures_v5):
  Fig01_block_diagram.svg   vector copy
  Fig01_block_diagram.png   600 dpi copy for the Word file
  Fig01_block_diagram.tiff  1200 dpi copy

Usage:  python3 make_fig1_block_diagram.py [--base /path/to/NayaDuarPaper3]
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

ap = argparse.ArgumentParser()
ap.add_argument('--base', default='/Users/sikhan/Documents/NayaDuarPaper3')
args = ap.parse_args()
FIG = os.path.join(args.base, 'outputs', 'figures_v5')
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
})

W, H = 2.25, 1.25          # box width and height (inches, data units)
XS = [0.25, 2.85, 5.45, 8.05]   # left edge of the four columns
YS = [4.65, 2.75, 0.85]         # bottom edge of the three rows


def box(ax, col, row, title, lines, bold_box=False):
    x, y = XS[col], YS[row]
    ax.add_patch(Rectangle((x, y), W, H, fill=False, ec='black',
                           lw=1.6 if bold_box else 1.1))
    ax.text(x + W / 2, y + H - 0.12, title, ha='center', va='top',
            fontsize=10.5, fontweight='bold', linespacing=1.05)
    n_title = title.count('\n') + 1
    top = y + H - 0.14 - 0.22 * n_title          # bottom of the title block
    ax.text(x + W / 2, (top + y) / 2, '\n'.join(lines),
            ha='center', va='center', fontsize=8.8, linespacing=1.25)
    return x, y


def arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=12,
                                 lw=1.1, color='black', shrinkA=0, shrinkB=0))


fig, ax = plt.subplots(figsize=(10.6, 6.6))
ax.set_xlim(0, 10.55)
ax.set_ylim(0.55, 6.15)
ax.axis('off')

# row 1: data to splitting (left to right)
box(ax, 0, 0, 'Multichannel\nEEG input',
    ['RepOD: 16 of 19 ch, 250 Hz', 'MSU: 16 ch, 128 Hz',
     'Button-tone: 9 ch ERP,', '1024 Hz decimated to 128 Hz'])
box(ax, 1, 0, 'Preprocessing',
    ['Bandpass 0.5 to 45 Hz', 'Notch filter at 50 Hz', 'Z-score normalization', '(resting-state cohorts)'])
box(ax, 2, 0, 'Epoch\nsegmentation',
    ['4 s epochs, 50% overlap', '(resting-state cohorts)'])
box(ax, 3, 0, 'Data splitting',
    ['Subject-wise: LOSO, GKF-10', 'Leaky: stratified 10-fold', 'over epochs (RepOD, MSU)'],
    bold_box=True)
for c in range(3):
    arrow(ax, (XS[c] + W, YS[0] + H / 2), (XS[c + 1], YS[0] + H / 2))

# row 2: steps fitted on the training data of each fold (right to left)
box(ax, 3, 1, 'Class-conditional\nTucker (CC-Tucker)',
    ['Pooled spatial whitening', 'SZ and HC subspace bases'])
box(ax, 2, 1, 'Subspace projection\nand reconstruction error',
    ['Class-filtered signals', 'Projection energies', r'Error descriptors ($\delta$, $\rho$, $\eta$)'])
box(ax, 1, 1, 'Feature\nextraction',
    ['Hjorth, phase space,', 'band power, connectivity', '(517 features in total)'])
box(ax, 0, 1, 'Feature\nselection',
    ['Kruskal-Wallis test', 'Top 80 features', 'per training fold'])
arrow(ax, (XS[3] + W / 2, YS[0]), (XS[3] + W / 2, YS[1] + H))
for c in (3, 2, 1):
    arrow(ax, (XS[c], YS[1] + H / 2), (XS[c - 1] + W, YS[1] + H / 2))
pad = 0.13
ax.add_patch(Rectangle((XS[0] - pad, YS[1] - pad), XS[3] + W - XS[0] + 2 * pad,
                       H + 2 * pad, fill=False, ec='black', lw=0.9, ls=(0, (5, 3))))
ax.text(XS[0] - pad + 0.05, YS[1] + H + pad + 0.05,
        'Fitted on the training subjects or epochs of each fold only',
        ha='left', va='bottom', fontsize=8.8, style='italic')

# row 3: classification to output (left to right)
box(ax, 0, 2, 'Classification',
    ['SVM, RF, KNN, LDA', 'Soft-voting ensemble'])
box(ax, 1, 2, 'Performance\nevaluation',
    ['Epoch- and subject-level', 'ACC, SEN, SPE, MCC, AUC'])
box(ax, 2, 2, 'Leakage\nmeasurement',
    ['Leaky minus subject-wise', 'accuracy, change in', 'feature-set ranking'])
box(ax, 3, 2, 'Output',
    ['Schizophrenia versus', 'healthy control'], bold_box=True)
arrow(ax, (XS[0] + W / 2, YS[1] - pad), (XS[0] + W / 2, YS[2] + H))
for c in range(3):
    arrow(ax, (XS[c] + W, YS[2] + H / 2), (XS[c + 1], YS[2] + H / 2))

for ext, kw in (('svg', {}), ('png', {'dpi': 600}),
                ('tiff', {'dpi': 1200, 'pil_kwargs': {'compression': 'tiff_lzw'}})):
    fig.savefig(os.path.join(FIG, f'Fig01_block_diagram.{ext}'), format=ext,
                bbox_inches='tight', facecolor='white', **kw)
print('Fig. 1 ->', FIG)
